"""Extract a global color-by-number palette from decomposed colored masks.

The coloring layer step writes one PNG per closed facet under ``colored_masks``.
Each mask image has black background pixels and the source/reference color
inside that facet. This module starts from those masks:

1. Extract 3-4 local KMeans colors for facets with enough area.
2. Merge visually close colors into a global palette.
3. Assign each facet to a palette index.
4. Write JSON/CSV metadata plus indexed preview images.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


logger = logging.getLogger(__name__)

DEFAULT_MIN_KMEANS_AREA = 500
DEFAULT_LOCAL_COLORS = 4
DEFAULT_MERGE_THRESHOLD = 18.0
DEFAULT_MIN_CLUSTER_FRACTION = 0.03
DEFAULT_SAMPLE_SIZE = 6000
DEFAULT_RANDOM_SEED = 42
DEFAULT_MIN_SUBFACET_AREA = 80


@dataclass
class LocalColor:
    """A weighted color candidate extracted from one facet."""

    id: int
    facet_id: str
    rgb: np.ndarray
    lab: np.ndarray
    pixel_count: int
    fraction: float
    source: str


@dataclass
class FacetInfo:
    """Color and geometry information for one decomposed facet."""

    facet_id: str
    file: str
    area: int
    centroid: tuple[int, int]
    local_colors: list[LocalColor] = field(default_factory=list)
    palette_index: int | None = None
    palette_rgb: np.ndarray | None = None
    palette_hex: str | None = None
    draw_label: bool = True
    mask_indices: tuple[np.ndarray, np.ndarray] | None = field(
        default=None,
        repr=False,
        compare=False,
    )


@dataclass
class PaletteColor:
    """One merged global palette color."""

    index: int
    rgb: np.ndarray
    lab: np.ndarray
    pixel_count: int
    candidate_count: int


def rgb_to_hex(rgb: np.ndarray | list[int]) -> str:
    values = np.asarray(rgb, dtype=np.uint8).tolist()
    return "#{:02X}{:02X}{:02X}".format(*values)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    rgb_uint8 = np.asarray(rgb, dtype=np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab_uint8 = np.clip(np.rint(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(lab_uint8, cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32)


def load_mask_pixels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read mask image: {path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mask = np.any(image_rgb != 0, axis=2)
    return image_rgb, mask


def facet_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    if match:
        return int(match.group(1)), path.name
    return 0, path.name


def facet_id_from_path(path: Path) -> str:
    return path.stem


def compute_centroid(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0, 0
    return int(round(float(xs.mean()))), int(round(float(ys.mean())))


def compute_centroid_from_indices(ys: np.ndarray, xs: np.ndarray) -> tuple[int, int]:
    if xs.size == 0:
        return 0, 0
    return int(round(float(xs.mean()))), int(round(float(ys.mean())))


def sample_pixels(
    pixels: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if pixels.shape[0] <= max_samples:
        return pixels
    indices = rng.choice(pixels.shape[0], size=max_samples, replace=False)
    return pixels[indices]


def representative_local_color(
    candidate_id: int,
    facet_id: str,
    pixels_rgb: np.ndarray,
    source: str,
) -> LocalColor:
    rgb = np.median(pixels_rgb, axis=0).astype(np.float32)
    return LocalColor(
        id=candidate_id,
        facet_id=facet_id,
        rgb=rgb,
        lab=rgb_to_lab(rgb),
        pixel_count=int(pixels_rgb.shape[0]),
        fraction=1.0,
        source=source,
    )


def extract_local_colors(
    facet_id: str,
    pixels_rgb: np.ndarray,
    candidate_start_id: int,
    *,
    min_kmeans_area: int = DEFAULT_MIN_KMEANS_AREA,
    local_colors: int = DEFAULT_LOCAL_COLORS,
    min_cluster_fraction: float = DEFAULT_MIN_CLUSTER_FRACTION,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    rng: np.random.Generator,
) -> list[LocalColor]:
    """Extract weighted local color candidates for one facet."""

    area = int(pixels_rgb.shape[0])
    if area == 0:
        return []

    unique_count = np.unique(pixels_rgb.reshape(-1, 3), axis=0).shape[0]
    if area < min_kmeans_area or unique_count < 2:
        return [
            representative_local_color(
                candidate_start_id,
                facet_id,
                pixels_rgb,
                source="representative",
            )
        ]

    k = min(local_colors, unique_count, area)
    sampled_rgb = sample_pixels(pixels_rgb, sample_size, rng)
    sampled_lab = cv2.cvtColor(
        sampled_rgb.reshape(-1, 1, 3).astype(np.uint8),
        cv2.COLOR_RGB2LAB,
    ).reshape(-1, 3)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.5,
    )
    compactness, labels, centers_lab = cv2.kmeans(
        sampled_lab.astype(np.float32),
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    del compactness

    labels = labels.reshape(-1)
    sample_counts = np.bincount(labels, minlength=k)
    order = np.argsort(sample_counts)[::-1]
    total_samples = float(sampled_rgb.shape[0])

    extracted: list[LocalColor] = []
    next_id = candidate_start_id
    for cluster_idx in order:
        count = int(sample_counts[cluster_idx])
        fraction = count / total_samples
        if fraction < min_cluster_fraction:
            continue

        center_lab = centers_lab[cluster_idx].astype(np.float32)
        center_rgb = lab_to_rgb(center_lab)
        extracted.append(
            LocalColor(
                id=next_id,
                facet_id=facet_id,
                rgb=center_rgb,
                lab=center_lab,
                pixel_count=max(1, int(round(area * fraction))),
                fraction=float(fraction),
                source="kmeans",
            )
        )
        next_id += 1

    if extracted:
        return extracted

    return [
        representative_local_color(
            candidate_start_id,
            facet_id,
            pixels_rgb,
            source="representative_fallback",
        )
    ]


def rgb_pixels_to_lab(pixels_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        pixels_rgb.reshape(-1, 1, 3).astype(np.uint8),
        cv2.COLOR_RGB2LAB,
    ).reshape(-1, 3).astype(np.float32)


def nearest_center_labels(
    pixels_lab: np.ndarray,
    centers_lab: np.ndarray,
    chunk_size: int = 100000,
) -> np.ndarray:
    labels = np.empty(pixels_lab.shape[0], dtype=np.int32)
    centers = centers_lab.astype(np.float32)

    for start in range(0, pixels_lab.shape[0], chunk_size):
        end = min(start + chunk_size, pixels_lab.shape[0])
        batch = pixels_lab[start:end].astype(np.float32)
        distances = np.sum((batch[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels[start:end] = np.argmin(distances, axis=1)

    return labels


def extract_color_clusters(
    mask_id: str,
    pixels_rgb: np.ndarray,
    candidate_start_id: int,
    *,
    min_kmeans_area: int,
    local_colors: int,
    min_cluster_fraction: float,
    sample_size: int,
    rng: np.random.Generator,
) -> tuple[list[LocalColor], np.ndarray]:
    """Extract local colors and assign every mask pixel to a local color."""

    area = int(pixels_rgb.shape[0])
    unique_count = np.unique(pixels_rgb.reshape(-1, 3), axis=0).shape[0]
    if area < min_kmeans_area or unique_count < 2:
        local_color = representative_local_color(
            candidate_start_id,
            mask_id,
            pixels_rgb,
            source="representative",
        )
        return [local_color], np.zeros(area, dtype=np.int32)

    k = min(local_colors, unique_count, area)
    sampled_rgb = sample_pixels(pixels_rgb, sample_size, rng)
    sampled_lab = rgb_pixels_to_lab(sampled_rgb)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.5,
    )
    compactness, sampled_labels, centers_lab = cv2.kmeans(
        sampled_lab.astype(np.float32),
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    del compactness

    sampled_labels = sampled_labels.reshape(-1)
    sample_counts = np.bincount(sampled_labels, minlength=k)
    dominant_cluster_order = np.argsort(sample_counts)[::-1]
    total_samples = float(sampled_rgb.shape[0])
    kept_cluster_indices = [
        int(cluster_idx)
        for cluster_idx in dominant_cluster_order
        if sample_counts[cluster_idx] / total_samples >= min_cluster_fraction
    ]
    if not kept_cluster_indices:
        kept_cluster_indices = [int(dominant_cluster_order[0])]

    kept_centers_lab = centers_lab[kept_cluster_indices].astype(np.float32)
    pixels_lab = rgb_pixels_to_lab(pixels_rgb)
    pixel_labels = nearest_center_labels(pixels_lab, kept_centers_lab)

    actual_counts = np.bincount(pixel_labels, minlength=len(kept_cluster_indices))
    local_label_order = np.argsort(actual_counts)[::-1]
    remapped_labels = np.empty_like(pixel_labels)
    local_colors_out: list[LocalColor] = []
    next_id = candidate_start_id

    for new_label, old_label in enumerate(local_label_order):
        assigned = pixel_labels == old_label
        count = int(np.count_nonzero(assigned))
        if count == 0:
            continue

        remapped_labels[assigned] = new_label
        center_lab = pixels_lab[assigned].mean(axis=0).astype(np.float32)
        center_rgb = lab_to_rgb(center_lab)
        local_colors_out.append(
            LocalColor(
                id=next_id,
                facet_id=mask_id,
                rgb=center_rgb,
                lab=center_lab,
                pixel_count=count,
                fraction=count / float(area),
                source="kmeans",
            )
        )
        next_id += 1

    if local_colors_out:
        return local_colors_out, remapped_labels

    local_color = representative_local_color(
        candidate_start_id,
        mask_id,
        pixels_rgb,
        source="representative_fallback",
    )
    return [local_color], np.zeros(area, dtype=np.int32)


def choose_merge_target_label(
    label_image: np.ndarray,
    component_mask: np.ndarray,
    source_label: int,
    local_colors: list[LocalColor],
) -> int | None:
    """Pick the best neighboring label for a small component."""

    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_ring = cv2.dilate(component_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    neighbor_ring &= ~component_mask

    neighbor_labels = label_image[neighbor_ring]
    neighbor_labels = neighbor_labels[neighbor_labels >= 0]
    if neighbor_labels.size == 0:
        return None

    different_labels = neighbor_labels[neighbor_labels != source_label]
    if different_labels.size > 0:
        neighbor_labels = different_labels

    labels, counts = np.unique(neighbor_labels, return_counts=True)
    max_count = counts.max()
    best_labels = labels[counts == max_count]
    if best_labels.size == 1:
        return int(best_labels[0])

    source_lab = local_colors[source_label].lab
    return int(
        min(
            best_labels,
            key=lambda label: float(np.linalg.norm(source_lab - local_colors[int(label)].lab)),
        )
    )


def merge_small_label_components(
    label_image: np.ndarray,
    local_colors: list[LocalColor],
    min_component_area: int,
) -> np.ndarray:
    """Merge tiny connected label components into adjacent color regions."""

    if min_component_area <= 1:
        return label_image

    merged = label_image.copy()
    for local_label in range(len(local_colors)):
        cluster_mask = (merged == local_label).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cluster_mask,
            connectivity=8,
        )

        component_order = sorted(
            range(1, num_labels),
            key=lambda component_label: int(stats[component_label, cv2.CC_STAT_AREA]),
        )
        for component_label in component_order:
            component_area = int(stats[component_label, cv2.CC_STAT_AREA])
            if component_area == 0 or component_area >= min_component_area:
                continue

            component_mask = labels == component_label
            target_label = choose_merge_target_label(
                merged,
                component_mask,
                local_label,
                local_colors,
            )
            if target_label is not None:
                merged[component_mask] = target_label

    return merged


def split_mask_into_facets(
    mask_path: Path,
    image_rgb: np.ndarray,
    mask: np.ndarray,
    candidate_start_id: int,
    *,
    min_kmeans_area: int,
    local_colors: int,
    min_cluster_fraction: float,
    sample_size: int,
    min_subfacet_area: int,
    rng: np.random.Generator,
) -> tuple[list[FacetInfo], list[LocalColor]]:
    """Split one colored mask into connected color sub-facets."""

    mask_id = facet_id_from_path(mask_path)
    mask_ys, mask_xs = np.nonzero(mask)
    pixels_rgb = image_rgb[mask]
    local_color_candidates, pixel_labels = extract_color_clusters(
        mask_id,
        pixels_rgb,
        candidate_start_id,
        min_kmeans_area=min_kmeans_area,
        local_colors=local_colors,
        min_cluster_fraction=min_cluster_fraction,
        sample_size=sample_size,
        rng=rng,
    )

    y0, y1 = int(mask_ys.min()), int(mask_ys.max()) + 1
    x0, x1 = int(mask_xs.min()), int(mask_xs.max()) + 1
    label_image = np.full((y1 - y0, x1 - x0), -1, dtype=np.int16)
    label_image[mask_ys - y0, mask_xs - x0] = pixel_labels.astype(np.int16)
    label_image = merge_small_label_components(
        label_image,
        local_color_candidates,
        min_subfacet_area,
    )
    final_label_counts = np.bincount(
        label_image[label_image >= 0].reshape(-1),
        minlength=len(local_color_candidates),
    )
    total_labeled_pixels = max(1, int(final_label_counts.sum()))
    for local_label, local_color in enumerate(local_color_candidates):
        local_color.pixel_count = int(final_label_counts[local_label])
        local_color.fraction = local_color.pixel_count / float(total_labeled_pixels)

    facets: list[FacetInfo] = []
    subfacet_count = 1
    for local_label, local_color in enumerate(local_color_candidates):
        cluster_mask = (label_image == local_label).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cluster_mask,
            connectivity=8,
        )

        component_order = sorted(
            range(1, num_labels),
            key=lambda component_label: int(
                stats[component_label, cv2.CC_STAT_AREA]
            ),
            reverse=True,
        )
        for component_label in component_order:
            component_area = int(stats[component_label, cv2.CC_STAT_AREA])
            if component_area == 0:
                continue

            component_ys, component_xs = np.nonzero(labels == component_label)
            component_ys = component_ys + y0
            component_xs = component_xs + x0

            center_x, center_y = centroids[component_label]
            center_x += x0
            center_y += y0
            component_color = LocalColor(
                id=local_color.id,
                facet_id=f"{mask_id}_{subfacet_count:03d}",
                rgb=local_color.rgb,
                lab=local_color.lab,
                pixel_count=component_area,
                fraction=component_area / float(pixels_rgb.shape[0]),
                source=f"{local_color.source}_component",
            )
            facets.append(
                FacetInfo(
                    facet_id=f"{mask_id}_{subfacet_count:03d}",
                    file=mask_path.name,
                    area=component_area,
                    centroid=(int(round(center_x)), int(round(center_y))),
                    local_colors=[component_color],
                    mask_indices=(component_ys, component_xs),
                )
            )
            subfacet_count += 1

    return facets, local_color_candidates


def merge_local_colors(
    candidates: list[LocalColor],
    merge_threshold: float = DEFAULT_MERGE_THRESHOLD,
) -> tuple[list[PaletteColor], dict[int, int]]:
    """Greedily merge close local colors in Lab space."""

    candidates = [candidate for candidate in candidates if candidate.pixel_count > 0]
    if not candidates:
        return [], {}

    clusters: list[dict[str, Any]] = []
    sorted_candidates = sorted(candidates, key=lambda c: c.pixel_count, reverse=True)

    for candidate in sorted_candidates:
        best_idx = None
        best_dist = float("inf")
        for idx, cluster in enumerate(clusters):
            dist = float(np.linalg.norm(candidate.lab - cluster["lab"]))
            if dist <= merge_threshold and dist < best_dist:
                best_idx = idx
                best_dist = dist

        if best_idx is None:
            clusters.append(
                {
                    "lab": candidate.lab.astype(np.float32).copy(),
                    "rgb": candidate.rgb.astype(np.float32).copy(),
                    "weight": int(candidate.pixel_count),
                    "candidate_ids": [candidate.id],
                }
            )
            continue

        cluster = clusters[best_idx]
        old_weight = int(cluster["weight"])
        new_weight = old_weight + int(candidate.pixel_count)
        cluster["lab"] = (
            cluster["lab"] * old_weight + candidate.lab * candidate.pixel_count
        ) / new_weight
        cluster["rgb"] = (
            cluster["rgb"] * old_weight + candidate.rgb * candidate.pixel_count
        ) / new_weight
        cluster["weight"] = new_weight
        cluster["candidate_ids"].append(candidate.id)

    while True:
        best_pair = None
        best_dist = float("inf")
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                dist = float(
                    np.linalg.norm(clusters[left]["lab"] - clusters[right]["lab"])
                )
                if dist <= merge_threshold and dist < best_dist:
                    best_pair = (left, right)
                    best_dist = dist

        if best_pair is None:
            break

        left, right = best_pair
        left_cluster = clusters[left]
        right_cluster = clusters.pop(right)
        old_weight = int(left_cluster["weight"])
        right_weight = int(right_cluster["weight"])
        new_weight = old_weight + right_weight
        left_cluster["lab"] = (
            left_cluster["lab"] * old_weight + right_cluster["lab"] * right_weight
        ) / new_weight
        left_cluster["rgb"] = (
            left_cluster["rgb"] * old_weight + right_cluster["rgb"] * right_weight
        ) / new_weight
        left_cluster["weight"] = new_weight
        left_cluster["candidate_ids"].extend(right_cluster["candidate_ids"])

    clusters.sort(key=lambda cluster: int(cluster["weight"]), reverse=True)

    palette: list[PaletteColor] = []
    candidate_to_palette: dict[int, int] = {}
    for index, cluster in enumerate(clusters, start=1):
        palette_rgb = np.clip(np.rint(cluster["rgb"]), 0, 255).astype(np.uint8)
        palette_lab = rgb_to_lab(palette_rgb)
        palette.append(
            PaletteColor(
                index=index,
                rgb=palette_rgb.astype(np.float32),
                lab=palette_lab,
                pixel_count=int(cluster["weight"]),
                candidate_count=len(cluster["candidate_ids"]),
            )
        )
        for candidate_id in cluster["candidate_ids"]:
            candidate_to_palette[candidate_id] = index

    return palette, candidate_to_palette


def assign_facets_to_palette(
    facets: list[FacetInfo],
    palette: list[PaletteColor],
    candidate_to_palette: dict[int, int],
) -> None:
    palette_by_index = {color.index: color for color in palette}

    for facet in facets:
        if not facet.local_colors:
            continue

        palette_weights: dict[int, int] = {}
        for local_color in facet.local_colors:
            palette_index = candidate_to_palette.get(local_color.id)
            if palette_index is None:
                distances = [
                    np.linalg.norm(local_color.lab - palette_color.lab)
                    for palette_color in palette
                ]
                palette_index = palette[int(np.argmin(distances))].index

            palette_weights[palette_index] = (
                palette_weights.get(palette_index, 0) + local_color.pixel_count
            )

        facet.palette_index = max(
            palette_weights.items(),
            key=lambda item: (item[1], -item[0]),
        )[0]
        palette_color = palette_by_index[facet.palette_index]
        facet.palette_rgb = palette_color.rgb
        facet.palette_hex = rgb_to_hex(palette_color.rgb)


def color_record(color: LocalColor) -> dict[str, Any]:
    return {
        "rgb": np.clip(np.rint(color.rgb), 0, 255).astype(int).tolist(),
        "hex": rgb_to_hex(color.rgb),
        "pixel_count": int(color.pixel_count),
        "fraction": round(float(color.fraction), 6),
        "source": color.source,
    }


def write_outputs(
    colored_masks_dir: Path,
    output_dir: Path,
    facets: list[FacetInfo],
    palette: list[PaletteColor],
    settings: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    unique_candidate_ids = {
        color.id
        for facet in facets
        for color in facet.local_colors
    }

    summary = {
        "mask_dir": str(colored_masks_dir),
        "mask_count": len({facet.file for facet in facets}),
        "facet_count": len(facets),
        "assigned_facet_count": sum(1 for facet in facets if facet.palette_index),
        "palette_size": len(palette),
        "candidate_count": len(unique_candidate_ids),
    }

    palette_payload = {
        "summary": summary,
        "settings": settings,
        "palette": [
            {
                "index": color.index,
                "rgb": np.clip(np.rint(color.rgb), 0, 255).astype(int).tolist(),
                "hex": rgb_to_hex(color.rgb),
                "pixel_count": int(color.pixel_count),
                "candidate_count": int(color.candidate_count),
            }
            for color in palette
        ],
    }
    (output_dir / "palette.json").write_text(
        json.dumps(palette_payload, indent=2),
        encoding="utf-8",
    )

    facets_payload = {
        "summary": summary,
        "facets": [
            {
                "facet_id": facet.facet_id,
                "file": facet.file,
                "area": int(facet.area),
                "centroid": list(facet.centroid),
                "source_mask": facet.file,
                "draw_label": facet.draw_label,
                "palette_index": facet.palette_index,
                "palette_rgb": (
                    np.clip(np.rint(facet.palette_rgb), 0, 255).astype(int).tolist()
                    if facet.palette_rgb is not None
                    else None
                ),
                "palette_hex": facet.palette_hex,
                "local_colors": [color_record(color) for color in facet.local_colors],
            }
            for facet in facets
        ],
    }
    (output_dir / "facets.json").write_text(
        json.dumps(facets_payload, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "facet_palette.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["facet_id", "file", "area", "palette_index", "hex", "rgb"])
        for facet in facets:
            rgb = ""
            if facet.palette_rgb is not None:
                rgb = " ".join(
                    str(v)
                    for v in np.clip(np.rint(facet.palette_rgb), 0, 255)
                    .astype(int)
                    .tolist()
                )
            writer.writerow(
                [
                    facet.facet_id,
                    facet.file,
                    facet.area,
                    facet.palette_index,
                    facet.palette_hex,
                    rgb,
                ]
            )

    write_preview_images(colored_masks_dir, output_dir, facets, palette)


def draw_centered_label(
    image_rgb: np.ndarray,
    text: str,
    center: tuple[int, int],
    background_rgb: np.ndarray,
) -> None:
    luminance = (
        0.2126 * float(background_rgb[0])
        + 0.7152 * float(background_rgb[1])
        + 0.0722 * float(background_rgb[2])
    )
    text_color = (0, 0, 0) if luminance > 150 else (255, 255, 255)
    outline_color = (255, 255, 255) if text_color == (0, 0, 0) else (0, 0, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45 if len(text) <= 2 else 0.38
    thickness = 1
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    x = int(center[0] - text_size[0] / 2)
    y = int(center[1] + text_size[1] / 2)
    y = max(text_size[1] + baseline, y)
    x = max(0, x)

    cv2.putText(image_rgb, text, (x, y), font, scale, outline_color, 3, cv2.LINE_AA)
    cv2.putText(image_rgb, text, (x, y), font, scale, text_color, thickness, cv2.LINE_AA)


def write_preview_images(
    colored_masks_dir: Path,
    output_dir: Path,
    facets: list[FacetInfo],
    palette: list[PaletteColor],
) -> None:
    if not facets:
        return

    first_image, _ = load_mask_pixels(colored_masks_dir / facets[0].file)
    preview = np.full_like(first_image, 255)
    labels_preview = np.full_like(first_image, 255)

    for facet in facets:
        if facet.palette_rgb is None or facet.palette_index is None:
            continue

        rgb = np.clip(np.rint(facet.palette_rgb), 0, 255).astype(np.uint8)
        if facet.mask_indices is not None:
            ys, xs = facet.mask_indices
            preview[ys, xs] = rgb
            labels_preview[ys, xs] = rgb
        else:
            _, mask = load_mask_pixels(colored_masks_dir / facet.file)
            preview[mask] = rgb
            labels_preview[mask] = rgb

    for facet in facets:
        if facet.palette_rgb is None or facet.palette_index is None:
            continue
        if not facet.draw_label:
            continue
        if facet.area < 80:
            continue
        draw_centered_label(
            labels_preview,
            str(facet.palette_index),
            facet.centroid,
            facet.palette_rgb,
        )

    cv2.imwrite(str(output_dir / "indexed_preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    cv2.imwrite(
        str(output_dir / "indexed_labels_preview.png"),
        cv2.cvtColor(labels_preview, cv2.COLOR_RGB2BGR),
    )
    write_palette_swatch(output_dir / "palette_swatch.png", palette)


def write_palette_swatch(path: Path, palette: list[PaletteColor]) -> None:
    if not palette:
        return

    swatch_w = 96
    swatch_h = 72
    cols = min(8, len(palette))
    rows = int(np.ceil(len(palette) / cols))
    image = np.full((rows * swatch_h, cols * swatch_w, 3), 255, dtype=np.uint8)

    for offset, color in enumerate(palette):
        row = offset // cols
        col = offset % cols
        y0 = row * swatch_h
        x0 = col * swatch_w
        rgb = np.clip(np.rint(color.rgb), 0, 255).astype(np.uint8)
        image[y0 : y0 + swatch_h, x0 : x0 + swatch_w] = rgb
        draw_centered_label(
            image,
            str(color.index),
            (x0 + swatch_w // 2, y0 + swatch_h // 2),
            rgb,
        )

    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def resolve_colored_masks_dir(input_path: Path) -> Path:
    input_path = input_path.expanduser().resolve()
    if input_path.name == "colored_masks":
        return input_path
    candidate = input_path / "colored_masks"
    if candidate.is_dir():
        return candidate
    raise ValueError(
        f"Expected a colored_masks directory or run directory containing one: {input_path}"
    )


def extract_palette_from_masks(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    min_kmeans_area: int = DEFAULT_MIN_KMEANS_AREA,
    local_colors: int = DEFAULT_LOCAL_COLORS,
    merge_threshold: float = DEFAULT_MERGE_THRESHOLD,
    min_cluster_fraction: float = DEFAULT_MIN_CLUSTER_FRACTION,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    random_seed: int = DEFAULT_RANDOM_SEED,
    min_subfacet_area: int = DEFAULT_MIN_SUBFACET_AREA,
) -> dict[str, Any]:
    colored_masks_dir = resolve_colored_masks_dir(Path(input_path))
    if output_dir is None:
        output_path = colored_masks_dir.parent / "color_palette"
    else:
        output_path = Path(output_dir).expanduser().resolve()

    mask_paths = sorted(colored_masks_dir.glob("area_*.png"), key=facet_sort_key)
    if not mask_paths:
        raise ValueError(f"No area_*.png masks found in {colored_masks_dir}")

    rng = np.random.default_rng(random_seed)
    facets: list[FacetInfo] = []
    candidates: list[LocalColor] = []
    next_candidate_id = 1

    for path in mask_paths:
        image_rgb, mask = load_mask_pixels(path)
        pixels_rgb = image_rgb[mask]
        area = int(pixels_rgb.shape[0])
        if area == 0:
            logger.warning("Skipping empty mask: %s", path)
            continue

        mask_facets, local_candidates = split_mask_into_facets(
            path,
            image_rgb,
            mask,
            next_candidate_id,
            min_kmeans_area=min_kmeans_area,
            local_colors=local_colors,
            min_cluster_fraction=min_cluster_fraction,
            sample_size=sample_size,
            min_subfacet_area=min_subfacet_area,
            rng=rng,
        )
        next_candidate_id += len(local_candidates)
        candidates.extend(local_candidates)
        facets.extend(mask_facets)

    palette, candidate_to_palette = merge_local_colors(candidates, merge_threshold)
    assign_facets_to_palette(facets, palette, candidate_to_palette)

    settings = {
        "min_kmeans_area": min_kmeans_area,
        "local_colors": local_colors,
        "merge_threshold": merge_threshold,
        "min_cluster_fraction": min_cluster_fraction,
        "sample_size": sample_size,
        "random_seed": random_seed,
        "min_subfacet_area": min_subfacet_area,
    }
    write_outputs(colored_masks_dir, output_path, facets, palette, settings)

    return {
        "colored_masks_dir": str(colored_masks_dir),
        "output_dir": str(output_path),
        "facet_count": len(facets),
        "candidate_count": len(candidates),
        "palette_size": len(palette),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a merged color-by-number palette from colored facet masks."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="image_decomposition/data/coloring_decompose/20260510145042/colored_masks",
        help="Path to colored_masks or its parent run directory.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Directory for palette outputs. Defaults to <run>/color_palette.",
    )
    parser.add_argument("--min-kmeans-area", type=int, default=DEFAULT_MIN_KMEANS_AREA)
    parser.add_argument("--local-colors", type=int, default=DEFAULT_LOCAL_COLORS)
    parser.add_argument("--merge-threshold", type=float, default=DEFAULT_MERGE_THRESHOLD)
    parser.add_argument(
        "--min-cluster-fraction",
        type=float,
        default=DEFAULT_MIN_CLUSTER_FRACTION,
    )
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--min-subfacet-area", type=int, default=DEFAULT_MIN_SUBFACET_AREA)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    result = extract_palette_from_masks(
        args.input_path,
        args.output_dir,
        min_kmeans_area=args.min_kmeans_area,
        local_colors=args.local_colors,
        merge_threshold=args.merge_threshold,
        min_cluster_fraction=args.min_cluster_fraction,
        sample_size=args.sample_size,
        random_seed=args.random_seed,
        min_subfacet_area=args.min_subfacet_area,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
