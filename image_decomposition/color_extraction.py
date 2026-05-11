"""Extract a global color-by-number palette from decomposed colored masks.

The coloring layer step writes one PNG per closed facet under ``colored_masks``.
Each mask image has black background pixels and the source/reference color
inside that facet. This module starts from those masks:

1. Extract 4-5 weighted local KMeans colors from quantized unique colors.
2. Split each mask into local facets from that local palette.
3. Clean up narrow one-pixel color strips and tiny connected components.
4. Merge visually close local palette colors into a global palette.
5. Assign each local facet to a global palette index.
6. Write JSON/CSV metadata plus indexed preview images.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import cv2
import numpy as np


logger = logging.getLogger(__name__)

DEFAULT_MIN_KMEANS_AREA = 500
DEFAULT_LOCAL_COLORS = 5
DEFAULT_MERGE_THRESHOLD = 18.0
DEFAULT_MIN_CLUSTER_FRACTION = 0.03
DEFAULT_SAMPLE_SIZE = 6000
DEFAULT_RANDOM_SEED = 42
DEFAULT_COLOR_QUANTIZATION_BITS = 2
DEFAULT_KMEANS_MIN_DELTA = 1.0
DEFAULT_KMEANS_MAX_ITERATIONS = 80
DEFAULT_NARROW_STRIP_CLEANUP_RUNS = 3
DEFAULT_MIN_LABEL_AREA = 500
DEFAULT_MIN_SUBFACET_AREA = DEFAULT_MIN_LABEL_AREA
DEFAULT_SVG_MIN_CONTOUR_AREA = 0.0
DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON = 1.5
DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS = 2
DEFAULT_LINE_ART_MIN_CONTOUR_AREA = 20.0
DEFAULT_LINE_ART_CONTOUR_APPROXIMATION_EPSILON = 4.0
DEFAULT_LINE_ART_CONTOUR_SMOOTHING_ITERATIONS = 3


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
    local_index: int | None = None


@dataclass
class FacetInfo:
    """Color and geometry information for one decomposed facet."""

    facet_id: str
    file: str
    area: int
    centroid: tuple[int, int]
    local_colors: list[LocalColor] = field(default_factory=list)
    local_palette_index: int | None = None
    local_palette_rgb: np.ndarray | None = None
    local_palette_hex: str | None = None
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


def representative_local_color(
    candidate_id: int,
    facet_id: str,
    pixels_rgb: np.ndarray,
    source: str,
    local_index: int = 1,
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
        local_index=local_index,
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
    color_quantization_bits: int = DEFAULT_COLOR_QUANTIZATION_BITS,
    kmeans_min_delta: float = DEFAULT_KMEANS_MIN_DELTA,
    kmeans_max_iterations: int = DEFAULT_KMEANS_MAX_ITERATIONS,
    rng: np.random.Generator,
) -> list[LocalColor]:
    """Extract weighted local color candidates for one facet."""

    if pixels_rgb.shape[0] == 0:
        return []

    local_candidates, _ = extract_color_clusters(
        facet_id,
        pixels_rgb,
        candidate_start_id,
        min_kmeans_area=min_kmeans_area,
        local_colors=local_colors,
        min_cluster_fraction=min_cluster_fraction,
        sample_size=sample_size,
        color_quantization_bits=color_quantization_bits,
        kmeans_min_delta=kmeans_min_delta,
        kmeans_max_iterations=kmeans_max_iterations,
        rng=rng,
    )
    return local_candidates


def rgb_pixels_to_lab(pixels_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        pixels_rgb.reshape(-1, 1, 3).astype(np.uint8),
        cv2.COLOR_RGB2LAB,
    ).reshape(-1, 3).astype(np.float32)


def quantize_rgb_pixels(pixels_rgb: np.ndarray, bits_to_chop: int) -> np.ndarray:
    """Group near-identical RGB colors by dropping low-order bits."""

    pixels_uint8 = pixels_rgb.astype(np.uint8, copy=False)
    if bits_to_chop <= 0:
        return pixels_uint8

    bits = min(7, int(bits_to_chop))
    return ((pixels_uint8 >> bits) << bits).astype(np.uint8, copy=False)


def weighted_unique_color_vectors(
    pixels_rgb: np.ndarray,
    *,
    max_vectors: int,
    quantization_bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build weighted unique-color vectors, matching coloring-by-number's reducer."""

    quantized_rgb = quantize_rgb_pixels(pixels_rgb, quantization_bits)
    unique_rgb, counts = np.unique(
        quantized_rgb.reshape(-1, 3),
        axis=0,
        return_counts=True,
    )
    total_unique = int(unique_rgb.shape[0])

    if max_vectors > 0 and unique_rgb.shape[0] > max_vectors:
        top_indices = np.argpartition(counts, -max_vectors)[-max_vectors:]
        top_indices = top_indices[np.argsort(counts[top_indices])[::-1]]
        unique_rgb = unique_rgb[top_indices]
        counts = counts[top_indices]

    vectors_lab = rgb_pixels_to_lab(unique_rgb)
    weights = counts.astype(np.float32)
    weight_sum = float(weights.sum())
    if weight_sum > 0:
        weights /= weight_sum

    return unique_rgb.astype(np.float32), vectors_lab, weights, total_unique


def initialize_weighted_centers(
    vectors: np.ndarray,
    weights: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if vectors.shape[0] <= k:
        return vectors.astype(np.float32, copy=True)

    probabilities = weights.astype(np.float64)
    probability_sum = float(probabilities.sum())
    if probability_sum <= 0:
        probabilities = None
    else:
        probabilities /= probability_sum

    indices = rng.choice(vectors.shape[0], size=k, replace=False, p=probabilities)
    return vectors[indices].astype(np.float32, copy=True)


def weighted_kmeans(
    vectors: np.ndarray,
    weights: np.ndarray,
    k: int,
    *,
    rng: np.random.Generator,
    min_delta: float = DEFAULT_KMEANS_MIN_DELTA,
    max_iterations: int = DEFAULT_KMEANS_MAX_ITERATIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted K-means over unique colors, ported from the TS reducer idea."""

    if vectors.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int32)

    k = max(1, min(int(k), vectors.shape[0]))
    centers = initialize_weighted_centers(vectors, weights, k, rng)
    labels = np.zeros(vectors.shape[0], dtype=np.int32)

    for _ in range(max(1, max_iterations)):
        distances = np.sum((vectors[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1).astype(np.int32)
        new_centers = centers.copy()

        for cluster_idx in range(k):
            assigned = labels == cluster_idx
            if np.any(assigned):
                cluster_weights = weights[assigned]
                weight_sum = float(cluster_weights.sum())
                if weight_sum > 0:
                    new_centers[cluster_idx] = (
                        vectors[assigned] * cluster_weights[:, None]
                    ).sum(axis=0) / weight_sum
                continue

            weighted_errors = distances.min(axis=1) * weights
            new_centers[cluster_idx] = vectors[int(np.argmax(weighted_errors))]

        delta = float(np.sum(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers.astype(np.float32, copy=False)
        if delta <= min_delta:
            break

    distances = np.sum((vectors[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1).astype(np.int32)
    return centers, labels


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
    color_quantization_bits: int,
    kmeans_min_delta: float,
    kmeans_max_iterations: int,
    rng: np.random.Generator,
) -> tuple[list[LocalColor], np.ndarray]:
    """Extract local colors and assign every mask pixel to a local color."""

    area = int(pixels_rgb.shape[0])
    unique_count = np.unique(
        quantize_rgb_pixels(pixels_rgb, color_quantization_bits).reshape(-1, 3),
        axis=0,
    ).shape[0]
    if area < min_kmeans_area or unique_count < 2:
        local_color = representative_local_color(
            candidate_start_id,
            mask_id,
            pixels_rgb,
            source="representative",
        )
        return [local_color], np.zeros(area, dtype=np.int32)

    k = min(local_colors, unique_count, area)
    _, weighted_vectors_lab, weights, _ = weighted_unique_color_vectors(
        pixels_rgb,
        max_vectors=sample_size,
        quantization_bits=color_quantization_bits,
    )

    centers_lab, weighted_labels = weighted_kmeans(
        weighted_vectors_lab,
        weights,
        k,
        rng=rng,
        min_delta=kmeans_min_delta,
        max_iterations=kmeans_max_iterations,
    )

    weighted_counts = np.bincount(
        weighted_labels,
        weights=weights,
        minlength=centers_lab.shape[0],
    )
    dominant_cluster_order = np.argsort(weighted_counts)[::-1]
    total_weight = max(float(weighted_counts.sum()), 1.0)
    kept_cluster_indices = [
        int(cluster_idx)
        for cluster_idx in dominant_cluster_order
        if weighted_counts[cluster_idx] / total_weight >= min_cluster_fraction
    ]
    if not kept_cluster_indices:
        kept_cluster_indices = [int(dominant_cluster_order[0])]

    kept_centers_lab = centers_lab[kept_cluster_indices].astype(np.float32, copy=False)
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
                local_index=new_label + 1,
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


def build_lab_distance_matrix(local_colors: list[LocalColor]) -> np.ndarray:
    if not local_colors:
        return np.empty((0, 0), dtype=np.float32)

    labs = np.stack([color.lab for color in local_colors]).astype(np.float32)
    deltas = labs[:, None, :] - labs[None, :, :]
    return np.sqrt(np.sum(deltas * deltas, axis=2)).astype(np.float32)


def process_narrow_pixel_strip_cleanup(
    label_image: np.ndarray,
    local_colors: list[LocalColor],
    runs: int,
) -> np.ndarray:
    """Remove one-pixel indexed-color strips, following coloring-by-number."""

    if runs <= 0 or len(local_colors) <= 1:
        return label_image

    color_distances = build_lab_distance_matrix(local_colors)
    cleaned = label_image.copy()
    height, width = cleaned.shape
    if height < 3 or width < 3:
        return cleaned

    for _ in range(runs):
        replaced = 0
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                current = int(cleaned[y, x])
                if current < 0:
                    continue

                top = int(cleaned[y - 1, x])
                bottom = int(cleaned[y + 1, x])
                left = int(cleaned[y, x - 1])
                right = int(cleaned[y, x + 1])

                if (
                    top >= 0
                    and bottom >= 0
                    and left >= 0
                    and right >= 0
                    and current != top
                    and current != bottom
                    and current != left
                    and current != right
                ):
                    continue

                if top >= 0 and bottom >= 0 and current != top and current != bottom:
                    cleaned[y, x] = (
                        top
                        if color_distances[current, top] < color_distances[current, bottom]
                        else bottom
                    )
                    replaced += 1
                elif left >= 0 and right >= 0 and current != left and current != right:
                    cleaned[y, x] = (
                        left
                        if color_distances[current, left] < color_distances[current, right]
                        else right
                    )
                    replaced += 1

        if replaced == 0:
            break

    return cleaned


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
    color_quantization_bits: int,
    kmeans_min_delta: float,
    kmeans_max_iterations: int,
    narrow_strip_cleanup_runs: int,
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
        color_quantization_bits=color_quantization_bits,
        kmeans_min_delta=kmeans_min_delta,
        kmeans_max_iterations=kmeans_max_iterations,
        rng=rng,
    )

    y0, y1 = int(mask_ys.min()), int(mask_ys.max()) + 1
    x0, x1 = int(mask_xs.min()), int(mask_xs.max()) + 1
    label_image = np.full((y1 - y0, x1 - x0), -1, dtype=np.int16)
    label_image[mask_ys - y0, mask_xs - x0] = pixel_labels.astype(np.int16)
    label_image = process_narrow_pixel_strip_cleanup(
        label_image,
        local_color_candidates,
        narrow_strip_cleanup_runs,
    )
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
                local_index=local_color.local_index,
            )
            facets.append(
                FacetInfo(
                    facet_id=f"{mask_id}_{subfacet_count:03d}",
                    file=mask_path.name,
                    area=component_area,
                    centroid=(int(round(center_x)), int(round(center_y))),
                    local_colors=[component_color],
                    local_palette_index=local_color.local_index,
                    local_palette_rgb=local_color.rgb,
                    local_palette_hex=rgb_to_hex(local_color.rgb),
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
        "candidate_id": int(color.id),
        "local_index": color.local_index,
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
    local_palette_candidates: list[LocalColor],
    settings: dict[str, Any],
    min_label_area: int = DEFAULT_MIN_LABEL_AREA,
    svg_min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    svg_contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    svg_contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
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
        "local_palette_count": len(local_palette_candidates),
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
                "local_palette_index": facet.local_palette_index,
                "local_palette_rgb": (
                    np.clip(np.rint(facet.local_palette_rgb), 0, 255).astype(int).tolist()
                    if facet.local_palette_rgb is not None
                    else None
                ),
                "local_palette_hex": facet.local_palette_hex,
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

    facets_by_mask_id: dict[str, list[FacetInfo]] = {}
    file_by_mask_id: dict[str, str] = {}
    for facet in facets:
        mask_id = Path(facet.file).stem
        facets_by_mask_id.setdefault(mask_id, []).append(facet)
        file_by_mask_id.setdefault(mask_id, facet.file)

    local_palettes_by_mask_id: dict[str, list[LocalColor]] = {}
    for color in local_palette_candidates:
        local_palettes_by_mask_id.setdefault(color.facet_id, []).append(color)

    local_palettes_payload = {
        "summary": summary,
        "local_palettes": [
            {
                "mask_id": mask_id,
                "file": file_by_mask_id.get(mask_id, f"{mask_id}.png"),
                "palette": [
                    color_record(color)
                    for color in sorted(
                        colors,
                        key=lambda color: (
                            color.local_index
                            if color.local_index is not None
                            else color.id
                        ),
                    )
                ],
                "facets": [
                    {
                        "facet_id": facet.facet_id,
                        "area": int(facet.area),
                        "centroid": list(facet.centroid),
                        "local_palette_index": facet.local_palette_index,
                        "local_palette_hex": facet.local_palette_hex,
                        "global_palette_index": facet.palette_index,
                        "global_palette_hex": facet.palette_hex,
                    }
                    for facet in sorted(
                        facets_by_mask_id.get(mask_id, []),
                        key=lambda facet: facet.facet_id,
                    )
                ],
            }
            for mask_id, colors in sorted(local_palettes_by_mask_id.items())
        ],
    }
    (output_dir / "local_palettes.json").write_text(
        json.dumps(local_palettes_payload, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "facet_palette.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "facet_id",
                "file",
                "area",
                "local_palette_index",
                "local_hex",
                "palette_index",
                "hex",
                "rgb",
            ]
        )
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
                    facet.local_palette_index,
                    facet.local_palette_hex,
                    facet.palette_index,
                    facet.palette_hex,
                    rgb,
                ]
            )

    write_preview_images(
        colored_masks_dir,
        output_dir,
        facets,
        palette,
        protected_line_art_path=colored_masks_dir.parent / "protected_line_art.png",
        min_label_area=min_label_area,
    )
    write_numbered_line_art_svg(
        colored_masks_dir,
        output_dir / "paintbynumbers-lineart.svg",
        facets,
        min_label_area=min_label_area,
        min_contour_area=max(svg_min_contour_area, DEFAULT_LINE_ART_MIN_CONTOUR_AREA),
        contour_approximation_epsilon=max(
            svg_contour_approximation_epsilon,
            DEFAULT_LINE_ART_CONTOUR_APPROXIMATION_EPSILON,
        ),
        contour_smoothing_iterations=max(
            svg_contour_smoothing_iterations,
            DEFAULT_LINE_ART_CONTOUR_SMOOTHING_ITERATIONS,
        ),
    )
    write_filled_color_svg(
        colored_masks_dir,
        output_dir / "paintbynumbers-filled.svg",
        facets,
        min_contour_area=svg_min_contour_area,
        contour_approximation_epsilon=svg_contour_approximation_epsilon,
        contour_smoothing_iterations=svg_contour_smoothing_iterations,
    )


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


def load_protected_line_art_canvas(
    path: Path,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None

    protected_line_art = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if protected_line_art is None:
        return None

    expected_h, expected_w = shape[:2]
    if protected_line_art.shape[:2] != (expected_h, expected_w):
        logger.warning(
            "Ignoring protected line art with mismatched size: %s",
            path,
        )
        return None

    if protected_line_art.ndim == 2:
        line_rgb = cv2.cvtColor(protected_line_art, cv2.COLOR_GRAY2RGB)
        line_mask = protected_line_art < 255
    elif protected_line_art.shape[2] == 4:
        line_rgb = cv2.cvtColor(protected_line_art[:, :, :3], cv2.COLOR_BGR2RGB)
        line_mask = (protected_line_art[:, :, 3] > 0) & np.any(line_rgb < 250, axis=2)
    else:
        line_rgb = cv2.cvtColor(protected_line_art, cv2.COLOR_BGR2RGB)
        line_mask = np.any(line_rgb < 250, axis=2)

    canvas = np.full(shape, 255, dtype=np.uint8)
    canvas[line_mask] = line_rgb[line_mask]
    return canvas, line_mask


def overlay_protected_line_art(
    image_rgb: np.ndarray,
    line_canvas_rgb: np.ndarray,
    line_mask: np.ndarray,
) -> None:
    image_rgb[line_mask] = line_canvas_rgb[line_mask]


def format_svg_number(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def contour_points_to_svg_path(
    points: np.ndarray,
) -> str | None:
    points = points.reshape(-1, 2)
    if points.shape[0] < 2:
        return None

    first_x, first_y = points[0]
    commands = [
        f"M {format_svg_number(float(first_x))} "
        f"{format_svg_number(float(first_y))}"
    ]

    for index in range(1, points.shape[0]):
        prev_x, prev_y = points[index - 1]
        x, y = points[index]
        midpoint_x = (float(prev_x) + float(x)) / 2.0
        midpoint_y = (float(prev_y) + float(y)) / 2.0
        commands.append(
            f"Q {format_svg_number(midpoint_x)} "
            f"{format_svg_number(midpoint_y)} "
            f"{format_svg_number(float(x))} "
            f"{format_svg_number(float(y))}"
        )

    commands.append("Z")
    return " ".join(commands)


def is_outside_border_point(point: np.ndarray, width: int, height: int) -> bool:
    x = float(point[0])
    y = float(point[1])
    return x <= 0 or y <= 0 or x >= width - 1 or y >= height - 1


def reduce_contour_haar_wavelet(
    points: np.ndarray,
    *,
    skip_outside_borders: bool,
    width: int,
    height: int,
) -> np.ndarray:
    """Reduce a contour by averaging point pairs, matching the reference renderer."""

    if points.shape[0] <= 5:
        return points

    reduced = [points[0]]
    for index in range(1, points.shape[0] - 2, 2):
        point = points[index]
        next_point = points[index + 1]
        if skip_outside_borders and is_outside_border_point(point, width, height):
            reduced.append(point)
            reduced.append(next_point)
            continue

        reduced.append((point + next_point) / 2.0)

    reduced.append(points[-1])
    return np.asarray(reduced, dtype=np.float32)


def smooth_closed_contour_points(
    contour: np.ndarray,
    iterations: int,
    image_shape: tuple[int, int],
    x_offset: int,
    y_offset: int,
) -> np.ndarray:
    """Smooth a closed contour using the reference Haar-style point reduction."""

    points = contour.reshape(-1, 2).astype(np.float32)
    points[:, 0] += float(x_offset)
    points[:, 1] += float(y_offset)

    if points.shape[0] < 3:
        return points

    if points[0, 0] != points[-1, 0] or points[0, 1] != points[-1, 1]:
        points = np.vstack([points, points[0]])

    if iterations <= 0:
        return points

    height, width = image_shape
    for _ in range(iterations):
        points = reduce_contour_haar_wavelet(
            points,
            skip_outside_borders=True,
            width=width,
            height=height,
        )

    return points


def mask_indices_to_svg_paths(
    ys: np.ndarray,
    xs: np.ndarray,
    image_shape: tuple[int, int],
    *,
    min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
    external_only: bool = True,
) -> list[str]:
    if ys.size == 0 or xs.size == 0:
        return []

    height, width = image_shape
    y0 = max(0, int(ys.min()) - 1)
    y1 = min(height, int(ys.max()) + 2)
    x0 = max(0, int(xs.min()) - 1)
    x1 = min(width, int(xs.max()) + 2)

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    mask[ys - y0, xs - x0] = 255
    retrieval_mode = cv2.RETR_EXTERNAL if external_only else cv2.RETR_CCOMP
    contours, _ = cv2.findContours(mask, retrieval_mode, cv2.CHAIN_APPROX_SIMPLE)

    paths: list[str] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_contour_area:
            continue

        approx = cv2.approxPolyDP(
            contour,
            contour_approximation_epsilon,
            True,
        )
        smoothed = smooth_closed_contour_points(
            approx,
            contour_smoothing_iterations,
            image_shape,
            x0,
            y0,
        )
        path = contour_points_to_svg_path(smoothed)
        if path is not None:
            paths.append(path)

    return paths


def facet_svg_paths(
    colored_masks_dir: Path,
    facet: FacetInfo,
    image_shape: tuple[int, int],
    *,
    min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
    external_only: bool = True,
) -> list[str]:
    if facet.mask_indices is not None:
        ys, xs = facet.mask_indices
        return mask_indices_to_svg_paths(
            ys,
            xs,
            image_shape,
            min_contour_area=min_contour_area,
            contour_approximation_epsilon=contour_approximation_epsilon,
            contour_smoothing_iterations=contour_smoothing_iterations,
            external_only=external_only,
        )

    _, mask = load_mask_pixels(colored_masks_dir / facet.file)
    ys, xs = np.nonzero(mask)
    return mask_indices_to_svg_paths(
        ys,
        xs,
        image_shape,
        min_contour_area=min_contour_area,
        contour_approximation_epsilon=contour_approximation_epsilon,
        contour_smoothing_iterations=contour_smoothing_iterations,
        external_only=external_only,
    )


def label_geometry_for_facet(
    facet: FacetInfo,
    image_shape: tuple[int, int],
) -> tuple[tuple[float, float], float]:
    if facet.mask_indices is None:
        return (float(facet.centroid[0]), float(facet.centroid[1])), 28.0

    ys, xs = facet.mask_indices
    if ys.size == 0 or xs.size == 0:
        return (float(facet.centroid[0]), float(facet.centroid[1])), 28.0

    height, width = image_shape
    y0 = max(0, int(ys.min()) - 1)
    y1 = min(height, int(ys.max()) + 2)
    x0 = max(0, int(xs.min()) - 1)
    x1 = min(width, int(xs.max()) + 2)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    mask[ys - y0, xs - x0] = 255

    distances = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, max_distance, _, max_location = cv2.minMaxLoc(distances)
    if max_distance > 0:
        center = (float(x0 + max_location[0]), float(y0 + max_location[1]))
    else:
        center = (float(facet.centroid[0]), float(facet.centroid[1]))

    label_box = max(18.0, min(120.0, max(24.0, max_distance * 2.4)))
    return center, label_box


def label_svg_element(
    facet: FacetInfo,
    image_shape: tuple[int, int],
) -> str | None:
    if facet.palette_index is None:
        return None

    label = str(facet.palette_index)
    center, box_size = label_geometry_for_facet(facet, image_shape)
    font_size = 50 / max(1, len(label))
    x = center[0] - box_size / 2.0
    y = center[1] - box_size / 2.0

    return (
        f'<g class="label" data-facetId="{escape(facet.facet_id)}" '
        f'transform="translate({format_svg_number(x)},{format_svg_number(y)})">'
        f'<svg width="{format_svg_number(box_size)}" '
        f'height="{format_svg_number(box_size)}" overflow="visible" '
        f'viewBox="-50 -50 100 100" preserveAspectRatio="xMidYMid meet">'
        f'<text font-family="Tahoma" font-size="{font_size}" '
        f'dominant-baseline="middle" text-anchor="middle" fill="#000">'
        f'{escape(label)}</text></svg></g>'
    )


def embedded_protected_line_art_svg_element(
    protected_line_art_path: Path,
    width: int,
    height: int,
) -> str | None:
    if not protected_line_art_path.is_file():
        return None

    protected_line_art = cv2.imread(str(protected_line_art_path), cv2.IMREAD_UNCHANGED)
    if protected_line_art is None or protected_line_art.shape[:2] != (height, width):
        logger.warning(
            "Skipping protected line art SVG layer with mismatched size: %s",
            protected_line_art_path,
        )
        return None

    encoded = base64.b64encode(protected_line_art_path.read_bytes()).decode("ascii")
    return (
        '<image class="protected-line-art" x="0" y="0" '
        f'width="{width}" height="{height}" '
        f'href="data:image/png;base64,{encoded}" />'
    )


def svg_path_style(
    facet: FacetInfo,
    *,
    fill: bool,
    stroke: bool,
) -> str:
    if fill:
        rgb = np.clip(np.rint(facet.palette_rgb), 0, 255).astype(int).tolist()
        fill_color = f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"
        stroke_color = "#000" if stroke else fill_color
        stroke_width = "1px" if stroke else "1.5px"
        return (
            f"fill: {fill_color}; stroke: {stroke_color}; "
            f"stroke-width: {stroke_width}; stroke-linejoin: round;"
        )

    if stroke:
        return (
            "fill: none; stroke: #000; stroke-width: 1px; "
            "stroke-linejoin: round; stroke-linecap: round;"
        )

    return "fill: none; stroke: none;"


def write_paint_by_numbers_svg(
    colored_masks_dir: Path,
    output_path: Path,
    facets: list[FacetInfo],
    *,
    fill: bool,
    stroke: bool,
    add_labels: bool,
    include_protected_line_art: bool,
    external_contours_only: bool = True,
    min_label_area: int = DEFAULT_MIN_LABEL_AREA,
    min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
) -> None:
    if not facets:
        return

    first_image, _ = load_mask_pixels(colored_masks_dir / facets[0].file)
    height, width = first_image.shape[:2]
    display_width = format_svg_number(width / 4.0)
    display_height = format_svg_number(height / 4.0)
    elements = [
        '<?xml version="1.0" standalone="no"?>',
        (
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'preserveAspectRatio="xMinYMin meet" '
            f'style="width: {display_width}px; height: {display_height}px;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        f'<rect width="{width}" height="{height}" fill="#fff"></rect>',
    ]
    if include_protected_line_art:
        protected_line_art_element = embedded_protected_line_art_svg_element(
            colored_masks_dir.parent / "protected_line_art.png",
            width,
            height,
        )
        if protected_line_art_element is not None:
            elements.append(protected_line_art_element)

    for facet_index, facet in enumerate(facets):
        if facet.palette_index is None or facet.palette_rgb is None:
            continue

        paths = facet_svg_paths(
            colored_masks_dir,
            facet,
            (height, width),
            min_contour_area=min_contour_area,
            contour_approximation_epsilon=contour_approximation_epsilon,
            contour_smoothing_iterations=contour_smoothing_iterations,
            external_only=external_contours_only,
        )
        if not paths:
            continue

        d = " ".join(paths)
        elements.append(
            f'<path data-facetId="{escape(facet.facet_id)}" '
            f'data-render-index="{facet_index}" '
            f'data-color-index="{facet.palette_index}" d="{d}" '
            f'fill-rule="evenodd" '
            f'style="{svg_path_style(facet, fill=fill, stroke=stroke)}"></path>'
        )

        if add_labels and facet.draw_label and facet.area >= min_label_area:
            label_element = label_svg_element(facet, (height, width))
            if label_element is not None:
                elements.append(label_element)

    elements.append("</svg>")
    output_path.write_text("".join(elements), encoding="utf-8")


def write_numbered_line_art_svg(
    colored_masks_dir: Path,
    output_path: Path,
    facets: list[FacetInfo],
    *,
    min_label_area: int = DEFAULT_MIN_LABEL_AREA,
    min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
) -> None:
    write_paint_by_numbers_svg(
        colored_masks_dir,
        output_path,
        facets,
        fill=False,
        stroke=True,
        add_labels=True,
        include_protected_line_art=False,
        external_contours_only=True,
        min_label_area=min_label_area,
        min_contour_area=min_contour_area,
        contour_approximation_epsilon=contour_approximation_epsilon,
        contour_smoothing_iterations=contour_smoothing_iterations,
    )


def write_filled_color_svg(
    colored_masks_dir: Path,
    output_path: Path,
    facets: list[FacetInfo],
    *,
    min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
) -> None:
    write_paint_by_numbers_svg(
        colored_masks_dir,
        output_path,
        facets,
        fill=True,
        stroke=False,
        add_labels=False,
        include_protected_line_art=False,
        external_contours_only=False,
        min_contour_area=min_contour_area,
        contour_approximation_epsilon=contour_approximation_epsilon,
        contour_smoothing_iterations=contour_smoothing_iterations,
    )


def facet_mask_indices(
    colored_masks_dir: Path,
    facet: FacetInfo,
) -> tuple[np.ndarray, np.ndarray]:
    if facet.mask_indices is not None:
        return facet.mask_indices

    _, mask = load_mask_pixels(colored_masks_dir / facet.file)
    return np.nonzero(mask)


def draw_facet_border(
    image_rgb: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
) -> None:
    if ys.size == 0 or xs.size == 0:
        return

    mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    mask[ys, xs] = 255
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(image_rgb, contours, -1, color, thickness, cv2.LINE_AA)


def write_preview_images(
    colored_masks_dir: Path,
    output_dir: Path,
    facets: list[FacetInfo],
    palette: list[PaletteColor],
    protected_line_art_path: Path | None = None,
    min_label_area: int = DEFAULT_MIN_LABEL_AREA,
) -> None:
    if not facets:
        return

    first_image, _ = load_mask_pixels(colored_masks_dir / facets[0].file)
    preview = np.full_like(first_image, 255)
    labels_preview = np.full_like(first_image, 255)
    drawable_facets: list[tuple[FacetInfo, np.ndarray, np.ndarray, np.ndarray]] = []

    for facet in facets:
        if facet.palette_rgb is None or facet.palette_index is None:
            continue

        rgb = np.clip(np.rint(facet.palette_rgb), 0, 255).astype(np.uint8)
        ys, xs = facet_mask_indices(colored_masks_dir, facet)
        preview[ys, xs] = rgb
        labels_preview[ys, xs] = rgb
        drawable_facets.append((facet, ys, xs, rgb))

    for facet, ys, xs, _ in drawable_facets:
        draw_facet_border(preview, ys, xs)
        draw_facet_border(labels_preview, ys, xs)

    if protected_line_art_path is not None:
        line_art = load_protected_line_art_canvas(protected_line_art_path, first_image.shape)
        if line_art is not None:
            line_canvas_rgb, line_mask = line_art
            overlay_protected_line_art(preview, line_canvas_rgb, line_mask)
            overlay_protected_line_art(labels_preview, line_canvas_rgb, line_mask)

    for facet, _, _, _ in drawable_facets:
        if not facet.draw_label or facet.area < min_label_area:
            continue

        center, _ = label_geometry_for_facet(facet, first_image.shape[:2])
        draw_centered_label(
            labels_preview,
            str(facet.palette_index),
            (int(round(center[0])), int(round(center[1]))),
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
    color_quantization_bits: int = DEFAULT_COLOR_QUANTIZATION_BITS,
    kmeans_min_delta: float = DEFAULT_KMEANS_MIN_DELTA,
    kmeans_max_iterations: int = DEFAULT_KMEANS_MAX_ITERATIONS,
    narrow_strip_cleanup_runs: int = DEFAULT_NARROW_STRIP_CLEANUP_RUNS,
    min_label_area: int = DEFAULT_MIN_LABEL_AREA,
    svg_min_contour_area: float = DEFAULT_SVG_MIN_CONTOUR_AREA,
    svg_contour_approximation_epsilon: float = DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
    svg_contour_smoothing_iterations: int = DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
) -> dict[str, Any]:
    colored_masks_dir = resolve_colored_masks_dir(Path(input_path))
    if output_dir is None:
        output_path = colored_masks_dir.parent / "color_palette"
    else:
        output_path = Path(output_dir).expanduser().resolve()

    mask_paths = sorted(colored_masks_dir.glob("area_*.png"), key=facet_sort_key)
    if not mask_paths:
        raise ValueError(f"No area_*.png masks found in {colored_masks_dir}")

    min_facet_area = max(min_subfacet_area, min_label_area)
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
            min_subfacet_area=min_facet_area,
            color_quantization_bits=color_quantization_bits,
            kmeans_min_delta=kmeans_min_delta,
            kmeans_max_iterations=kmeans_max_iterations,
            narrow_strip_cleanup_runs=narrow_strip_cleanup_runs,
            rng=rng,
        )
        next_candidate_id += len(local_candidates)
        candidates.extend(local_candidates)
        facets.extend(mask_facets)

    active_candidates = [
        candidate for candidate in candidates if candidate.pixel_count > 0
    ]
    palette, candidate_to_palette = merge_local_colors(active_candidates, merge_threshold)
    assign_facets_to_palette(facets, palette, candidate_to_palette)

    settings = {
        "min_kmeans_area": min_kmeans_area,
        "local_colors": local_colors,
        "merge_threshold": merge_threshold,
        "min_cluster_fraction": min_cluster_fraction,
        "sample_size": sample_size,
        "random_seed": random_seed,
        "min_subfacet_area": min_facet_area,
        "min_label_area": min_facet_area,
        "color_quantization_bits": color_quantization_bits,
        "kmeans_min_delta": kmeans_min_delta,
        "kmeans_max_iterations": kmeans_max_iterations,
        "narrow_strip_cleanup_runs": narrow_strip_cleanup_runs,
        "svg_min_contour_area": svg_min_contour_area,
        "svg_contour_approximation_epsilon": svg_contour_approximation_epsilon,
        "svg_contour_smoothing_iterations": svg_contour_smoothing_iterations,
    }
    write_outputs(
        colored_masks_dir,
        output_path,
        facets,
        palette,
        active_candidates,
        settings,
        min_label_area=min_label_area,
        svg_min_contour_area=svg_min_contour_area,
        svg_contour_approximation_epsilon=svg_contour_approximation_epsilon,
        svg_contour_smoothing_iterations=svg_contour_smoothing_iterations,
    )

    return {
        "colored_masks_dir": str(colored_masks_dir),
        "output_dir": str(output_path),
        "facet_count": len(facets),
        "candidate_count": len(active_candidates),
        "local_palette_count": len(active_candidates),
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
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Maximum weighted unique colors to cluster per mask.",
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--min-subfacet-area", type=int, default=DEFAULT_MIN_SUBFACET_AREA)
    parser.add_argument(
        "--color-quantization-bits",
        type=int,
        default=DEFAULT_COLOR_QUANTIZATION_BITS,
        help="RGB low-order bits to drop before weighted local K-means.",
    )
    parser.add_argument(
        "--kmeans-min-delta",
        type=float,
        default=DEFAULT_KMEANS_MIN_DELTA,
        help="Stop weighted local K-means when center movement falls below this value.",
    )
    parser.add_argument(
        "--kmeans-max-iterations",
        type=int,
        default=DEFAULT_KMEANS_MAX_ITERATIONS,
    )
    parser.add_argument(
        "--narrow-strip-cleanup-runs",
        type=int,
        default=DEFAULT_NARROW_STRIP_CLEANUP_RUNS,
        help="Number of indexed-map cleanup passes for one-pixel color strips.",
    )
    parser.add_argument("--min-label-area", type=int, default=DEFAULT_MIN_LABEL_AREA)
    parser.add_argument(
        "--svg-min-contour-area",
        type=float,
        default=DEFAULT_SVG_MIN_CONTOUR_AREA,
    )
    parser.add_argument(
        "--svg-contour-approximation-epsilon",
        type=float,
        default=DEFAULT_SVG_CONTOUR_APPROXIMATION_EPSILON,
        help="Higher values simplify SVG outlines more aggressively.",
    )
    parser.add_argument(
        "--svg-contour-smoothing-iterations",
        type=int,
        default=DEFAULT_SVG_CONTOUR_SMOOTHING_ITERATIONS,
        help="Closed-contour smoothing passes for numbered line-art SVG paths.",
    )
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
        color_quantization_bits=args.color_quantization_bits,
        kmeans_min_delta=args.kmeans_min_delta,
        kmeans_max_iterations=args.kmeans_max_iterations,
        narrow_strip_cleanup_runs=args.narrow_strip_cleanup_runs,
        min_label_area=args.min_label_area,
        svg_min_contour_area=args.svg_min_contour_area,
        svg_contour_approximation_epsilon=args.svg_contour_approximation_epsilon,
        svg_contour_smoothing_iterations=args.svg_contour_smoothing_iterations,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
