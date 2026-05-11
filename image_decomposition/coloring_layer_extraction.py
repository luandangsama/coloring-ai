"""Coloring Layer Extraction Module

This module provides functionality to decompose images into colorable layers by identifying
closed regions using connected component analysis. It's particularly useful for creating
coloring book pages, segmenting artwork, and extracting fillable areas from line drawings.

Key Features:
    - Binary thresholding using Otsu's method
    - Connected component analysis to identify regions
    - Closed region detection (regions not touching borders)
    - SVG path generation for each region
    - Batch SVG export with proper formatting

Typical Workflow:
    1. Load image and convert to grayscale
    2. Apply binary threshold to separate lines from background
    3. Identify connected components (regions)
    4. Filter closed regions (not touching image borders)
    5. Extract contours for each region
    6. Convert contours to SVG paths
    7. Generate individual SVG files for each region

Algorithm Details:
    - Uses OpenCV's connectedComponentsWithStats for region detection
    - Applies 4-connectivity for component analysis
    - Filters regions by minimum area threshold
    - Approximates contours using Douglas-Peucker algorithm
    - Generates SVG with fill-rule="evenodd" for proper rendering

Configuration Constants:
    - MIN_COMPONENT_AREA: Minimum pixels for a region to be considered (default: 10)
    - MIN_CONTOUR_AREA: Minimum contour area in pixels (default: 5.0)
    - CONTOUR_APPROXIMATION_EPSILON: Contour simplification factor (default: 0.5)

Examples:
    >>> from PIL import Image
    >>> img = Image.open('drawing.png')
    >>> result = image_to_svgs('drawing.png', 'output/svgs')
    >>> result.save('colored_preview.png')

Notes:
    - Input images should have clear line art with closed regions
    - Works best with black lines on white background
    - Very small color components (< MIN_COMPONENT_AREA) are merged into the nearest larger region
    - SVG files use fill-rule="evenodd" for proper hole handling

Author: Coloring AI Team
Version: 1.0
"""

from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import logging

logger = logging.getLogger(__name__)

# Constants
MIN_COMPONENT_AREA = 10
MIN_CONTOUR_AREA = 5.0
CONTOUR_APPROXIMATION_EPSILON = 0.5
COLOR_REGION_CLUSTERS = 12
COLOR_KMEANS_SAMPLE_SIZE = 50000
COLOR_KMEANS_RANDOM_SEED = 42
KMEANS_ASSIGNMENT_CHUNK_SIZE = 200000
COLOR_KMEANS_MAX_ITER = 50
COLOR_KMEANS_EPSILON = 0.5
COLOR_KMEANS_ATTEMPTS = 3
COLOR_MEDIAN_BLUR_KERNEL = 3
COLOR_COMPONENT_CONNECTIVITY = 8
IMAGE_BORDER_PADDING = 10


def process_image(img: Image.Image) -> Image.Image:
    """Convert image to grayscale."""
    return img.convert("L")


def contour_to_svg_path(contour):
    """
    Convert contour numpy array to SVG path string.
    
    Args:
        contour: numpy array of shape (N, 1, 2) or (N, 2)
    
    Returns:
        SVG path string like "M x0 y0 L x1 y1 ... Z"
    """
    try:
        pts = contour.reshape(-1, 2)
        
        if len(pts) < 2:
            return None

        # Start at first point
        x0, y0 = pts[0]
        commands = [f"M {float(x0):.2f} {float(y0):.2f}"]

        # Line to each subsequent point
        for x, y in pts[1:]:
            commands.append(f"L {float(x):.2f} {float(y):.2f}")

        # Close the path
        commands.append("Z")
        return " ".join(commands)
    except Exception as e:
        logger.warning(f"Error converting contour to SVG path: {e}")
        return None


def _apply_binary_threshold(gray):
    """
    Apply binary threshold to grayscale image.
    
    Returns:
        Binary image where lines are 0 (black), empty areas are 255 (white)
    """
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


LINE_MAX_CHANNEL_VALUE = 20  # pixels with all channels below this are treated as black lines

def _extract_protected_line_mask(img):
    """
    Return pixels that should stay out of color segmentation.

    Otsu thresholding handles black and anti-aliased dark line pixels without
    assuming a fixed line color threshold. A second pass restricts the mask to
    pixels that are actually near-black in the original image, so colored regions
    that fall below the Otsu boundary are not mistakenly protected as lines.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = _apply_binary_threshold(gray)
    is_dark_in_binary = binary == 0
    is_actually_dark = np.max(img, axis=2) < LINE_MAX_CHANNEL_VALUE
    return is_dark_in_binary & is_actually_dark


def _assign_pixels_to_centers(pixels, centers, assignment_chunk_size):
    """Assign Lab pixels to the nearest KMeans center without a large temp array."""
    labels = np.empty((pixels.shape[0],), dtype=np.int16)
    centers = centers.astype(np.float32)

    for start in range(0, pixels.shape[0], assignment_chunk_size):
        end = start + assignment_chunk_size
        chunk = pixels[start:end].astype(np.float32)
        distances = np.sum((chunk[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels[start:end] = np.argmin(distances, axis=1).astype(np.int16)

    return labels


def _normalize_median_kernel(kernel_size):
    """OpenCV median blur needs an odd kernel greater than 1."""
    if kernel_size <= 1:
        return 1
    return kernel_size if kernel_size % 2 == 1 else kernel_size + 1


def _cluster_non_line_pixels(
    color_source,
    protected_mask,
    *,
    color_region_clusters=COLOR_REGION_CLUSTERS,
    color_kmeans_sample_size=COLOR_KMEANS_SAMPLE_SIZE,
    color_kmeans_random_seed=COLOR_KMEANS_RANDOM_SEED,
    color_kmeans_max_iter=COLOR_KMEANS_MAX_ITER,
    color_kmeans_epsilon=COLOR_KMEANS_EPSILON,
    color_kmeans_attempts=COLOR_KMEANS_ATTEMPTS,
    color_median_blur_kernel=COLOR_MEDIAN_BLUR_KERNEL,
    min_component_area=MIN_COMPONENT_AREA,
    assignment_chunk_size=KMEANS_ASSIGNMENT_CHUNK_SIZE,
):
    """
    Cluster all non-line pixels by color and return a label image.

    Protected line pixels are labeled -1. Other pixels are labeled with their
    Lab-space color cluster id.
    """
    valid_mask = ~protected_mask
    label_image = np.full(protected_mask.shape, -1, dtype=np.int16)
    if not np.any(valid_mask):
        return label_image

    blur_kernel = _normalize_median_kernel(color_median_blur_kernel)
    smoothed = (
        cv2.medianBlur(color_source, blur_kernel)
        if blur_kernel > 1
        else color_source
    )
    lab = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB)
    pixels = lab[valid_mask].astype(np.float32)
    if pixels.size == 0:
        return label_image

    rng = np.random.default_rng(color_kmeans_random_seed)
    sample_count = min(color_kmeans_sample_size, pixels.shape[0])
    if sample_count < pixels.shape[0]:
        sample_indices = rng.choice(pixels.shape[0], size=sample_count, replace=False)
        fit_pixels = pixels[sample_indices]
    else:
        fit_pixels = pixels

    unique_colors = np.unique(fit_pixels.astype(np.uint8), axis=0).shape[0]
    max_clusters_by_area = max(1, pixels.shape[0] // min_component_area)
    cluster_count = min(color_region_clusters, unique_colors, max_clusters_by_area)
    if cluster_count <= 1:
        label_image[valid_mask] = 0
        return label_image

    cv2.setRNGSeed(color_kmeans_random_seed)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        color_kmeans_max_iter,
        color_kmeans_epsilon,
    )
    _, _, centers = cv2.kmeans(
        fit_pixels,
        cluster_count,
        None,
        criteria,
        color_kmeans_attempts,
        cv2.KMEANS_PP_CENTERS,
    )

    label_image[valid_mask] = _assign_pixels_to_centers(
        pixels,
        centers,
        assignment_chunk_size,
    )
    return label_image


def _svg_content_from_mask(
    mask,
    width,
    height,
    *,
    min_contour_area=MIN_CONTOUR_AREA,
    contour_approximation_epsilon=CONTOUR_APPROXIMATION_EPSILON,
):
    """Build the SVG document for one binary region mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    subpaths = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_contour_area:
            continue

        approx = cv2.approxPolyDP(cnt, contour_approximation_epsilon, True)
        d = contour_to_svg_path(approx)
        if d is not None:
            subpaths.append(d)

    if not subpaths:
        return None

    d_all = " ".join(subpaths)
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'fill="none" xmlns="http://www.w3.org/2000/svg">\n'
        f'<path d="{d_all}" fill="white" fill-rule="evenodd"/>\n'
        f'</svg>'
    )


def _build_large_color_region_labels(
    color_labels,
    *,
    min_component_area,
    color_component_connectivity,
):
    """Assign final region ids to connected color components above the area threshold."""
    region_labels = np.full(color_labels.shape, -1, dtype=np.int32)
    next_region_id = 1
    color_label_ids = sorted(
        int(label) for label in np.unique(color_labels) if label >= 0
    )

    for color_label in color_label_ids:
        cluster_mask = (color_labels == color_label).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cluster_mask,
            connectivity=color_component_connectivity,
        )

        component_order = sorted(
            range(1, num_labels),
            key=lambda component_label: int(
                stats[component_label, cv2.CC_STAT_AREA]
            ),
            reverse=True,
        )

        for component_label in component_order:
            area = int(stats[component_label, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue

            region_labels[labels == component_label] = next_region_id
            next_region_id += 1

    return region_labels


def _nearest_large_region_maps(region_labels):
    """Return distance and nearest-region lookup maps for already assigned regions."""
    large_region_mask = region_labels > 0
    if not np.any(large_region_mask):
        return None, None

    distance_input = np.full(region_labels.shape, 255, dtype=np.uint8)
    distance_input[large_region_mask] = 0
    distances, nearest_zero_labels = cv2.distanceTransformWithLabels(
        distance_input,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )

    label_to_region = np.zeros(int(nearest_zero_labels.max()) + 1, dtype=np.int32)
    label_to_region[nearest_zero_labels[large_region_mask]] = region_labels[
        large_region_mask
    ]
    nearest_region_labels = label_to_region[nearest_zero_labels]

    return distances, nearest_region_labels


def _merge_small_color_components_to_nearest_large_region(
    color_labels,
    region_labels,
    *,
    min_component_area,
    color_component_connectivity,
):
    """Merge connected color components below the threshold into the nearest large region."""
    if min_component_area <= 1:
        return region_labels

    distances, nearest_region_labels = _nearest_large_region_maps(region_labels)
    if distances is None:
        return region_labels

    merged_region_labels = region_labels.copy()
    color_label_ids = sorted(
        int(label) for label in np.unique(color_labels) if label >= 0
    )

    for color_label in color_label_ids:
        cluster_mask = (color_labels == color_label).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cluster_mask,
            connectivity=color_component_connectivity,
        )

        component_order = sorted(
            range(1, num_labels),
            key=lambda component_label: int(stats[component_label, cv2.CC_STAT_AREA]),
        )

        for component_label in component_order:
            area = int(stats[component_label, cv2.CC_STAT_AREA])
            if area == 0 or area >= min_component_area:
                continue

            component_pixels = labels == component_label
            component_nearest_regions = nearest_region_labels[component_pixels]
            valid_nearest_regions = component_nearest_regions[
                component_nearest_regions > 0
            ]
            if valid_nearest_regions.size == 0:
                continue

            component_distances = distances[component_pixels]
            min_distance = component_distances.min()
            closest_regions = component_nearest_regions[
                (component_distances == min_distance) & (component_nearest_regions > 0)
            ]
            if closest_regions.size == 0:
                closest_regions = valid_nearest_regions

            target_regions, counts = np.unique(closest_regions, return_counts=True)
            target_region = int(target_regions[np.argmax(counts)])
            merged_region_labels[component_pixels] = target_region

    return merged_region_labels


def _save_protected_line_art_png(img, protected_line_mask, output_path):
    """Save protected line pixels as a transparent PNG overlay."""
    line_art = np.zeros((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    line_art[protected_line_mask, :3] = img[protected_line_mask]
    line_art[protected_line_mask, 3] = 255
    cv2.imwrite(output_path, line_art)


def _find_closed_regions(binary, labels, stats):
    """
    Find closed regions (not touching image borders).
    
    Returns:
        Mask of closed regions
    """
    h, w = binary.shape
    closed_mask = np.zeros_like(binary, dtype=np.uint8)

    num_labels = len(stats)
    for label in range(1, num_labels):
        ys, xs = np.where(labels == label)
        if ys.size == 0:
            continue

        # Check if touches image border
        if (ys.min() == 0 or ys.max() == h-1 or
            xs.min() == 0 or xs.max() == w-1):
            continue  # Open to the outside

        # Check minimum area
        area = stats[label][cv2.CC_STAT_AREA]
        if area < MIN_COMPONENT_AREA:
            continue

        # Mark as closed area
        closed_mask[labels == label] = 255

    return closed_mask


def image_decomposition(img) -> Image.Image:
    """
    Decompose image into colored regions based on connected components.
    
    Args:
        img: OpenCV image (BGR format)
    
    Returns:
        PIL Image with colored connected components
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary = _apply_binary_threshold(gray)

        # Connected components analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=4
        )

        closed_mask = _find_closed_regions(binary, labels, stats)

        # Color closed regions
        color_img = img.copy()
        random.seed(42)  # for reproducibility
        
        for label in range(1, num_labels):
            if np.any(closed_mask[labels == label]):
                color = np.random.randint(0, 255, size=3, dtype=np.uint8)
                color_img[labels == label] = color
        
        pil_img = Image.fromarray(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
        return pil_img
    
    except Exception as e:
        logger.error(f"Error in image_decomposition: {e}")
        raise


def image_to_svgs(
    img_path,
    output_dir,
    reference_colored_path=None,
    *,
    min_component_area=MIN_COMPONENT_AREA,
    min_contour_area=MIN_CONTOUR_AREA,
    contour_approximation_epsilon=CONTOUR_APPROXIMATION_EPSILON,
    color_region_clusters=COLOR_REGION_CLUSTERS,
    color_kmeans_sample_size=COLOR_KMEANS_SAMPLE_SIZE,
    color_kmeans_random_seed=COLOR_KMEANS_RANDOM_SEED,
    assignment_chunk_size=KMEANS_ASSIGNMENT_CHUNK_SIZE,
    color_kmeans_max_iter=COLOR_KMEANS_MAX_ITER,
    color_kmeans_epsilon=COLOR_KMEANS_EPSILON,
    color_kmeans_attempts=COLOR_KMEANS_ATTEMPTS,
    color_median_blur_kernel=COLOR_MEDIAN_BLUR_KERNEL,
    color_component_connectivity=COLOR_COMPONENT_CONNECTIVITY,
    image_border_padding=IMAGE_BORDER_PADDING,
) -> Image.Image:
    """
    Convert image to SVG files for each protected-line/color region.

    Args:
        img_path: Path to input image
        output_dir: Directory to save SVG files
        reference_colored_path: Optional path to aligned colored reference image

    Returns:
        PIL Image with color components and the protected line layer overlaid
    """
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")

        img = cv2.copyMakeBorder(
            img,
            image_border_padding,
            image_border_padding,
            image_border_padding,
            image_border_padding,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        if reference_colored_path is not None:
            original_colored = cv2.imread(reference_colored_path)
            if original_colored is None:
                raise ValueError(
                    f"Could not read reference colored image: {reference_colored_path}"
                )
            original_colored = cv2.copyMakeBorder(
                original_colored,
                image_border_padding,
                image_border_padding,
                image_border_padding,
                image_border_padding,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        else:
            original_colored = None

        color_source = original_colored if original_colored is not None else img
        protected_line_mask = _extract_protected_line_mask(img)
        color_labels = _cluster_non_line_pixels(
            color_source,
            protected_line_mask,
            color_region_clusters=color_region_clusters,
            color_kmeans_sample_size=color_kmeans_sample_size,
            color_kmeans_random_seed=color_kmeans_random_seed,
            color_kmeans_max_iter=color_kmeans_max_iter,
            color_kmeans_epsilon=color_kmeans_epsilon,
            color_kmeans_attempts=color_kmeans_attempts,
            color_median_blur_kernel=color_median_blur_kernel,
            min_component_area=min_component_area,
            assignment_chunk_size=assignment_chunk_size,
        )
        h, w = protected_line_mask.shape

        os.makedirs(output_dir, exist_ok=True)
        _save_protected_line_art_png(
            img,
            protected_line_mask,
            os.path.join(output_dir, "protected_line_art.png"),
        )

        svg_mask_dir = os.path.join(output_dir, "svgs")
        os.makedirs(svg_mask_dir, exist_ok=True)
        colored_mask_dir = os.path.join(output_dir, "colored_masks")
        os.makedirs(colored_mask_dir, exist_ok=True)
        with open(
            os.path.join(output_dir, "region_extraction_settings.json"),
            "w",
            encoding="utf-8",
        ) as f:
            import json
            json.dump(
                {
                    "min_component_area": min_component_area,
                    "min_contour_area": min_contour_area,
                    "contour_approximation_epsilon": contour_approximation_epsilon,
                    "color_region_clusters": color_region_clusters,
                    "color_kmeans_sample_size": color_kmeans_sample_size,
                    "color_kmeans_random_seed": color_kmeans_random_seed,
                    "assignment_chunk_size": assignment_chunk_size,
                    "color_kmeans_max_iter": color_kmeans_max_iter,
                    "color_kmeans_epsilon": color_kmeans_epsilon,
                    "color_kmeans_attempts": color_kmeans_attempts,
                    "color_median_blur_kernel": color_median_blur_kernel,
                    "color_component_connectivity": color_component_connectivity,
                    "image_border_padding": image_border_padding,
                },
                f,
                indent=2,
            )

        rng = np.random.default_rng(color_kmeans_random_seed)
        color_img = np.ones_like(color_source) * 255

        region_labels = _build_large_color_region_labels(
            color_labels,
            min_component_area=min_component_area,
            color_component_connectivity=color_component_connectivity,
        )
        region_labels = _merge_small_color_components_to_nearest_large_region(
            color_labels,
            region_labels,
            min_component_area=min_component_area,
            color_component_connectivity=color_component_connectivity,
        )

        area_count = 1
        region_ids = sorted(
            int(region_id) for region_id in np.unique(region_labels) if region_id > 0
        )

        for region_label in region_ids:
            component_pixels = region_labels == region_label
            mask_svg = np.zeros((h, w), dtype=np.uint8)
            mask_svg[component_pixels] = 255

            svg_content = _svg_content_from_mask(
                mask_svg,
                w,
                h,
                min_contour_area=min_contour_area,
                contour_approximation_epsilon=contour_approximation_epsilon,
            )
            if svg_content is None:
                continue

            preview_color = rng.integers(0, 255, size=3, dtype=np.uint8)
            color_img[component_pixels] = (
                color_source[component_pixels]
                if original_colored is not None
                else preview_color
            )

            region_id = area_count

            mask_png = np.zeros_like(color_source, dtype=np.uint8)
            mask_png[component_pixels] = color_source[component_pixels]

            out_path = os.path.join(svg_mask_dir, f"area_{region_id:04d}.svg")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(svg_content)

            cv2.imwrite(
                os.path.join(colored_mask_dir, f"area_{region_id:04d}.png"),
                mask_png,
            )

            area_count += 1

        color_img[protected_line_mask] = img[protected_line_mask]
        logger.info(f"Generated {area_count - 1} SVG files in {output_dir}")

        pil_img = Image.fromarray(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
        return pil_img

    except Exception as e:
        logger.error(f"Error in image_to_svgs: {e}")
        raise
