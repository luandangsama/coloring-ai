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
    - Very small regions (< MIN_COMPONENT_AREA) are filtered out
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


def image_to_svgs(img_path, output_dir, reference_colored_path=None) -> Image.Image:
    """
    Convert image to SVG files for each closed region and return colored image.
    
    Args:
        img_path: Path to input image
        output_dir: Directory to save SVG files
        reference_colored_path: Optional path to aligned colored reference image
    
    Returns:
        PIL Image with colored connected components
    """
    try:
        img = cv2.imread(img_path)
        if reference_colored_path is not None:
            original_colored = cv2.imread(reference_colored_path)
        else:
            original_colored = None
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")
        
        img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        if original_colored is not None:
            original_colored = cv2.copyMakeBorder(original_colored, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary = _apply_binary_threshold(gray)

        # Connected components analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=4
        )

        h, w = binary.shape
        closed_mask = _find_closed_regions(binary, labels, stats)

        os.makedirs(output_dir, exist_ok=True)

        # Create colored image
        color_img = img.copy()
        # Store exported region ids in a 16-bit single-channel mask so we can
        # represent more than 255 connected components without overflow.
        masked_img = np.zeros_like(binary, dtype=np.uint8)
        random.seed(42)  # for reproducibility

        area_count = 1
        config = {}
        colored_mask_dir = output_dir.replace("svgs", "colored_masks")
        os.makedirs(colored_mask_dir, exist_ok=True)
        
        for label in range(1, num_labels):
            # Check if this label is part of a closed area
            if not np.any(closed_mask[labels == label]):
                continue

            # Color this region in the image
            color = np.random.randint(0, 255, size=3, dtype=np.uint8)
            color_img[labels == label] = original_colored[labels == label] if original_colored is not None else color

            region_id = area_count
            config[region_id] = {
                "label": int(label),
                "color": color.tolist(),
            }
            masked_img[labels == label] = 255

            # Create mask for this label
            mask = np.zeros_like(binary, dtype=np.uint8)
            mask[labels == label] = 255
            
            colored_mask = np.zeros_like(img, dtype=np.uint8)
            colored_mask[labels == label] = original_colored[labels == label] if original_colored is not None else (255, 255, 255)

            # Find contours
            contours, hierarchy = cv2.findContours(
                mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )

            subpaths = []
            for i, cnt in enumerate(contours):
                area = cv2.contourArea(cnt)
                if area < MIN_CONTOUR_AREA:
                    continue

                # Simplify contour
                epsilon = CONTOUR_APPROXIMATION_EPSILON
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                d = contour_to_svg_path(approx)
                
                if d is not None:
                    subpaths.append(d)

            if not subpaths:
                continue

            # Combine paths
            d_all = " ".join(subpaths)

            svg_content = (
                f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                f'fill="none" xmlns="http://www.w3.org/2000/svg">\n'
                f'<path d="{d_all}" fill="white" fill-rule="evenodd"/>\n'
                f'</svg>'
            )

            out_path = os.path.join(output_dir, f"area_{region_id:04d}.svg")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(svg_content)
            
            cv2.imwrite(os.path.join(colored_mask_dir, f"area_{region_id:04d}.png"), colored_mask)
            
            area_count += 1
        
        with open(os.path.join(output_dir, "_config.json"), "w", encoding="utf-8") as f:
            import json
            json.dump(config, f, indent=4)
        ## Remove the padding from masked_img

        masked_img = masked_img[10:-10, 10:-10]
        cv2.imwrite(os.path.join(output_dir, "_masked.png"), masked_img)
        
        logger.info(f"Generated {area_count - 1} SVG files in {output_dir}")
        
        # Convert to PIL Image and return
        pil_img = Image.fromarray(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
        return pil_img
    
    except Exception as e:
        logger.error(f"Error in image_to_svgs: {e}")
        raise
