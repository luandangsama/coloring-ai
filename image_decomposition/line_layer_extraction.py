"""Line Layer Extraction Module

This module implements AI-powered line art segmentation using a combination of:
1. Facebook's SAM3 (Segment Anything Model) for object segmentation
2. Google's Gemini AI for semantic label extraction
3. Computer vision techniques for line extraction and refinement

The module is designed to separate line drawings into meaningful layers based on the
objects depicted in the image, making it ideal for:
    - Comic book colorization workflows
    - Animation cel preparation
    - Educational material creation
    - Digital art processing
    - Line art organization

Architecture:
    ┌─────────────┐
    │ Input Image │
    └──────┬──────┘
           │
           ├─► Binary Conversion (line detection)
           │
           ├─► Gemini AI (semantic label extraction)
           │   "person", "car", "tree", etc.
           │
           └─► For each label:
               ├─► SAM3 Segmentation (find object masks)
               ├─► Mask Expansion (cover line boundaries)
               ├─► Line Extraction (extract lines within mask)
               └─► SVG Generation (vectorize lines)

Key Components:
    1. labels_extraction(): Uses Gemini AI to identify objects in the image
    2. load_sam_model(): Loads and caches SAM3 model for segmentation
    3. extract_line_layers(): Main processing pipeline
    4. save_mask_as_svg(): Converts binary masks to SVG format

Processing Pipeline:
    1. Convert image to binary (lines as foreground)
    2. Query Gemini AI to extract semantic labels
    3. For each label:
       a. Use SAM3 to segment matching objects
       b. Expand masks by 5 pixels (to cover line boundaries)
       c. Extract lines within expanded masks
       d. Save as separate SVG and PNG layers
    4. Save remaining unattributed lines
    5. Generate colored visualization

Configuration:
    - GEMINI_APIKEY: API key for Google Gemini (required)
    - SAM3 Model: facebook/sam3 from HuggingFace
    - Mask Expansion: 5 pixels (adjustable in code)
    - Device: CUDA if available, else CPU

Performance:
    - Model Loading: ~5-10 seconds (one-time at startup)
    - Per Image: 30-120 seconds depending on:
      * Number of objects detected
      * Image resolution
      * GPU availability
      * Network latency (Gemini API)

Limitations:
    - Requires valid Gemini API key
    - Processing time increases with image complexity
    - GPU strongly recommended for reasonable performance
    - May miss objects not identified by Gemini
    - Small or overlapping objects may be challenging

Environment Variables:
    GEMINI_APIKEY: Your Google Gemini API key (required)

Dependencies:
    - transformers: For SAM3 model
    - torch: PyTorch backend
    - google-genai: Gemini AI client
    - opencv-python: Image processing
    - scipy: Distance transforms
    - rembg: Background removal (imported but not actively used)

Examples:
    >>> # Process with pre-loaded model
    >>> model, processor, device = load_sam_model()
    >>> result = extract_line_layers(
    ...     'artwork.png',
    ...     model=model,
    ...     processor=processor,
    ...     device=device
    ... )
    
    >>> # Process standalone (model loads automatically)
    >>> result = extract_line_layers('artwork.png')

Output Structure:
    data/line_decompose/{timestamp}/
    ├── svgs/
    │   ├── 0_person_lines.svg
    │   ├── 1_car_lines.svg
    │   └── remaining_lines.svg
    ├── images/
    │   ├── 0_person_lines.png
    │   ├── all_lines.png
    │   ├── colored_lines.png
    │   └── remaining_lines.png

Author: Coloring AI Team
Version: 1.0
"""

import os
from dotenv import find_dotenv, load_dotenv
from google import genai
from google.genai import types
import numpy as np
import matplotlib
from PIL import Image, ImageDraw
from transformers import Sam3Processor, Sam3Model
import torch
from PIL import Image
import requests
import os
from PIL import Image
import cv2
import numpy as np
from rembg import remove, new_session
from PIL import Image
from rembg import remove
from scipy.interpolate import splprep, splev
from scipy.ndimage import distance_transform_edt
import scipy
from io import BytesIO
from datetime import datetime

load_dotenv(find_dotenv())

GEMINI_API_KEY = os.getenv("GEMINI_APIKEY")

with open("prompts/labels_extraction_prompt.txt", "r") as f:
    LABELS_EXTRACTION_PROMPT = f.read()

with open("prompts/labels_sorting_prompt.txt", "r") as f:
    LABELS_SORTING_PROMPT = f.read()

GEMINI_PRICING_INFO = {
    "gemini-2.5-pro": {
        "input_token_cost": 1.25 / 1000000,    # $ per input token
        "output_token_cost": 10 / 1000000,
    },
    'gemini-2.5-flash': {
        "input_token_cost": 0.3 / 1000000,    # $ per input token
        "output_token_cost": 2.5 / 1000000
    },
    'gemini-3-flash-preview': {
        "input_token_cost": 0.5 / 1000000,    # $ per input token
        "output_token_cost": 3 / 1000000
    }
}

def labels_extraction(image_bytes: bytes, model='gemini-2.5-flash') -> np.ndarray:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(
                data=image_bytes,
                mime_type='image/jpeg',
                ),
                LABELS_EXTRACTION_PROMPT
            ]
    )
    
    try:
        labels = response.text.split(", ")
        input_tokens = response.usage_metadata.prompt_token_count
        output_tokens = response.usage_metadata.candidates_token_count
        thinking_tokens = response.usage_metadata.thoughts_token_count
        model_version = response.model_version
        ### logging
        print(f"{model_version} Usage - Input tokens: {input_tokens}, Output tokens: {output_tokens}, Thinking tokens: {thinking_tokens}")
        total_cost = GEMINI_PRICING_INFO[model_version]["input_token_cost"] * input_tokens + \
                     GEMINI_PRICING_INFO[model_version]["output_token_cost"] * (output_tokens + thinking_tokens)

        return {'labels': labels, 'cost': total_cost}
    except Exception as e:
        print("Error in labels extraction:", e)
        print("Response text:", response.text)
        return {}

def labels_sorting(labels: list, image_bytes: bytes, model='gemini-2.5-flash') -> list:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(
                data=image_bytes,
                mime_type='image/jpeg',
                ),
                LABELS_SORTING_PROMPT.format(extracted_labels=", ".join(labels))
            ]
    )
    try:
        sorted_labels = response.text.split(", ")
        input_tokens = response.usage_metadata.prompt_token_count
        output_tokens = response.usage_metadata.candidates_token_count
        thinking_tokens = response.usage_metadata.thoughts_token_count
        model_version = response.model_version
        ### logging
        print(f"{model_version} Usage - Input tokens: {input_tokens}, Output tokens: {output_tokens}, Thinking tokens: {thinking_tokens}")
        total_cost = GEMINI_PRICING_INFO[model_version]["input_token_cost"] * input_tokens + \
                     GEMINI_PRICING_INFO[model_version]["output_token_cost"] * (output_tokens + thinking_tokens)

        return {'labels': sorted_labels, 'cost': total_cost}
    except Exception as e:
        print("Error in labels sorting:", e)
        print("Response text:", response.text)
        return {'labels': labels, 'cost': 0}

def save_mask_as_svg(mask: np.ndarray, svg_path: str):
    """Convert a binary mask to a simple SVG by contour tracing.

    - Accepts 2D or 3D mask arrays; for 3D, first channel is used.
    - Writes filled shapes for each external contour.
    """
    # Ensure single-channel binary mask
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    h, w = mask.shape[:2]
    mask_bin = (mask > 0).astype(np.uint8)

    # Find external contours
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Build SVG content
    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    ]

    for cnt in contours:
        if cnt is None or len(cnt) == 0:
            continue
        pts = cnt.squeeze(1)
        if pts.ndim != 2 or pts.shape[0] < 2:
            continue
        # Path: move to first point, then line through remaining, close
        d = f'M {int(pts[0][0])} {int(pts[0][1])} '
        d += ' '.join(f'L {int(x)} {int(y)}' for x, y in pts[1:])
        d += ' Z'
        svg_lines.append(f'<path d="{d}" fill="white" stroke="none"/>')

    svg_lines.append('</svg>')

    # Write to file
    os.makedirs(os.path.dirname(svg_path), exist_ok=True)
    with open(svg_path, 'w') as f:
        f.write('\n'.join(svg_lines))

def load_sam_model():
    """Load SAM model and processor once."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    return model, processor, device

def extract_line_layer(image, text, remaining_masks, save_path: str, model=None, processor=None, device=None):
    """Extract line layers from image using SAM model.
    
    Args:
        image: PIL Image input
        save_path: Path to save the output SVG
    """

    ## Load SAM model if not provided
    if model is None or processor is None:
        model, processor, device = load_sam_model()
    elif device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Segment using text prompt
    inputs = processor(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
                outputs,
                threshold=0.5,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]
        print(f"Extracted {len(results['masks'])} masks for label: {text}")
        if len(results['masks']) == 0:
            return None, None

        masks = results['masks'].cpu().numpy().astype(np.uint8)
        dist = distance_transform_edt(1 - masks)
        expanded_mask = dist <= 5   # expand masks by 5 pixels to cover lines better
        all_masks = np.sum(expanded_mask, axis=0, keepdims=False) > 0
        
        line_layers =  all_masks[:, :, np.newaxis] * remaining_masks

        color = np.random.randint(0, 255, size=(3,), dtype=np.uint8)
        color_map = np.zeros_like(remaining_masks)
        color_map[line_layers[:, :, 0] > 0] = color

        # Image.fromarray(line_layers).save(f"{save_path}/images/{text}_lines.png")
        # save_mask_as_svg(line_layers, f"{save_path}/svgs/{text}_lines.svg")

        return Image.fromarray(color_map), line_layers

def extract_line_layers(image_path: str, save_dir: str, model=None, processor=None, device=None, mllm_model='gemini-2.5-flash'):
    """Extract line layers from image using SAM model.
    
    Args:
        image_path: Path to input image
        model: Pre-loaded SAM model (optional, will load if not provided)
        processor: Pre-loaded SAM processor (optional, will load if not provided)
        device: Device to use (optional, will detect if not provided)
    """
    ## Load image
    image = Image.open(image_path).convert("RGB")

    ## Reverse to get lines
    image_arr = np.array(image)
    _, bw = cv2.threshold(image_arr, 100, 255, cv2.THRESH_BINARY_INV)

    ## Get image bytes
    image_bytes = BytesIO()
    image.save(image_bytes, format='JPEG')

    ## Get labels
    results = labels_extraction(image_bytes.getvalue(), model=mllm_model)
    labels = results.get('labels') or []
    cost = results.get('cost') or 0.0
    
    Image.fromarray(bw).save(f"{save_dir}/images/all_lines.png")

    if len(labels) == 0:
        print("No labels extracted, saving all lines only.")
    
    print("Extracted labels:", labels)
    ## Load SAM model if not provided
    if model is None or processor is None:
        model, processor, device = load_sam_model()
    elif device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    remaining_masks = bw.copy()
    color_map = np.zeros_like(image_arr)
    num_masks = []
    all_layers = []
    extracted_labels = []
    for label in labels:
        # Segment using text prompt
        inputs = processor(images=image, text=label, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
                outputs,
                threshold=0.5,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]
        num_masks.append(len(results['masks']))
        if len(results['masks']) == 0:
            continue

        masks = results['masks'].cpu().numpy().astype(np.uint8)
        dist = distance_transform_edt(1 - masks)
        expanded_mask = dist <= 5   # expand masks by 5 pixels to cover lines better
        all_masks = np.sum(expanded_mask, axis=0, keepdims=False) > 0
        
        line_layers =  all_masks[:, :, np.newaxis] * remaining_masks
        if np.sum(line_layers > 0) < 10:
            print(f"Skipping label {label} due to insufficient line pixels.")
            continue

        remaining_masks = remaining_masks * (line_layers == 0)

        ## Color lines with a random color for visualization
        color = np.random.randint(0, 255, size=(3,), dtype=np.uint8)
        color_map[line_layers[:, :, 0] > 0] = color

        ### Append into the list
        all_layers.append((line_layers, label))
        extracted_labels.append(label)
    
    ### Color remaining lines
    if np.sum(remaining_masks > 0) > 10:
        color = np.random.randint(0, 255, size=(3,), dtype=np.uint8)
        color_map[remaining_masks[:, :, 0] > 0] = color
    colored_img = Image.fromarray(color_map)
    colored_img.save(f"{save_dir}/images/colored_lines.png")
    print("Number of masks per label:", num_masks)

    ### sort all_layers by the np.sum(element > 0)
    # all_layers = sorted(all_layers, key=lambda x: np.sum(x[0] > 0), reverse=True)
    ### Sort by LLM
    color_image_bytes = BytesIO()
    image.save(color_image_bytes, format='JPEG')
    sorting_results = labels_sorting(extracted_labels, color_image_bytes.getvalue(), model=mllm_model)
    sorted_labels = sorting_results.get('labels')
    cost += sorting_results.get('cost', 0.0)
    print("Extracted labels:", extracted_labels)
    print("Sorted labels:", sorted_labels)
     ### Reorder all_layers according to sorted_labels
    
    all_layers_dict = {label: layer for layer, label in all_layers}
    all_layers = [(all_layers_dict[label], label) for label in sorted_labels if label in all_layers_dict]

    accumulated_masks = np.zeros((image.size[1], image.size[0]), dtype=np.uint8)
    for idx, (line_layers, label) in enumerate(all_layers):
        # Save as PNG with black lines on transparent background
        line_mask = line_layers[:, :, 0] if line_layers.ndim == 3 else line_layers
        accumulated_masks += line_mask
        rgba = np.zeros((line_mask.shape[0], line_mask.shape[1], 4), dtype=np.uint8)
        rgba[accumulated_masks > 0] = [0, 0, 0, 255]  # Black lines with full opacity
        Image.fromarray(rgba, 'RGBA').save(f"{save_dir}/images/{idx}_{label}_lines.png")
        # Also save as SVG
        save_mask_as_svg(line_layers, f"{save_dir}/svgs/{idx}_{label}_lines.svg")

    # Save remaining lines
    if np.sum(remaining_masks > 0) > 10:
        # Save as PNG with black lines on transparent background
        rem_mask = remaining_masks[:, :, 0] if remaining_masks.ndim == 3 else remaining_masks
        accumulated_masks += rem_mask
        rem_rgba = np.zeros((rem_mask.shape[0], rem_mask.shape[1], 4), dtype=np.uint8)
        rem_rgba[accumulated_masks > 0] = [0, 0, 0, 255]  # Black lines with full opacity
        Image.fromarray(rem_rgba, 'RGBA').save(f"{save_dir}/images/{idx + 1}_remaining_lines.png")
        # Also save remaining lines as SVG
        save_mask_as_svg(remaining_masks, f"{save_dir}/svgs/{idx + 1}_remaining_lines.svg")
    
    return {"colored_img": colored_img, 'cost': cost}