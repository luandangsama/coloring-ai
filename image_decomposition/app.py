"""Flask Application for Image Decomposition

This Flask web application provides two main image processing services:
1. Coloring Layer Decomposition - Segments images into fillable regions
2. Line Layer Extraction - AI-powered line art segmentation

The application loads the SAM3 model once at startup for efficient processing
and uses session management to track user uploads and generated files.

Routes:
    GET  /                  - Main web interface
    POST /process           - Process image for coloring decomposition
    GET  /download-zip      - Download coloring decomposition results
    POST /process-line      - Process image for line layer extraction
    GET  /download-line-zip - Download line layer extraction results

Author: Coloring AI Team
"""

from flask import Flask, request, send_file, render_template, jsonify, session
from io import BytesIO
from PIL import Image
from coloring_layer_extraction import process_image, image_decomposition, image_to_svgs
from line_layer_extraction import extract_line_layers, load_sam_model
from datetime import datetime
import os
import zipfile
import numpy as np
import cv2
import logging
from pathlib import Path
from werkzeug.exceptions import RequestEntityTooLarge

# Initialize Flask application
app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for session management
BASE_DIR = Path(__file__).resolve().parent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load SAM model once at startup for better performance
# This avoids reloading the ~400MB model for each request
logger.info("Loading SAM model...")
SAM_MODEL, SAM_PROCESSOR, SAM_DEVICE = load_sam_model()
logger.info(f"SAM model loaded successfully on device: {SAM_DEVICE}")

# Application Configuration
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB limit for uploads
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE


def allowed_file(filename):
    """Check if uploaded file has an allowed extension.
    
    Validates file extension against ALLOWED_EXTENSIONS set to prevent
    processing of unsupported file types.
    
    Args:
        filename (str): Name of the uploaded file (e.g., 'image.png')
    
    Returns:
        bool: True if file extension is allowed, False otherwise
    
    Examples:
        >>> allowed_file('photo.png')
        True
        >>> allowed_file('document.pdf')
        False
        >>> allowed_file('noextension')
        False
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(file):
    """Validate uploaded file for security and compatibility.
    
    Performs comprehensive validation including:
    - File presence check
    - Extension validation
    - Image format verification (can PIL open it?)
    - Dimension constraints (10x10 to 10000x10000)
    
    Args:
        file: FileStorage object from Flask request.files
    
    Returns:
        tuple: (success: bool, result: Image or error_message: str)
            - If valid: (True, PIL.Image.Image)
            - If invalid: (False, "Error description")
    
    Examples:
        >>> is_valid, result = validate_image(request.files.get('image'))
        >>> if is_valid:
        ...     img = result  # PIL Image object
        ... else:
        ...     error = result  # Error message string
    """
    if file is None or file.filename == '':
        return False, "No file selected"
    
    if not allowed_file(file.filename):
        return False, f"File type not allowed. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
    
    try:
        img = Image.open(file.stream).convert("RGB")
        # Validate image dimensions
        if img.size[0] > 10000 or img.size[1] > 10000:
            return False, "Image dimensions too large (max 10000x10000)"
        if img.size[0] < 10 or img.size[1] < 10:
            return False, "Image dimensions too small (min 10x10)"
        return True, img
    except Exception as e:
        return False, f"Invalid image file: {str(e)}"


@app.route("/")
def index():
    """Render the main web interface.
    
    Serves the HTML page with dual-mode interface for:
    - Coloring decomposition (tab 1)
    - Line layer extraction (tab 2)
    
    Returns:
        str: Rendered HTML template
    
    Template: templates/index.html
    Static files: static/css/styles.css, static/js/app.js
    """
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    """Process uploaded image for coloring layer decomposition.
    
    This endpoint:
    1. Validates the uploaded image
    2. Applies connected component analysis
    3. Generates SVG files for each closed region
    4. Creates a ZIP file with all results
    5. Returns a preview image
    
    Request:
        - Method: POST
        - Content-Type: multipart/form-data
        - Body: 'image' field with file upload
    
    Response (Success):
        - Content-Type: image/png
        - Body: Preview image showing colored regions
        - Side effect: ZIP path stored in session['zip_path']
    
    Response (Error):
        - Content-Type: application/json
        - Status: 400 or 500
        - Body: {"error": "Error description"}
    
    Output Files:
        data/coloring_decompose/{timestamp}/
        ├── svgs/area_0001.svg, area_0002.svg, ...
        ├── original.png
        ├── decomposed.png
        └── coloring_result.zip
    
    Processing Time: 1-5 seconds typical
    """
    try:
        file = request.files.get("image")
        is_valid, result = validate_image(file)
        
        if not is_valid:
            return jsonify({"error": result}), 400
        
        img = result
        td = datetime.now()
        save_dir = f"data/coloring_decompose/{td.strftime('%Y%m%d%H%M%S')}"
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(f"{save_dir}/svgs", exist_ok=True)
            
            # Save original image
            temp_path = f"{save_dir}/original.png"
            img.save(temp_path)
            
            # Process and Generate SVGs in background
            out_img = image_to_svgs(temp_path, f"{save_dir}/svgs")
            out_img.save(f"{save_dir}/decomposed.png")
            
            # Collect SVG files
            SVG_DIR = BASE_DIR / save_dir / "svgs"
            svg_files = list(SVG_DIR.glob("*.svg"))
            
            if svg_files:
                # Create ZIP file and save to disk
                zip_path = f"{save_dir}/coloring_result.zip"
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    # Add SVG files
                    for svg_path in svg_files:
                        zf.write(svg_path, arcname=svg_path.name)
                    
                    # Add decomposed image
                    zf.write(f"{save_dir}/decomposed.png", arcname="decomposed.png")
                    
                    # Add original image
                    zf.write(temp_path, arcname="original.png")
                
                # Store ZIP path in session for later download
                session['zip_path'] = zip_path
                session['zip_filename'] = f"coloring_result_{save_dir}.zip"
                logger.info(f"ZIP created successfully with {len(svg_files)} SVG files at {zip_path}")
            
            # Return preview image
            buf = BytesIO()
            out_img.save(buf, format="PNG")
            buf.seek(0)
            
            logger.info("Image preview processed successfully")
            return send_file(buf, mimetype="image/png")
            
        except Exception as e:
            logger.error(f"Error during processing: {str(e)}")
            raise
    
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        return jsonify({"error": f"Processing error: {str(e)}"}), 500


@app.route("/download-zip", methods=["GET"])
def download_zip():
    """Download ZIP file from most recent coloring decomposition.
    
    Retrieves the ZIP file path from Flask session and serves it for download.
    Must be called after a successful /process request in the same session.
    
    Request:
        - Method: GET
        - Headers: Must include session cookie
    
    Response (Success):
        - Content-Type: application/zip
        - Content-Disposition: attachment
        - Body: ZIP file containing SVGs and images
    
    Response (Error):
        - Content-Type: application/json
        - Status: 404 or 500
        - Body: {"error": "Description"}
    
    ZIP Contents:
        - area_0001.svg, area_0002.svg, ... (individual regions)
        - decomposed.png (colored preview)
        - original.png (uploaded image)
    
    Requires:
        - Active Flask session
        - Previous successful /process call
    """
    try:
        zip_path = session.get('zip_path')
        zip_filename = session.get('zip_filename', 'coloring_result.zip')
        
        if not zip_path or not os.path.exists(zip_path):
            return jsonify({"error": "No ZIP file available. Please process an image first."}), 404
        
        logger.info(f"Serving ZIP file: {zip_path}")
        return send_file(
            zip_path,
            mimetype="application/zip",
            as_attachment=True,
            download_name=zip_filename,
        )
    
    except Exception as e:
        logger.error(f"Error downloading ZIP: {str(e)}")
        return jsonify({"error": f"Download error: {str(e)}"}), 500


@app.route("/process-line", methods=["POST"])
def process_line():
    """Process uploaded image for AI-powered line layer extraction.
    
    This endpoint performs advanced line art segmentation using:
    1. Gemini AI for semantic label extraction
    2. SAM3 (Segment Anything Model) for object segmentation
    3. Distance transform for mask expansion
    4. Line extraction within each mask
    5. SVG generation for each layer
    
    Request:
        - Method: POST
        - Content-Type: multipart/form-data
        - Body: 'image' field with file upload
    
    Response (Success):
        - Content-Type: image/png
        - Body: Preview image showing colored line layers
        - Side effect: ZIP path stored in session['line_zip_path']
    
    Response (Error):
        - Content-Type: application/json
        - Status: 400 or 500
        - Body: {"error": "Error description"}
    
    Output Files:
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
        └── line_result.zip
    
    Processing Time: 30-120 seconds (GPU recommended)
    
    Requirements:
        - GEMINI_APIKEY environment variable
        - Pre-loaded SAM3 model (loaded at startup)
        - Internet connection (for Gemini API)
    """
    try:
        file = request.files.get("image")
        is_valid, result = validate_image(file)
        
        if not is_valid:
            return jsonify({"error": result}), 400
        
        img = result
        td = datetime.now()
        save_dir = f"data/line_decompose/{td.strftime('%Y%m%d%H%M')}"
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(f"{save_dir}/svgs", exist_ok=True)
            os.makedirs(f"{save_dir}/images", exist_ok=True)
            
            # Save original image
            temp_path = f"{save_dir}/original.png"
            img.save(temp_path)
            
            # Process and Generate line layers (using pre-loaded model)
            out_img = extract_line_layers(temp_path, SAM_MODEL, SAM_PROCESSOR, SAM_DEVICE)
            
            # Collect SVG files and images
            SVG_DIR = BASE_DIR / save_dir / "svgs"
            IMG_DIR = BASE_DIR / save_dir / "images"
            svg_files = list(SVG_DIR.glob("*.svg"))
            img_files = list(IMG_DIR.glob("*.png"))
            
            if svg_files or img_files:
                # Create ZIP file and save to disk
                zip_path = f"{save_dir}/line_result.zip"
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    # Add SVG files
                    for svg_path in svg_files:
                        zf.write(svg_path, arcname=f"svgs/{svg_path.name}")
                    
                    # Add image files
                    for img_path in img_files:
                        zf.write(img_path, arcname=f"images/{img_path.name}")
                    
                    # Add original image
                    zf.write(temp_path, arcname="original.png")
                
                # Store ZIP path in session for later download
                session['line_zip_path'] = zip_path
                session['line_zip_filename'] = f"line_result_{save_dir.replace('/', '_')}.zip"
                logger.info(f"Line ZIP created successfully with {len(svg_files)} SVG files at {zip_path}")
            
            # Return preview image
            buf = BytesIO()
            out_img.save(buf, format="PNG")
            buf.seek(0)
            
            logger.info("Line image preview processed successfully")
            return send_file(buf, mimetype="image/png")
            
        except Exception as e:
            logger.error(f"Error during line processing: {str(e)}")
            raise
    
    except Exception as e:
        logger.error(f"Error processing line image: {str(e)}")
        return jsonify({"error": f"Processing error: {str(e)}"}), 500


@app.route("/download-line-zip", methods=["GET"])
def download_line_zip():
    """Download ZIP file from most recent line layer extraction.
    
    Retrieves the line extraction ZIP file path from Flask session and serves
    it for download. Must be called after successful /process-line request.
    
    Request:
        - Method: GET
        - Headers: Must include session cookie
    
    Response (Success):
        - Content-Type: application/zip
        - Content-Disposition: attachment
        - Body: ZIP file containing line layers
    
    Response (Error):
        - Content-Type: application/json
        - Status: 404 or 500
        - Body: {"error": "Description"}
    
    ZIP Contents:
        - svgs/ directory with labeled line SVGs
        - images/ directory with PNG layers and visualizations
        - original.png
    
    Requires:
        - Active Flask session
        - Previous successful /process-line call
    """
    try:
        zip_path = session.get('line_zip_path')
        zip_filename = session.get('line_zip_filename', 'line_result.zip')
        
        if not zip_path or not os.path.exists(zip_path):
            return jsonify({"error": "No ZIP file available. Please process an image first."}), 404
        
        logger.info(f"Serving line ZIP file: {zip_path}")
        return send_file(
            zip_path,
            mimetype="application/zip",
            as_attachment=True,
            download_name=zip_filename,
        )
    
    except Exception as e:
        logger.error(f"Error downloading line ZIP: {str(e)}")
        return jsonify({"error": f"Download error: {str(e)}"}), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle HTTP 413 Request Entity Too Large errors.
    
    Triggered when uploaded file exceeds MAX_CONTENT_LENGTH (50MB).
    Returns a user-friendly JSON error message.
    
    Args:
        error: Flask error object (automatically passed)
    
    Returns:
        tuple: (JSON response, HTTP status code 413)
    
    Response:
        {"error": "File too large (max 50MB)"}
    """
    return jsonify({"error": f"File too large (max {MAX_FILE_SIZE // (1024*1024)}MB)"}), 413


if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    app.run(debug=True, port=5001)
