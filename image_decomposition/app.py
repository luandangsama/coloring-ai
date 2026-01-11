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

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for session management
BASE_DIR = Path(__file__).resolve().parent

# Load SAM model once at startup
logger = logging.getLogger(__name__)
logger.info("Loading SAM model...")
SAM_MODEL, SAM_PROCESSOR, SAM_DEVICE = load_sam_model()
logger.info(f"SAM model loaded successfully on device: {SAM_DEVICE}")

# Configuration
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def allowed_file(filename):
    """Check if file has allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(file):
    """Validate uploaded file."""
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
    """Render the HTML page."""
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    """Process image and return preview, while also preparing ZIP for download."""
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
    """Download the pre-generated ZIP file from the last /process call."""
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
    """Process image for line decomposition and return preview, while also preparing ZIP for download."""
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
    """Download the pre-generated ZIP file from the last /process-line call."""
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
    """Handle file too large errors."""
    return jsonify({"error": f"File too large (max {MAX_FILE_SIZE // (1024*1024)}MB)"}), 413


if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    app.run(debug=True, port=5001)
