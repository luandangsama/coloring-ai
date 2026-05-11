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

from flask import Flask, request, send_file, render_template, jsonify, session, redirect, url_for
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from io import BytesIO
from PIL import Image
from coloring_layer_extraction import (
    COLOR_COMPONENT_CONNECTIVITY,
    COLOR_KMEANS_ATTEMPTS,
    COLOR_KMEANS_EPSILON,
    COLOR_KMEANS_MAX_ITER,
    COLOR_KMEANS_RANDOM_SEED,
    COLOR_KMEANS_SAMPLE_SIZE,
    COLOR_MEDIAN_BLUR_KERNEL,
    COLOR_REGION_CLUSTERS,
    CONTOUR_APPROXIMATION_EPSILON,
    IMAGE_BORDER_PADDING,
    KMEANS_ASSIGNMENT_CHUNK_SIZE,
    MIN_COMPONENT_AREA,
    MIN_CONTOUR_AREA,
    image_decomposition,
    image_to_svgs,
    process_image,
)
from color_extraction import (
    DEFAULT_LOCAL_COLORS,
    DEFAULT_MERGE_THRESHOLD,
    DEFAULT_MIN_CLUSTER_FRACTION,
    DEFAULT_MIN_KMEANS_AREA,
    DEFAULT_MIN_LABEL_AREA,
    DEFAULT_MIN_SUBFACET_AREA,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SAMPLE_SIZE,
    extract_palette_from_masks,
)
from line_layer_extraction import extract_line_layers, load_sam_model, extract_line_layer, save_mask_as_svg
from datetime import datetime
import os
import zipfile
import numpy as np
import cv2
import logging
from pathlib import Path
from werkzeug.exceptions import RequestEntityTooLarge
from functools import wraps
import json
import secrets
import hashlib

# Initialize Flask application
app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for session management
BASE_DIR = Path(__file__).resolve().parent

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# User Management
USERS_FILE = BASE_DIR / "users.json"
API_TOKENS_FILE = BASE_DIR / "api_tokens.json"


class User(UserMixin):
    """User class for Flask-Login authentication."""
    def __init__(self, username):
        self.id = username
        self.username = username


def load_users():
    """Load users from JSON file."""
    if not USERS_FILE.exists():
        # Create default user file
        default_users = {
            "varmeta100m": {
                "password_hash": hashlib.sha256("varmeta@2030100m".encode()).hexdigest()
            }
        }
        with open(USERS_FILE, 'w') as f:
            json.dump(default_users, f, indent=2)
    
    with open(USERS_FILE, 'r') as f:
        return json.load(f)


def load_api_tokens():
    """Load API tokens from JSON file."""
    if not API_TOKENS_FILE.exists():
        with open(API_TOKENS_FILE, 'w') as f:
            json.dump({}, f, indent=2)
        return {}
    
    with open(API_TOKENS_FILE, 'r') as f:
        return json.load(f)


def save_api_tokens(tokens):
    """Save API tokens to JSON file."""
    with open(API_TOKENS_FILE, 'w') as f:
        json.dump(tokens, f, indent=2)


def verify_password(username, password):
    """Verify username and password."""
    users = load_users()
    if username in users:
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        return password_hash == users[username]["password_hash"]
    return False


def require_api_token(f):
    """Decorator to require API token authentication for API endpoints."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Check if user is logged in via session (web UI)
        if current_user.is_authenticated:
            return f(*args, **kwargs)
        
        # Check for API token in headers
        token = request.headers.get('X-API-Token')
        if not token:
            return jsonify({"error": "Missing API token. Include X-API-Token header."}), 401
        
        api_tokens = load_api_tokens()
        if token not in api_tokens:
            return jsonify({"error": "Invalid API token"}), 401
        
        return f(*args, **kwargs)
    return decorated_function


@login_manager.user_loader
def load_user(user_id):
    """Load user by ID for Flask-Login."""
    users = load_users()
    if user_id in users:
        return User(user_id)
    return None

# Load SAM model once at startup for better performance
# This avoids reloading the ~400MB model for each request
logger.info("Loading SAM model...")
SAM_MODEL, SAM_PROCESSOR, SAM_DEVICE = None, None, None # load_sam_model()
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


def get_form_int(name, default, min_value=None, max_value=None):
    """Parse and validate an integer form field."""
    raw_value = request.form.get(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be an integer")

    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be at most {max_value}")
    return value


def get_form_float(name, default, min_value=None, max_value=None):
    """Parse and validate a float form field."""
    raw_value = request.form.get(name, str(default)).strip()
    try:
        value = float(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be a number")

    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be at most {max_value}")
    return value


@app.route("/")
@login_required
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
    stage_defaults = {
        "min_component_area": MIN_COMPONENT_AREA,
        "min_contour_area": MIN_CONTOUR_AREA,
        "contour_approximation_epsilon": CONTOUR_APPROXIMATION_EPSILON,
        "color_region_clusters": COLOR_REGION_CLUSTERS,
        "color_kmeans_sample_size": COLOR_KMEANS_SAMPLE_SIZE,
        "color_kmeans_random_seed": COLOR_KMEANS_RANDOM_SEED,
        "assignment_chunk_size": KMEANS_ASSIGNMENT_CHUNK_SIZE,
        "color_kmeans_max_iter": COLOR_KMEANS_MAX_ITER,
        "color_kmeans_epsilon": COLOR_KMEANS_EPSILON,
        "color_kmeans_attempts": COLOR_KMEANS_ATTEMPTS,
        "color_median_blur_kernel": COLOR_MEDIAN_BLUR_KERNEL,
        "color_component_connectivity": COLOR_COMPONENT_CONNECTIVITY,
        "image_border_padding": IMAGE_BORDER_PADDING,
    }
    return render_template(
        "index.html",
        username=current_user.username,
        stage_defaults=stage_defaults,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login for web interface.
    
    GET: Display login form
    POST: Process login credentials and create session
    
    Request (POST):
        - Content-Type: application/x-www-form-urlencoded
        - Body: username, password
    
    Response (Success):
        - Redirect to main interface
    
    Response (Error):
        - Render login page with error message
    """
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if verify_password(username, password):
            user = User(username)
            login_user(user)
            logger.info(f"User {username} logged in successfully")
            
            next_page = request.args.get('next')
            return redirect(next_page or url_for('index'))
        else:
            logger.warning(f"Failed login attempt for username: {username}")
            return render_template("login.html", error="Invalid username or password")
    
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    """Handle user logout.
    
    Clears user session and redirects to login page.
    
    Returns:
        Redirect to login page
    """
    username = current_user.username
    logout_user()
    logger.info(f"User {username} logged out")
    return redirect(url_for('login'))


@app.route("/api/generate-token", methods=["POST", "GET"])
@login_required
def generate_api_token():
    """Generate a new API token for the current user.
    
    Request:
        - Method: POST or GET
        - Authentication: Required (logged in user)
    
    Response:
        - Content-Type: text/html (GET) or application/json (POST)
        - Body: Token page or {"token": "generated_token", "username": "username"}
    
    The generated token can be used for API authentication via X-API-Token header.
    """
    token = secrets.token_urlsafe(32)
    api_tokens = load_api_tokens()
    api_tokens[token] = {
        "username": current_user.username,
        "created_at": datetime.now().isoformat()
    }
    save_api_tokens(api_tokens)
    
    logger.info(f"API token generated for user: {current_user.username}")
    
    if request.method == "GET":
        return render_template("token.html", token=token, username=current_user.username)
    
    return jsonify({"token": token, "username": current_user.username})


@app.route("/api/tokens", methods=["GET"])
@login_required
def list_api_tokens():
    """List all API tokens for the current user.
    
    Request:
        - Method: GET
        - Authentication: Required (logged in user)
    
    Response:
        - Content-Type: application/json
        - Body: {"tokens": [{"token": "...", "created_at": "..."}]}
    """
    api_tokens = load_api_tokens()
    user_tokens = [
        {"token": token, "created_at": data["created_at"]}
        for token, data in api_tokens.items()
        if data["username"] == current_user.username
    ]
    return jsonify({"tokens": user_tokens})


@app.route("/process", methods=["POST"])
@require_api_token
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
        - Optional Body: 'reference_image' field with aligned colored image upload
    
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
        reference_file = request.files.get("reference_image")
        reference_img = None
        if reference_file and reference_file.filename:
            is_valid_reference, reference_result = validate_image(reference_file)
            if not is_valid_reference:
                return jsonify({"error": f"Invalid reference image: {reference_result}"}), 400

            reference_img = reference_result
            if reference_img.size != img.size:
                return jsonify({
                    "error": f"Reference image must have the same dimensions as the uploaded image, get reference image size: {reference_img.size}, uploaded image size: {img.size}"
                }), 400

        try:
            extraction_params = {
                "min_component_area": get_form_int(
                    "stage_min_component_area",
                    MIN_COMPONENT_AREA,
                    min_value=1,
                    max_value=1000000,
                ),
                "min_contour_area": get_form_float(
                    "stage_min_contour_area",
                    MIN_CONTOUR_AREA,
                    min_value=0.0,
                    max_value=1000000.0,
                ),
                "contour_approximation_epsilon": get_form_float(
                    "stage_contour_approximation_epsilon",
                    CONTOUR_APPROXIMATION_EPSILON,
                    min_value=0.0,
                    max_value=100.0,
                ),
                "color_region_clusters": get_form_int(
                    "stage_color_region_clusters",
                    COLOR_REGION_CLUSTERS,
                    min_value=1,
                    max_value=64,
                ),
                "color_kmeans_sample_size": get_form_int(
                    "stage_color_kmeans_sample_size",
                    COLOR_KMEANS_SAMPLE_SIZE,
                    min_value=100,
                    max_value=1000000,
                ),
                "color_kmeans_random_seed": get_form_int(
                    "stage_color_kmeans_random_seed",
                    COLOR_KMEANS_RANDOM_SEED,
                    min_value=0,
                    max_value=2147483647,
                ),
                "assignment_chunk_size": get_form_int(
                    "stage_assignment_chunk_size",
                    KMEANS_ASSIGNMENT_CHUNK_SIZE,
                    min_value=1000,
                    max_value=5000000,
                ),
                "color_kmeans_max_iter": get_form_int(
                    "stage_color_kmeans_max_iter",
                    COLOR_KMEANS_MAX_ITER,
                    min_value=1,
                    max_value=1000,
                ),
                "color_kmeans_epsilon": get_form_float(
                    "stage_color_kmeans_epsilon",
                    COLOR_KMEANS_EPSILON,
                    min_value=0.0,
                    max_value=100.0,
                ),
                "color_kmeans_attempts": get_form_int(
                    "stage_color_kmeans_attempts",
                    COLOR_KMEANS_ATTEMPTS,
                    min_value=1,
                    max_value=20,
                ),
                "color_median_blur_kernel": get_form_int(
                    "stage_color_median_blur_kernel",
                    COLOR_MEDIAN_BLUR_KERNEL,
                    min_value=1,
                    max_value=99,
                ),
                "color_component_connectivity": get_form_int(
                    "stage_color_component_connectivity",
                    COLOR_COMPONENT_CONNECTIVITY,
                    min_value=4,
                    max_value=8,
                ),
                "image_border_padding": get_form_int(
                    "stage_image_border_padding",
                    IMAGE_BORDER_PADDING,
                    min_value=0,
                    max_value=1000,
                ),
            }
            if extraction_params["color_component_connectivity"] not in (4, 8):
                raise ValueError("stage_color_component_connectivity must be 4 or 8")

            palette_params = {
                "min_kmeans_area": get_form_int(
                    "min_kmeans_area",
                    DEFAULT_MIN_KMEANS_AREA,
                    min_value=1,
                    max_value=1000000,
                ),
                "local_colors": get_form_int(
                    "local_colors",
                    DEFAULT_LOCAL_COLORS,
                    min_value=1,
                    max_value=12,
                ),
                "merge_threshold": get_form_float(
                    "merge_threshold",
                    DEFAULT_MERGE_THRESHOLD,
                    min_value=0.0,
                    max_value=100.0,
                ),
                "min_cluster_fraction": get_form_float(
                    "min_cluster_fraction",
                    DEFAULT_MIN_CLUSTER_FRACTION,
                    min_value=0.0,
                    max_value=1.0,
                ),
                "sample_size": get_form_int(
                    "sample_size",
                    DEFAULT_SAMPLE_SIZE,
                    min_value=100,
                    max_value=200000,
                ),
                "min_subfacet_area": get_form_int(
                    "min_subfacet_area",
                    DEFAULT_MIN_SUBFACET_AREA,
                    min_value=1,
                    max_value=1000000,
                ),
                "min_label_area": get_form_int(
                    "min_label_area",
                    DEFAULT_MIN_LABEL_AREA,
                    min_value=1,
                    max_value=1000000,
                ),
                "random_seed": get_form_int(
                    "random_seed",
                    DEFAULT_RANDOM_SEED,
                    min_value=0,
                    max_value=2147483647,
                ),
            }
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        td = datetime.now()
        save_dir = f"data/coloring_decompose/{td.strftime('%Y%m%d%H%M%S')}"
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(f"{save_dir}/svgs", exist_ok=True)
            
            # Save original image
            temp_path = f"{save_dir}/original.png"
            img.save(temp_path)

            reference_path = None
            if reference_img is not None:
                reference_path = f"{save_dir}/reference_colored.png"
                reference_img.save(reference_path)
            
            # Process and Generate SVGs in background
            out_img = image_to_svgs(
                temp_path,
                f"{save_dir}",
                reference_colored_path=reference_path,
                **extraction_params,
            )
            out_img.save(f"{save_dir}/decomposed.png")

            palette_result = extract_palette_from_masks(
                f"{save_dir}/colored_masks",
                output_dir=f"{save_dir}/color_palette",
                **palette_params,
            )
            palette_dir = Path(save_dir) / "color_palette"
            
            # Collect SVG files
            SVG_DIR = BASE_DIR / save_dir / "svgs"
            svg_files = list(SVG_DIR.glob("*.svg"))
            palette_files = list((BASE_DIR / palette_dir).glob("*"))
            
            if svg_files:
                # Create ZIP file and save to disk
                zip_path = f"{save_dir}/coloring_result.zip"
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    # Add SVG files
                    for svg_path in svg_files:
                        zf.write(svg_path, arcname=svg_path.name)
                    
                    # Add decomposed image
                    zf.write(f"{save_dir}/decomposed.png", arcname="decomposed.png")

                    protected_line_art_path = f"{save_dir}/protected_line_art.png"
                    if os.path.exists(protected_line_art_path):
                        zf.write(
                            protected_line_art_path,
                            arcname="protected_line_art.png",
                        )

                    region_settings_path = f"{save_dir}/region_extraction_settings.json"
                    if os.path.exists(region_settings_path):
                        zf.write(
                            region_settings_path,
                            arcname="region_extraction_settings.json",
                        )
                    
                    # Add original image
                    zf.write(temp_path, arcname="original.png")

                    if reference_path is not None:
                        zf.write(reference_path, arcname="reference_colored.png")

                    for palette_path in palette_files:
                        if palette_path.is_file():
                            zf.write(
                                palette_path,
                                arcname=f"color_palette/{palette_path.name}",
                            )
                
                # Store ZIP path in session for later download
                session['zip_path'] = zip_path
                session['zip_filename'] = f"coloring_result_{save_dir}.zip"
                session['color_palette_dir'] = str(palette_dir)
                logger.info(
                    "ZIP created successfully with %s SVG files and %s palette colors at %s",
                    len(svg_files),
                    palette_result.get("palette_size"),
                    zip_path,
                )
            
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


@app.route("/get-color-palette", methods=["GET"])
@require_api_token
def get_color_palette():
    """Return palette metadata for the most recent coloring decomposition."""
    try:
        palette_dir = session.get('color_palette_dir')
        if not palette_dir:
            return jsonify({"error": "No palette available. Please process an image first."}), 404

        palette_path = BASE_DIR / palette_dir / "palette.json"
        facets_path = BASE_DIR / palette_dir / "facets.json"
        local_palettes_path = BASE_DIR / palette_dir / "local_palettes.json"
        if not palette_path.exists() or not facets_path.exists():
            return jsonify({"error": "Palette files are missing. Please process an image again."}), 404

        with open(palette_path, "r", encoding="utf-8") as f:
            palette_data = json.load(f)
        with open(facets_path, "r", encoding="utf-8") as f:
            facets_data = json.load(f)
        local_palettes_data = {}
        if local_palettes_path.exists():
            with open(local_palettes_path, "r", encoding="utf-8") as f:
                local_palettes_data = json.load(f)

        return jsonify({
            "summary": palette_data.get("summary", {}),
            "settings": palette_data.get("settings", {}),
            "palette": palette_data.get("palette", []),
            "facets": facets_data.get("facets", []),
            "local_palettes": local_palettes_data.get("local_palettes", []),
            "images": {
                "indexed_preview": "/get-color-palette-image/indexed_preview",
                "indexed_labels_preview": "/get-color-palette-image/indexed_labels_preview",
                "numbered_line_art": "/get-color-palette-image/numbered_line_art",
                "filled_color_svg": "/get-color-palette-image/filled_color_svg",
                "palette_swatch": "/get-color-palette-image/palette_swatch",
            }
        })

    except Exception as e:
        logger.error(f"Error getting color palette: {str(e)}")
        return jsonify({"error": f"Palette error: {str(e)}"}), 500


@app.route("/get-color-palette-image/<image_name>", methods=["GET"])
@require_api_token
def get_color_palette_image(image_name):
    """Serve generated palette preview images for the most recent run."""
    allowed_files = {
        "indexed_preview": ("indexed_preview.png", "image/png"),
        "indexed_labels_preview": ("indexed_labels_preview.png", "image/png"),
        "numbered_line_art": ("paintbynumbers-lineart.svg", "image/svg+xml"),
        "filled_color_svg": ("paintbynumbers-filled.svg", "image/svg+xml"),
        "palette_swatch": ("palette_swatch.png", "image/png"),
    }
    try:
        file_info = allowed_files.get(image_name)
        if file_info is None:
            return jsonify({"error": "Unknown palette output."}), 404
        file_name, mimetype = file_info

        palette_dir = session.get('color_palette_dir')
        if not palette_dir:
            return jsonify({"error": "No palette available. Please process an image first."}), 404

        image_path = BASE_DIR / palette_dir / file_name
        if not image_path.exists():
            return jsonify({"error": "Palette output is missing. Please process an image again."}), 404

        return send_file(image_path, mimetype=mimetype)

    except Exception as e:
        logger.error(f"Error serving palette image: {str(e)}")
        return jsonify({"error": f"Palette image error: {str(e)}"}), 500


@app.route("/download-zip", methods=["GET"])
@require_api_token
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
@require_api_token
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
        
        # Get the MLLM model selection from request, default to gemini-2.5-flash
        mllm_model = request.form.get("mllm_model", "gemini-2.5-flash")
        
        # Validate the model selection
        valid_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-flash-preview"]
        if mllm_model not in valid_models:
            return jsonify({"error": f"Invalid MLLM model. Must be one of: {', '.join(valid_models)}"}), 400
        
        img = result
        td = datetime.now()
        save_dir = f"data/line_decompose/{td.strftime('%Y%m%d%H%M%S')}"
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(f"{save_dir}/svgs", exist_ok=True)
            os.makedirs(f"{save_dir}/images", exist_ok=True)
            
            # Save original image
            temp_path = f"{save_dir}/original.png"
            img.save(temp_path)
            
            # Process and Generate line layers (using pre-loaded model and selected MLLM)
            logger.info(f"Processing with MLLM model: {mllm_model}")
            results = extract_line_layers(temp_path, save_dir, SAM_MODEL, SAM_PROCESSOR, SAM_DEVICE, mllm_model=mllm_model)
            out_img = results['colored_img']
            cost = results.get('cost', 0.0)
            
            # Store cost in session for display
            session['line_cost'] = cost
            logger.info(f"Processing cost: ${cost:.6f}")
            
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


@app.route("/get-line-cost", methods=["GET"])
@require_api_token
def get_line_cost():
    """Get the cost of the most recent line layer extraction.
    
    Request:
        - Method: GET
        - Headers: Must include session cookie
    
    Response (Success):
        - Content-Type: application/json
        - Body: {"cost": 0.001234, "formatted": "$0.001234"}
    
    Response (Error):
        - Content-Type: application/json
        - Status: 404
        - Body: {"error": "No cost available"}
    """
    try:
        cost = session.get('line_cost')
        
        if cost is None:
            return jsonify({"error": "No cost available. Please process an image first."}), 404
        
        return jsonify({
            "cost": cost,
            "formatted": f"${cost:.6f}"
        })
    
    except Exception as e:
        logger.error(f"Error getting line cost: {str(e)}")
        return jsonify({"error": f"Error: {str(e)}"}), 500


@app.route("/download-line-zip", methods=["GET"])
@require_api_token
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

@app.route("/start-iterative-extraction", methods=["POST"])
@require_api_token
def start_iterative_extraction():
    """Initialize iterative line layer extraction session.
    
    Uploads image and prepares it for iterative extraction. Creates a session
    to track the extraction state, including the original image and remaining masks.
    
    Request:
        - Method: POST
        - Content-Type: multipart/form-data
        - Body: 'image' field with file upload
    
    Response (Success):
        - Content-Type: application/json
        - Body: {
            "success": true,
            "session_id": "20260111170024",
            "message": "Session initialized"
          }
    
    Response (Error):
        - Content-Type: application/json
        - Status: 400 or 500
        - Body: {"error": "Error description"}
    """
    try:
        file = request.files.get("image")
        is_valid, result = validate_image(file)
        
        if not is_valid:
            return jsonify({"error": result}), 400
        
        img = result
        td = datetime.now()
        session_id = td.strftime('%Y%m%d%H%M%S')
        save_dir = f"data/line_decompose/{session_id}"
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f"{save_dir}/svgs", exist_ok=True)
        os.makedirs(f"{save_dir}/images", exist_ok=True)
        
        # Save original image
        temp_path = f"{save_dir}/original.png"
        img.save(temp_path)
        
        # Convert to binary (lines as foreground)
        image_arr = np.array(img)
        _, bw = cv2.threshold(image_arr, 100, 255, cv2.THRESH_BINARY_INV)
        Image.fromarray(bw).save(f"{save_dir}/images/all_lines.png")
        
        # Store session data
        session['iterative_session_id'] = session_id
        session['iterative_save_dir'] = save_dir
        session['iterative_accepted_count'] = 0
        session['iterative_image_path'] = temp_path
        
        logger.info(f"Iterative extraction session initialized: {session_id}")
        
        return jsonify({
            "success": True,
            "session_id": session_id,
            "message": "Session initialized successfully",
            "original_image_url": f"/get-iterative-image/{session_id}/original",
            "remaining_mask_url": f"/get-iterative-image/{session_id}/remaining"
        })
        
    except Exception as e:
        logger.error(f"Error starting iterative extraction: {str(e)}")
        return jsonify({"error": f"Initialization error: {str(e)}"}), 500


@app.route("/extract-iteration", methods=["POST"])
@require_api_token
def extract_iteration():
    """Process a single iterative extraction with text prompt.
    
    Uses the provided text prompt to extract matching line layers from the image
    using SAM3 model. Returns a colored visualization of the extracted layer.
    
    Request:
        - Method: POST
        - Content-Type: application/json
        - Body: {"prompt": "text description of object to extract"}
    
    Response (Success):
        - Content-Type: image/png
        - Body: Color map image showing extracted lines
        - Side effect: Stores extraction data in session
    
    Response (Error):
        - Content-Type: application/json
        - Status: 400 or 500
        - Body: {"error": "Error description"}
    """
    try:
        # Validate session
        session_id = session.get('iterative_session_id')
        save_dir = session.get('iterative_save_dir')
        image_path = session.get('iterative_image_path')
        
        if not all([session_id, save_dir, image_path]):
            return jsonify({"error": "No active session. Please start extraction first."}), 400
        
        # Get prompt from request
        data = request.get_json()
        prompt = data.get('prompt', '').strip()
        
        if not prompt:
            return jsonify({"error": "Prompt is required"}), 400
        
        # Load original image
        image = Image.open(image_path).convert("RGB")
        
        # Get remaining masks
        remaining_mask_path = f"{save_dir}/images/remaining_lines.png"
        if os.path.exists(remaining_mask_path):
            remaining_masks = np.array(Image.open(remaining_mask_path))
        else:
            # First iteration - use all lines
            all_lines_path = f"{save_dir}/images/all_lines.png"
            remaining_masks = np.array(Image.open(all_lines_path))
        
        # Extract line layer using the provided prompt
        color_map, line_layers = extract_line_layer(
            image, 
            prompt, 
            remaining_masks, 
            save_dir,
            model=SAM_MODEL,
            processor=SAM_PROCESSOR,
            device=SAM_DEVICE
        )
        
        if color_map is None:
            return jsonify({"error": f"No objects found for prompt: {prompt}"}), 404
        
        # Store current extraction in session
        session['current_prompt'] = prompt
        session['current_line_layers'] = f"{save_dir}/temp_current_layer.png"
        session['current_color_map'] = f"{save_dir}/temp_current_colormap.png"
        
        # Save temporary files
        Image.fromarray(line_layers).save(session['current_line_layers'])
        color_map.save(session['current_color_map'])
        
        # Return color map as image
        buf = BytesIO()
        color_map.save(buf, format="PNG")
        buf.seek(0)
        
        logger.info(f"Extraction completed for prompt: {prompt}")
        return send_file(buf, mimetype="image/png")
        
    except Exception as e:
        logger.error(f"Error during extraction iteration: {str(e)}")
        return jsonify({"error": f"Extraction error: {str(e)}"}), 500


@app.route("/accept-iteration", methods=["POST"])
@require_api_token
def accept_iteration():
    """Accept current extraction result and save it permanently.
    
    Saves the current extraction as a numbered layer (SVG and PNG), updates
    remaining masks, and increments the accepted count.
    
    Request:
        - Method: POST
        - Content-Type: application/json
        - Body: {} (empty, uses session data)
    
    Response (Success):
        - Content-Type: application/json
        - Body: {
            "success": true,
            "accepted_count": 3,
            "prompt": "person",
            "message": "Layer accepted"
          }
    
    Response (Error):
        - Content-Type: application/json
        - Status: 400 or 500
        - Body: {"error": "Error description"}
    """
    try:
        # Validate session
        save_dir = session.get('iterative_save_dir')
        current_line_layers = session.get('current_line_layers')
        current_prompt = session.get('current_prompt')
        accepted_count = session.get('iterative_accepted_count', 0)
        
        if not all([save_dir, current_line_layers, current_prompt]):
            return jsonify({"error": "No current extraction to accept"}), 400
        
        # Load current line layers
        line_layers = np.array(Image.open(current_line_layers))
        
        # Save as numbered layer
        layer_idx = accepted_count
        Image.fromarray(line_layers).save(f"{save_dir}/images/{layer_idx}_{current_prompt}_lines.png")
        save_mask_as_svg(line_layers, f"{save_dir}/svgs/{layer_idx}_{current_prompt}_lines.svg")
        
        # Update remaining masks
        remaining_mask_path = f"{save_dir}/images/remaining_lines.png"
        if os.path.exists(remaining_mask_path):
            remaining_masks = np.array(Image.open(remaining_mask_path))
        else:
            all_lines_path = f"{save_dir}/images/all_lines.png"
            remaining_masks = np.array(Image.open(all_lines_path))
        
        # Remove accepted lines from remaining
        remaining_masks = remaining_masks * (line_layers == 0)
        Image.fromarray(remaining_masks).save(remaining_mask_path)
        
        # Update session
        session['iterative_accepted_count'] = accepted_count + 1
        
        # Clear current extraction
        session.pop('current_line_layers', None)
        session.pop('current_color_map', None)
        session.pop('current_prompt', None)
        
        logger.info(f"Layer accepted: {layer_idx}_{current_prompt}")
        
        session_id = session.get('iterative_session_id')
        
        return jsonify({
            "success": True,
            "accepted_count": accepted_count + 1,
            "prompt": current_prompt,
            "message": "Layer accepted and saved",
            "remaining_mask_url": f"/get-iterative-image/{session_id}/remaining"
        })
        
    except Exception as e:
        logger.error(f"Error accepting iteration: {str(e)}")
        return jsonify({"error": f"Accept error: {str(e)}"}), 500


@app.route("/reject-iteration", methods=["POST"])
@require_api_token
def reject_iteration():
    """Reject current extraction result without saving.
    
    Simply clears the current extraction from session, allowing user to try
    a different prompt.
    
    Request:
        - Method: POST
        - Content-Type: application/json
        - Body: {} (empty, uses session data)
    
    Response (Success):
        - Content-Type: application/json
        - Body: {"success": true, "message": "Layer rejected"}
    """
    try:
        # Clear current extraction
        session.pop('current_line_layers', None)
        session.pop('current_color_map', None)
        session.pop('current_prompt', None)
        
        logger.info("Layer rejected")
        
        return jsonify({
            "success": True,
            "message": "Layer rejected"
        })
        
    except Exception as e:
        logger.error(f"Error rejecting iteration: {str(e)}")
        return jsonify({"error": f"Reject error: {str(e)}"}), 500


@app.route("/cancel-iteration", methods=["POST"])
@require_api_token
def cancel_iteration():
    """Cancel the current iterative extraction session.
    
    Clears all session data related to the iterative extraction and allows
    the user to start over. Does not save any results.
    
    Request:
        - Method: POST
        - Content-Type: application/json
        - Body: {} (empty, uses session data)
    
    Response (Success):
        - Content-Type: application/json
        - Body: {"success": true, "message": "Session cancelled"}
    
    Response (Error):
        - Content-Type: application/json
        - Status: 500
        - Body: {"error": "Error description"}
    """
    try:
        # Clear all iterative session data
        session.pop('iterative_session_id', None)
        session.pop('iterative_save_dir', None)
        session.pop('iterative_accepted_count', None)
        session.pop('iterative_image_path', None)
        session.pop('current_line_layers', None)
        session.pop('current_color_map', None)
        session.pop('current_prompt', None)
        
        logger.info("Iterative extraction session cancelled")
        
        return jsonify({
            "success": True,
            "message": "Session cancelled successfully"
        })
        
    except Exception as e:
        logger.error(f"Error cancelling iteration: {str(e)}")
        return jsonify({"error": f"Cancel error: {str(e)}"}), 500


@app.route("/end-iteration", methods=["POST"])
@require_api_token
def end_iteration():
    """Finalize iterative extraction and create downloadable ZIP.
    
    Saves any remaining lines, creates a colored visualization, and packages
    all accepted layers into a ZIP file for download.
    
    Request:
        - Method: POST
        - Content-Type: application/json
        - Body: {} (empty, uses session data)
    
    Response (Success):
        - Content-Type: application/json
        - Body: {
            "success": true,
            "total_layers": 5,
            "download_ready": true,
            "message": "Extraction completed"
          }
    
    Response (Error):
        - Content-Type: application/json
        - Status: 400 or 500
        - Body: {"error": "Error description"}
    """
    try:
        # Validate session
        save_dir = session.get('iterative_save_dir')
        accepted_count = session.get('iterative_accepted_count', 0)
        image_path = session.get('iterative_image_path')
        
        if not save_dir:
            return jsonify({"error": "No active session"}), 400
        
        # Load original image for coloring
        image = Image.open(image_path).convert("RGB")
        image_arr = np.array(image)
        color_map = np.zeros_like(image_arr)
        
        # Collect all accepted layers and color them
        SVG_DIR = Path(save_dir) / "svgs"
        IMG_DIR = Path(save_dir) / "images"
        
        for idx in range(accepted_count):
            # Find layer file (we don't know the exact prompt name)
            layer_files = list(IMG_DIR.glob(f"{idx}_*_lines.png"))
            if layer_files:
                layer = np.array(Image.open(layer_files[0]))
                color = np.random.randint(0, 255, size=(3,), dtype=np.uint8)
                if layer.ndim == 2:
                    color_map[layer > 0] = color
                else:
                    color_map[layer[:, :, 0] > 0] = color
        
        # Save remaining lines if any exist
        remaining_mask_path = f"{save_dir}/images/remaining_lines.png"
        if os.path.exists(remaining_mask_path):
            remaining_masks = np.array(Image.open(remaining_mask_path))
            if np.sum(remaining_masks > 0) > 10:
                save_mask_as_svg(remaining_masks, f"{save_dir}/svgs/remaining_lines.svg")
                color = np.random.randint(0, 255, size=(3,), dtype=np.uint8)
                if remaining_masks.ndim == 2:
                    color_map[remaining_masks > 0] = color
                else:
                    color_map[remaining_masks[:, :, 0] > 0] = color
        
        # Save colored visualization
        colored_img = Image.fromarray(color_map)
        colored_img.save(f"{save_dir}/images/colored_lines.png")
        
        # Create ZIP file
        svg_files = list(SVG_DIR.glob("*.svg"))
        img_files = list(IMG_DIR.glob("*.png"))
        
        zip_path = f"{save_dir}/iterative_result.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            # Add SVG files
            for svg_file in svg_files:
                zf.write(svg_file, arcname=f"svgs/{svg_file.name}")
            
            # Add image files
            for img_file in img_files:
                zf.write(img_file, arcname=f"images/{img_file.name}")
            
            # Add original image
            zf.write(image_path, arcname="original.png")
        
        # Store ZIP info in session
        session['iterative_zip_path'] = zip_path
        session['iterative_zip_filename'] = f"iterative_result_{session.get('iterative_session_id')}.zip"
        
        logger.info(f"Iterative extraction completed with {accepted_count} layers")
        
        return jsonify({
            "success": True,
            "total_layers": accepted_count,
            "download_ready": True,
            "message": f"Extraction completed with {accepted_count} layers"
        })
        
    except Exception as e:
        logger.error(f"Error ending iteration: {str(e)}")
        return jsonify({"error": f"Finalization error: {str(e)}"}), 500


@app.route("/get-iterative-image/<session_id>/<image_type>", methods=["GET"])
@require_api_token
def get_iterative_image(session_id, image_type):
    """Get original image or remaining mask for iterative extraction display.
    
    Args:
        session_id: The session ID for the extraction
        image_type: Either 'original' or 'remaining'
    
    Request:
        - Method: GET
        - URL params: session_id, image_type
    
    Response (Success):
        - Content-Type: image/png
        - Body: Image file
    
    Response (Error):
        - Content-Type: application/json
        - Status: 404 or 500
        - Body: {"error": "Description"}
    """
    try:
        # Validate session
        current_session_id = session.get('iterative_session_id')
        if current_session_id != session_id:
            return jsonify({"error": "Invalid session"}), 403
        
        save_dir = session.get('iterative_save_dir')
        if not save_dir:
            return jsonify({"error": "No active session"}), 404
        
        if image_type == 'original':
            image_path = f"{save_dir}/original.png"
        elif image_type == 'remaining':
            remaining_path = f"{save_dir}/images/remaining_lines.png"
            if os.path.exists(remaining_path):
                image_path = remaining_path
            else:
                # First iteration - use all lines
                image_path = f"{save_dir}/images/all_lines.png"
        else:
            return jsonify({"error": "Invalid image type"}), 400
        
        if not os.path.exists(image_path):
            return jsonify({"error": "Image not found"}), 404
        
        return send_file(image_path, mimetype="image/png")
        
    except Exception as e:
        logger.error(f"Error getting iterative image: {str(e)}")
        return jsonify({"error": f"Image retrieval error: {str(e)}"}), 500


@app.route("/download-iterative-zip", methods=["GET"])
@require_api_token
def download_iterative_zip():
    """Download ZIP file from iterative extraction session.
    
    Retrieves the ZIP file created during end-iteration and serves it for download.
    
    Request:
        - Method: GET
        - Headers: Must include session cookie
    
    Response (Success):
        - Content-Type: application/zip
        - Content-Disposition: attachment
        - Body: ZIP file containing all accepted layers
    
    Response (Error):
        - Content-Type: application/json
        - Status: 404 or 500
        - Body: {"error": "Description"}
    """
    try:
        zip_path = session.get('iterative_zip_path')
        zip_filename = session.get('iterative_zip_filename', 'iterative_result.zip')
        
        if not zip_path or not os.path.exists(zip_path):
            return jsonify({"error": "No ZIP file available. Please complete extraction first."}), 404
        
        logger.info(f"Serving iterative ZIP file: {zip_path}")
        return send_file(
            zip_path,
            mimetype="application/zip",
            as_attachment=True,
            download_name=zip_filename,
        )
        
    except Exception as e:
        logger.error(f"Error downloading iterative ZIP: {str(e)}")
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
    ### add port as input argument
    import argparse
    parser = argparse.ArgumentParser(description="Image Decomposition Flask App")
    parser.add_argument("--port", type=int, default=5002, help="Port to run the Flask app on")
    args = parser.parse_args()
    app.run(debug=True, port=args.port)
