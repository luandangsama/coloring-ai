# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Coloring AI** is a Flask-based image decomposition application that converts images into colorable layers and line layers. It serves two main use cases:

1. **Coloring Decomposition**: Computer vision-based segmentation that identifies closed regions in images using connected component analysis
2. **Line Layer Extraction**: AI-powered segmentation using Facebook's SAM3 model and Google's Gemini API to separate line drawings into semantic layers

The application includes both a web UI (login-based) and a REST API (token-based authentication).

## Quick Start

### Running the Application

```bash
# 1. Install dependencies (Python 3.11+, uses uv as package manager)
uv sync
# or: pip install -r requirements.txt

# 2. Set environment variables
export GEMINI_APIKEY=your_api_key_here  # Required for line extraction

# 3. Run the Flask server
cd image_decomposition
python app.py
```

The application starts on `http://localhost:5001` with default login credentials:
- Username: `varmeta100m`
- Password: `varmeta@2030100m`

### Testing Authentication

```bash
# Test login and token generation
python test_auth.py

# Manual token generation via API
curl -c cookies.txt -X POST http://localhost:5001/login \
  -d "username=varmeta100m&password=varmeta@2030100m"
curl -b cookies.txt -X POST http://localhost:5001/api/generate-token
```

## Architecture

The application follows a client-server architecture:

### Backend Structure

```
image_decomposition/
├── app.py                      # Flask application (1500+ lines)
│   ├── Authentication (login, logout, token generation)
│   ├── Route handlers for both processing modes
│   ├── File validation and error handling
│   └── Session management for download tracking
├── coloring_layer_extraction.py  # CV-based decomposition
│   ├── Binary thresholding (Otsu's method)
│   ├── Connected component analysis
│   ├── Contour extraction and SVG generation
│   └── Color clustering with K-means
├── line_layer_extraction.py      # AI-powered line extraction
│   ├── Gemini API integration (semantic labels)
│   ├── SAM3 model segmentation
│   ├── Mask expansion and line extraction
│   └── SVG generation from masks
├── color_extraction.py           # Color palette extraction
├── templates/                    # HTML templates
│   ├── index.html              # Main web interface (dual-tab)
│   ├── login.html              # Login form
│   └── token.html              # Token display page
└── static/                       # Frontend assets
    ├── css/styles.css
    └── js/app.js               # AJAX handlers for image upload/download
```

### Key Components

**app.py** (1500+ lines) - Core Flask server:
- Routes: 20+ endpoints including `/process`, `/process-line`, `/download-zip`, iterative extraction modes
- Authentication: Username/password (Web UI) and API token (REST API)
- Session management: Tracks user uploads and generated file paths
- SAM3 model loading: Pre-loaded at startup (avoided per-request)
- File validation: Comprehensive checks for file type, dimensions (10x10 to 10000x10000), and file size (50MB limit)

**coloring_layer_extraction.py** (500+ lines) - Computer Vision Pipeline:
- Grayscale conversion → Binary thresholding → Connected components → Contour extraction → SVG generation
- Constants: `MIN_COMPONENT_AREA=10`, `MIN_CONTOUR_AREA=5.0`, `CONTOUR_APPROXIMATION_EPSILON=0.5`
- Color assignment: K-means clustering with configurable parameters (12 clusters by default)
- SVG output: Uses fill-rule="evenodd" for proper hole handling

**line_layer_extraction.py** (500+ lines) - AI Pipeline:
- Binary image conversion → Gemini label extraction → SAM3 segmentation per label → Line extraction → SVG generation
- Mask expansion: 5 pixels to cover line boundaries
- Performance: 30-120 seconds per image depending on complexity and GPU availability
- Requires `GEMINI_APIKEY` environment variable

**Frontend** (index.html + app.js):
- Dual-tab interface for both processing modes
- AJAX-based file upload with progress feedback
- Form-based parameter tuning for coloring decomposition
- Real-time preview rendering

### Data Flow

1. **Web UI**: User → HTML form → app.js (AJAX) → Flask route → processing module → SVG/PNG output
2. **API**: External client → X-API-Token header → Flask route (requires_api_token decorator) → processing module → response
3. **Processing**: Image uploaded → validation → processing (CV or AI) → results saved to `data/{timestamp}/` → ZIP created → session tracks path

### Authentication System

- **Login**: SHA-256 password hashing, session-based for web UI
- **API Tokens**: Stored in `api_tokens.json`, tied to username, validated in `@require_api_token` decorator
- **Protected Routes**: 15+ endpoints require either session login or valid API token

## Key Technical Details

### Processing Parameters (Configurable via UI or Code)

**Coloring Decomposition:**
- `MIN_COMPONENT_AREA`: Minimum region size in pixels (default: 10)
- `MIN_CONTOUR_AREA`: Minimum contour area (default: 5.0)
- `CONTOUR_APPROXIMATION_EPSILON`: Contour simplification (default: 0.5)
- `COLOR_REGION_CLUSTERS`: K-means clusters for color assignment (default: 12)
- `COLOR_KMEANS_SAMPLE_SIZE`: Sample size for K-means (default: 50000)

**Line Extraction:**
- Uses SAM3 (Segment Anything Model) from Hugging Face
- Gemini API for semantic label extraction (requires API key)
- Mask expansion of 5 pixels to capture line boundaries

### Output Structure

```
data/
├── coloring_decompose/{timestamp}/
│   ├── svgs/               # Individual SVG files for each region
│   ├── original.png
│   ├── decomposed.png      # Colored preview
│   └── coloring_result.zip
└── line_decompose/{timestamp}/
    ├── svgs/               # SVG files for each semantic layer
    ├── images/             # PNG files for each layer
    ├── colored_viz.png
    └── line_result.zip
```

## REST API Endpoints

### Coloring Decomposition
- `POST /process` - Process image for coloring decomposition
  - Form data: `image` (file), optional: `reference_image` (aligned colored reference)
  - Optional form params: `stage_min_component_area`, `stage_min_contour_area`, `stage_contour_approximation_epsilon`, `stage_color_region_clusters`, etc.
  - Response: PNG preview image
- `GET /download-zip` - Download coloring results as ZIP
- `GET /get-color-palette` - Get extracted color palette metadata

### Line Layer Extraction
- `POST /process-line` - Process image for line layer extraction
  - Form data: `image` (file)
  - Response: PNG preview showing colored layers
- `GET /download-line-zip` - Download line extraction results
- `GET /get-line-cost` - Estimate processing cost/time (Gemini API usage)

### Iterative Extraction (Advanced)
- `POST /start-iterative-extraction` - Begin interactive extraction session
- `POST /extract-iteration` - Generate next extraction candidate
- `POST /accept-iteration` - Accept current iteration
- `POST /reject-iteration` - Reject current iteration
- `POST /end-iteration` - Finalize extraction

### Authentication
- `POST /login` - Web UI login
- `GET /logout` - Web UI logout
- `POST /api/generate-token` - Generate API token
- `GET /api/tokens` - List user's API tokens

## Development Workflow

### Adding New Features

1. **New image processing algorithm**: Create new module in `image_decomposition/`, add route in `app.py` with `@require_api_token` decorator
2. **UI changes**: Modify `templates/index.html` and `static/js/app.js` for AJAX handling
3. **New parameter**: Add to form validation functions (`get_form_int`, `get_form_float`) and processing module

### Debugging

- Flask debug mode: Set `FLASK_DEBUG=1` when running
- Logs: Check console output for processing errors and API calls
- Session data: Check `session['zip_path']` and `session['line_zip_path']` for file tracking
- User files: Load users from `users.json`, API tokens from `api_tokens.json`

### Dependencies

Key packages:
- **Flask 3.1+**: Web framework
- **PyTorch 2.0+**: Deep learning backend
- **transformers**: SAM3 model interface
- **opencv-python**: Computer vision (connected components, contours)
- **Pillow**: Image I/O and manipulation
- **google-genai**: Gemini API client
- **CairoSVG 2.8+**: SVG generation

Run `pip install -r requirements.txt` to install all dependencies.

## Important Notes

- **SAM3 Model**: ~400MB, pre-loaded at startup for performance. Disabled by default in app.py (line 169) due to development constraints. Uncomment to enable.
- **GEMINI_APIKEY**: Required for line extraction features. Set in `.env` or environment variable.
- **Default User**: Username `varmeta100m`, password `varmeta@2030100m` (change immediately in production)
- **File Size Limit**: 50MB maximum upload size configured via `app.config['MAX_CONTENT_LENGTH']`
- **Output Storage**: All processed images saved to `data/` directory which can grow large
- **Django Project**: `coloring_ai_assistant/` exists but is not actively used (legacy/experimental)
- **Existing Documentation**: Extensive markdown docs available (README.md, ARCHITECTURE.md, API.md, QUICKSTART.md, AUTHENTICATION.md, etc.)

## Configuration Files

- `.env`: API keys (`GEMINI_APIKEY`)
- `image_decomposition/users.json`: User credentials (auto-created with default user on first run)
- `image_decomposition/api_tokens.json`: API tokens (auto-created on first token generation)
- `.python-version`: Pins Python 3.11
