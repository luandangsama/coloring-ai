# Coloring AI - Image Decomposition Tools

A powerful image processing application that decomposes images into colorable layers and line layers, making it easier to create coloring books, analyze artwork, and extract meaningful segments from images.

## 🌟 Features

### 🔒 Security & Authentication
- **Username/Password Login**: Secure web interface access with session management
- **API Token Authentication**: Token-based authentication for programmatic API access
- **User Management**: Simple JSON-based user configuration
- **Protected Endpoints**: All processing endpoints require authentication

### Coloring Layer Decomposition
- **Connected Component Analysis**: Automatically identifies and segments closed regions in images
- **SVG Generation**: Converts each region into editable SVG paths
- **Color Visualization**: Assigns random colors to different regions for easy identification
- **Batch Export**: Downloads all layers as individual SVG files plus processed images in a ZIP

### Line Layer Decomposition
- **AI-Powered Segmentation**: Uses Facebook's SAM3 (Segment Anything Model) for intelligent object detection
- **Text-Based Prompting**: Uses Google's Gemini AI to extract semantic labels from images
- **Multi-Layer Extraction**: Separates different line art elements into individual layers
- **Smart Line Detection**: Automatically identifies and preserves line art from images

## 🏗️ Architecture

```
coloring-ai/
├── image_decomposition/          # Main Flask application
│   ├── app.py                    # Flask server with API endpoints
│   ├── coloring_layer_extraction.py  # Coloring decomposition logic
│   ├── line_layer_extraction.py      # Line layer extraction with SAM3
│   ├── templates/                # HTML templates
│   ├── static/                   # CSS and JavaScript files
│   └── prompts/                  # AI prompts for label extraction
├── data/                         # Output directory for processed images
├── weights/                      # Model weights (ONNX files)
├── requirements.txt              # Python dependencies
└── pyproject.toml               # Project configuration
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11 or higher
- CUDA-compatible GPU (recommended for line layer extraction)
- Node.js (optional, for local tunnel)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/luandangsama/coloring-ai.git
   cd coloring-ai
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   GEMINI_APIKEY=your_gemini_api_key_here
   ```

5. **Run the application**
   ```bash
   cd image_decomposition
   python app.py
   ```

6. **Access the web interface**
   Open your browser and navigate to `http://localhost:5001`
   
   **Default login credentials:**
   - Username: `admin`
   - Password: `admin123`
   
   ⚠️ **Important:** Change the default password immediately! See [Authentication Guide](AUTHENTICATION.md)

## 🔐 Authentication

The application now includes a comprehensive security layer:

- **Web UI:** Username/password login with session management
- **API Access:** Token-based authentication for programmatic access

**Quick Start:**
1. Log in with default credentials (admin/admin123)
2. Click "Generate API Token" to create a token for API access
3. Use the token in the `X-API-Token` header for API requests

**Documentation:**
- **[Authentication Quick Start](AUTHENTICATION_QUICKSTART.md)** - Get started in 2 minutes 🔑
- **[Authentication Guide](AUTHENTICATION.md)** - Complete authentication documentation 📖

## � Documentation

**New to Coloring AI?** Start with the [Quick Start Guide](QUICKSTART.md) or [Documentation Index](DOCS_INDEX.md)

### Getting Started
- **[Quick Start Guide](QUICKSTART.md)** - 5-minute setup and first steps ⚡
- **[Installation Guide](INSTALLATION.md)** - Detailed setup for all platforms 🔧
- **[FAQ](FAQ.md)** - Frequently asked questions and answers ❓

### Reference
- **[API Documentation](API.md)** - Complete REST API reference 🔌
- **[Architecture](ARCHITECTURE.md)** - System design and technical details 🏗️

### Development
- **[Contributing](CONTRIBUTING.md)** - Guidelines for contributors 🤝
- **[Improvements Log](IMPROVEMENTS.md)** - Recent enhancements and changes 📝

**📑 [Complete Documentation Index](DOCS_INDEX.md)** - Find any documentation topic

## �📖 Usage

### Coloring Layer Decomposition

1. Select the "Coloring Decomposition" tab
2. Upload or drag-and-drop an image (PNG, JPG, JPEG, GIF, BMP, WebP)
3. Click "Click to Process"
4. Preview the colored decomposition result
5. Click "Download Result" to get a ZIP containing:
   - Individual SVG files for each region (`area_0001.svg`, `area_0002.svg`, etc.)
   - Colored preview image (`decomposed.png`)
   - Original image (`original.png`)

### Line Layer Decomposition

1. Select the "Line Decomposition" tab
2. Upload an image with line art
3. Click "Click to Process" (may take longer due to AI processing)
4. Preview the colored line layers
5. Download the ZIP containing:
   - SVG files for each line layer (labeled by detected objects)
   - PNG images of individual layers
   - Colored visualization
   - Original image

## 🔧 API Endpoints

### `POST /process`
Process an image for coloring layer decomposition.

**Request:**
- Content-Type: `multipart/form-data`
- Body: `image` (file, max 50MB)

**Response:**
- Success: PNG image preview
- Error: JSON with error message

### `GET /download-zip`
Download the ZIP file from the last coloring decomposition.

**Response:**
- Success: ZIP file download
- Error: JSON with error message

### `POST /process-line`
Process an image for line layer extraction.

**Request:**
- Content-Type: `multipart/form-data`
- Body: `image` (file, max 50MB)

**Response:**
- Success: PNG image preview
- Error: JSON with error message

### `GET /download-line-zip`
Download the ZIP file from the last line decomposition.

**Response:**
- Success: ZIP file download
- Error: JSON with error message

## 🔬 Technical Details

### Coloring Layer Extraction Algorithm
1. **Grayscale Conversion**: Convert input to grayscale
2. **Binary Thresholding**: Apply Otsu's thresholding to separate lines from background
3. **Connected Component Analysis**: Identify all connected regions
4. **Closed Region Detection**: Filter regions that don't touch image borders
5. **Contour Extraction**: Trace contours for each region
6. **SVG Generation**: Convert contours to SVG path format with fill-rule="evenodd"

### Line Layer Extraction Algorithm
1. **Line Inversion**: Convert image to binary with lines as foreground
2. **AI Label Extraction**: Use Gemini AI to identify objects in the image
3. **SAM3 Segmentation**: For each label, use SAM3 to segment matching regions
4. **Mask Expansion**: Expand masks by 5 pixels to better cover line boundaries
5. **Line Extraction**: Extract lines within each mask from the binary image
6. **SVG Conversion**: Convert each layer's lines to SVG format

## 🛠️ Configuration

### Image Constraints
- Maximum file size: 50 MB
- Maximum dimensions: 10,000 x 10,000 pixels
- Minimum dimensions: 10 x 10 pixels
- Supported formats: PNG, JPG, JPEG, GIF, BMP, WebP

### Processing Parameters
- **MIN_COMPONENT_AREA**: 10 pixels (minimum region size)
- **MIN_CONTOUR_AREA**: 5.0 pixels (minimum contour area)
- **CONTOUR_APPROXIMATION_EPSILON**: 0.5 (contour simplification)
- **MASK_EXPANSION**: 5 pixels (for line layer extraction)

## 🌐 Deployment

### Local Tunnel (for sharing)
```bash
npm install -g localtunnel
lt --port 5001
```

### Production Deployment
For production, consider:
- Using a production WSGI server (Gunicorn, uWSGI)
- Setting up proper error logging
- Implementing rate limiting
- Using a reverse proxy (Nginx, Apache)
- Configuring HTTPS

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.

## 📝 License

This project is available for educational and research purposes.

## 🙏 Acknowledgments

- **Facebook AI Research**: SAM3 (Segment Anything Model)
- **Google**: Gemini AI for semantic understanding
- **OpenCV**: Computer vision operations
- **Flask**: Web framework

## 📞 Support

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Made with ❤️ for artists, designers, and developers**