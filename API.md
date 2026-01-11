# API Documentation

This document describes the REST API endpoints available in the Coloring AI application.

## Base URL

```
http://localhost:5001
```

## Authentication

Currently, no authentication is required for API endpoints.

## Rate Limiting

No rate limiting is currently implemented. Consider implementing rate limiting for production use.

---

## Endpoints

### 1. Home Page

#### `GET /`

Renders the main web interface for the application.

**Response:**
- **Content-Type**: `text/html`
- **Status**: `200 OK`
- **Body**: HTML page with image upload interface

**Example:**
```bash
curl http://localhost:5001/
```

---

### 2. Process Image for Coloring Decomposition

#### `POST /process`

Processes an uploaded image to extract coloring layers using connected component analysis.

**Request:**

- **Content-Type**: `multipart/form-data`
- **Body Parameters**:
  - `image` (required): Image file to process
    - Max size: 50 MB
    - Allowed formats: PNG, JPG, JPEG, GIF, BMP, WebP
    - Min dimensions: 10x10 pixels
    - Max dimensions: 10000x10000 pixels

**Response (Success):**

- **Content-Type**: `image/png`
- **Status**: `200 OK`
- **Body**: PNG image showing colored decomposition preview

**Response (Error):**

- **Content-Type**: `application/json`
- **Status**: `400 Bad Request` or `500 Internal Server Error`
- **Body**:
  ```json
  {
    "error": "Error description"
  }
  ```

**Possible Errors:**
- `"No file selected"` - No file was uploaded
- `"File type not allowed. Allowed: png, jpg, jpeg, gif, bmp, webp"` - Invalid file type
- `"Image dimensions too large (max 10000x10000)"` - Image too large
- `"Image dimensions too small (min 10x10)"` - Image too small
- `"Invalid image file: [details]"` - Corrupted or invalid image
- `"Processing error: [details]"` - Error during processing

**Side Effects:**
- Creates a directory at `data/coloring_decompose/{timestamp}/svgs/`
- Generates SVG files for each detected region
- Stores ZIP file path in session for later download
- Saves original and decomposed images

**Example:**
```bash
curl -X POST http://localhost:5001/process \
  -F "image=@/path/to/image.png" \
  --output preview.png
```

**Example (Python):**
```python
import requests

with open('image.png', 'rb') as f:
    response = requests.post(
        'http://localhost:5001/process',
        files={'image': f}
    )
    
if response.status_code == 200:
    with open('preview.png', 'wb') as out:
        out.write(response.content)
else:
    print(response.json())
```

---

### 3. Download Coloring Decomposition Results

#### `GET /download-zip`

Downloads a ZIP file containing all SVG layers and images from the most recent coloring decomposition.

**Request:**

- **Method**: `GET`
- **Parameters**: None
- **Requires**: Previous successful call to `/process` in the same session

**Response (Success):**

- **Content-Type**: `application/zip`
- **Status**: `200 OK`
- **Headers**: `Content-Disposition: attachment; filename="coloring_result_[timestamp].zip"`
- **Body**: ZIP file containing:
  - `area_0001.svg`, `area_0002.svg`, etc. - Individual region SVGs
  - `decomposed.png` - Colored preview image
  - `original.png` - Original uploaded image

**Response (Error):**

- **Content-Type**: `application/json`
- **Status**: `404 Not Found` or `500 Internal Server Error`
- **Body**:
  ```json
  {
    "error": "No ZIP file available. Please process an image first."
  }
  ```

**Example:**
```bash
curl http://localhost:5001/download-zip \
  -H "Cookie: session=[session_cookie]" \
  --output results.zip
```

**Example (Python):**
```python
import requests

session = requests.Session()

# First process an image
with open('image.png', 'rb') as f:
    session.post(
        'http://localhost:5001/process',
        files={'image': f}
    )

# Then download the results
response = session.get('http://localhost:5001/download-zip')
if response.status_code == 200:
    with open('results.zip', 'wb') as f:
        f.write(response.content)
```

---

### 4. Process Image for Line Layer Extraction

#### `POST /process-line`

Processes an uploaded image to extract line layers using AI-powered segmentation (SAM3 and Gemini).

**Request:**

- **Content-Type**: `multipart/form-data`
- **Body Parameters**:
  - `image` (required): Image file to process
    - Max size: 50 MB
    - Allowed formats: PNG, JPG, JPEG, GIF, BMP, WebP
    - Min dimensions: 10x10 pixels
    - Max dimensions: 10000x10000 pixels

**Response (Success):**

- **Content-Type**: `image/png`
- **Status**: `200 OK`
- **Body**: PNG image showing colored line layers preview

**Response (Error):**

- **Content-Type**: `application/json`
- **Status**: `400 Bad Request` or `500 Internal Server Error`
- **Body**:
  ```json
  {
    "error": "Error description"
  }
  ```

**Processing Time:**
- Significantly longer than coloring decomposition (30s - 2min)
- Depends on image complexity and number of detected objects
- Requires GPU for optimal performance

**Side Effects:**
- Creates directory at `data/line_decompose/{timestamp}/`
- Generates SVG and PNG files for each detected line layer
- Uses pre-loaded SAM3 model (loaded at startup)
- Queries Gemini AI API for label extraction
- Stores ZIP file path in session

**Example:**
```bash
curl -X POST http://localhost:5001/process-line \
  -F "image=@/path/to/line_art.png" \
  --output line_preview.png
```

**Example (Python):**
```python
import requests

with open('line_art.png', 'rb') as f:
    response = requests.post(
        'http://localhost:5001/process-line',
        files={'image': f}
    )
    
if response.status_code == 200:
    with open('line_preview.png', 'wb') as out:
        out.write(response.content)
```

---

### 5. Download Line Layer Results

#### `GET /download-line-zip`

Downloads a ZIP file containing all line layer SVGs and images from the most recent line decomposition.

**Request:**

- **Method**: `GET`
- **Parameters**: None
- **Requires**: Previous successful call to `/process-line` in the same session

**Response (Success):**

- **Content-Type**: `application/zip`
- **Status**: `200 OK`
- **Headers**: `Content-Disposition: attachment; filename="line_result_[timestamp].zip"`
- **Body**: ZIP file containing:
  - `svgs/` directory:
    - `0_[label]_lines.svg` - Line SVG for each detected object
    - `remaining_lines.svg` - Lines not attributed to any object
  - `images/` directory:
    - `0_[label]_lines.png` - Line image for each object
    - `all_lines.png` - All detected lines
    - `colored_lines.png` - Colored visualization
    - `remaining_lines.png` - Unattributed lines
  - `original.png` - Original uploaded image

**Response (Error):**

- **Content-Type**: `application/json`
- **Status**: `404 Not Found` or `500 Internal Server Error`
- **Body**:
  ```json
  {
    "error": "No ZIP file available. Please process an image first."
  }
  ```

**Example:**
```bash
curl http://localhost:5001/download-line-zip \
  -H "Cookie: session=[session_cookie]" \
  --output line_results.zip
```

---

## Error Handling

### HTTP Status Codes

- `200 OK` - Request successful
- `400 Bad Request` - Invalid input (file type, size, format)
- `404 Not Found` - Resource not found (e.g., no ZIP available)
- `413 Request Entity Too Large` - File size exceeds 50MB limit
- `500 Internal Server Error` - Server-side processing error

### Error Response Format

All error responses follow this JSON format:

```json
{
  "error": "Human-readable error message"
}
```

### Special Error: File Too Large

```json
{
  "error": "File too large (max 50MB)"
}
```

**Status Code**: `413 Request Entity Too Large`

---

## Session Management

The application uses Flask sessions to track:
- `zip_path` - Path to coloring decomposition ZIP
- `zip_filename` - Filename for coloring ZIP download
- `line_zip_path` - Path to line layer ZIP
- `line_zip_filename` - Filename for line ZIP download

**Session Requirements:**
- Cookies must be enabled
- Sessions are required for downloading ZIPs
- Sessions expire when browser closes (unless configured otherwise)

**Session Cookie Name**: `session` (Flask default)

---

## Data Storage

### Directory Structure

```
data/
├── coloring_decompose/
│   └── {YYYYMMDDHHMMSS}/
│       ├── svgs/
│       │   ├── area_0001.svg
│       │   ├── area_0002.svg
│       │   └── ...
│       ├── original.png
│       ├── decomposed.png
│       └── coloring_result.zip
└── line_decompose/
    └── {YYYYMMDDHHMM}/
        ├── svgs/
        │   ├── 0_object1_lines.svg
        │   ├── 1_object2_lines.svg
        │   └── remaining_lines.svg
        ├── images/
        │   ├── 0_object1_lines.png
        │   ├── all_lines.png
        │   ├── colored_lines.png
        │   └── remaining_lines.png
        ├── original.png
        └── line_result.zip
```

### File Cleanup

**Note**: The application does not automatically clean up old processed files. Consider implementing a cleanup strategy for production use:

1. Scheduled cleanup of old directories
2. Maximum storage limits
3. User-specific data management

---

## Performance Considerations

### Coloring Decomposition
- **Processing Time**: 1-5 seconds for typical images
- **Memory Usage**: Proportional to image size
- **CPU Intensive**: Yes
- **GPU Required**: No

### Line Layer Extraction
- **Processing Time**: 30 seconds - 2 minutes
- **Memory Usage**: High (model loading)
- **CPU Intensive**: Yes
- **GPU Recommended**: Strongly recommended (CUDA)
- **External API Calls**: Yes (Gemini AI)

### Recommendations
- Use GPU for line layer extraction
- Implement request queuing for concurrent requests
- Cache model in memory (already implemented)
- Consider async processing for line extraction
- Implement progress callbacks for long operations

---

## Example: Complete Workflow

```python
import requests
from pathlib import Path

# Create session to maintain cookies
session = requests.Session()
base_url = "http://localhost:5001"

# 1. Upload and process image for coloring
with open("input.png", "rb") as f:
    response = session.post(
        f"{base_url}/process",
        files={"image": f}
    )

if response.status_code == 200:
    # Save preview
    Path("preview.png").write_bytes(response.content)
    print("✓ Processing successful")
    
    # 2. Download results
    response = session.get(f"{base_url}/download-zip")
    if response.status_code == 200:
        Path("results.zip").write_bytes(response.content)
        print("✓ Download successful")
else:
    print(f"✗ Error: {response.json()['error']}")

# 3. Process for line layers (optional)
with open("input.png", "rb") as f:
    response = session.post(
        f"{base_url}/process-line",
        files={"image": f}
    )

if response.status_code == 200:
    Path("line_preview.png").write_bytes(response.content)
    
    # Download line results
    response = session.get(f"{base_url}/download-line-zip")
    Path("line_results.zip").write_bytes(response.content)
```

---

## Security Considerations

### Current Implementation
- ✅ File size validation
- ✅ File type validation
- ✅ Image dimension validation
- ✅ Session-based access control for downloads

### Recommended for Production
- ❌ Rate limiting
- ❌ API authentication
- ❌ Input sanitization for filenames
- ❌ CORS configuration
- ❌ HTTPS enforcement
- ❌ Request timeout limits
- ❌ Antivirus scanning of uploads

---

## Troubleshooting

### Common Issues

**Issue**: `"No ZIP file available"`
- **Cause**: Trying to download before processing
- **Solution**: Call `/process` or `/process-line` first

**Issue**: 413 File Too Large
- **Cause**: Image exceeds 50MB
- **Solution**: Reduce file size or increase `MAX_CONTENT_LENGTH`

**Issue**: Slow line processing
- **Cause**: Running on CPU instead of GPU
- **Solution**: Install CUDA-compatible PyTorch

**Issue**: Gemini API errors
- **Cause**: Invalid or missing API key
- **Solution**: Set `GEMINI_APIKEY` in `.env` file

---

## API Versioning

**Current Version**: 1.0 (unversioned)

Future versions may include versioning in the URL:
```
/api/v1/process
/api/v1/download-zip
```

---

For more information, see the [main README](README.md) or open an issue on GitHub.
