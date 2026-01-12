# Architecture Documentation

This document provides a comprehensive overview of Coloring AI's system architecture, design decisions, and technical implementation details.

## Table of Contents

- [System Overview](#system-overview)
- [Technology Stack](#technology-stack)
- [Architecture Diagram](#architecture-diagram)
- [Component Details](#component-details)
- [Data Flow](#data-flow)
- [Processing Pipelines](#processing-pipelines)
- [Design Decisions](#design-decisions)
- [Performance Considerations](#performance-considerations)
- [Security](#security)
- [Future Enhancements](#future-enhancements)

---

## System Overview

Coloring AI is a Flask-based web application that provides two distinct image processing services:

1. **Coloring Layer Decomposition**: Computer vision-based segmentation using connected components
2. **Line Layer Extraction**: AI-powered segmentation using deep learning models

The system follows a client-server architecture with:
- **Frontend**: HTML/CSS/JavaScript (vanilla, no framework)
- **Backend**: Python Flask REST API
- **Processing**: OpenCV, PyTorch, Transformers
- **AI Services**: Google Gemini API, Facebook SAM3 model

---

## Technology Stack

### Backend

| Component | Technology | Purpose |
|-----------|------------|---------|
| Web Framework | Flask 3.1+ | HTTP server, routing, sessions |
| Image Processing | OpenCV 4.12+ | Computer vision operations |
| Deep Learning | PyTorch 2.0+ | Neural network inference |
| Transformers | Hugging Face | SAM3 model interface |
| Image Manipulation | Pillow 12.0+ | Image I/O and conversion |
| AI API | Google Gemini | Semantic label extraction |
| Vector Graphics | CairoSVG 2.8+ | SVG generation and rendering |
| Math/Science | NumPy, SciPy | Numerical operations |

### Frontend

| Component | Technology | Purpose |
|-----------|------------|---------|
| Structure | HTML5 | Page layout and semantic markup |
| Styling | CSS3 | Visual design, animations |
| Interactivity | Vanilla JavaScript | File upload, AJAX, UI updates |
| Drag & Drop | HTML5 File API | User-friendly file selection |

### Development Tools

- **Version Control**: Git/GitHub
- **Package Management**: pip, pyproject.toml
- **Environment**: Python virtual environments
- **Documentation**: Markdown

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                          User Browser                            │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                     index.html                             │  │
│  │  ┌─────────────────┐         ┌──────────────────┐        │  │
│  │  │ Coloring Tab    │         │  Line Tab        │        │  │
│  │  │ - Upload UI     │         │  - Upload UI     │        │  │
│  │  │ - Preview       │         │  - Preview       │        │  │
│  │  │ - Download      │         │  - Download      │        │  │
│  │  └─────────────────┘         └──────────────────┘        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                              │                                   │
│                          app.js (AJAX)                           │
└──────────────────────────────┼───────────────────────────────────┘
                               │ HTTP/REST
                               │
┌──────────────────────────────▼───────────────────────────────────┐
│                      Flask Application (app.py)                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Route Handlers                         │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │   │
│  │  │ /process     │  │ /process-line│  │ /download-*   │  │   │
│  │  │ POST         │  │ POST         │  │ GET           │  │   │
│  │  └──────┬───────┘  └──────┬───────┘  └───────────────┘  │   │
│  └─────────┼──────────────────┼──────────────────────────────┘   │
│            │                  │                                  │
│  ┌─────────▼──────────┐  ┌────▼─────────────────────────────┐   │
│  │ coloring_layer_    │  │ line_layer_extraction.py         │   │
│  │ extraction.py      │  │                                   │   │
│  │                    │  │  ┌─────────────┐  ┌────────────┐ │   │
│  │ - Binary threshold │  │  │ Gemini API  │  │ SAM3 Model │ │   │
│  │ - Connected comp.  │  │  │ (labels)    │  │ (segment)  │ │   │
│  │ - Contour extract. │  │  └─────────────┘  └────────────┘ │   │
│  │ - SVG generation   │  │                                   │   │
│  └────────────────────┘  └───────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Session Manager                        │   │
│  │   - Track ZIP paths                                       │   │
│  │   - User state                                            │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                  File System Storage                      │   │
│  │   data/coloring_decompose/{timestamp}/                    │   │
│  │   data/line_decompose/{timestamp}/                        │   │
│  └──────────────────────────────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────────┘
                               │
                               │ External APIs
                               │
                    ┌──────────▼─────────────┐
                    │  Google Gemini API     │
                    │  (Semantic Analysis)   │
                    └────────────────────────┘
```

---

## Component Details

### 1. Flask Application (`app.py`)

**Responsibilities:**
- HTTP request/response handling
- File upload validation
- Session management
- Route orchestration
- Error handling
- Model lifecycle management

**Key Features:**
- Pre-loads SAM3 model at startup (avoids per-request loading)
- Session-based download tracking
- Comprehensive input validation
- Structured error responses

**Configuration:**
```python
MAX_FILE_SIZE = 50 MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
TIMEOUT = None (synchronous processing)
```

### 2. Coloring Layer Extraction Module

**File:** `coloring_layer_extraction.py`

**Algorithm Pipeline:**

```
Input Image (PIL)
    │
    ├─► Convert to grayscale
    │
    ├─► Binary threshold (Otsu's method)
    │
    ├─► Connected components analysis (4-connectivity)
    │
    ├─► Filter closed regions (not touching borders)
    │       │
    │       ├─► Check minimum area (> 10 pixels)
    │       └─► Verify border distance
    │
    ├─► For each closed region:
    │       │
    │       ├─► Find contours
    │       ├─► Simplify contours (Douglas-Peucker)
    │       ├─► Convert to SVG path
    │       └─► Assign random color
    │
    └─► Output:
            ├─► Individual SVG files
            ├─► Colored preview image
            └─► ZIP archive
```

**Key Functions:**
- `image_to_svgs()`: Main processing pipeline
- `_apply_binary_threshold()`: Otsu's thresholding
- `_find_closed_regions()`: Region validation
- `contour_to_svg_path()`: SVG path generation

**Parameters:**
```python
MIN_COMPONENT_AREA = 10        # pixels
MIN_CONTOUR_AREA = 5.0         # pixels
CONTOUR_APPROXIMATION_EPSILON = 0.5
```

### 3. Line Layer Extraction Module

**File:** `line_layer_extraction.py`

**Algorithm Pipeline:**

```
Input Image (PIL)
    │
    ├─► Convert to binary (lines = foreground)
    │
    ├─► Extract semantic labels (Gemini AI)
    │       │
    │       └─► Output: ["person", "car", "tree", ...]
    │
    ├─► For each label:
    │       │
    │       ├─► Segment objects (SAM3 model)
    │       │       │
    │       │       ├─► Process text prompt
    │       │       ├─► Generate masks
    │       │       └─► Post-process (threshold=0.5)
    │       │
    │       ├─► Expand masks (distance transform, 5px)
    │       │
    │       ├─► Extract lines within mask
    │       │       │
    │       │       └─► Boolean AND with binary image
    │       │
    │       ├─► Generate SVG (contour tracing)
    │       │
    │       └─► Subtract from remaining lines
    │
    └─► Output:
            ├─► Labeled line SVGs
            ├─► Remaining lines SVG
            ├─► Individual PNG layers
            └─► Colored visualization
```

**Key Functions:**
- `extract_line_layers()`: Main processing pipeline
- `labels_extraction()`: Gemini API integration
- `load_sam_model()`: Model initialization
- `save_mask_as_svg()`: SVG conversion

**Model Details:**
- **SAM3**: facebook/sam3 (~400MB)
- **Device**: CUDA if available, else CPU
- **Mask Expansion**: 5 pixels (configurable)

### 4. Frontend (`index.html`, `app.js`)

**Features:**
- Dual-mode tabbed interface
- Drag-and-drop file upload
- Client-side validation
- AJAX requests (async)
- Progress indicators
- Real-time status updates
- Error handling with user-friendly messages

**JavaScript Architecture:**
```javascript
// For each mode (coloring/line):
class ImageProcessor {
  constructor(mode) {
    this.mode = mode;
    this.fileInput = ...;
    this.dropZone = ...;
  }
  
  handleFile(file) {
    validate();
    showPreview();
    enableProcessButton();
  }
  
  async process() {
    showSpinner();
    const response = await fetch('/process', ...);
    showResult(response);
    enableDownloadButton();
  }
  
  async download() {
    const response = await fetch('/download-zip', ...);
    saveFile(response);
  }
}
```

---

## Data Flow

### Coloring Decomposition Flow

```
1. User uploads image via browser
   └─► POST /process with multipart/form-data

2. Flask validates input
   ├─► Check file size
   ├─► Check file type
   └─► Validate image dimensions

3. Save to temporary directory
   └─► data/coloring_decompose/{timestamp}/

4. Process image
   ├─► Binary threshold
   ├─► Connected components
   ├─► Extract contours
   └─► Generate SVGs

5. Create ZIP archive
   ├─► Add all SVG files
   ├─► Add decomposed.png
   └─► Add original.png

6. Store ZIP path in session
   └─► session['zip_path'] = ...

7. Return preview image to browser
   └─► PNG image (Content-Type: image/png)

8. User clicks download
   └─► GET /download-zip

9. Retrieve ZIP from session
   └─► Send file with Content-Disposition: attachment
```

### Line Layer Extraction Flow

```
1. User uploads image via browser
   └─► POST /process-line

2. Flask validates input
   (same as coloring flow)

3. Save to temporary directory
   └─► data/line_decompose/{timestamp}/

4. Convert to binary (lines)
   └─► Threshold with inversion

5. Extract labels (Gemini AI)
   ├─► Convert image to JPEG bytes
   ├─► Send to Gemini API
   └─► Parse response: ["person", "car", ...]

6. For each label:
   ├─► Segment with SAM3
   │   ├─► Encode text prompt
   │   ├─► Run model inference
   │   └─► Post-process masks
   │
   ├─► Expand masks (distance transform)
   │
   ├─► Extract lines
   │   └─► mask AND binary_image
   │
   ├─► Save as SVG and PNG
   │
   └─► Update remaining_lines

7. Generate colored visualization
   └─► Assign random colors to each layer

8. Create ZIP archive
   └─► Include svgs/ and images/ directories

9. Store ZIP path in session
   └─► session['line_zip_path'] = ...

10. Return preview to browser
    └─► Colored visualization PNG

11. User downloads results
    └─► GET /download-line-zip
```

---

## Processing Pipelines

### Computer Vision Pipeline (Coloring)

**Technology:** OpenCV + NumPy

**Steps:**

1. **Grayscale Conversion**
   ```python
   gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
   ```

2. **Binary Thresholding (Otsu)**
   ```python
   _, binary = cv2.threshold(gray, 0, 255, 
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
   ```

3. **Connected Components**
   ```python
   num_labels, labels, stats, centroids = \
       cv2.connectedComponentsWithStats(binary, connectivity=4)
   ```

4. **Region Filtering**
   ```python
   # Check border touching
   if (ys.min() == 0 or ys.max() == h-1 or
       xs.min() == 0 or xs.max() == w-1):
       continue  # Open region
   
   # Check minimum area
   if area < MIN_COMPONENT_AREA:
       continue
   ```

5. **Contour Extraction**
   ```python
   contours, hierarchy = cv2.findContours(
       mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
   ```

6. **Contour Simplification**
   ```python
   epsilon = 0.5
   approx = cv2.approxPolyDP(contour, epsilon, True)
   ```

7. **SVG Path Generation**
   ```python
   d = f"M {x0} {y0} " + " ".join(f"L {x} {y}" for x,y in pts[1:]) + " Z"
   ```

**Complexity:** O(n) where n = number of pixels

**Performance:** 1-5 seconds on typical images

### AI Pipeline (Line Extraction)

**Technology:** PyTorch + Transformers + Google AI

**Steps:**

1. **Semantic Label Extraction (Gemini)**
   ```python
   response = client.models.generate_content(
       model='gemini-2.5-flash',
       contents=[image_bytes, prompt]
   )
   labels = response.text.split(", ")
   ```

2. **Text Encoding (SAM3 Processor)**
   ```python
   inputs = processor(
       images=image,
       text=label,
       return_tensors="pt"
   ).to(device)
   ```

3. **Model Inference (SAM3)**
   ```python
   with torch.no_grad():
       outputs = model(**inputs)
   ```

4. **Mask Post-Processing**
   ```python
   results = processor.post_process_instance_segmentation(
       outputs,
       threshold=0.5,
       mask_threshold=0.5,
       target_sizes=input_sizes
   )
   ```

5. **Mask Expansion (Distance Transform)**
   ```python
   dist = distance_transform_edt(1 - masks)
   expanded_mask = dist <= 5  # 5 pixel expansion
   ```

6. **Line Extraction**
   ```python
   line_layers = expanded_mask * binary_lines
   remaining_lines = remaining_lines * (line_layers == 0)
   ```

**Complexity:** O(k × m) where k = number of labels, m = model inference time

**Performance:** 30-120 seconds depending on image complexity and GPU

---

## Design Decisions

### 1. Model Pre-loading

**Decision:** Load SAM3 model once at application startup

**Rationale:**
- Model loading takes ~5-10 seconds
- Model size: ~400MB in memory
- Per-request loading would add significant latency
- Single model instance can handle multiple requests

**Trade-offs:**
- ✅ Much faster per-request processing
- ✅ Consistent performance
- ❌ Higher memory baseline
- ❌ Longer startup time

### 2. Synchronous Processing

**Decision:** Process images synchronously (blocking)

**Rationale:**
- Simpler implementation
- Most images process in < 2 minutes
- Session-based download tracking

**Trade-offs:**
- ✅ Simple architecture
- ✅ Easy debugging
- ❌ Can't handle concurrent requests well
- ❌ No progress updates during processing

**Future:** Consider Celery or async processing for production

### 3. Session-Based Downloads

**Decision:** Store ZIP paths in Flask sessions

**Rationale:**
- Simple state management
- Automatic cleanup on session expiry
- Secure (paths not exposed to client)

**Trade-offs:**
- ✅ Secure and simple
- ✅ Works with browser sessions
- ❌ Requires cookies
- ❌ Not scalable to multiple servers (without shared storage)

### 4. File System Storage

**Decision:** Store results in local file system

**Rationale:**
- Simple and fast
- No database needed
- Easy debugging (can inspect files)

**Trade-offs:**
- ✅ Fast and simple
- ✅ No database complexity
- ❌ No automatic cleanup
- ❌ Not suitable for distributed deployment

**Production:** Consider S3/cloud storage + TTL policies

### 5. Gemini API for Label Extraction

**Decision:** Use Gemini API instead of local model

**Rationale:**
- Excellent semantic understanding
- No local model to maintain
- Fast and reliable
- Cost-effective for moderate usage

**Trade-offs:**
- ✅ High-quality labels
- ✅ No local compute needed
- ❌ Requires API key
- ❌ Network dependency
- ❌ API quota limits

**Alternative:** Could use CLIP or other vision-language models locally

### 6. Vanilla JavaScript Frontend

**Decision:** Use plain JavaScript instead of React/Vue

**Rationale:**
- Simple application (two modes)
- No build step needed
- Fast loading
- Easy to understand

**Trade-offs:**
- ✅ No build complexity
- ✅ Fast page load
- ✅ Easy to modify
- ❌ Less maintainable for complex UIs
- ❌ Manual DOM manipulation

---

## Performance Considerations

### Bottlenecks

1. **SAM3 Model Inference** (30-90s)
   - Solution: Use GPU, batch processing
   
2. **Gemini API Latency** (1-5s)
   - Solution: Cache common labels, fallback to local model

3. **Contour Processing** (varies with complexity)
   - Solution: Parallel processing, simplification

4. **ZIP Creation** (1-2s)
   - Solution: Stream instead of creating full ZIP in memory

### Optimizations

**Implemented:**
- Model pre-loading at startup
- Efficient NumPy operations
- Contour simplification (Douglas-Peucker)
- Single GPU device placement

**Potential:**
- Batch processing for multiple images
- Async processing with Celery
- Caching of frequently processed images
- WebSocket for progress updates
- CDN for static assets

### Memory Usage

| Component | Memory |
|-----------|--------|
| Flask App | ~100 MB |
| SAM3 Model | ~400 MB |
| Per Image Processing | ~100-500 MB (varies with resolution) |
| **Total Baseline** | **~600 MB** |

**Recommendations:**
- 2GB RAM minimum (with GPU)
- 8GB RAM for CPU-only processing
- GPU VRAM: 6GB+ recommended

---

## Security

### Current Security Measures

1. **Authentication**
   - **Web UI**: Username/password login with session management
   - **API Access**: Token-based authentication (`X-API-Token` header)
   - **Password Hashing**: SHA-256 hashing for stored passwords
   - **Token Generation**: Secure random token generation with `col_` prefix

2. **File Validation**
   - Extension whitelist
   - MIME type checking (via PIL)
   - Size limits (50MB)
   - Dimension validation

3. **Input Sanitization**
   - No user-provided filenames in filesystem
   - Generated timestamped directories
   - Session-based access control for downloads

4. **Session Management**
   - Secure session cookies
   - Flask-Login integration
   - Protected endpoints with `@login_required` and `@require_api_token` decorators

### Security Gaps (For Production)

1. **Missing:**
   - Rate limiting
   - Token expiration and rotation
   - HTTPS enforcement
   - CORS configuration
   - Antivirus scanning
   - Stronger password hashing (bcrypt/argon2 instead of SHA-256)

2. **Recommendations:**
   ```python
   # Add rate limiting
   from flask_limiter import Limiter
   limiter = Limiter(app, key_func=get_remote_address)
   
   @limiter.limit("10 per minute")
   @app.route("/process")
   def process():
       ...
   
   # Use stronger password hashing
   from argon2 import PasswordHasher
   ph = PasswordHasher()
   hashed = ph.hash(password)
   ```

3. **File Storage:**
   - Implement cleanup cron job
   - Set file TTL (e.g., 24 hours)
   - Use separate storage volume

---

## Future Enhancements

### Short Term

1. **Progress Tracking**
   - WebSocket connection
   - Real-time progress updates
   - Estimated time remaining

2. **Batch Processing**
   - Upload multiple images
   - Process in parallel
   - Single ZIP download

3. **Configuration UI**
   - Adjust threshold parameters
   - Choose output formats
   - Select color schemes

### Medium Term

1. **Async Processing**
   - Celery task queue
   - Background workers
   - Job status API

2. **User Accounts**
   - Save processing history
   - Custom presets
   - Usage analytics

3. **Additional Formats**
   - Export to DXF (CAD)
   - PDF with layers
   - Animated previews

### Long Term

1. **Model Improvements**
   - Fine-tune SAM3 for line art
   - Train custom segmentation model
   - Add style transfer

2. **Cloud Deployment**
   - Kubernetes orchestration
   - Auto-scaling
   - Distributed storage

3. **Mobile Apps**
   - React Native app
   - On-device processing
   - Camera integration

---

## Testing Strategy

### Current State

⚠️ **No automated tests currently implemented**

### Recommended Test Structure

```
tests/
├── unit/
│   ├── test_coloring_extraction.py
│   ├── test_line_extraction.py
│   └── test_utils.py
├── integration/
│   ├── test_api_endpoints.py
│   └── test_processing_pipeline.py
├── performance/
│   ├── test_benchmarks.py
│   └── test_memory_usage.py
└── fixtures/
    └── sample_images/
        ├── simple_line.png
        ├── complex_drawing.png
        └── edge_cases/
```

### Test Coverage Goals

- **Unit Tests**: 80%+ coverage
- **Integration Tests**: All API endpoints
- **Visual Regression**: SVG output consistency
- **Performance**: Baseline benchmarks

---

## Deployment Architecture

### Development

```
Local Machine
├── Python Virtual Environment
├── Flask Development Server (debug=True)
└── File System Storage
```

### Production (Recommended)

```
                    ┌─────────────┐
                    │   Nginx     │
                    │  (Reverse   │
                    │   Proxy)    │
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
              │                         │
        ┌─────▼─────┐           ┌──────▼──────┐
        │  Gunicorn │           │  Gunicorn   │
        │  Worker 1 │           │  Worker 2   │
        └─────┬─────┘           └──────┬──────┘
              │                        │
              └────────┬───────────────┘
                       │
                ┌──────▼──────┐
                │   Flask     │
                │   App       │
                └──────┬──────┘
                       │
          ┌────────────┼────────────┐
          │            │            │
    ┌─────▼─────┐ ┌────▼────┐ ┌────▼─────┐
    │  Redis    │ │  GPU    │ │   S3     │
    │ (Session) │ │ Server  │ │(Storage) │
    └───────────┘ └─────────┘ └──────────┘
```

---

## Conclusion

Coloring AI demonstrates a well-structured approach to combining traditional computer vision with modern AI techniques. The architecture prioritizes:

1. **Simplicity** - Easy to understand and modify
2. **Performance** - Optimized where it matters
3. **Extensibility** - Clear separation of concerns
4. **User Experience** - Fast processing, clear feedback

The system is production-ready for moderate loads but would benefit from async processing, proper testing, and enhanced security for large-scale deployment.

---

**Document Version:** 1.1  
**Last Updated:** January 12, 2026  
**Maintainer:** Coloring AI Team
