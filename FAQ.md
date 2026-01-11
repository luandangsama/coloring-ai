# Frequently Asked Questions (FAQ)

Common questions and answers about Coloring AI.

## Table of Contents

- [General](#general)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Technical](#technical)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [API & Integration](#api--integration)
- [Contributing](#contributing)

---

## General

### What is Coloring AI?

Coloring AI is an image processing application that decomposes images into separate layers. It offers two main features:
1. **Coloring Layer Decomposition** - Separates images into fillable regions using computer vision
2. **Line Layer Extraction** - Uses AI to intelligently separate line art by detected objects

### What can I use it for?

- Creating coloring book pages from drawings
- Preparing comic book art for colorization
- Extracting vector layers from raster images
- Organizing line art into meaningful layers
- Educational materials creation
- Digital art processing workflows

### Is it free to use?

Yes, the software is free and open source. However, the line extraction feature requires a Google Gemini API key, which has a free tier with usage limits.

### Do I need programming knowledge to use it?

No! The web interface is user-friendly and requires no coding. However, basic command-line knowledge is helpful for installation.

### What's the difference between the two processing modes?

| Feature | Coloring Decomposition | Line Layer Extraction |
|---------|----------------------|---------------------|
| Method | Computer vision (OpenCV) | AI-powered (SAM3 + Gemini) |
| Speed | Fast (1-5 seconds) | Slower (30-120 seconds) |
| Output | Regions by connectivity | Layers by semantic meaning |
| GPU Required | No | Recommended |
| API Key | Not needed | Required (Gemini) |
| Best For | Simple shapes, coloring books | Complex images, semantic separation |

---

## Installation & Setup

### What are the minimum system requirements?

- **OS**: Linux, macOS, or Windows 10/11
- **Python**: 3.11+
- **RAM**: 8GB (16GB recommended)
- **Storage**: 5GB free space
- **Internet**: Required for setup and line extraction

### Do I need a GPU?

**For coloring decomposition**: No, CPU is sufficient.

**For line layer extraction**: Highly recommended. Without GPU:
- Processing takes 20-30x longer
- 30 seconds → 10-15 minutes per image

### Which NVIDIA GPU do I need?

Any CUDA-compatible GPU with:
- Compute Capability 3.5 or higher
- 6GB+ VRAM recommended
- Popular choices: GTX 1060, RTX 2060, RTX 3060 or better

Check compatibility: https://developer.nvidia.com/cuda-gpus

### Can I use AMD or Intel GPUs?

Currently, only NVIDIA GPUs with CUDA are supported. AMD ROCm support could be added in the future.

### What about Apple Silicon (M1/M2/M3)?

Yes! PyTorch supports Metal Performance Shaders (MPS) on Apple Silicon. Performance is good but not as fast as NVIDIA CUDA.

### Where do I get a Gemini API key?

1. Visit https://aistudio.google.com/app/apikey
2. Sign in with Google account
3. Click "Create API Key"
4. Copy and add to `.env` file

**Free tier**: 60 requests per minute, sufficient for most users.

### How do I know if installation was successful?

Run these commands:
```bash
python --version          # Should show 3.11+
python -c "import torch; print(torch.cuda.is_available())"  # True if GPU works
cd image_decomposition && python app.py  # Should start without errors
```

Then open `http://localhost:5001` in your browser.

---

## Usage

### What image formats are supported?

- PNG (recommended)
- JPG/JPEG
- GIF
- BMP
- WebP

### What's the maximum image size?

- **File size**: 50MB maximum
- **Dimensions**: 10,000 x 10,000 pixels maximum
- **Minimum**: 10 x 10 pixels

### What's the ideal image size?

For best results:
- **Coloring decomposition**: 1000-2000 pixels width
- **Line extraction**: 512-1024 pixels width
- Larger = slower processing, more memory

### What kind of images work best?

**Coloring decomposition works best with:**
- Clear line drawings
- Black lines on white background
- Closed regions (no gaps in lines)
- Simple to moderate complexity

**Line extraction works best with:**
- Images with distinct objects
- Clear subjects (people, animals, vehicles, etc.)
- Not too cluttered
- Reasonable contrast

### Can I process photos?

- **Coloring decomposition**: Works poorly on photos (needs line art)
- **Line extraction**: Works better, but designed for drawings

For photos, consider converting to line art first using edge detection or other tools.

### Why are some regions not detected?

Common reasons:
1. **Open regions** - Lines don't fully close (touching image borders)
2. **Too small** - Below minimum area threshold (10 pixels)
3. **Weak lines** - Light or broken lines
4. **Complex overlaps** - Overlapping regions

Solutions:
- Clean up line art (close gaps)
- Increase line thickness
- Remove border-touching elements
- Simplify the image

### How do I get better line extraction results?

Tips:
1. Use clear, simple images
2. Ensure good contrast
3. Avoid extremely cluttered scenes
4. Use descriptive, common objects
5. Process sections separately if needed

### Can I process multiple images at once?

Not currently. Batch processing is a planned feature. Workaround: Use the API with a script.

### Where are my processed files saved?

```
data/
├── coloring_decompose/{timestamp}/
│   └── ... (SVGs, images, ZIP)
└── line_decompose/{timestamp}/
    └── ... (SVGs, images, ZIP)
```

Timestamps are in format: `YYYYMMDDHHMMSS` or `YYYYMMDDHHMM`

### Are processed files deleted automatically?

No, files are kept permanently. You should:
- Manually delete old files
- Set up a cleanup script
- Monitor disk usage

---

## Technical

### What AI models are used?

1. **SAM3 (Segment Anything Model 3)**
   - From: Facebook AI Research
   - Size: ~400MB
   - Purpose: Object segmentation

2. **Gemini 2.5 Flash**
   - From: Google AI
   - Purpose: Semantic label extraction
   - API-based (not local)

### How does coloring decomposition work?

High-level algorithm:
1. Convert to grayscale
2. Binary threshold (Otsu's method)
3. Find connected components
4. Filter closed regions
5. Extract contours
6. Generate SVG paths

See [ARCHITECTURE.md](ARCHITECTURE.md) for details.

### How does line extraction work?

High-level algorithm:
1. Convert to binary (lines as foreground)
2. Ask Gemini to identify objects
3. For each object label:
   - Segment with SAM3
   - Expand mask by 5 pixels
   - Extract lines within mask
4. Generate SVGs for each layer

See [ARCHITECTURE.md](ARCHITECTURE.md) for details.

### Why use connected components instead of AI for coloring?

Connected components are:
- ✅ Fast (no neural network needed)
- ✅ Deterministic (same input → same output)
- ✅ Precise (pixel-perfect)
- ✅ No API/GPU required
- ✅ Perfect for the use case

AI would be overkill and slower.

### Can I use different AI models?

Yes, but requires code changes:
- Replace SAM3 with SAM2, EfficientSAM, etc.
- Replace Gemini with CLIP, LLaVA, etc.
- Modify `line_layer_extraction.py`

### What about privacy? Where is my data sent?

- **Coloring decomposition**: All local, nothing sent
- **Line extraction**: Image sent to Gemini API for label extraction only
- No data stored by Google after processing (per API terms)
- Files stay on your server

### Can I run this completely offline?

- **Coloring decomposition**: Yes, fully offline
- **Line extraction**: No, requires Gemini API

To make line extraction offline, you'd need to:
- Replace Gemini with a local vision-language model
- Modify `labels_extraction()` function

---

## Performance

### How long does processing take?

**Coloring decomposition:**
- Small (500x500): < 1 second
- Medium (1000x1000): 1-2 seconds
- Large (2000x2000): 3-5 seconds

**Line extraction (with GPU):**
- Simple image: 30-40 seconds
- Complex image: 60-120 seconds

**Line extraction (CPU only):**
- 10-30 minutes (not recommended)

### Why is line extraction so slow?

1. **Gemini API call**: 1-3 seconds
2. **SAM3 inference**: 2-5 seconds per label
3. **Multiple labels**: 5-10+ labels typical
4. **Post-processing**: 5-10 seconds

With 8 detected objects: 8 × 5s = 40s just for SAM3 inference.

### How can I speed up processing?

1. **Use GPU** (20-30x faster for line extraction)
2. **Reduce image size** (resize to 512-1024px width)
3. **Simplify images** (fewer objects = fewer labels)
4. **Close other GPU applications**
5. **Use SSD** for faster I/O

### Can I run multiple requests at once?

Not recommended. The app is designed for single-user use. Concurrent requests will:
- Queue up (synchronous processing)
- Compete for GPU memory
- Potentially crash

For multi-user: Deploy multiple instances or implement async processing.

### How much memory does it use?

**RAM:**
- Base: ~600MB (Flask + SAM3 model)
- Per request: +100-500MB (varies with image size)

**GPU VRAM:**
- SAM3 model: ~400MB
- Inference: +1-2GB per image

**Disk:**
- Per coloring result: 1-10MB
- Per line result: 5-20MB

### Can I reduce memory usage?

Yes:
- Process smaller images
- Reduce MAX_FILE_SIZE
- Close other applications
- Use model quantization (requires code changes)

---

## Troubleshooting

### "Connection refused" or "Can't connect"

**Cause**: Flask server not running

**Solution**:
```bash
cd image_decomposition
python app.py
```

Wait for "Running on http://127.0.0.1:5001"

### "CUDA out of memory"

**Causes**: GPU VRAM exhausted

**Solutions**:
1. Process smaller images
2. Close other GPU applications
3. Restart Flask app
4. Use CPU instead (set `device = "cpu"` in code)

### "Gemini API error"

**Causes**:
- Invalid API key
- No API key set
- Rate limit exceeded
- Network error

**Solutions**:
1. Check `.env` file has correct key
2. Verify key at https://aistudio.google.com/app/apikey
3. Wait 60 seconds (rate limit)
4. Check internet connection

### "No closed regions found"

**Cause**: Image has no closed regions or all regions touch borders

**Solutions**:
1. Check that lines fully enclose areas
2. Add border/padding to image
3. Close gaps in line art
4. Verify image is line art, not a photo

### "ModuleNotFoundError"

**Cause**: Missing Python package

**Solution**:
```bash
source venv/bin/activate  # Activate venv
pip install -r requirements.txt
```

### Processing seems stuck

**Normal behavior**:
- Coloring: Completes in < 10 seconds
- Line extraction: 30-120 seconds is normal

**If truly stuck**:
1. Check terminal for errors
2. Check browser console (F12)
3. Restart Flask app
4. Try simpler image

### Browser shows "Failed to fetch"

**Causes**:
- Flask crashed
- Request timeout
- Network error

**Solutions**:
1. Check Flask terminal for errors
2. Restart Flask app
3. Try again with smaller image
4. Check browser console (F12)

---

## API & Integration

### Can I use this as an API?

Yes! The Flask app is already a REST API. See [API.md](API.md) for documentation.

### Can I integrate this into my app?

Yes, you can:
1. Use the REST API endpoints
2. Import Python modules directly
3. Run as a microservice

### Example API usage?

```python
import requests

session = requests.Session()

# Process image
with open('image.png', 'rb') as f:
    response = session.post(
        'http://localhost:5001/process',
        files={'image': f}
    )

# Download results
response = session.get('http://localhost:5001/download-zip')
with open('results.zip', 'wb') as f:
    f.write(response.content)
```

### Can I use just the processing functions without Flask?

Yes! Import directly:

```python
from coloring_layer_extraction import image_to_svgs

# Process image
result = image_to_svgs('input.png', 'output_dir')
result.save('preview.png')
```

### Is there rate limiting?

No rate limiting by default. For production:
- Implement with Flask-Limiter
- Use nginx rate limiting
- Implement token-based authentication

### Can I deploy this to the cloud?

Yes! Works on:
- AWS EC2 (with GPU instances)
- Google Cloud (with GPU)
- Azure (with GPU)
- DigitalOcean (CPU only)
- Heroku (CPU only, long timeouts needed)

See deployment guides in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Contributing

### How can I contribute?

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines. Ways to help:
- Report bugs
- Suggest features
- Improve documentation
- Submit pull requests
- Add tests
- Share use cases

### I found a bug, what should I do?

1. Check if already reported in [GitHub Issues](https://github.com/luandangsama/coloring-ai/issues)
2. If not, create new issue with:
   - Clear description
   - Steps to reproduce
   - Expected vs actual behavior
   - System info (OS, Python version, GPU)
   - Error messages/screenshots

### I have a feature request

Great! Open a GitHub Issue with:
- Use case description
- Why it's useful
- Proposed implementation (if you have ideas)
- Willingness to contribute (optional)

### How do I submit a pull request?

1. Fork the repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Update documentation
6. Submit PR with clear description

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

### What should I work on?

Check these for ideas:
- "good first issue" label in Issues
- [CONTRIBUTING.md](CONTRIBUTING.md) "Areas Needing Contribution"
- Missing tests (high priority!)
- Performance optimizations
- Documentation improvements

---

## Still Have Questions?

- 📖 [Full Documentation](README.md)
- 🚀 [Quick Start Guide](QUICKSTART.md)
- 🏗️ [Architecture Details](ARCHITECTURE.md)
- 🔌 [API Reference](API.md)
- 🛠️ [Installation Guide](INSTALLATION.md)
- 🤝 [Contributing Guide](CONTRIBUTING.md)
- 🐛 [Report Issue](https://github.com/luandangsama/coloring-ai/issues)

---

**Can't find your answer?** Open a [GitHub Issue](https://github.com/luandangsama/coloring-ai/issues) and ask!
