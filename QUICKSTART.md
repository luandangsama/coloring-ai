# Quick Start Guide

Get up and running with Coloring AI in 5 minutes!

## TL;DR

```bash
# 1. Clone
git clone https://github.com/luandangsama/coloring-ai.git && cd coloring-ai

# 2. Setup Python
python3.11 -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Configure
echo "GEMINI_APIKEY=your_api_key_here" > .env

# 5. Run
cd image_decomposition && python app.py
```

Open `http://localhost:5001` 🎉

**Login:** `admin` / `admin123` (change this immediately!)

---

## What Does It Do?

### Coloring Decomposition
Upload an image → Get SVG layers for each closed region

**Use Cases:** Coloring books, vector art, region segmentation

### Line Extraction  
Upload an image → Get line art separated by detected objects

**Use Cases:** Comic coloring, animation cells, organized layers

---

## Common Commands

```bash
# Start server
cd image_decomposition
python app.py

# With specific port
FLASK_PORT=8080 python app.py

# Check if GPU is available
python -c "import torch; print(torch.cuda.is_available())"

# Test installation
python -c "from transformers import Sam3Model; print('OK')"
```

---

## Project Structure

```
coloring-ai/
├── image_decomposition/      # Main app
│   ├── app.py               # Flask server ← START HERE
│   ├── coloring_layer_extraction.py  # CV processing
│   ├── line_layer_extraction.py      # AI processing
│   └── templates/           # Web UI
├── data/                    # Generated files (gitignored)
├── requirements.txt         # Dependencies
└── .env                     # API keys (create this)
```

---

## Key Files

| File | Purpose | When to Edit |
|------|---------|-------------|
| `app.py` | Routes, validation, sessions | Add endpoints, change limits |
| `coloring_layer_extraction.py` | CV algorithm | Tune thresholds, add features |
| `line_layer_extraction.py` | AI pipeline | Change models, adjust masks |
| `templates/index.html` | UI | Modify interface |
| `static/js/app.js` | Frontend logic | Add interactions |
| `requirements.txt` | Dependencies | Add packages |

---

## Configuration

### Environment Variables (.env)

```env
# Required for line extraction
GEMINI_APIKEY=your_api_key_here

# Optional
FLASK_PORT=5001
FLASK_DEBUG=True
```

### In-Code Constants

**Coloring Extraction:**
```python
# image_decomposition/coloring_layer_extraction.py
MIN_COMPONENT_AREA = 10        # Min region size (pixels)
MIN_CONTOUR_AREA = 5.0         # Min contour area
CONTOUR_APPROXIMATION_EPSILON = 0.5  # Simplification factor
```

**Flask App:**
```python
# image_decomposition/app.py
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
```

---

## API Quick Reference

**Note:** All API endpoints require authentication. Generate a token via the web UI or use session cookies.

### Process Image (Coloring)
```bash
# With API token (recommended)
curl -X POST http://localhost:5001/process \
  -H "X-API-Token: your_token_here" \
  -F "image=@image.png" \
  --output preview.png
```

### Download Results
```bash
curl http://localhost:5001/download-zip \
  -H "X-API-Token: your_token_here" \
  --output results.zip
```

### Python
```python
import requests

headers = {'X-API-Token': 'your_token_here'}

# Upload and process
with open('image.png', 'rb') as f:
    r = requests.post(
        'http://localhost:5001/process',
        headers=headers,
        files={'image': f}
    )
    with open('preview.png', 'wb') as out:
        out.write(r.content)

# Download ZIP
r = requests.get(
    'http://localhost:5001/download-zip',
    headers=headers
)
with open('results.zip', 'wb') as f:
    f.write(r.content)
```

**Getting an API Token:**
1. Log in to the web interface
2. Click "Generate API Token"
3. Copy and save the token securely

See [Authentication Guide](AUTHENTICATION.md) for details.

---

## Troubleshooting

### Problem: Import errors
```bash
# Solution: Activate virtual environment
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### Problem: Port already in use
```bash
# Solution: Change port in app.py or kill process
lsof -i :5001  # Find PID
kill -9 <PID>  # Kill it
```

### Problem: "No module named 'cv2'"
```bash
pip install opencv-python
```

### Problem: CUDA not available
```bash
# Check CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Problem: Gemini API errors
- Check API key in `.env`
- Verify at https://aistudio.google.com/app/apikey
- Check internet connection

---

## Development Workflow

1. **Make changes** to Python files
2. **Restart Flask** (Ctrl+C, then `python app.py`)
3. **Refresh browser** to test
4. **Check terminal** for errors

**Hot Reload:** Flask debug mode auto-reloads on file changes!

---

## Testing Your Changes

```python
# Test coloring extraction
from coloring_layer_extraction import image_to_svgs
result = image_to_svgs('test.png', 'output/svgs')
result.show()

# Test line extraction (requires API key)
from line_layer_extraction import extract_line_layers
result = extract_line_layers('test.png')
result.show()
```

---

## Performance Tips

### Speed Up Processing

1. **Use GPU** for line extraction
   ```bash
   nvidia-smi  # Check GPU usage
   ```

2. **Process smaller images**
   - Resize before upload
   - 1024x1024 is usually sufficient

3. **Reduce image complexity**
   - Fewer colors → faster processing
   - Simpler shapes → fewer regions

### Optimize for Your Hardware

**CPU Only:**
- Focus on coloring decomposition
- Line extraction will be slow (30-60s)

**With GPU:**
- Both methods work well
- Line extraction: 10-30s typical

**Low Memory:**
- Reduce MAX_FILE_SIZE
- Process smaller images
- Close other applications

---

## Next Steps

### Learn More
- 📘 [Full Documentation](README.md)
- 🏗️ [Architecture Details](ARCHITECTURE.md)
- 🔌 [API Reference](API.md)
- 🛠️ [Installation Guide](INSTALLATION.md)

### Extend the Project
- 📝 [Contributing Guide](CONTRIBUTING.md)
- 🐛 [Report Issues](https://github.com/luandangsama/coloring-ai/issues)
- 💡 [Request Features](https://github.com/luandangsama/coloring-ai/issues/new)

### Example Projects
1. **Coloring Book Generator**
   - Upload drawings → Generate printable PDFs
   
2. **Comic Colorization Tool**
   - Separate line art → Color individual elements
   
3. **Animation Helper**
   - Extract layers → Prepare for animation software

---

## Useful Resources

- [Flask Documentation](https://flask.palletsprojects.com/)
- [OpenCV Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [SAM3 Model Card](https://huggingface.co/facebook/sam3)
- [Gemini API Docs](https://ai.google.dev/docs)

---

## Cheat Sheet

### Virtual Environment
```bash
# Create
python -m venv venv

# Activate
source venv/bin/activate     # Linux/Mac
venv\Scripts\activate        # Windows

# Deactivate
deactivate
```

### Package Management
```bash
pip install <package>        # Install package
pip freeze > requirements.txt  # Save dependencies
pip list                     # List installed
pip show <package>          # Package info
```

### Git
```bash
git status                   # Check changes
git add .                   # Stage all
git commit -m "message"     # Commit
git push                    # Push to remote
```

### Flask
```bash
flask run                   # Run with flask CLI
python app.py              # Run directly
FLASK_DEBUG=1 python app.py  # Debug mode
```

---

**Ready to Build? Start Coding! 🚀**

Need help? Check the [full documentation](README.md) or open an [issue](https://github.com/luandangsama/coloring-ai/issues).
