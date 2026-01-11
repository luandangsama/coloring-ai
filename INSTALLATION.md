# Installation Guide

This guide provides detailed step-by-step instructions for setting up Coloring AI on different platforms.

## Table of Contents

- [System Requirements](#system-requirements)
- [Quick Start](#quick-start)
- [Detailed Installation](#detailed-installation)
  - [Linux](#linux-ubuntu--debian)
  - [macOS](#macos)
  - [Windows](#windows)
- [Environment Configuration](#environment-configuration)
- [Verification](#verification)
- [Troubleshooting](#troubleshooting)
- [Optional Components](#optional-components)

---

## System Requirements

### Minimum Requirements

- **OS**: Linux, macOS, or Windows 10/11
- **Python**: 3.11 or higher
- **RAM**: 8 GB (16 GB recommended)
- **Storage**: 5 GB free space
- **Internet**: Required for downloading models and API access

### Recommended Requirements

- **GPU**: NVIDIA GPU with CUDA support (for line extraction)
- **VRAM**: 6 GB+ (for SAM3 model)
- **RAM**: 16 GB or more
- **CPU**: Multi-core processor (4+ cores)

### GPU Requirements (Optional but Recommended)

For **line layer extraction**, a CUDA-compatible GPU significantly improves performance:

- **NVIDIA GPU** with CUDA Compute Capability 3.5+
- **CUDA Toolkit**: 11.8 or 12.x
- **cuDNN**: Compatible version with CUDA

Without GPU:
- Line extraction will run on CPU (20-30x slower)
- Coloring decomposition works fine on CPU

---

## Quick Start

For experienced users, here's the quick version:

```bash
# Clone and navigate
git clone https://github.com/luandangsama/coloring-ai.git
cd coloring-ai

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
echo "GEMINI_APIKEY=your_api_key_here" > .env

# Run application
cd image_decomposition
python app.py
```

Open `http://localhost:5001` in your browser.

---

## Detailed Installation

### Linux (Ubuntu / Debian)

#### 1. Install System Dependencies

```bash
# Update package list
sudo apt update

# Install Python and development tools
sudo apt install -y python3.11 python3.11-venv python3-pip git

# Install build essentials (required for some Python packages)
sudo apt install -y build-essential python3.11-dev

# Install system libraries for image processing
sudo apt install -y libcairo2-dev libgirepository1.0-dev
```

#### 2. (Optional) Install CUDA for GPU Support

**For NVIDIA GPUs:**

```bash
# Check if you have NVIDIA GPU
lspci | grep -i nvidia

# Install NVIDIA drivers
sudo ubuntu-drivers autoinstall

# Install CUDA Toolkit (example for CUDA 12.1)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-1

# Add CUDA to PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Verify CUDA installation
nvcc --version
nvidia-smi
```

#### 3. Clone Repository

```bash
# Navigate to your projects directory
cd ~/projects  # or wherever you keep projects

# Clone the repository
git clone https://github.com/luandangsama/coloring-ai.git
cd coloring-ai
```

#### 4. Create Virtual Environment

```bash
# Create virtual environment
python3.11 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip
```

#### 5. Install Python Dependencies

```bash
# Install all requirements
pip install -r requirements.txt

# This will take several minutes as it downloads:
# - PyTorch (large, ~2GB with CUDA)
# - Transformers and model files
# - OpenCV and image processing libraries
# - Flask and web dependencies
```

**For GPU support**, ensure PyTorch is installed with CUDA:

```bash
# Check PyTorch CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# If CUDA is not available but you have a GPU, reinstall PyTorch:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### 6. Configure Environment Variables

```bash
# Create .env file
nano .env

# Add the following (replace with your actual API key):
GEMINI_APIKEY=your_gemini_api_key_here

# Save and exit (Ctrl+X, Y, Enter)
```

#### 7. Run the Application

```bash
cd image_decomposition
python app.py
```

You should see:
```
 * Running on http://127.0.0.1:5001
 * Loading SAM model...
 * SAM model loaded successfully on device: cuda
```

---

### macOS

#### 1. Install Homebrew (if not installed)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

#### 2. Install Python and Dependencies

```bash
# Install Python 3.11
brew install python@3.11

# Install system libraries
brew install cairo pkg-config
```

#### 3. Install Xcode Command Line Tools

```bash
xcode-select --install
```

#### 4. Clone Repository

```bash
# Navigate to projects directory
cd ~/Developer  # or your preferred location

# Clone repository
git clone https://github.com/luandangsama/coloring-ai.git
cd coloring-ai
```

#### 5. Create Virtual Environment

```bash
# Create virtual environment
python3.11 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip
```

#### 6. Install Python Dependencies

```bash
# Install requirements
pip install -r requirements.txt
```

**Note for Apple Silicon (M1/M2/M3):**

PyTorch will use Metal Performance Shaders (MPS) backend:

```bash
# Verify MPS availability
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

#### 7. Configure Environment

```bash
# Create .env file
echo "GEMINI_APIKEY=your_api_key_here" > .env
```

#### 8. Run Application

```bash
cd image_decomposition
python app.py
```

---

### Windows

#### 1. Install Python

1. Download Python 3.11 from [python.org](https://www.python.org/downloads/)
2. Run the installer
3. **Important**: Check "Add Python to PATH"
4. Choose "Customize installation"
5. Ensure "pip" is selected
6. Complete installation

Verify installation:
```cmd
python --version
pip --version
```

#### 2. Install Git

1. Download Git from [git-scm.com](https://git-scm.com/download/win)
2. Run installer with default settings
3. Verify: `git --version`

#### 3. (Optional) Install CUDA for GPU

**For NVIDIA GPUs:**

1. Download CUDA Toolkit from [NVIDIA website](https://developer.nvidia.com/cuda-downloads)
2. Run installer
3. Install cuDNN (requires NVIDIA account)
4. Add CUDA to PATH (usually done automatically)

Verify:
```cmd
nvcc --version
nvidia-smi
```

#### 4. Clone Repository

```cmd
# Open Command Prompt or PowerShell
cd C:\Users\YourUsername\Documents

# Clone repository
git clone https://github.com/luandangsama/coloring-ai.git
cd coloring-ai
```

#### 5. Create Virtual Environment

```cmd
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip
```

#### 6. Install Visual C++ Build Tools

Some Python packages require compilation. Download and install:

[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)

Or install Visual Studio Community with "Desktop development with C++" workload.

#### 7. Install Python Dependencies

```cmd
# Install requirements
pip install -r requirements.txt
```

**For GPU support:**

```cmd
# Verify CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# If not available, reinstall PyTorch with CUDA:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### 8. Configure Environment

Create `.env` file in project root:

```cmd
# Using notepad
notepad .env

# Add this line:
GEMINI_APIKEY=your_api_key_here

# Save and close
```

#### 9. Run Application

```cmd
cd image_decomposition
python app.py
```

---

## Environment Configuration

### Required: Gemini API Key

The line layer extraction feature requires a Google Gemini API key.

#### Get API Key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with Google account
3. Click "Create API Key"
4. Copy the key

#### Configure API Key

Create or edit `.env` file in project root:

```env
GEMINI_APIKEY=AIzaSy...your_actual_key_here...
```

**Security Note**: Never commit `.env` file to version control!

### Optional Configuration

You can add these to `.env` for additional configuration:

```env
# Flask settings
FLASK_ENV=development
FLASK_DEBUG=True

# Model settings
SAM_MODEL_PATH=facebook/sam3
DEVICE=cuda  # or 'cpu', 'mps' (for Apple Silicon)

# Server settings
FLASK_PORT=5001
FLASK_HOST=0.0.0.0
```

---

## Verification

### Test Coloring Decomposition

1. Open browser: `http://localhost:5001`
2. Click "Coloring Decomposition" tab
3. Upload a simple line drawing
4. Click "Click to Process"
5. Verify preview appears
6. Download ZIP and check SVG files

### Test Line Layer Extraction

**Important**: This requires Gemini API key!

1. Switch to "Line Decomposition" tab
2. Upload an image with clear objects
3. Click "Click to Process"
4. Wait 30-120 seconds
5. Verify colored layers appear
6. Download and check results

### Check System Status

```bash
# Check Python version
python --version  # Should be 3.11+

# Check installed packages
pip list

# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Check transformers
python -c "from transformers import Sam3Model; print('Transformers OK')"

# Check OpenCV
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
```

---

## Troubleshooting

### Common Issues

#### 1. "ModuleNotFoundError: No module named 'cv2'"

**Solution:**
```bash
pip install opencv-python
```

#### 2. "CUDA out of memory"

**Solution:**
- Process smaller images
- Close other GPU applications
- Use CPU instead:
  ```python
  # In line_layer_extraction.py
  device = "cpu"
  ```

#### 3. "Gemini API error"

**Solution:**
- Check API key in `.env`
- Verify API key is valid at [Google AI Studio](https://aistudio.google.com/app/apikey)
- Check internet connection
- Ensure API quota not exceeded

#### 4. "ImportError: DLL load failed" (Windows)

**Solution:**
- Install Visual C++ Redistributable
- Download from: https://aka.ms/vs/17/release/vc_redist.x64.exe

#### 5. "cairo" library errors

**Linux:**
```bash
sudo apt install libcairo2-dev
pip install --force-reinstall cairocffi cairosvg
```

**macOS:**
```bash
brew install cairo
pip install --force-reinstall cairocffi cairosvg
```

**Windows:**
- Download GTK3 runtime
- Or use conda: `conda install -c conda-forge cairo`

#### 6. Port 5001 already in use

**Solution:**
```bash
# Find process using port
# Linux/Mac:
lsof -i :5001

# Windows:
netstat -ano | findstr :5001

# Kill the process or change port in app.py:
# app.run(debug=True, port=5002)
```

#### 7. SAM model download fails

**Solution:**
```bash
# Pre-download model
python -c "from transformers import Sam3Model; Sam3Model.from_pretrained('facebook/sam3')"

# Or use cached model
export HF_HOME=/path/to/cache
```

### Getting Help

If you encounter issues not listed here:

1. Check [GitHub Issues](https://github.com/luandangsama/coloring-ai/issues)
2. Search existing issues
3. Create new issue with:
   - Error message
   - System info (OS, Python version)
   - Steps to reproduce
   - Screenshots

---

## Optional Components

### Local Tunnel (for sharing)

Share your local server with others:

```bash
# Install localtunnel
npm install -g localtunnel

# Start tunnel
lt --port 5001

# You'll get a URL like: https://abc-123.loca.lt
```

### Jupyter Notebook

For experimentation:

```bash
pip install jupyter
jupyter notebook
```

### Docker (Advanced)

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libcairo2-dev \
    libgirepository1.0-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 5001

# Run application
WORKDIR /app/image_decomposition
CMD ["python", "app.py"]
```

Build and run:
```bash
docker build -t coloring-ai .
docker run -p 5001:5001 --env-file .env coloring-ai
```

---

## Next Steps

After successful installation:

1. Read the [README](README.md) for usage guide
2. Check [API Documentation](API.md) for programmatic access
3. Review [CONTRIBUTING](CONTRIBUTING.md) to contribute
4. Explore example images in `data/` directory
5. Experiment with different settings

---

**Installation Complete! 🎉**

You're now ready to use Coloring AI for image decomposition and line layer extraction.

For questions or issues, please open an issue on GitHub.
