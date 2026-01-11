# Contributing to Coloring AI

Thank you for your interest in contributing to Coloring AI! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Submitting Changes](#submitting-changes)
- [Reporting Bugs](#reporting-bugs)
- [Suggesting Enhancements](#suggesting-enhancements)

---

## Code of Conduct

This project follows a simple code of conduct:

- **Be respectful** - Treat all contributors with respect and kindness
- **Be collaborative** - Work together to improve the project
- **Be constructive** - Provide helpful feedback and suggestions
- **Be patient** - Remember that everyone is learning

---

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/your-username/coloring-ai.git
   cd coloring-ai
   ```
3. **Create a branch** for your changes:
   ```bash
   git checkout -b feature/your-feature-name
   ```

---

## How to Contribute

### Types of Contributions

We welcome various types of contributions:

- 🐛 **Bug fixes** - Fix issues in existing code
- ✨ **New features** - Add new functionality
- 📝 **Documentation** - Improve docs, add examples
- 🎨 **UI/UX improvements** - Enhance the web interface
- ⚡ **Performance optimizations** - Make the code faster
- 🧪 **Tests** - Add or improve test coverage
- 🔧 **Tooling** - Improve development tools and workflows

---

## Development Setup

### Prerequisites

- Python 3.11+
- Git
- Virtual environment tool (venv, conda, etc.)
- (Optional) CUDA-compatible GPU for line extraction

### Setup Steps

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
   Create a `.env` file:
   ```env
   GEMINI_APIKEY=your_api_key_here
   ```

4. **Run the application:**
   ```bash
   cd image_decomposition
   python app.py
   ```

5. **Verify the setup:**
   Open `http://localhost:5001` in your browser

---

## Coding Standards

### Python Style Guide

We follow **PEP 8** with some specific preferences:

- **Line length**: 100 characters maximum
- **Indentation**: 4 spaces (no tabs)
- **Imports**: Organized into standard library, third-party, local
- **Docstrings**: Google style for functions and classes
- **Type hints**: Encouraged for function signatures

### Example Function Documentation

```python
def process_image(img: Image.Image, threshold: int = 128) -> np.ndarray:
    """Process an image and apply binary threshold.
    
    Args:
        img: Input PIL Image in RGB format
        threshold: Threshold value for binarization (0-255)
    
    Returns:
        Binary numpy array where 0 is black, 255 is white
    
    Raises:
        ValueError: If threshold is out of range
    
    Examples:
        >>> img = Image.open('photo.png')
        >>> binary = process_image(img, threshold=100)
    """
    # Implementation here
```

### JavaScript Style Guide

For frontend code:

- Use **const** and **let** (no var)
- **2 spaces** for indentation
- **Semicolons** required
- **camelCase** for variables and functions
- **Async/await** preferred over promises

### File Naming

- Python files: `snake_case.py`
- JavaScript files: `camelCase.js` or `kebab-case.js`
- CSS files: `kebab-case.css`
- HTML files: `kebab-case.html`

---

## Code Organization

### Project Structure

```
coloring-ai/
├── image_decomposition/        # Main application
│   ├── app.py                  # Flask server - keep routes clean
│   ├── coloring_layer_extraction.py  # Image processing logic
│   ├── line_layer_extraction.py      # AI-powered extraction
│   ├── templates/              # HTML templates
│   ├── static/                 # CSS, JS, assets
│   └── prompts/                # AI prompts (versioned)
├── data/                       # Generated output (gitignored)
├── weights/                    # Model weights
├── tests/                      # Test files (to be created)
└── docs/                       # Additional documentation
```

### Guidelines

- **app.py**: Keep routes simple, delegate logic to modules
- **Processing modules**: Pure functions when possible
- **Templates**: Keep logic minimal, use JavaScript for interactivity
- **Static files**: Organize by type (css/, js/, images/)

---

## Testing

### Running Tests

Currently, the project lacks comprehensive tests. **Adding tests is a high-priority contribution!**

To add tests:

1. Create `tests/` directory structure:
   ```
   tests/
   ├── test_coloring_extraction.py
   ├── test_line_extraction.py
   ├── test_app.py
   └── fixtures/
       └── sample_images/
   ```

2. Use `pytest` as the testing framework:
   ```bash
   pip install pytest pytest-cov
   pytest tests/
   ```

### Test Coverage Goals

- **Unit tests** for image processing functions
- **Integration tests** for API endpoints
- **Visual regression tests** for SVG output (optional)
- **Performance benchmarks** for processing speed

### Example Test

```python
import pytest
from PIL import Image
from coloring_layer_extraction import process_image

def test_process_image_converts_to_grayscale():
    # Create a test image
    img = Image.new('RGB', (100, 100), color='red')
    
    # Process it
    result = process_image(img)
    
    # Verify it's grayscale
    assert result.mode == 'L'
    assert result.size == (100, 100)
```

---

## Submitting Changes

### Before Submitting

- [ ] Code follows style guidelines
- [ ] All tests pass (if applicable)
- [ ] Documentation is updated
- [ ] Commit messages are clear
- [ ] Changes are in a feature branch

### Commit Messages

Use clear, descriptive commit messages:

```
<type>: <short description>

<optional longer description>

<optional footer>
```

**Types:**
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `style:` Code style changes (formatting, etc.)
- `refactor:` Code restructuring
- `perf:` Performance improvements
- `test:` Adding or updating tests
- `chore:` Maintenance tasks

**Examples:**
```
feat: add support for GIF images in coloring decomposition

fix: handle edge case where no closed regions are found

docs: update API documentation with new endpoints

refactor: extract SVG generation into separate function
```

### Pull Request Process

1. **Update documentation** if needed
2. **Test your changes** thoroughly
3. **Push to your fork:**
   ```bash
   git push origin feature/your-feature-name
   ```
4. **Create a Pull Request** on GitHub
5. **Fill out the PR template** (describe changes, add screenshots if UI-related)
6. **Wait for review** - maintainers will provide feedback
7. **Address feedback** if needed
8. **Merge** - once approved, your PR will be merged!

### PR Template

When creating a PR, include:

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Code refactoring

## Testing
How did you test these changes?

## Screenshots (if applicable)
Add screenshots for UI changes

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] Tests added/updated
- [ ] All tests pass
```

---

## Reporting Bugs

### Before Reporting

1. **Search existing issues** - your bug may already be reported
2. **Try the latest version** - the bug may be fixed
3. **Gather information** - screenshots, error messages, steps to reproduce

### Bug Report Template

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce:
1. Go to '...'
2. Click on '...'
3. Upload image '...'
4. See error

**Expected behavior**
What you expected to happen

**Screenshots**
If applicable, add screenshots

**Environment**
- OS: [e.g., Ubuntu 22.04]
- Python version: [e.g., 3.11.5]
- Browser: [e.g., Chrome 120]
- GPU: [e.g., NVIDIA RTX 3080 or N/A]

**Additional context**
Any other relevant information
```

---

## Suggesting Enhancements

### Feature Request Template

```markdown
**Is your feature request related to a problem?**
A clear description of the problem

**Describe the solution you'd like**
What you want to happen

**Describe alternatives you've considered**
Other solutions you've thought about

**Additional context**
Mockups, examples, or references
```

### Priority Guidelines

Features are prioritized based on:

1. **Impact** - How many users benefit?
2. **Feasibility** - How complex is implementation?
3. **Alignment** - Does it fit project goals?
4. **Maintenance** - Long-term support needs?

---

## Development Tips

### Debugging

1. **Enable Flask debug mode** (already enabled in `app.py`):
   ```python
   app.run(debug=True)
   ```

2. **Check logs** in terminal for processing errors

3. **Use browser DevTools** for frontend debugging

4. **Test with sample images** in `tests/fixtures/`

### Performance Profiling

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Your code here

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)
```

### Working with Models

- **SAM3 model** is loaded once at startup
- Changes to `line_layer_extraction.py` require restart
- Use **small test images** during development
- Consider **mocking API calls** for faster iteration

---

## Areas Needing Contribution

### High Priority

- [ ] **Test suite** - Unit and integration tests
- [ ] **Performance optimization** - Speed up processing
- [ ] **Error handling** - Better error messages
- [ ] **Input validation** - More robust validation
- [ ] **Documentation** - More examples and tutorials

### Medium Priority

- [ ] **Batch processing** - Process multiple images
- [ ] **API authentication** - Add security
- [ ] **Progress tracking** - Show processing progress
- [ ] **More output formats** - DXF, PDF, etc.
- [ ] **Configuration UI** - Adjust parameters in browser

### Low Priority

- [ ] **CLI tool** - Command-line interface
- [ ] **Docker support** - Containerization
- [ ] **Cloud deployment** - AWS/GCP guides
- [ ] **Mobile app** - React Native or Flutter
- [ ] **Alternative models** - Try different AI models

---

## Questions?

If you have questions about contributing:

1. **Check existing documentation** - README, API docs
2. **Search closed issues** - may already be answered
3. **Open a discussion** - ask in GitHub Discussions
4. **Contact maintainers** - for specific questions

---

## Recognition

Contributors will be:

- Listed in the project's contributors page
- Mentioned in release notes for significant contributions
- Credited in documentation for major features

---

## License

By contributing, you agree that your contributions will be licensed under the same license as the project.

---

**Thank you for contributing to Coloring AI! 🎨**

Every contribution, no matter how small, helps make this project better for everyone.
