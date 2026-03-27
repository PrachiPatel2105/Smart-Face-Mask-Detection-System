# Installation Guide

## Quick Installation (Recommended)

Run the automated setup script:

```bash
python setup.py
```

This will:
- Check Python version
- Create required directories
- Install dependencies
- Verify installation
- Show next steps

## Manual Installation

### Step 1: Verify Python

Ensure Python 3.8+ is installed:

```bash
python --version
```

### Step 2: Create Virtual Environment (Optional but Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Create Directories

```bash
# Windows
mkdir dataset\with_mask
mkdir dataset\without_mask
mkdir model

# Linux/Mac
mkdir -p dataset/with_mask dataset/without_mask model
```

### Step 5: Verify Installation

```bash
python test_system.py
```

## Dependency Details

### Core Dependencies

- **TensorFlow 2.15.0**: Deep learning framework for CNN model
- **OpenCV 4.8.1**: Computer vision library for face detection
- **NumPy 1.24.3**: Numerical computing
- **Pandas 2.1.4**: Data manipulation and CSV handling
- **Matplotlib 3.8.2**: Visualization and plotting
- **scikit-learn 1.3.2**: Machine learning utilities

### System Requirements

- **OS**: Windows 10/11, Linux, macOS
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 500MB for dependencies, 1GB+ for dataset
- **Webcam**: Required for real-time detection
- **GPU**: Optional (speeds up training)

## Platform-Specific Notes

### Windows

- Use PowerShell or Command Prompt
- Webcam permissions may require admin access
- Antivirus may flag TensorFlow installation

### Linux

- May need to install additional packages:
  ```bash
  sudo apt-get install python3-tk
  sudo apt-get install libgl1-mesa-glx
  ```

### macOS

- May need to grant camera permissions in System Preferences
- Use Homebrew for Python installation if needed

## Troubleshooting Installation

### Issue: "pip not found"

```bash
python -m ensurepip --upgrade
```

### Issue: "TensorFlow installation fails"

Try installing CPU-only version:
```bash
pip install tensorflow-cpu==2.15.0
```

### Issue: "OpenCV import error"

```bash
pip uninstall opencv-python
pip install opencv-python-headless
```

### Issue: "Permission denied"

Use --user flag:
```bash
pip install --user -r requirements.txt
```

### Issue: "Slow installation"

Use a mirror:
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Verification Checklist

After installation, verify:

- [ ] Python 3.8+ installed
- [ ] All dependencies installed
- [ ] Directories created (dataset/, model/)
- [ ] Webcam accessible
- [ ] test_system.py runs without errors

## Next Steps

Once installation is complete:

1. **Prepare Dataset**: See QUICKSTART.md
2. **Train Model**: Run `python train_model.py`
3. **Start Detection**: Run `python main.py`

## Getting Help

If you encounter issues:

1. Run diagnostic: `python test_system.py`
2. Check error messages carefully
3. Verify all dependencies are installed
4. Ensure webcam is not in use by other apps
5. Check Python version compatibility

## Uninstallation

To remove the project:

```bash
# Deactivate virtual environment (if used)
deactivate

# Remove project directory
# Windows: rmdir /s face-mask-detection
# Linux/Mac: rm -rf face-mask-detection
```

To remove dependencies only:

```bash
pip uninstall -r requirements.txt -y
```

---

For more information, see README.md and QUICKSTART.md
