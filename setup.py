"""
Setup Script for Face Mask Detection System
Automates the initial setup process
"""

import os
import sys
import subprocess

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(text.center(60))
    print("="*60 + "\n")

def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"  ✗ Python {version.major}.{version.minor} detected")
        print("  Required: Python 3.8 or higher")
        return False
    
    print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
    return True

def create_directories():
    """Create required directories"""
    print("\nCreating directories...")
    
    directories = [
        'dataset/with_mask',
        'dataset/without_mask',
        'model'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✓ {directory}")
    
    return True

def install_dependencies():
    """Install required packages"""
    print("\nInstalling dependencies...")
    print("This may take a few minutes...\n")
    
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        print("\n  ✓ All dependencies installed")
        return True
    except subprocess.CalledProcessError:
        print("\n  ✗ Failed to install dependencies")
        print("  Try manually: pip install -r requirements.txt")
        return False

def verify_installation():
    """Verify all components are installed"""
    print("\nVerifying installation...")
    
    required_modules = [
        'cv2', 'tensorflow', 'numpy', 'pandas', 'matplotlib', 'sklearn'
    ]
    
    all_installed = True
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError:
            print(f"  ✗ {module} - MISSING")
            all_installed = False
    
    return all_installed

def create_readme_files():
    """Ensure all documentation exists"""
    print("\nVerifying documentation...")
    
    docs = ['README.md', 'QUICKSTART.md', 'PROJECT_OVERVIEW.md']
    
    for doc in docs:
        if os.path.exists(doc):
            print(f"  ✓ {doc}")
        else:
            print(f"  ⚠ {doc} - Missing")
    
    return True

def print_next_steps():
    """Print instructions for next steps"""
    print_header("SETUP COMPLETE!")
    
    print("Next Steps:\n")
    print("1. Prepare Dataset:")
    print("   Option A: Download from Kaggle")
    print("   Option B: Run: python create_dataset_from_webcam.py")
    print("   Option C: Manually add images to dataset/ folders\n")
    
    print("2. Train Model:")
    print("   python train_model.py\n")
    
    print("3. Run Detection:")
    print("   CLI: python main.py")
    print("   GUI: python gui_app.py\n")
    
    print("4. Test System:")
    print("   python test_system.py\n")
    
    print("5. View Analytics:")
    print("   python visualize_results.py\n")
    
    print("For detailed instructions, see:")
    print("  - README.md (full documentation)")
    print("  - QUICKSTART.md (quick guide)")
    print("  - PROJECT_OVERVIEW.md (technical details)")
    
    print("\n" + "="*60)

def main():
    """Main setup function"""
    print_header("FACE MASK DETECTION SYSTEM - SETUP")
    
    # Check Python version
    if not check_python_version():
        print("\n⚠ Please upgrade Python and try again.")
        return
    
    # Create directories
    if not create_directories():
        print("\n⚠ Failed to create directories.")
        return
    
    # Ask about dependency installation
    print("\nDo you want to install dependencies now? (y/n): ", end='')
    response = input().strip().lower()
    
    if response == 'y':
        if not install_dependencies():
            print("\n⚠ Dependency installation failed.")
            print("You can install manually later with:")
            print("pip install -r requirements.txt")
        else:
            verify_installation()
    else:
        print("\nSkipping dependency installation.")
        print("Install later with: pip install -r requirements.txt")
    
    # Verify documentation
    create_readme_files()
    
    # Print next steps
    print_next_steps()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
    except Exception as e:
        print(f"\n\nSetup failed with error: {e}")
