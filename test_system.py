"""
System Test Script
Tests all components of the face mask detection system
"""

import os
import sys
import cv2
import numpy as np

def test_dependencies():
    """Test if all required packages are installed"""
    print("Testing dependencies...")
    
    required_packages = {
        'cv2': 'opencv-python',
        'tensorflow': 'tensorflow',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'sklearn': 'scikit-learn'
    }
    
    missing = []
    
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
            print(f"  ✓ {pip_name}")
        except ImportError:
            print(f"  ✗ {pip_name} - MISSING")
            missing.append(pip_name)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join(missing))
        return False
    
    print("All dependencies installed!\n")
    return True

def test_webcam():
    """Test webcam access"""
    print("Testing webcam...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("  ✗ Webcam not accessible")
        print("  Try: Check if another app is using the camera")
        return False
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("  ✗ Could not capture frame")
        return False
    
    print(f"  ✓ Webcam working (Resolution: {frame.shape[1]}x{frame.shape[0]})\n")
    return True

def test_face_detection():
    """Test face detection"""
    print("Testing face detection...")
    
    try:
        from utils import FaceDetector
        
        detector = FaceDetector()
        
        # Create a test image
        test_img = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = detector.detect_faces(test_img)
        
        print("  ✓ Face detector initialized\n")
        return True
    except Exception as e:
        print(f"  ✗ Face detection failed: {e}\n")
        return False

def test_model():
    """Test if model exists and can be loaded"""
    print("Testing model...")
    
    model_path = 'model/mask_detector.h5'
    
    if not os.path.exists(model_path):
        print(f"  ✗ Model not found at {model_path}")
        print("  Run: python train_model.py")
        return False
    
    try:
        from tensorflow import keras
        model = keras.models.load_model(model_path)
        print(f"  ✓ Model loaded successfully")
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}\n")
        return True
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}\n")
        return False

def test_dataset():
    """Test dataset structure"""
    print("Testing dataset...")
    
    dataset_path = 'dataset'
    with_mask_path = os.path.join(dataset_path, 'with_mask')
    without_mask_path = os.path.join(dataset_path, 'without_mask')
    
    if not os.path.exists(with_mask_path):
        print(f"  ✗ {with_mask_path} not found")
        return False
    
    if not os.path.exists(without_mask_path):
        print(f"  ✗ {without_mask_path} not found")
        return False
    
    with_mask_count = len([f for f in os.listdir(with_mask_path) 
                           if f.endswith(('.jpg', '.jpeg', '.png'))])
    without_mask_count = len([f for f in os.listdir(without_mask_path) 
                              if f.endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"  With mask images: {with_mask_count}")
    print(f"  Without mask images: {without_mask_count}")
    
    if with_mask_count == 0 or without_mask_count == 0:
        print("  ⚠ Dataset is empty. Add images before training.")
        return False
    
    if with_mask_count < 50 or without_mask_count < 50:
        print("  ⚠ Small dataset. Recommend 100+ images per category.")
    
    print("  ✓ Dataset structure OK\n")
    return True

def test_logging():
    """Test logging functionality"""
    print("Testing logging system...")
    
    try:
        from utils import MaskLogger
        
        logger = MaskLogger('test_log.csv')
        logger.log_detection('TestPerson', 'Mask')
        
        if os.path.exists('test_log.csv'):
            os.remove('test_log.csv')
            print("  ✓ Logging system working\n")
            return True
        else:
            print("  ✗ Log file not created\n")
            return False
    except Exception as e:
        print(f"  ✗ Logging failed: {e}\n")
        return False

def run_all_tests():
    """Run all system tests"""
    print("="*60)
    print("FACE MASK DETECTION SYSTEM - DIAGNOSTIC TEST")
    print("="*60 + "\n")
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Webcam", test_webcam),
        ("Face Detection", test_face_detection),
        ("Dataset", test_dataset),
        ("Model", test_model),
        ("Logging", test_logging)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"  ✗ {test_name} test crashed: {e}\n")
            results[test_name] = False
    
    # Summary
    print("="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {test_name}: {status}")
    
    passed_count = sum(results.values())
    total_count = len(results)
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n✓ System ready to use!")
        print("Run: python main.py")
    else:
        print("\n⚠ Some tests failed. Please fix the issues above.")
    
    print("="*60)

if __name__ == '__main__':
    run_all_tests()
