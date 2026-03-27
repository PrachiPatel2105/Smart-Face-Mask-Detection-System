# Smart Face Mask Detection System

A real-time face mask detection system using Python, OpenCV, and TensorFlow/Keras. The system detects faces via webcam, classifies them as "Mask" or "No Mask", logs detections, and generates summary reports.

## Features

- Real-time face detection using OpenCV Haar Cascade
- Mask classification using CNN (Convolutional Neural Network)
- Bounding boxes with labels and confidence scores
- Alert system for unmasked faces
- CSV logging with duplicate prevention
- Summary report generation using Pandas
- Clean modular code structure

## Project Structure

```
face-mask-detection/
├── dataset/
│   ├── with_mask/          # Training images with masks
│   └── without_mask/       # Training images without masks
├── model/
│   ├── mask_detector.h5    # Trained model (generated)
│   └── training_history.png # Training plots (generated)
├── main.py                 # Real-time detection system
├── train_model.py          # Model training script
├── utils.py                # Helper functions and classes
├── attendance_log.csv      # Detection logs (auto-generated)
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. Clone or download this project

2. Install Python 3.8 or higher

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Dataset Preparation

1. Create the dataset structure:
```bash
mkdir -p dataset/with_mask dataset/without_mask
```

2. Add training images:
   - Place images of people wearing masks in `dataset/with_mask/`
   - Place images of people without masks in `dataset/without_mask/`
   - Recommended: At least 100-200 images per category
   - Images can be any size (will be resized to 128x128)

**Note:** You can download mask datasets from:
- Kaggle: "Face Mask Detection Dataset"
- GitHub: Various open-source mask detection datasets

## Usage

### Step 1: Train the Model

```bash
python train_model.py
```

This will:
- Load images from the dataset
- Train a CNN model (20 epochs)
- Save the model to `model/mask_detector.h5`
- Generate training history plot

### Step 2: Run Real-Time Detection

```bash
python main.py
```

Controls:
- Press `q` to quit
- Press `s` to show summary report

## How It Works

### Face Detection
- Uses OpenCV Haar Cascade for fast face detection
- Detects multiple faces simultaneously

### Mask Classification
- CNN model with 3 convolutional blocks
- Input: 128x128 RGB images
- Output: Mask / No Mask with confidence score

### Logging System
- Logs each detection to `attendance_log.csv`
- Prevents duplicate logs within 5 seconds
- Tracks: Person ID, Date, Time, Mask Status

### Alert System
- Red bounding box for unmasked faces
- Alert banner displayed on screen
- Green bounding box for masked faces

## Sample Output

### Console Output
```
Initializing Face Mask Detection System...
Model loaded successfully
Starting webcam...
System running. Press 'q' to quit, 's' to show summary

==================================================
DETECTION SUMMARY REPORT
==================================================
Total Detections: 45
Unique People: 3
With Mask: 30
Without Mask: 15
Mask Compliance: 66.7%
==================================================
```

### CSV Log Format
```csv
PersonID,Date,Time,MaskStatus
Person_1,2026-03-27,14:30:15,Mask
Person_2,2026-03-27,14:30:18,No Mask
Person_1,2026-03-27,14:30:45,Mask
```

## Model Architecture

```
Conv2D(32) -> MaxPool -> Dropout(0.25)
Conv2D(64) -> MaxPool -> Dropout(0.25)
Conv2D(128) -> MaxPool -> Dropout(0.25)
Flatten
Dense(128) -> Dropout(0.5)
Dense(2, softmax)
```

## Configuration

Edit these parameters in the code:

**utils.py:**
- `cooldown`: Time between duplicate logs (default: 5 seconds)

**train_model.py:**
- `epochs`: Training epochs (default: 20)
- `batch_size`: Batch size (default: 32)
- `test_size`: Validation split (default: 0.2)

**main.py:**
- `img_size`: Input image size (default: 128x128)

## Troubleshooting

**Webcam not opening:**
- Check if another application is using the webcam
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

**Model not found:**
- Run `train_model.py` first to train the model

**Low accuracy:**
- Add more training images
- Increase training epochs
- Use a pre-trained model or larger dataset

**Face not detected:**
- Ensure good lighting
- Face the camera directly
- Adjust `minSize` parameter in `utils.py`

## Requirements

- Python 3.8+
- TensorFlow 2.15.0
- OpenCV 4.8.1
- NumPy 1.24.3
- Pandas 2.1.4
- Matplotlib 3.8.2

## Bonus Features

### GUI Application (Included!)

Run the GUI version with a modern interface:
```bash
python gui_app.py
```

Features:
- Real-time video display
- Live statistics dashboard
- Start/Stop controls
- Summary reports
- Professional UI design

### Visualization Dashboard (Included!)

Generate graphical reports:
```bash
python visualize_results.py
```

Generates:
- Pie charts for mask distribution
- Time-series detection graphs
- Hourly pattern analysis
- Compliance rate visualization
- Detailed statistics

### Additional Tools

- `test_system.py` - Run diagnostic tests
- `create_dataset_from_webcam.py` - Build custom dataset
- `download_dataset.py` - Dataset download guide

## Future Enhancements

- Sound alerts using pygame
- Multi-face tracking improvements
- Mobile app integration
- Cloud deployment
- Email notifications
- Database integration

## License

This project is open-source and available for educational purposes.

## Author

Built with Python, OpenCV, and TensorFlow/Keras
