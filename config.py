"""
Configuration file for Face Mask Detection System
Modify these settings to customize the system behavior
"""

# Model Configuration
MODEL_PATH = 'model/mask_detector.h5'
IMG_SIZE = (128, 128)
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for detection

# Detection Configuration
FACE_DETECTION_SCALE = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (60, 60)

# Logging Configuration
LOG_FILE = 'attendance_log.csv'
LOG_COOLDOWN = 5  # Seconds between duplicate logs for same person
PERSON_TRACKING_THRESHOLD = 100  # Pixel distance for same person

# Display Configuration
MASK_COLOR = (0, 255, 0)  # Green for mask
NO_MASK_COLOR = (0, 0, 255)  # Red for no mask
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Alert Configuration
ENABLE_ALERTS = True
ALERT_MESSAGE = "ALERT: Mask Not Detected!"
ALERT_COLOR = (0, 0, 255)  # Red

# Training Configuration
EPOCHS = 20
BATCH_SIZE = 32
TEST_SPLIT = 0.2
LEARNING_RATE = 0.001

# Dataset Configuration
DATASET_PATH = 'dataset'
WITH_MASK_PATH = 'dataset/with_mask'
WITHOUT_MASK_PATH = 'dataset/without_mask'

# Camera Configuration
CAMERA_INDEX = 0  # Change to 1 if default camera doesn't work
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# GUI Configuration
GUI_WINDOW_WIDTH = 1000
GUI_WINDOW_HEIGHT = 700
GUI_TITLE = "Smart Face Mask Detection System"

# Report Configuration
REPORT_OUTPUT = 'detection_analysis.png'
REPORT_DPI = 300
