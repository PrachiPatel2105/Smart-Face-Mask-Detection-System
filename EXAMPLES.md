# Usage Examples

## Example 1: Basic Detection (CLI)

```bash
# Start the detection system
python main.py

# Controls:
# - Press 'q' to quit
# - Press 's' to show summary
```

**Expected Output:**
```
Initializing Face Mask Detection System...
Model loaded successfully
Starting webcam...
System running. Press 'q' to quit, 's' to show summary

[Video window opens with real-time detection]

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

## Example 2: GUI Application

```bash
# Launch GUI version
python gui_app.py
```

**Features:**
- Click "Start Detection" to begin
- View live statistics in sidebar
- Click "Stop Detection" to pause
- Click "View Summary" for detailed report
- Click "Exit" to close

## Example 3: Training Custom Model

```bash
# Train with your dataset
python train_model.py
```

**Expected Output:**
```
Loading dataset...
Loaded 400 images
Creating model...
Model: "sequential"
_________________________________________________________________
Layer (type)                Output Shape              Param #   
=================================================================
conv2d (Conv2D)            (None, 126, 126, 32)      896       
max_pooling2d (MaxPooling2D) (None, 63, 63, 32)      0         
...
=================================================================
Total params: 1,523,714
Trainable params: 1,523,714

Training model...
Epoch 1/20
10/10 [==============================] - 5s 450ms/step - loss: 0.6931 - accuracy: 0.5000
Epoch 2/20
10/10 [==============================] - 4s 400ms/step - loss: 0.6523 - accuracy: 0.6250
...
Epoch 20/20
10/10 [==============================] - 4s 380ms/step - loss: 0.1234 - accuracy: 0.9500

Test Accuracy: 95.00%
Model saved to model/mask_detector.h5
Training history saved to model/training_history.png
```

## Example 4: Creating Dataset from Webcam

```bash
# Create custom dataset
python create_dataset_from_webcam.py
```

**Workflow:**
1. Position your face in frame
2. Press 'w' to capture WITH mask
3. Press 'n' to capture WITHOUT mask
4. Capture 50-100 images per category
5. Press 'q' when done

**Output:**
```
Dataset Creation Tool
============================================================
Instructions:
1. Press 'w' to capture WITH mask
2. Press 'n' to capture WITHOUT mask
3. Press 'q' to quit
============================================================

Current dataset size:
  With mask: 0 images
  Without mask: 0 images

Starting capture...

Saved: dataset/with_mask/mask_20260327_143015_123456.jpg
Saved: dataset/with_mask/mask_20260327_143016_234567.jpg
...
Saved: dataset/without_mask/nomask_20260327_143045_345678.jpg

============================================================
Dataset creation completed!
Total images captured:
  With mask: 75
  Without mask: 68

You can now run: python train_model.py
============================================================
```

## Example 5: System Diagnostics

```bash
# Run comprehensive tests
python test_system.py
```

**Output:**
```
============================================================
FACE MASK DETECTION SYSTEM - DIAGNOSTIC TEST
============================================================

Testing dependencies...
  ✓ opencv-python
  ✓ tensorflow
  ✓ pandas
  ✓ numpy
  ✓ matplotlib
  ✓ scikit-learn
All dependencies installed!

Testing webcam...
  ✓ Webcam working (Resolution: 640x480)

Testing face detection...
  ✓ Face detector initialized

Testing dataset...
  With mask images: 150
  Without mask images: 145
  ✓ Dataset structure OK

Testing model...
  ✓ Model loaded successfully
  Input shape: (None, 128, 128, 3)
  Output shape: (None, 2)

Testing logging system...
  ✓ Logging system working

============================================================
TEST SUMMARY
============================================================
  Dependencies: ✓ PASS
  Webcam: ✓ PASS
  Face Detection: ✓ PASS
  Dataset: ✓ PASS
  Model: ✓ PASS
  Logging: ✓ PASS

Total: 6/6 tests passed

✓ System ready to use!
Run: python main.py
============================================================
```

## Example 6: Generating Analytics

```bash
# Create visual reports
python visualize_results.py
```

**Output:**
```
Generating visualization...
Analysis saved to detection_analysis.png

Generating detailed report...

============================================================
DETAILED DETECTION REPORT
============================================================

OVERALL STATISTICS:
  Total Detections: 120
  Unique People: 8
  Date Range: 2026-03-27 to 2026-03-27

MASK STATUS BREAKDOWN:
  Mask: 85 (70.8%)
  No Mask: 35 (29.2%)

PER PERSON ANALYSIS:
                PersonID                    MaskStatus
0              Person_1  Mask: 15, No Mask: 3
1              Person_2  Mask: 12, No Mask: 0
2              Person_3  Mask: 8, No Mask: 5
...

HOURLY DETECTION PATTERN:
  14:00 - 45 detections
  15:00 - 38 detections
  16:00 - 37 detections

============================================================
```

## Example 7: Viewing Detection Logs

```bash
# View CSV logs
cat attendance_log.csv
```

**Output:**
```csv
PersonID,Date,Time,MaskStatus
Person_1,2026-03-27,14:30:15,Mask
Person_2,2026-03-27,14:30:18,No Mask
Person_1,2026-03-27,14:30:45,Mask
Person_3,2026-03-27,14:31:02,Mask
Person_2,2026-03-27,14:31:15,No Mask
Person_4,2026-03-27,14:31:30,Mask
```

## Example 8: Using with Different Camera

If default camera doesn't work, modify `main.py`:

```python
# Change camera index
cap = cv2.VideoCapture(1)  # Try 1, 2, etc.
```

Or edit `config.py`:

```python
CAMERA_INDEX = 1  # Change this value
```

## Example 9: Adjusting Detection Sensitivity

Edit `config.py`:

```python
# More sensitive (detects smaller faces)
FACE_MIN_SIZE = (40, 40)
FACE_MIN_NEIGHBORS = 3

# Less sensitive (only larger, clearer faces)
FACE_MIN_SIZE = (80, 80)
FACE_MIN_NEIGHBORS = 7
```

## Example 10: Custom Training Parameters

Edit `train_model.py`:

```python
# Train for more epochs (better accuracy)
history = model.fit(
    X_train, y_train,
    epochs=50,  # Increased from 20
    batch_size=16,  # Smaller batch size
    validation_data=(X_test, y_test)
)
```

## Common Workflows

### Workflow 1: First-Time Setup

```bash
# 1. Install
python setup.py

# 2. Create dataset
python create_dataset_from_webcam.py

# 3. Train model
python train_model.py

# 4. Test system
python test_system.py

# 5. Run detection
python main.py
```

### Workflow 2: Daily Usage

```bash
# Quick start
python main.py

# Or use GUI
python gui_app.py

# View analytics at end of day
python visualize_results.py
```

### Workflow 3: Model Improvement

```bash
# 1. Add more training images
python create_dataset_from_webcam.py

# 2. Retrain model
python train_model.py

# 3. Test improvements
python test_system.py

# 4. Run detection
python main.py
```

## Tips and Tricks

### Tip 1: Better Accuracy
- Use at least 200 images per category
- Ensure good lighting in training images
- Include diverse faces and angles
- Balance dataset (equal images per class)

### Tip 2: Faster Detection
- Reduce camera resolution in config.py
- Use smaller model input size
- Adjust face detection parameters

### Tip 3: Better Logging
- Adjust cooldown period in config.py
- Modify person tracking threshold
- Export logs to Excel for analysis

### Tip 4: Debugging
- Run test_system.py first
- Check webcam with other apps
- Verify model file exists
- Review error messages carefully

## Integration Examples

### Example: Email Alerts

```python
import smtplib
from email.mime.text import MIMEText

def send_alert(person_id):
    msg = MIMEText(f"Alert: {person_id} detected without mask")
    msg['Subject'] = 'Mask Detection Alert'
    msg['From'] = '[email]'
    msg['To'] = '[email]'
    
    with smtplib.SMTP('smtp.gmail.com', 587) as server:
        server.starttls()
        server.login('[email]', '[password]')
        server.send_message(msg)
```

### Example: Database Storage

```python
import sqlite3

def log_to_database(person_id, mask_status):
    conn = sqlite3.connect('detections.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO detections (person_id, timestamp, mask_status)
        VALUES (?, datetime('now'), ?)
    ''', (person_id, mask_status))
    conn.commit()
    conn.close()
```

---

For more examples and documentation, see README.md
