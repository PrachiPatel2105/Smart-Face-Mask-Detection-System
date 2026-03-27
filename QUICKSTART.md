# Quick Start Guide

## Step-by-Step Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

You have 3 options:

#### Option A: Download Existing Dataset (Recommended)
1. Visit: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
2. Download and extract
3. Copy images to:
   - `dataset/with_mask/` (images with masks)
   - `dataset/without_mask/` (images without masks)

#### Option B: Create Your Own Dataset
```bash
python create_dataset_from_webcam.py
```
- Press 'W' to capture images WITH mask
- Press 'N' to capture images WITHOUT mask
- Capture at least 50-100 images per category

#### Option C: Use Sample Images
Manually add your own images to the dataset folders.

### 3. Train the Model

```bash
python train_model.py
```

This will:
- Load your dataset
- Train a CNN model
- Save to `model/mask_detector.h5`
- Generate training plots

Expected output:
```
Loading dataset...
Loaded 400 images
Creating model...
Training model...
Epoch 1/20 ...
Test Accuracy: 95.00%
Model saved to model/mask_detector.h5
```

### 4. Run Detection System

```bash
python main.py
```

Controls:
- `Q` - Quit
- `S` - Show summary

### 5. View Results

Check `attendance_log.csv` for detection logs:
```csv
PersonID,Date,Time,MaskStatus
Person_1,2026-03-27,14:30:15,Mask
Person_2,2026-03-27,14:30:18,No Mask
```

## Troubleshooting

### "Model not found"
→ Run `python train_model.py` first

### "No data found"
→ Add images to `dataset/with_mask/` and `dataset/without_mask/`

### "Webcam not opening"
→ Check if another app is using the camera
→ Try changing camera index in main.py: `cv2.VideoCapture(1)`

### Low accuracy
→ Add more training images (aim for 200+ per category)
→ Increase epochs in train_model.py

## Expected Performance

- Training time: 5-10 minutes (depends on dataset size)
- Detection speed: 15-30 FPS
- Accuracy: 90-98% (with good dataset)

## Next Steps

1. Test with different lighting conditions
2. Add more diverse training images
3. Fine-tune model parameters
4. Implement sound alerts
5. Add GUI interface

## Support

For issues or questions, check:
- README.md for detailed documentation
- Code comments for implementation details
- Requirements.txt for dependency versions
