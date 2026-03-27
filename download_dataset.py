"""
Dataset Download Helper Script

This script helps you download a sample face mask dataset.
You can also manually add your own images to dataset/with_mask and dataset/without_mask
"""

import os
import urllib.request
import zipfile

def download_sample_dataset():
    """
    Instructions to get a dataset:
    
    Option 1: Kaggle Dataset (Recommended)
    1. Go to: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
    2. Download the dataset
    3. Extract to the dataset/ folder
    4. Organize images into with_mask/ and without_mask/ folders
    
    Option 2: Manual Collection
    1. Collect images of people with masks -> dataset/with_mask/
    2. Collect images of people without masks -> dataset/without_mask/
    3. Aim for at least 100-200 images per category
    
    Option 3: Use Webcam to Create Dataset
    Run the create_dataset_from_webcam.py script (see below)
    """
    
    print("Dataset Download Instructions:")
    print("="*60)
    print("\nOption 1: Download from Kaggle")
    print("  URL: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset")
    print("  - Download and extract to dataset/ folder")
    print("\nOption 2: GitHub Dataset")
    print("  URL: https://github.com/chandrikadeb7/Face-Mask-Detection")
    print("  - Clone and copy images to dataset/ folder")
    print("\nOption 3: Manual Collection")
    print("  - Add your own images to:")
    print("    * dataset/with_mask/")
    print("    * dataset/without_mask/")
    print("\nOption 4: Create from Webcam")
    print("  - Run: python create_dataset_from_webcam.py")
    print("="*60)

if __name__ == '__main__':
    download_sample_dataset()
