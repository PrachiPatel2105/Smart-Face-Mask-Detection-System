"""
Create Dataset from Webcam

This script helps you create a custom dataset using your webcam.
Useful if you don't have a pre-existing dataset.
"""

import cv2
import os
from datetime import datetime

def create_dataset_from_webcam():
    """Capture images from webcam to build dataset"""
    
    print("Dataset Creation Tool")
    print("="*60)
    print("Instructions:")
    print("1. Press 'w' to capture WITH mask")
    print("2. Press 'n' to capture WITHOUT mask")
    print("3. Press 'q' to quit")
    print("="*60)
    
    # Create directories
    os.makedirs('dataset/with_mask', exist_ok=True)
    os.makedirs('dataset/without_mask', exist_ok=True)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    with_mask_count = len(os.listdir('dataset/with_mask'))
    without_mask_count = len(os.listdir('dataset/without_mask'))
    
    print(f"\nCurrent dataset size:")
    print(f"  With mask: {with_mask_count} images")
    print(f"  Without mask: {without_mask_count} images")
    print("\nStarting capture...\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Display instructions on frame
        cv2.putText(frame, "W: With Mask | N: Without Mask | Q: Quit", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"With Mask: {with_mask_count} | Without: {without_mask_count}", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        cv2.imshow('Dataset Creation - Position your face', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('w'):
            # Save with mask
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = f'dataset/with_mask/mask_{timestamp}.jpg'
            cv2.imwrite(filename, frame)
            with_mask_count += 1
            print(f"Saved: {filename}")
            
        elif key == ord('n'):
            # Save without mask
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = f'dataset/without_mask/nomask_{timestamp}.jpg'
            cv2.imwrite(filename, frame)
            without_mask_count += 1
            print(f"Saved: {filename}")
            
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("Dataset creation completed!")
    print(f"Total images captured:")
    print(f"  With mask: {with_mask_count}")
    print(f"  Without mask: {without_mask_count}")
    print("\nYou can now run: python train_model.py")
    print("="*60)

if __name__ == '__main__':
    create_dataset_from_webcam()
