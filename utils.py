import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

class FaceDetector:
    """Face detection using Haar Cascade"""
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_faces(self, frame):
        """Detect faces in frame and return coordinates"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return faces

class MaskLogger:
    """Log mask detection events to CSV"""
    
    def __init__(self, log_file='attendance_log.csv'):
        self.log_file = log_file
        self.recent_logs = {}
        self.cooldown = 5  # seconds between duplicate logs
        
        # Create log file if it doesn't exist
        if not os.path.exists(self.log_file):
            df = pd.DataFrame(columns=['PersonID', 'Date', 'Time', 'MaskStatus'])
            df.to_csv(self.log_file, index=False)
    
    def log_detection(self, person_id, mask_status):
        """Log detection with duplicate prevention"""
        current_time = datetime.now()
        key = f"{person_id}_{mask_status}"
        
        # Check if this detection was recently logged
        if key in self.recent_logs:
            time_diff = (current_time - self.recent_logs[key]).total_seconds()
            if time_diff < self.cooldown:
                return False
        
        # Log the detection
        self.recent_logs[key] = current_time
        log_entry = {
            'PersonID': person_id,
            'Date': current_time.strftime('%Y-%m-%d'),
            'Time': current_time.strftime('%H:%M:%S'),
            'MaskStatus': mask_status
        }
        
        df = pd.DataFrame([log_entry])
        df.to_csv(self.log_file, mode='a', header=False, index=False)
        return True
    
    def generate_summary(self):
        """Generate summary report from logs"""
        if not os.path.exists(self.log_file):
            return None
        
        df = pd.read_csv(self.log_file)
        if df.empty:
            return None
        
        summary = {
            'total_detections': len(df),
            'masked': len(df[df['MaskStatus'] == 'Mask']),
            'unmasked': len(df[df['MaskStatus'] == 'No Mask']),
            'unique_people': df['PersonID'].nunique()
        }
        return summary

def draw_label(frame, text, x, y, w, h, color):
    """Draw bounding box and label on frame"""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    
    # Draw label background
    label_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - 30), (x + label_size[0], y), color, -1)
    
    # Draw label text
    cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, (255, 255, 255), 2)

def show_alert(frame, message):
    """Display alert message on frame"""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (10, 10), (w - 10, 60), (0, 0, 255), -1)
    cv2.putText(frame, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (255, 255, 255), 2)
