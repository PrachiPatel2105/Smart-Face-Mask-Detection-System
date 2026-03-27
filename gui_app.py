"""
GUI Application for Face Mask Detection
Bonus feature using Tkinter
"""

import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import threading
from tensorflow import keras
import numpy as np
import os
from utils import FaceDetector, MaskLogger

class MaskDetectionGUI:
    """GUI application for mask detection"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Face Mask Detection System")
        self.root.geometry("1000x700")
        
        # Load model
        model_path = 'model/mask_detector.h5'
        if not os.path.exists(model_path):
            messagebox.showerror("Error", "Model not found! Please train the model first.")
            self.root.destroy()
            return
        
        self.model = keras.models.load_model(model_path)
        self.face_detector = FaceDetector()
        self.logger = MaskLogger()
        
        # Configuration
        self.img_size = (128, 128)
        self.labels = ['Mask', 'No Mask']
        self.running = False
        self.cap = None
        
        # Statistics
        self.stats = {'masked': 0, 'unmasked': 0, 'total': 0}
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=60)
        title_frame.pack(fill=tk.X)
        
        title_label = tk.Label(
            title_frame, 
            text="Smart Face Mask Detection System",
            font=('Arial', 20, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=15)
        
        # Main content frame
        content_frame = tk.Frame(self.root)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Video feed
        left_frame = tk.Frame(content_frame, relief=tk.RIDGE, borderwidth=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        self.video_label = tk.Label(left_frame, bg='black')
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Right panel - Controls and stats
        right_frame = tk.Frame(content_frame, width=250)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        
        # Control buttons
        control_frame = tk.LabelFrame(right_frame, text="Controls", font=('Arial', 12, 'bold'))
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.start_btn = tk.Button(
            control_frame,
            text="Start Detection",
            command=self.start_detection,
            bg='#27ae60',
            fg='white',
            font=('Arial', 12, 'bold'),
            height=2
        )
        self.start_btn.pack(fill=tk.X, padx=10, pady=5)
        
        self.stop_btn = tk.Button(
            control_frame,
            text="Stop Detection",
            command=self.stop_detection,
            bg='#e74c3c',
            fg='white',
            font=('Arial', 12, 'bold'),
            height=2,
            state=tk.DISABLED
        )
        self.stop_btn.pack(fill=tk.X, padx=10, pady=5)
        
        # Statistics
        stats_frame = tk.LabelFrame(right_frame, text="Statistics", font=('Arial', 12, 'bold'))
        stats_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.total_label = tk.Label(stats_frame, text="Total Detections: 0", font=('Arial', 11))
        self.total_label.pack(anchor=tk.W, padx=10, pady=5)
        
        self.masked_label = tk.Label(stats_frame, text="With Mask: 0", font=('Arial', 11), fg='green')
        self.masked_label.pack(anchor=tk.W, padx=10, pady=5)
        
        self.unmasked_label = tk.Label(stats_frame, text="Without Mask: 0", font=('Arial', 11), fg='red')
        self.unmasked_label.pack(anchor=tk.W, padx=10, pady=5)
        
        self.compliance_label = tk.Label(stats_frame, text="Compliance: 0%", font=('Arial', 11, 'bold'))
        self.compliance_label.pack(anchor=tk.W, padx=10, pady=5)
        
        # Status
        status_frame = tk.LabelFrame(right_frame, text="Status", font=('Arial', 12, 'bold'))
        status_frame.pack(fill=tk.X)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready",
            font=('Arial', 11),
            bg='#95a5a6',
            fg='white',
            height=2
        )
        self.status_label.pack(fill=tk.X, padx=10, pady=10)
        
        # Bottom buttons
        bottom_frame = tk.Frame(right_frame)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)
        
        tk.Button(
            bottom_frame,
            text="View Summary",
            command=self.show_summary,
            font=('Arial', 10)
        ).pack(fill=tk.X, padx=10, pady=2)
        
        tk.Button(
            bottom_frame,
            text="Exit",
            command=self.on_closing,
            font=('Arial', 10)
        ).pack(fill=tk.X, padx=10, pady=2)
    
    def start_detection(self):
        """Start the detection process"""
        self.running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_label.config(text="Running", bg='#27ae60')
        
        self.cap = cv2.VideoCapture(0)
        threading.Thread(target=self.detection_loop, daemon=True).start()
    
    def stop_detection(self):
        """Stop the detection process"""
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_label.config(text="Stopped", bg='#e74c3c')
        
        if self.cap:
            self.cap.release()
    
    def detection_loop(self):
        """Main detection loop"""
        person_counter = 0
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            for (x, y, w, h) in faces:
                # Extract and preprocess face
                face_img = frame[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, self.img_size)
                face_img = face_img / 255.0
                face_img = np.expand_dims(face_img, axis=0)
                
                # Predict
                prediction = self.model.predict(face_img, verbose=0)
                class_idx = np.argmax(prediction[0])
                confidence = prediction[0][class_idx] * 100
                
                label = self.labels[class_idx]
                color = (0, 255, 0) if label == 'Mask' else (0, 0, 255)
                
                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                text = f"{label}: {confidence:.1f}%"
                cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, color, 2)
                
                # Update stats
                person_counter += 1
                person_id = f"Person_{person_counter}"
                
                if self.logger.log_detection(person_id, label):
                    self.stats['total'] += 1
                    if label == 'Mask':
                        self.stats['masked'] += 1
                    else:
                        self.stats['unmasked'] += 1
                    
                    self.update_stats()
            
            # Convert frame for display
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            img = ImageTk.PhotoImage(image=img)
            
            self.video_label.config(image=img)
            self.video_label.image = img
    
    def update_stats(self):
        """Update statistics display"""
        self.total_label.config(text=f"Total Detections: {self.stats['total']}")
        self.masked_label.config(text=f"With Mask: {self.stats['masked']}")
        self.unmasked_label.config(text=f"Without Mask: {self.stats['unmasked']}")
        
        if self.stats['total'] > 0:
            compliance = (self.stats['masked'] / self.stats['total']) * 100
            self.compliance_label.config(text=f"Compliance: {compliance:.1f}%")
    
    def show_summary(self):
        """Show summary report"""
        summary = self.logger.generate_summary()
        
        if summary is None:
            messagebox.showinfo("Summary", "No detections logged yet")
            return
        
        message = f"""
Detection Summary Report

Total Detections: {summary['total_detections']}
Unique People: {summary['unique_people']}
With Mask: {summary['masked']}
Without Mask: {summary['unmasked']}

Mask Compliance: {(summary['masked']/summary['total_detections']*100):.1f}%
        """
        
        messagebox.showinfo("Summary Report", message)
    
    def on_closing(self):
        """Handle window closing"""
        if self.running:
            self.stop_detection()
        self.root.destroy()

def main():
    """Main entry point"""
    root = tk.Tk()
    app = MaskDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == '__main__':
    main()
