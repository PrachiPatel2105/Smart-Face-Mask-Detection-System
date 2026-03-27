import cv2
import numpy as np
from tensorflow import keras
import os
from utils import FaceDetector, MaskLogger, draw_label, show_alert

class MaskDetectionSystem:
    """Real-time face mask detection system"""
    
    def __init__(self, model_path='model/mask_detector.h5'):
        print("Initializing Face Mask Detection System...")
        
        # Load model
        if not os.path.exists(model_path):
            print(f"Error: Model not found at {model_path}")
            print("Please run train_model.py first to train the model")
            exit(1)
        
        self.model = keras.models.load_model(model_path)
        print("Model loaded successfully")
        
        # Initialize components
        self.face_detector = FaceDetector()
        self.logger = MaskLogger()
        
        # Configuration
        self.img_size = (128, 128)
        self.labels = ['Mask', 'No Mask']
        self.colors = [(0, 255, 0), (0, 0, 255)]  # Green for mask, Red for no mask
        
        # Person tracking
        self.person_counter = 0
        self.tracked_faces = {}
        
    def preprocess_face(self, face_img):
        """Preprocess face image for model prediction"""
        face_img = cv2.resize(face_img, self.img_size)
        face_img = face_img / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        return face_img
    
    def get_person_id(self, x, y, w, h):
        """Simple person tracking based on face position"""
        center = (x + w // 2, y + h // 2)
        
        # Check if this face matches any tracked face
        for person_id, (px, py) in self.tracked_faces.items():
            distance = np.sqrt((center[0] - px) ** 2 + (center[1] - py) ** 2)
            if distance < 100:  # Threshold for same person
                self.tracked_faces[person_id] = center
                return person_id
        
        # New person
        self.person_counter += 1
        person_id = f"Person_{self.person_counter}"
        self.tracked_faces[person_id] = center
        return person_id
    
    def run(self):
        """Run real-time detection"""
        print("Starting webcam...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("System running. Press 'q' to quit, 's' to show summary")
        
        alert_active = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            # Reset alert
            alert_active = False
            
            # Process each face
            for (x, y, w, h) in faces:
                # Extract and preprocess face
                face_img = frame[y:y+h, x:x+w]
                processed_face = self.preprocess_face(face_img)
                
                # Predict
                prediction = self.model.predict(processed_face, verbose=0)
                class_idx = np.argmax(prediction[0])
                confidence = prediction[0][class_idx] * 100
                
                label = self.labels[class_idx]
                color = self.colors[class_idx]
                
                # Get person ID
                person_id = self.get_person_id(x, y, w, h)
                
                # Log detection
                self.logger.log_detection(person_id, label)
                
                # Draw label
                text = f"{label}: {confidence:.1f}%"
                draw_label(frame, text, x, y, w, h, color)
                
                # Trigger alert if no mask
                if label == 'No Mask':
                    alert_active = True
            
            # Show alert if needed
            if alert_active:
                show_alert(frame, "ALERT: Mask Not Detected!")
            
            # Display frame
            cv2.imshow('Face Mask Detection System', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.show_summary()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final summary
        print("\nGenerating final summary...")
        self.show_summary()
    
    def show_summary(self):
        """Display summary report"""
        summary = self.logger.generate_summary()
        
        if summary is None:
            print("\nNo detections logged yet")
            return
        
        print("\n" + "="*50)
        print("DETECTION SUMMARY REPORT")
        print("="*50)
        print(f"Total Detections: {summary['total_detections']}")
        print(f"Unique People: {summary['unique_people']}")
        print(f"With Mask: {summary['masked']}")
        print(f"Without Mask: {summary['unmasked']}")
        
        if summary['total_detections'] > 0:
            mask_percentage = (summary['masked'] / summary['total_detections']) * 100
            print(f"Mask Compliance: {mask_percentage:.1f}%")
        
        print("="*50 + "\n")

def main():
    """Main entry point"""
    try:
        system = MaskDetectionSystem()
        system.run()
    except KeyboardInterrupt:
        print("\nSystem stopped by user")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
