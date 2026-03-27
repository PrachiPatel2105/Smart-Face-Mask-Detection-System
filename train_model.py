import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

def load_dataset(dataset_path='dataset'):
    """Load images from dataset folder"""
    data = []
    labels = []
    
    categories = ['with_mask', 'without_mask']
    
    for category_idx, category in enumerate(categories):
        path = os.path.join(dataset_path, category)
        if not os.path.exists(path):
            print(f"Warning: {path} not found. Creating directory...")
            os.makedirs(path, exist_ok=True)
            continue
        
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path)
                img = cv2.resize(img, (128, 128))
                img = img / 255.0  # Normalize
                
                data.append(img)
                labels.append(category_idx)
            except Exception as e:
                print(f"Error loading {img_name}: {e}")
    
    return np.array(data), np.array(labels)

def create_model(input_shape=(128, 128, 3)):
    """Create CNN model for mask detection"""
    model = keras.Sequential([
        # First Conv Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Conv Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Conv Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense Layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """Train the mask detection model"""
    print("Loading dataset...")
    X, y = load_dataset()
    
    if len(X) == 0:
        print("No data found! Please add images to dataset/with_mask and dataset/without_mask")
        return
    
    print(f"Loaded {len(X)} images")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("Creating model...")
    model = create_model()
    model.summary()
    
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # Evaluate model
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    
    # Save model
    os.makedirs('model', exist_ok=True)
    model.save('model/mask_detector.h5')
    print("Model saved to model/mask_detector.h5")
    
    # Plot training history
    plot_training_history(history)
    
    return model, history

def plot_training_history(history):
    """Plot training and validation accuracy/loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('model/training_history.png')
    print("Training history saved to model/training_history.png")
    plt.close()

if __name__ == '__main__':
    train_model()
