import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("TensorFlow version:", tf.__version__)
print("Using CPU for training (stable and reliable)")

class FormalClothingDetector:
    """Simple CNN for formal clothing detection"""
    
    def __init__(self, img_size=(128, 128)):
        self.img_size = img_size
        self.model = None
        
    def build_simple_model(self):
        """Build a simple CNN that works reliably"""
        model = models.Sequential([
            layers.Input(shape=(*self.img_size, 3)),
            
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Classifier
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("✓ Model built successfully")
        return model
    
    def train(self, train_dir, epochs=30, batch_size=32):
        """Train the model"""
        if self.model is None:
            self.build_simple_model()
        
        # Data generators
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            validation_split=0.2
        )
        
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.img_size,
            batch_size=batch_size,
            class_mode='binary',
            classes=['informal', 'formal'],
            subset='training',
            shuffle=True
        )
        
        val_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.img_size,
            batch_size=batch_size,
            class_mode='binary',
            classes=['informal', 'formal'],
            subset='validation',
            shuffle=False
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print("\n🚀 Starting training...")
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {val_generator.samples}\n")
        
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def preprocess_image(self, img_path):
        """Preprocess single image"""
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Cannot read image: {img_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0
        return img
    
    def predict(self, img_path):
        """Predict clothing type"""
        if self.model is None:
            raise ValueError("Model not loaded")
        
        img = self.preprocess_image(img_path)
        img_batch = np.expand_dims(img, axis=0)
        
        pred = self.model.predict(img_batch, verbose=0)[0][0]
        
        is_formal = pred >= 0.5
        label = 'formal' if is_formal else 'informal'
        confidence = pred if is_formal else (1 - pred)
        
        return {
            'label': label,
            'confidence': float(confidence),
            'score': float(pred)
        }
    
    def predict_from_frame(self, frame):
        """Predict clothing type from a video frame (numpy array)"""
        if self.model is None:
            raise ValueError("Model not loaded")

        # Preprocess the frame
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img, axis=0)

        pred = self.model.predict(img_batch, verbose=0)[0][0]

        is_formal = pred >= 0.5
        label = 'formal' if is_formal else 'informal'
        confidence = pred if is_formal else (1 - pred)

        return {'label': label, 'confidence': float(confidence), 'score': float(pred)}


    def predict_and_show(self, img_path):
        """Predict and display result"""
        result = self.predict(img_path)
        
        img = cv2.imread(img_path)
        img = cv2.resize(img, (600, 800))
        
        label = result['label'].upper()
        conf = result['confidence']
        color = (0, 255, 0) if result['label'] == 'formal' else (0, 165, 255)
        
        cv2.putText(img, label, (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)
        cv2.putText(img, f"{conf:.1%}", (20, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        
        cv2.imshow('Prediction', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return result
    
    def save_model(self, filepath='formal_detector.h5'):
        """Save model"""
        if self.model:
            self.model.save(filepath)
            print(f"✓ Model saved: {filepath}")
    
    def load_model(self, filepath='formal_detector.h5'):
        """Load model"""
        self.model = keras.models.load_model(filepath)
        print(f"✓ Model loaded: {filepath}")


if __name__ == "__main__":
    print("=" * 60)
    print("   FORMAL CLOTHING DETECTOR - CPU VERSION")
    print("=" * 60)
    
    TRAIN_PATH = '/home/shashiks/Documents/RAIot/Formal_detecter/data/train'
    
    # Check if path exists
    if not os.path.exists(TRAIN_PATH):
        print(f" Error: Path not found: {TRAIN_PATH}")
        exit(1)
    
    # Check folders
    formal_path = os.path.join(TRAIN_PATH, 'formal')
    informal_path = os.path.join(TRAIN_PATH, 'informal')
    
    if not os.path.exists(formal_path):
        print(f" Error: 'formal' folder not found in {TRAIN_PATH}")
        exit(1)
    
    if not os.path.exists(informal_path):
        print(f" Error: 'informal' folder not found in {TRAIN_PATH}")
        exit(1)
    
    formal_count = len([f for f in os.listdir(formal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    informal_count = len([f for f in os.listdir(informal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"\nDataset:")
    print(f"   Formal images: {formal_count}")
    print(f"   Informal images: {informal_count}")
    print(f"   Total: {formal_count + informal_count}\n")
    
    if formal_count == 0 or informal_count == 0:
        print(" Error: Need images in both folders!")
        exit(1)
    
    # Initialize and train
    detector = FormalClothingDetector(img_size=(128, 128))
    detector.build_simple_model()
    
    print("\nModel Summary:")
    detector.model.summary()
    
    # Train
    history = detector.train(TRAIN_PATH, epochs=30, batch_size=32)
    
    # Save
    detector.save_model('formal_detector.h5')
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print("\nTo use your model:")
    print("   detector = FormalClothingDetector()")
    print("   detector.load_model('formal_detector.h5')")
    print("   result = detector.predict('image.jpg')")
    print("   print(result)")