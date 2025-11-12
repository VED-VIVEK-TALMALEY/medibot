#!/usr/bin/env python3
"""
Training script for the Medical Prescription Detection System
This script trains the model on the dataset of prescription images.
"""

import os
import sys
import json
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from datetime import datetime
import logging
import random
from typing import Dict, List, Tuple, Optional
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PrescriptionDataset:
    """Dataset handler for prescription images"""
    
    def __init__(self, data_dir: str, target_size: Tuple[int, int] = (224, 224)):
        self.data_dir = data_dir
        self.target_size = target_size
        self.images = []
        self.labels = []
        self.label_encoder = LabelEncoder()
        
    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess the dataset"""
        logger.info(f"Loading dataset from {self.data_dir}")
        
        # Get all image files
        image_files = [f for f in os.listdir(self.data_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        logger.info(f"Found {len(image_files)} images")
        
        # For this dataset, we'll use a heuristic approach to label images
        # In a real scenario, you would have ground truth labels
        labels = []
        processed_images = []
        
        for i, filename in enumerate(image_files):
            try:
                image_path = os.path.join(self.data_dir, filename)
                
                # Load and preprocess image
                image = self.preprocess_image(image_path)
                if image is not None:
                    processed_images.append(image)
                    
                    # Determine label based on image characteristics
                    label = self.classify_image_type(image_path)
                    labels.append(label)
                    
                    if (i + 1) % 20 == 0:
                        logger.info(f"Processed {i + 1}/{len(image_files)} images")
                        
            except Exception as e:
                logger.warning(f"Error processing {filename}: {e}")
                continue
        
        self.images = np.array(processed_images)
        self.labels = np.array(labels)
        
        # Encode labels
        self.labels_encoded = self.label_encoder.fit_transform(self.labels)
        
        logger.info(f"Dataset loaded: {len(self.images)} images")
        logger.info(f"Label distribution: {dict(zip(*np.unique(self.labels, return_counts=True)))}")
        
        return self.images, self.labels_encoded
    
    def preprocess_image(self, image_path: str) -> Optional[np.ndarray]:
        """Preprocess a single image"""
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            resized_image = cv2.resize(image_rgb, self.target_size)
            
            # Normalize pixel values
            normalized_image = resized_image.astype(np.float32) / 255.0
            
            return normalized_image
            
        except Exception as e:
            logger.error(f"Error preprocessing {image_path}: {e}")
            return None
    
    def classify_image_type(self, image_path: str) -> str:
        """
        Classify image as handwritten or typed based on image characteristics.
        This is a heuristic approach - in a real scenario, you'd have ground truth labels.
        """
        try:
            # Load image for analysis
            image = cv2.imread(image_path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Analyze image characteristics
            features = self.analyze_image_features(gray)
            
            # Simple heuristic classification
            # Higher edge density and stroke variance suggest handwritten
            if features['edge_density'] > 0.1 and features['stroke_variance'] > 0.05:
                return 'handwritten'
            else:
                return 'typed'
                
        except Exception as e:
            logger.warning(f"Error classifying {image_path}: {e}")
            return 'typed'  # Default to typed
    
    def analyze_image_features(self, gray_image: np.ndarray) -> Dict[str, float]:
        """Analyze image features for classification"""
        features = {}
        
        # Edge detection
        edges = cv2.Canny(gray_image, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Stroke width analysis
        distance_transform = cv2.distanceTransform(255 - gray_image, cv2.DIST_L2, 5)
        features['stroke_variance'] = np.var(distance_transform)
        
        # Contour analysis
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        features['contour_count'] = len(contours)
        
        return features
    
    def augment_data(self, images: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation to increase dataset size"""
        logger.info("Applying data augmentation...")
        
        augmented_images = []
        augmented_labels = []
        
        for i, (image, label) in enumerate(zip(images, labels)):
            # Original image
            augmented_images.append(image)
            augmented_labels.append(label)
            
            # Apply augmentations only to a subset to avoid memory issues
            if i % 2 == 0:  # Apply augmentation to every other image
                # Rotation
                rotated = self.rotate_image(image, angle=random.uniform(-5, 5))
                augmented_images.append(rotated)
                augmented_labels.append(label)
                
                # Brightness adjustment
                brightened = self.adjust_brightness(image, factor=random.uniform(0.9, 1.1))
                augmented_images.append(brightened)
                augmented_labels.append(label)
        
        # Convert to numpy arrays with proper shape handling
        try:
            augmented_images = np.array(augmented_images)
            augmented_labels = np.array(augmented_labels)
        except ValueError as e:
            logger.warning(f"Shape mismatch in augmentation: {e}")
            # Fallback: return original data
            return images, labels
        
        return augmented_images, augmented_labels
    
    def rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by given angle"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, matrix, (w, h))
        return rotated
    
    def adjust_brightness(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust image brightness"""
        adjusted = np.clip(image * factor, 0, 1)
        return adjusted
    
    def zoom_image(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Apply zoom to image"""
        h, w = image.shape[:2]
        new_h, new_w = int(h * factor), int(w * factor)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h))
        
        # Crop or pad to original size
        if factor > 1:
            # Crop from center
            start_h = max(0, (new_h - h) // 2)
            start_w = max(0, (new_w - w) // 2)
            end_h = min(new_h, start_h + h)
            end_w = min(new_w, start_w + w)
            cropped = resized[start_h:end_h, start_w:end_w]
            
            # Ensure correct shape
            if cropped.shape[:2] != (h, w):
                cropped = cv2.resize(cropped, (w, h))
            return cropped
        else:
            # Pad to original size
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = np.pad(resized, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='constant', constant_values=0)
            
            # Ensure correct shape
            if padded.shape[:2] != (h, w):
                padded = cv2.resize(padded, (w, h))
            return padded

class PrescriptionModelTrainer:
    """Trainer class for the prescription detection model"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 3), num_classes: int = 2):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build the CNN model for prescription classification"""
        logger.info("Building model architecture...")
        
        # Input layer
        inputs = keras.Input(shape=self.input_shape, name='image')
        
        # Data augmentation layer
        x = layers.RandomRotation(0.1)(inputs)
        x = layers.RandomZoom(0.1)(x)
        x = layers.RandomBrightness(0.1)(x)
        
        # Convolutional layers
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax', name='classification')(x)
        
        self.model = keras.Model(inputs, outputs)
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Model built successfully")
        self.model.summary()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 50, batch_size: int = 32):
        """Train the model"""
        logger.info(f"Starting training for {epochs} epochs...")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_prescription_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed")
        return self.history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate the model"""
        logger.info("Evaluating model...")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        
        accuracy = accuracy_score(y_test, y_pred_classes)
        
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        logger.info("Classification Report:")
        logger.info(classification_report(y_test, y_pred_classes))
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred_classes,
            'probabilities': y_pred
        }
    
    def plot_training_history(self, save_path: str = 'training_history.png'):
        """Plot training history"""
        if self.history is None:
            logger.warning("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Training history plot saved to {save_path}")
    
    def save_model(self, model_path: str = 'trained_prescription_model.keras'):
        """Save the trained model"""
        if self.model is None:
            logger.error("No model to save")
            return
        
        self.model.save(model_path)
        logger.info(f"Model saved to {model_path}")

def main():
    """Main training function"""
    logger.info("Starting Prescription Detection Model Training")
    logger.info("=" * 60)
    
    # Configuration
    DATA_DIR = 'data'
    MODEL_SAVE_PATH = 'trained_prescription_model.keras'
    EPOCHS = 50
    BATCH_SIZE = 16
    TEST_SIZE = 0.2
    VAL_SIZE = 0.2
    
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        logger.error(f"Data directory '{DATA_DIR}' not found!")
        return False
    
    try:
        # Load dataset
        logger.info("Loading dataset...")
        dataset = PrescriptionDataset(DATA_DIR)
        images, labels = dataset.load_dataset()
        
        if len(images) == 0:
            logger.error("No images found in dataset!")
            return False
        
        # Apply data augmentation
        logger.info("Applying data augmentation...")
        images_aug, labels_aug = dataset.augment_data(images, labels)
        
        # Split dataset
        logger.info("Splitting dataset...")
        X_temp, X_test, y_temp, y_test = train_test_split(
            images_aug, labels_aug, test_size=TEST_SIZE, random_state=42, stratify=labels_aug
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=VAL_SIZE, random_state=42, stratify=y_temp
        )
        
        logger.info(f"Dataset split:")
        logger.info(f"  Training: {len(X_train)} images")
        logger.info(f"  Validation: {len(X_val)} images")
        logger.info(f"  Test: {len(X_test)} images")
        
        # Build and train model
        trainer = PrescriptionModelTrainer()
        trainer.build_model()
        
        # Train model
        history = trainer.train(X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)
        
        # Evaluate model
        results = trainer.evaluate(X_test, y_test)
        
        # Plot training history
        trainer.plot_training_history()
        
        # Save model
        trainer.save_model(MODEL_SAVE_PATH)
        
        # Save training metadata
        metadata = {
            'model_path': MODEL_SAVE_PATH,
            'training_date': datetime.now().isoformat(),
            'dataset_size': len(images),
            'augmented_size': len(images_aug),
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'test_accuracy': results['accuracy'],
            'label_encoder_classes': dataset.label_encoder.classes_.tolist()
        }
        
        with open('training_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {MODEL_SAVE_PATH}")
        logger.info(f"Test accuracy: {results['accuracy']:.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n" + "=" * 60)
            print("🎉 Training completed successfully!")
            print("=" * 60)
            print("Next steps:")
            print("1. The trained model is saved as 'trained_prescription_model.h5'")
            print("2. Training metadata is saved as 'training_metadata.json'")
            print("3. You can now use the trained model in your application")
            print("4. Run the Flask app to test the trained model")
        else:
            print("\n❌ Training failed!")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
