"""
Task 10: Bounding Box Regression and Object Classification with VGG16
Date: Friday 17-Oct-2025
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2
import os

# Setup logging
logging.basicConfig(
    filename='10_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def create_synthetic_dataset(num_samples=500):
    """Create synthetic dataset for demonstration"""
    try:
        logger.info("Creating synthetic dataset for object detection...")
        
        images = []
        bboxes = []
        labels = []
        
        # 3 classes: circle, square, triangle
        class_names = ['circle', 'square', 'triangle']
        
        for i in range(num_samples):
            # Create blank image
            img = np.ones((128, 128, 3), dtype=np.uint8) * 255
            
            # Random class
            class_id = np.random.randint(0, 3)
            
            # Random position and size
            size = np.random.randint(20, 50)
            x = np.random.randint(size, 128 - size)
            y = np.random.randint(size, 128 - size)
            
            # Draw shape
            if class_id == 0:  # Circle
                cv2.circle(img, (x, y), size, (100, 150, 200), -1)
                bbox = [x - size, y - size, x + size, y + size]
            elif class_id == 1:  # Square
                cv2.rectangle(img, (x - size, y - size), (x + size, y + size), 
                            (200, 100, 150), -1)
                bbox = [x - size, y - size, x + size, y + size]
            else:  # Triangle
                pts = np.array([[x, y - size], [x - size, y + size], [x + size, y + size]], 
                              np.int32)
                cv2.fillPoly(img, [pts], (150, 200, 100))
                bbox = [x - size, y - size, x + size, y + size]
            
            # Normalize bbox coordinates to [0, 1]
            bbox = [bbox[0]/128, bbox[1]/128, bbox[2]/128, bbox[3]/128]
            
            images.append(img)
            bboxes.append(bbox)
            labels.append(class_id)
        
        images = np.array(images, dtype=np.float32) / 255.0
        bboxes = np.array(bboxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int32)
        
        logger.info(f"Created {num_samples} samples")
        logger.info(f"Images shape: {images.shape}")
        logger.info(f"Bboxes shape: {bboxes.shape}")
        logger.info(f"Labels shape: {labels.shape}")
        logger.info(f"Class distribution: {np.bincount(labels)}")
        
        return images, bboxes, labels, class_names
    
    except Exception as e:
        logger.error(f"Dataset creation failed: {str(e)}")
        raise

def create_detection_model(num_classes=3):
    """Create model for bbox regression and classification"""
    try:
        logger.info("Creating detection model with VGG16 backbone...")
        
        # Load VGG16 as backbone
        vgg_base = VGG16(weights='imagenet', include_top=False, 
                        input_shape=(128, 128, 3))
        
        # Freeze VGG16 layers
        for layer in vgg_base.layers:
            layer.trainable = False
        
        # Input
        inputs = keras.Input(shape=(128, 128, 3))
        
        # VGG16 features
        x = vgg_base(inputs)
        x = layers.Flatten()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Bounding box regression head (4 coordinates: x1, y1, x2, y2)
        bbox_output = layers.Dense(128, activation='relu', name='bbox_head')(x)
        bbox_output = layers.Dense(4, activation='sigmoid', name='bbox')(bbox_output)
        
        # Classification head
        class_output = layers.Dense(128, activation='relu', name='class_head')(x)
        class_output = layers.Dense(num_classes, activation='softmax', name='class')(class_output)
        
        # Create model
        model = keras.Model(inputs=inputs, outputs=[bbox_output, class_output])
        
        logger.info("Model created successfully")
        model.summary(print_fn=lambda x: logger.info(x))
        
        return model
    
    except Exception as e:
        logger.error(f"Model creation failed: {str(e)}")
        raise

def train_detection_model(model, X_train, y_bbox_train, y_class_train,
                         X_val, y_bbox_val, y_class_val):
    """Train the detection model"""
    try:
        logger.info("Training detection model...")
        
        # Compile model with multiple losses
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'bbox': 'mse',  # Mean Squared Error for bbox regression
                'class': 'sparse_categorical_crossentropy'  # Classification loss
            },
            loss_weights={
                'bbox': 1.0,
                'class': 1.0
            },
            metrics={
                'bbox': 'mae',  # Mean Absolute Error
                'class': 'accuracy'
            }
        )
        
        # Train
        history = model.fit(
            X_train,
            {'bbox': y_bbox_train, 'class': y_class_train},
            validation_data=(X_val, {'bbox': y_bbox_val, 'class': y_class_val}),
            epochs=20,
            batch_size=32,
            verbose=0
        )
        
        logger.info("Training completed")
        
        return history
    
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

def visualize_predictions(model, images, true_bboxes, true_labels, 
                         class_names, num_samples=9):
    """Visualize model predictions"""
    try:
        logger.info("Visualizing predictions...")
        
        # Get predictions
        pred_bboxes, pred_classes = model.predict(images[:num_samples], verbose=0)
        pred_labels = np.argmax(pred_classes, axis=1)
        
        # Create visualization
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.ravel()
        
        for i in range(min(num_samples, len(images))):
            ax = axes[i]
            
            # Get image
            img = (images[i] * 255).astype(np.uint8).copy()
            
            # Denormalize bboxes
            true_bbox = (true_bboxes[i] * 128).astype(int)
            pred_bbox = (pred_bboxes[i] * 128).astype(int)
            
            # Draw ground truth (green)
            cv2.rectangle(img, (true_bbox[0], true_bbox[1]), 
                         (true_bbox[2], true_bbox[3]), (0, 255, 0), 2)
            
            # Draw prediction (red)
            cv2.rectangle(img, (pred_bbox[0], pred_bbox[1]), 
                         (pred_bbox[2], pred_bbox[3]), (255, 0, 0), 2)
            
            ax.imshow(img)
            ax.set_title(f'True: {class_names[true_labels[i]]}\n'
                        f'Pred: {class_names[pred_labels[i]]}',
                        fontsize=10)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('bbox_predictions.png', dpi=150)
        plt.close()
        
        logger.info("Predictions visualized")
        
        # Calculate IoU (Intersection over Union)
        ious = []
        for i in range(len(pred_bboxes)):
            iou = calculate_iou(true_bboxes[i], pred_bboxes[i])
            ious.append(iou)
        
        mean_iou = np.mean(ious)
        logger.info(f"Mean IoU: {mean_iou:.4f}")
        
        return mean_iou
    
    except Exception as e:
        logger.error(f"Visualization failed: {str(e)}")
        raise

def calculate_iou(bbox1, bbox2):
    """Calculate Intersection over Union"""
    # bbox format: [x1, y1, x2, y2] normalized to [0, 1]
    
    # Calculate intersection
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Calculate union
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - intersection
    
    # IoU
    iou = intersection / (union + 1e-6)
    
    return iou

def plot_training_history(history):
    """Plot training history"""
    try:
        logger.info("Plotting training history...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Bbox loss
        axes[0, 0].plot(history.history['bbox_loss'], label='Train')
        axes[0, 0].plot(history.history['val_bbox_loss'], label='Val')
        axes[0, 0].set_title('Bounding Box Loss (MSE)')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Classification loss
        axes[0, 1].plot(history.history['class_loss'], label='Train')
        axes[0, 1].plot(history.history['val_class_loss'], label='Val')
        axes[0, 1].set_title('Classification Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Bbox MAE
        axes[1, 0].plot(history.history['bbox_mae'], label='Train')
        axes[1, 0].plot(history.history['val_bbox_mae'], label='Val')
        axes[1, 0].set_title('Bounding Box MAE')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Classification accuracy
        axes[1, 1].plot(history.history['class_accuracy'], label='Train')
        axes[1, 1].plot(history.history['val_class_accuracy'], label='Val')
        axes[1, 1].set_title('Classification Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        plt.close()
        
        logger.info("Training history plotted")
    
    except Exception as e:
        logger.error(f"Plotting failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting Bounding Box Regression and Classification Task")
    logger.info("=" * 60)
    
    try:
        # Create dataset
        images, bboxes, labels, class_names = create_synthetic_dataset(num_samples=500)
        
        # Split dataset
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_bbox_train, y_bbox_test, y_class_train, y_class_test = \
            train_test_split(images, bboxes, labels, test_size=0.2, random_state=42)
        
        X_train, X_val, y_bbox_train, y_bbox_val, y_class_train, y_class_val = \
            train_test_split(X_train, y_bbox_train, y_class_train, 
                           test_size=0.2, random_state=42)
        
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        logger.info(f"Test samples: {len(X_test)}")
        
        # Create model
        model = create_detection_model(num_classes=3)
        
        # Train model
        history = train_detection_model(model, X_train, y_bbox_train, y_class_train,
                                       X_val, y_bbox_val, y_class_val)
        
        # Plot training history
        plot_training_history(history)
        
        # Evaluate on test set
        logger.info("\nEvaluating on test set...")
        test_results = model.evaluate(
            X_test,
            {'bbox': y_bbox_test, 'class': y_class_test},
            verbose=0
        )
        
        logger.info(f"Test results: {dict(zip(model.metrics_names, test_results))}")
        
        # Visualize predictions
        mean_iou = visualize_predictions(model, X_test, y_bbox_test, y_class_test, 
                                        class_names, num_samples=9)
        
        # Save model
        model.save('bbox_classification_model.h5')
        logger.info("Model saved")
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 10_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 10_logs.txt for details.")

if __name__ == "__main__":
    main()
