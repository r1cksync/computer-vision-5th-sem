"""
Task 8: Visualizing Filters and Feature Maps in CNNs
Date: Friday 26-Sep-2025
"""

import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.applications import VGG16
import cv2

# Setup logging
logging.basicConfig(
    filename='8_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def create_simple_cnn():
    """Create a simple CNN for demonstration"""
    try:
        logger.info("Creating simple CNN model")
        
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1'),
            layers.MaxPooling2D((2, 2)),
            
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2'),
            layers.MaxPooling2D((2, 2)),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3'),
            layers.MaxPooling2D((2, 2)),
            
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        model.compile(optimizer='adam',
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        
        logger.info("Model created successfully")
        model.summary(print_fn=lambda x: logger.info(x))
        
        return model
    except Exception as e:
        logger.error(f"Model creation failed: {str(e)}")
        raise

def train_model(model):
    """Train the model on CIFAR-10"""
    try:
        logger.info("Loading CIFAR-10 dataset")
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        
        # Use smaller subset for faster training
        X_train_small = X_train[:1000].astype('float32') / 255.0
        y_train_small = y_train[:1000]
        X_test_small = X_test[:200].astype('float32') / 255.0
        y_test_small = y_test[:200]
        
        logger.info(f"Training samples: {len(X_train_small)}")
        logger.info("Training model...")
        
        history = model.fit(
            X_train_small, y_train_small,
            epochs=3,
            batch_size=32,
            validation_split=0.2,
            verbose=0
        )
        
        test_loss, test_acc = model.evaluate(X_test_small, y_test_small, verbose=0)
        logger.info(f"Test accuracy: {test_acc:.4f}")
        
        return model, X_test_small[0]  # Return model and a test image
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

def task1_visualize_filters(model):
    """1. Visualize convolutional filters"""
    try:
        logger.info("Task 1: Visualizing Convolutional Filters")
        
        # Build the model by doing a forward pass if not already built
        if not model.built:
            logger.info("Building model...")
            dummy_input = tf.zeros((1, 32, 32, 3))
            _ = model(dummy_input, training=False)
        
        # Get filters from first convolutional layer
        for layer in model.layers:
            if 'conv' in layer.name:
                filters, biases = layer.get_weights()
                logger.info(f"Layer: {layer.name}")
                logger.info(f"Filter shape: {filters.shape}")
                
                # Normalize filter values to 0-1
                f_min, f_max = filters.min(), filters.max()
                filters_normalized = (filters - f_min) / (f_max - f_min)
                
                # Plot filters
                n_filters = min(32, filters.shape[3])  # Plot first 32 filters
                fig, axes = plt.subplots(4, 8, figsize=(16, 8))
                fig.suptitle(f'Filters from {layer.name}')
                
                for i in range(n_filters):
                    ax = axes[i // 8, i % 8]
                    
                    # Get the filter
                    f = filters_normalized[:, :, :, i]
                    
                    # Handle different input channels
                    if f.shape[2] == 3:
                        # RGB filter
                        ax.imshow(f)
                    else:
                        # Grayscale or multi-channel - show first channel
                        ax.imshow(f[:, :, 0], cmap='gray')
                    
                    ax.axis('off')
                    ax.set_title(f'F{i}')
                
                plt.tight_layout()
                plt.savefig(f'filters_{layer.name}.png', dpi=100, bbox_inches='tight')
                plt.close('all')
                
                logger.info(f"Saved filters visualization for {layer.name}")
                
                # Only visualize first conv layer's filters in detail
                break
        
        logger.info("Task 1 completed successfully")
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_visualize_feature_maps(model, test_image):
    """2. Visualize feature maps (activations)"""
    try:
        logger.info("Task 2: Visualizing Feature Maps")
        
        # Prepare image
        img = np.expand_dims(test_image, axis=0)
        
        # Get layer outputs directly without creating a new model
        conv_pool_layers = [layer for layer in model.layers 
                           if 'conv' in layer.name or 'pool' in layer.name]
        
        # Get activations by running predictions on each layer
        activations = []
        x = img
        for layer in model.layers:
            x = layer(x, training=False)
            if layer in conv_pool_layers:
                activations.append(x.numpy())
        
        logger.info(f"Generated {len(activations)} activation maps")
        
        # Visualize activations for each layer
        for layer_idx, (layer_activation, layer) in enumerate(zip(activations, 
                                                                   [l for l in model.layers 
                                                                    if 'conv' in l.name or 'pool' in l.name])):
            
            logger.info(f"Layer: {layer.name}, Activation shape: {layer_activation.shape}")
            
            n_features = min(32, layer_activation.shape[-1])  # Show first 32 feature maps
            size = layer_activation.shape[1]
            
            # Create grid
            n_cols = 8
            n_rows = (n_features + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2 * n_rows))
            fig.suptitle(f'Feature Maps from {layer.name}')
            
            if n_rows == 1:
                axes = axes.reshape(1, -1)
            
            for i in range(n_features):
                row = i // n_cols
                col = i % n_cols
                ax = axes[row, col]
                
                ax.imshow(layer_activation[0, :, :, i], cmap='viridis')
                ax.axis('off')
                ax.set_title(f'FM{i}')
            
            # Hide unused subplots
            for i in range(n_features, n_rows * n_cols):
                row = i // n_cols
                col = i % n_cols
                axes[row, col].axis('off')
            
            plt.tight_layout()
            plt.savefig(f'feature_maps_{layer.name}.png', dpi=100, bbox_inches='tight')
            plt.close('all')
            
            logger.info(f"Saved feature maps for {layer.name}")
        
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def task3_visualize_with_pretrained_vgg():
    """3. Visualize filters and feature maps with pre-trained VGG16"""
    try:
        logger.info("Task 3: Visualizing with Pre-trained VGG16")
        
        # Load VGG16
        logger.info("Loading VGG16 model...")
        vgg_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        
        logger.info("VGG16 loaded successfully")
        
        # Load and preprocess image
        img = cv2.imread(IMAGE_PATH)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img_array = np.expand_dims(img, axis=0)
        img_array = img_array.astype('float32') / 255.0
        
        # Visualize first layer filters
        first_conv_layer = None
        for layer in vgg_model.layers:
            if isinstance(layer, layers.Conv2D):
                first_conv_layer = layer
                break
        
        if first_conv_layer:
            filters, biases = first_conv_layer.get_weights()
            logger.info(f"First conv layer: {first_conv_layer.name}")
            logger.info(f"Filter shape: {filters.shape}")
            
            # Normalize
            f_min, f_max = filters.min(), filters.max()
            filters_normalized = (filters - f_min) / (f_max - f_min)
            
            # Plot first 32 filters instead of 64 to reduce memory
            fig, axes = plt.subplots(4, 8, figsize=(12, 6))
            fig.suptitle(f'VGG16 Filters from {first_conv_layer.name}')
            
            for i in range(32):
                ax = axes[i // 8, i % 8]
                f = filters_normalized[:, :, :, i]
                ax.imshow(f)
                ax.axis('off')
                ax.set_title(f'F{i}', fontsize=6)
            
            plt.tight_layout()
            plt.savefig('vgg16_filters.png', dpi=100, bbox_inches='tight')
            plt.close('all')  # Close all figures
            logger.info("Saved VGG16 filters")
            
            logger.info("VGG16 filters visualized")
        
        # Visualize feature maps
        layer_names = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1']
        
        for layer_name in layer_names:
            layer = vgg_model.get_layer(layer_name)
            feature_map_model = models.Model(inputs=vgg_model.input, outputs=layer.output)
            feature_maps = feature_map_model.predict(img_array, verbose=0)
            
            logger.info(f"Feature maps from {layer_name}: {feature_maps.shape}")
            
            # Plot 12 feature maps (3x4 grid for smaller memory footprint)
            fig, axes = plt.subplots(3, 4, figsize=(10, 8))
            fig.suptitle(f'VGG16 Feature Maps from {layer_name}')
            
            for i in range(12):
                ax = axes[i // 4, i % 4]
                ax.imshow(feature_maps[0, :, :, i], cmap='viridis')
                ax.axis('off')
                ax.set_title(f'FM{i}', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'vgg16_feature_maps_{layer_name}.png', dpi=100, bbox_inches='tight')
            plt.close('all')
            
            logger.info(f"VGG16 feature maps from {layer_name} visualized")
        
        logger.info("Task 3 completed successfully")
    except Exception as e:
        logger.error(f"Task 3 failed: {str(e)}")
        raise

def task4_activation_heatmap():
    """4. Create activation heatmap (Grad-CAM style)"""
    try:
        logger.info("Task 4: Creating Activation Heatmap")
        
        # Load image
        img = cv2.imread(IMAGE_PATH)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img_array = np.expand_dims(img, axis=0).astype('float32') / 255.0
        
        # Load VGG16
        model = VGG16(weights='imagenet', include_top=True)
        
        # Get prediction
        preds = model.predict(img_array, verbose=0)
        top_pred_idx = np.argmax(preds[0])
        
        logger.info(f"Top prediction index: {top_pred_idx}")
        
        # Get last conv layer
        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, layers.Conv2D):
                last_conv_layer = layer
                break
        
        if last_conv_layer:
            logger.info(f"Last conv layer: {last_conv_layer.name}")
            
            # Create model that outputs last conv layer and predictions
            grad_model = models.Model(
                inputs=model.input,
                outputs=[last_conv_layer.output, model.output]
            )
            
            # Get gradients
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_array)
                loss = predictions[:, top_pred_idx]
            
            grads = tape.gradient(loss, conv_outputs)
            
            # Global average pooling of gradients
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Multiply each channel by importance
            conv_outputs = conv_outputs[0].numpy()  # Convert to numpy first
            pooled_grads = pooled_grads.numpy()
            
            for i in range(pooled_grads.shape[0]):
                conv_outputs[:, :, i] *= pooled_grads[i]
            
            # Average over all channels
            heatmap = np.mean(conv_outputs, axis=-1)
            
            # Normalize heatmap
            heatmap = np.maximum(heatmap, 0)
            heatmap /= (np.max(heatmap) + 1e-10)
            
            # Resize heatmap to image size
            heatmap = cv2.resize(heatmap, (224, 224))
            
            # Convert to RGB
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            
            # Superimpose
            superimposed = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
            
            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(img)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(heatmap)
            axes[1].set_title('Activation Heatmap')
            axes[1].axis('off')
            
            axes[2].imshow(superimposed)
            axes[2].set_title('Superimposed')
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig('activation_heatmap.png', dpi=150)
            plt.close()
            
            logger.info("Activation heatmap created")
        
        logger.info("Task 4 completed successfully")
    except Exception as e:
        logger.error(f"Task 4 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting CNN Visualization Tasks")
    logger.info("=" * 60)
    
    try:
        # Create and train a simple CNN
        model = create_simple_cnn()
        model, test_image = train_model(model)
        
        # Task 1: Visualize filters
        task1_visualize_filters(model)
        
        # Task 2: Visualize feature maps
        task2_visualize_feature_maps(model, test_image)
        
        # Task 3: Visualize with VGG16
        task3_visualize_with_pretrained_vgg()
        
        # Task 4: Activation heatmap
        task4_activation_heatmap()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 8_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 8_logs.txt for details.")

if __name__ == "__main__":
    main()
