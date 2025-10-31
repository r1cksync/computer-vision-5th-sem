"""
Task 6: Vanishing/Exploding Gradients and EfficientNet
Date: Friday 11-Sep-2025
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.datasets import cifar10

# Setup logging
logging.basicConfig(
    filename='6_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

def task1_vanishing_gradient_problem():
    """Demonstrate vanishing gradient problem"""
    try:
        logger.info("Task 1: Vanishing Gradient Problem Demonstration")
        
        # Create a deep network without normalization or skip connections
        logger.info("Creating deep network with sigmoid activation (prone to vanishing gradients)")
        
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Flatten()
        ])
        
        # Add many layers with sigmoid activation
        for i in range(10):
            model.add(layers.Dense(100, activation='sigmoid'))
        
        model.add(layers.Dense(10, activation='softmax'))
        
        # Compile model
        model.compile(optimizer='adam',
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        
        logger.info(f"Model created with {len(model.layers)} layers")
        
        # Create dummy data
        X_train = np.random.randn(100, 32, 32, 3)
        y_train = np.random.randint(0, 10, 100)
        
        # Train for a few epochs and track gradients
        logger.info("Training model to observe vanishing gradients...")
        
        # Custom training loop to track gradients
        optimizer = keras.optimizers.Adam()
        loss_fn = keras.losses.SparseCategoricalCrossentropy()
        
        gradients_per_layer = []
        
        for epoch in range(3):
            with tf.GradientTape() as tape:
                predictions = model(X_train[:32], training=True)
                loss = loss_fn(y_train[:32], predictions)
            
            gradients = tape.gradient(loss, model.trainable_variables)
            
            # Calculate gradient magnitudes
            grad_magnitudes = [tf.reduce_mean(tf.abs(g)).numpy() if g is not None else 0 
                             for g in gradients]
            
            gradients_per_layer.append(grad_magnitudes)
            logger.info(f"Epoch {epoch + 1}, Loss: {loss.numpy():.4f}")
        
        # Plot gradients
        plt.figure(figsize=(12, 6))
        for epoch, grads in enumerate(gradients_per_layer):
            plt.plot(grads, label=f'Epoch {epoch + 1}')
        plt.xlabel('Layer')
        plt.ylabel('Mean Gradient Magnitude')
        plt.title('Vanishing Gradient Problem - Sigmoid Activation')
        plt.legend()
        plt.yscale('log')
        plt.grid(True)
        plt.savefig('vanishing_gradients.png')
        plt.close()
        
        logger.info("Vanishing gradient demonstration saved")
        logger.info("Task 1 completed successfully")
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_exploding_gradient_problem():
    """Demonstrate exploding gradient problem"""
    try:
        logger.info("Task 2: Exploding Gradient Problem Demonstration")
        
        # Create a network with poor initialization
        logger.info("Creating deep network with large initial weights")
        
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Flatten()
        ])
        
        # Add layers with large weight initialization
        for i in range(5):
            model.add(layers.Dense(100, 
                                  kernel_initializer=keras.initializers.RandomNormal(mean=0, stddev=2.0),
                                  activation='relu'))
        
        model.add(layers.Dense(10, activation='softmax'))
        
        # Compile without gradient clipping
        model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1),
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        
        # Create dummy data
        X_train = np.random.randn(100, 32, 32, 3)
        y_train = np.random.randint(0, 10, 100)
        
        logger.info("Training model to observe exploding gradients...")
        
        # Custom training loop
        optimizer = keras.optimizers.SGD(learning_rate=0.1)
        loss_fn = keras.losses.SparseCategoricalCrossentropy()
        
        gradient_norms = []
        losses = []
        
        for epoch in range(5):
            with tf.GradientTape() as tape:
                predictions = model(X_train[:32], training=True)
                loss = loss_fn(y_train[:32], predictions)
            
            gradients = tape.gradient(loss, model.trainable_variables)
            
            # Calculate gradient norm
            grad_norm = tf.sqrt(sum([tf.reduce_sum(tf.square(g)) 
                                    for g in gradients if g is not None])).numpy()
            
            gradient_norms.append(grad_norm)
            losses.append(loss.numpy())
            
            logger.info(f"Epoch {epoch + 1}, Loss: {loss.numpy():.4f}, Gradient Norm: {grad_norm:.4f}")
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        ax1.plot(gradient_norms)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Gradient Norm')
        ax1.set_title('Exploding Gradients')
        ax1.grid(True)
        
        ax2.plot(losses)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('Training Loss')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('exploding_gradients.png')
        plt.close()
        
        logger.info("Exploding gradient demonstration saved")
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def task3_solutions_to_gradient_problems():
    """Demonstrate solutions: Batch Normalization, Gradient Clipping, Better Activations"""
    try:
        logger.info("Task 3: Solutions to Gradient Problems")
        
        # Solution 1: Batch Normalization
        logger.info("Solution 1: Using Batch Normalization")
        model_bn = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Flatten()
        ])
        
        for i in range(10):
            model_bn.add(layers.Dense(100))
            model_bn.add(layers.BatchNormalization())
            model_bn.add(layers.Activation('relu'))
        
        model_bn.add(layers.Dense(10, activation='softmax'))
        logger.info("Model with Batch Normalization created")
        
        # Solution 2: Gradient Clipping
        logger.info("Solution 2: Using Gradient Clipping")
        optimizer_clipped = keras.optimizers.Adam(clipnorm=1.0)
        logger.info("Optimizer with gradient clipping (clipnorm=1.0) configured")
        
        # Solution 3: ReLU and its variants
        logger.info("Solution 3: Using ReLU activation instead of sigmoid")
        
        # Solution 4: Proper initialization (He initialization for ReLU)
        logger.info("Solution 4: Using He initialization")
        model_improved = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Flatten(),
            layers.Dense(100, kernel_initializer='he_normal', activation='relu'),
            layers.Dense(100, kernel_initializer='he_normal', activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        logger.info("Solutions summary:")
        logger.info("1. Batch Normalization - normalizes inputs to each layer")
        logger.info("2. Gradient Clipping - limits gradient magnitude")
        logger.info("3. ReLU activation - doesn't saturate like sigmoid")
        logger.info("4. He initialization - proper weight initialization for ReLU")
        
        logger.info("Task 3 completed successfully")
    except Exception as e:
        logger.error(f"Task 3 failed: {str(e)}")
        raise

def task4_efficientnet_classification():
    """Image Classification using EfficientNet"""
    try:
        logger.info("Task 4: Image Classification using EfficientNet")
        
        # Load CIFAR-10 dataset
        logger.info("Loading CIFAR-10 dataset...")
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        
        logger.info(f"Training data shape: {X_train.shape}")
        logger.info(f"Test data shape: {X_test.shape}")
        
        # Use a small subset for demonstration
        X_train_small = X_train[:1000]
        y_train_small = y_train[:1000]
        X_test_small = X_test[:200]
        y_test_small = y_test[:200]
        
        # Preprocess data
        X_train_small = X_train_small.astype('float32') / 255.0
        X_test_small = X_test_small.astype('float32') / 255.0
        
        logger.info("Creating EfficientNetB0 model...")
        
        # Create base model
        base_model = EfficientNetB0(include_top=False, 
                                    weights='imagenet',
                                    input_shape=(32, 32, 3),
                                    pooling='avg')
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Create full model
        inputs = keras.Input(shape=(32, 32, 3))
        x = base_model(inputs, training=False)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(10, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        
        logger.info("Model architecture:")
        model.summary(print_fn=lambda x: logger.info(x))
        
        # Compile model
        model.compile(optimizer='adam',
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        
        logger.info("Training model...")
        
        # Train
        history = model.fit(X_train_small, y_train_small,
                          epochs=3,
                          batch_size=32,
                          validation_split=0.2,
                          verbose=0)
        
        # Evaluate
        test_loss, test_acc = model.evaluate(X_test_small, y_test_small, verbose=0)
        
        logger.info(f"Test accuracy: {test_acc:.4f}")
        logger.info(f"Test loss: {test_loss:.4f}")
        
        # Plot training history
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('efficientnet_training.png')
        plt.close()
        
        logger.info("Training history saved")
        
        # Save model
        model.save('efficientnet_cifar10.h5')
        logger.info("Model saved as efficientnet_cifar10.h5")
        
        logger.info("Task 4 completed successfully")
    except Exception as e:
        logger.error(f"Task 4 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting Gradient Problems and EfficientNet Tasks")
    logger.info("=" * 60)
    
    try:
        task1_vanishing_gradient_problem()
        task2_exploding_gradient_problem()
        task3_solutions_to_gradient_problems()
        task4_efficientnet_classification()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 6_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 6_logs.txt for details.")

if __name__ == "__main__":
    main()
