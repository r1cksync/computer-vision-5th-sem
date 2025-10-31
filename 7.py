"""
Task 7: Depthwise Separable Convolutions in TensorFlow
Date: Friday 19-Sep-2025
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10

# Setup logging
logging.basicConfig(
    filename='7_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

def task1_standard_convolution():
    """Standard Convolution Layer"""
    try:
        logger.info("Task 1: Standard Convolution")
        
        # Create a simple model with standard convolution
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        logger.info("Standard CNN Model:")
        model.summary(print_fn=lambda x: logger.info(x))
        
        # Count parameters
        total_params = model.count_params()
        logger.info(f"Total parameters: {total_params:,}")
        
        return model, total_params
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_depthwise_convolution():
    """Depthwise Convolution"""
    try:
        logger.info("Task 2: Depthwise Convolution")
        
        # Create a model demonstrating depthwise convolution
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            # Depthwise convolution - applies filter to each channel separately
            layers.DepthwiseConv2D((3, 3), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.DepthwiseConv2D((3, 3), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        logger.info("Depthwise Convolution Model:")
        model.summary(print_fn=lambda x: logger.info(x))
        
        total_params = model.count_params()
        logger.info(f"Total parameters: {total_params:,}")
        
        return model, total_params
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def task3_pointwise_convolution():
    """Pointwise Convolution (1x1 convolution)"""
    try:
        logger.info("Task 3: Pointwise Convolution")
        
        # Pointwise convolution is just a 1x1 convolution
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Conv2D(32, (1, 1), padding='same', activation='relu'),  # Pointwise
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (1, 1), padding='same', activation='relu'),  # Pointwise
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        logger.info("Pointwise Convolution Model:")
        model.summary(print_fn=lambda x: logger.info(x))
        
        total_params = model.count_params()
        logger.info(f"Total parameters: {total_params:,}")
        
        return model, total_params
    except Exception as e:
        logger.error(f"Task 3 failed: {str(e)}")
        raise

def task4_depthwise_separable_convolution():
    """Depthwise Separable Convolution"""
    try:
        logger.info("Task 4: Depthwise Separable Convolution")
        
        # Depthwise Separable = Depthwise + Pointwise
        model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            # SeparableConv2D performs depthwise convolution followed by pointwise
            layers.SeparableConv2D(32, (3, 3), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        logger.info("Depthwise Separable Convolution Model:")
        model.summary(print_fn=lambda x: logger.info(x))
        
        total_params = model.count_params()
        logger.info(f"Total parameters: {total_params:,}")
        
        return model, total_params
    except Exception as e:
        logger.error(f"Task 4 failed: {str(e)}")
        raise

def task5_comparison_and_training():
    """Compare models and train on CIFAR-10"""
    try:
        logger.info("Task 5: Comparison and Training")
        
        # Load data
        logger.info("Loading CIFAR-10 dataset...")
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        
        # Use subset for faster training
        X_train_small = X_train[:5000].astype('float32') / 255.0
        y_train_small = y_train[:5000]
        X_test_small = X_test[:1000].astype('float32') / 255.0
        y_test_small = y_test[:1000]
        
        logger.info(f"Training samples: {len(X_train_small)}")
        logger.info(f"Test samples: {len(X_test_small)}")
        
        # Create models
        models_dict = {}
        
        # Standard CNN
        logger.info("\n" + "="*60)
        logger.info("Creating Standard CNN...")
        standard_model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        standard_params = standard_model.count_params()
        logger.info(f"Standard CNN parameters: {standard_params:,}")
        models_dict['Standard'] = standard_model
        
        # Depthwise Separable CNN
        logger.info("\n" + "="*60)
        logger.info("Creating Depthwise Separable CNN...")
        separable_model = models.Sequential([
            layers.Input(shape=(32, 32, 3)),
            layers.SeparableConv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        separable_params = separable_model.count_params()
        logger.info(f"Separable CNN parameters: {separable_params:,}")
        models_dict['Separable'] = separable_model
        
        # Parameter reduction
        reduction = (1 - separable_params / standard_params) * 100
        logger.info(f"\nParameter reduction: {reduction:.2f}%")
        
        # Train both models
        histories = {}
        
        for name, model in models_dict.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {name} CNN...")
            
            model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            history = model.fit(
                X_train_small, y_train_small,
                epochs=5,
                batch_size=64,
                validation_split=0.2,
                verbose=0
            )
            
            histories[name] = history
            
            # Evaluate
            test_loss, test_acc = model.evaluate(X_test_small, y_test_small, verbose=0)
            logger.info(f"{name} Test Accuracy: {test_acc:.4f}")
            logger.info(f"{name} Test Loss: {test_loss:.4f}")
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy comparison
        axes[0, 0].plot(histories['Standard'].history['accuracy'], label='Standard Train')
        axes[0, 0].plot(histories['Standard'].history['val_accuracy'], label='Standard Val')
        axes[0, 0].plot(histories['Separable'].history['accuracy'], label='Separable Train', linestyle='--')
        axes[0, 0].plot(histories['Separable'].history['val_accuracy'], label='Separable Val', linestyle='--')
        axes[0, 0].set_title('Training Accuracy Comparison')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss comparison
        axes[0, 1].plot(histories['Standard'].history['loss'], label='Standard Train')
        axes[0, 1].plot(histories['Standard'].history['val_loss'], label='Standard Val')
        axes[0, 1].plot(histories['Separable'].history['loss'], label='Separable Train', linestyle='--')
        axes[0, 1].plot(histories['Separable'].history['val_loss'], label='Separable Val', linestyle='--')
        axes[0, 1].set_title('Training Loss Comparison')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Parameter comparison
        axes[1, 0].bar(['Standard CNN', 'Separable CNN'], 
                       [standard_params, separable_params])
        axes[1, 0].set_title('Parameter Count Comparison')
        axes[1, 0].set_ylabel('Number of Parameters')
        axes[1, 0].grid(True, axis='y')
        
        # Add text with values
        for i, (name, params) in enumerate([('Standard', standard_params), 
                                            ('Separable', separable_params)]):
            axes[1, 0].text(i, params, f'{params:,}', 
                          ha='center', va='bottom')
        
        # Summary table
        axes[1, 1].axis('off')
        table_data = [
            ['Metric', 'Standard CNN', 'Separable CNN'],
            ['Parameters', f'{standard_params:,}', f'{separable_params:,}'],
            ['Reduction', '-', f'{reduction:.2f}%'],
            ['Final Train Acc', 
             f"{histories['Standard'].history['accuracy'][-1]:.4f}",
             f"{histories['Separable'].history['accuracy'][-1]:.4f}"],
            ['Final Val Acc',
             f"{histories['Standard'].history['val_accuracy'][-1]:.4f}",
             f"{histories['Separable'].history['val_accuracy'][-1]:.4f}"]
        ]
        
        table = axes[1, 1].table(cellText=table_data, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header row
        for i in range(3):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.tight_layout()
        plt.savefig('depthwise_separable_comparison.png', dpi=300)
        plt.close()
        
        logger.info("\nComparison plot saved")
        logger.info("Task 5 completed successfully")
        
    except Exception as e:
        logger.error(f"Task 5 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting Depthwise Separable Convolutions Tasks")
    logger.info("=" * 60)
    
    try:
        task1_standard_convolution()
        task2_depthwise_convolution()
        task3_pointwise_convolution()
        task4_depthwise_separable_convolution()
        task5_comparison_and_training()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 7_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 7_logs.txt for details.")

if __name__ == "__main__":
    main()
