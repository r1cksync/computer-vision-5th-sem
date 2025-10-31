"""
Task 9: AdaBoost and Viola-Jones Face Detection
Date: Friday 10-Oct-2025
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import cv2

# Setup logging
logging.basicConfig(
    filename='9_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def task1_adaboost_understanding():
    """1. Understand and implement AdaBoost ML algorithm"""
    try:
        logger.info("Task 1: Understanding and Implementing AdaBoost")
        
        # Generate synthetic dataset
        logger.info("Generating synthetic dataset...")
        X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                                   n_redundant=5, n_classes=2, random_state=42)
        
        logger.info(f"Dataset shape: {X.shape}")
        logger.info(f"Class distribution: {np.bincount(y)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                            random_state=42)
        
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Test samples: {len(X_test)}")
        
        # Single Decision Tree (base estimator)
        logger.info("\nTraining single Decision Tree...")
        single_tree = DecisionTreeClassifier(max_depth=1, random_state=42)
        single_tree.fit(X_train, y_train)
        
        single_pred = single_tree.predict(X_test)
        single_accuracy = accuracy_score(y_test, single_pred)
        
        logger.info(f"Single Decision Tree Accuracy: {single_accuracy:.4f}")
        
        # AdaBoost with different number of estimators
        logger.info("\nTraining AdaBoost with various estimators...")
        n_estimators_list = [1, 5, 10, 25, 50, 100]
        accuracies = []
        
        for n_est in n_estimators_list:
            # Try new parameter name first, fallback to old for compatibility
            try:
                ada_clf = AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=1),
                    n_estimators=n_est,
                    random_state=42
                )
            except TypeError:
                ada_clf = AdaBoostClassifier(
                    base_estimator=DecisionTreeClassifier(max_depth=1),
                    n_estimators=n_est,
                    random_state=42
                )
            
            ada_clf.fit(X_train, y_train)
            ada_pred = ada_clf.predict(X_test)
            ada_accuracy = accuracy_score(y_test, ada_pred)
            accuracies.append(ada_accuracy)
            
            logger.info(f"AdaBoost ({n_est} estimators) Accuracy: {ada_accuracy:.4f}")
        
        # Final AdaBoost model
        logger.info("\nTraining final AdaBoost model with 50 estimators...")
        try:
            final_ada = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1),
                n_estimators=50,
                learning_rate=1.0,
                random_state=42
            )
        except TypeError:
            final_ada = AdaBoostClassifier(
                base_estimator=DecisionTreeClassifier(max_depth=1),
                n_estimators=50,
                learning_rate=1.0,
                random_state=42
            )
        
        final_ada.fit(X_train, y_train)
        final_pred = final_ada.predict(X_test)
        final_accuracy = accuracy_score(y_test, final_pred)
        
        logger.info(f"Final AdaBoost Accuracy: {final_accuracy:.4f}")
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(y_test, final_pred))
        
        # Plot accuracy vs number of estimators
        plt.figure(figsize=(10, 6))
        plt.plot(n_estimators_list, accuracies, marker='o', linewidth=2, markersize=8)
        plt.axhline(y=single_accuracy, color='r', linestyle='--', 
                   label=f'Single Tree: {single_accuracy:.4f}')
        plt.xlabel('Number of Estimators')
        plt.ylabel('Accuracy')
        plt.title('AdaBoost Performance vs Number of Estimators')
        plt.legend()
        plt.grid(True)
        plt.savefig('adaboost_performance.png', dpi=150)
        plt.close()
        
        logger.info("AdaBoost performance plot saved")
        
        # Visualize feature importance
        feature_importance = final_ada.feature_importances_
        
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(feature_importance)), feature_importance)
        plt.xlabel('Feature Index')
        plt.ylabel('Importance')
        plt.title('Feature Importance from AdaBoost')
        plt.grid(True, axis='y')
        plt.savefig('adaboost_feature_importance.png', dpi=150)
        plt.close()
        
        logger.info("Feature importance plot saved")
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, final_pred)
        
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, cmap='Blues', interpolation='nearest')
        plt.colorbar()
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        # Add text annotations
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center', 
                        color='white' if cm[i, j] > cm.max() / 2 else 'black',
                        fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('adaboost_confusion_matrix.png', dpi=150)
        plt.close()
        
        logger.info("Confusion matrix saved")
        
        # Explain AdaBoost algorithm
        explanation = """
        AdaBoost (Adaptive Boosting) Algorithm Explanation:
        
        1. Initialize: Set equal weights to all training samples (w_i = 1/N)
        
        2. For each iteration t = 1 to T:
           a. Train a weak classifier h_t on weighted training data
           b. Calculate error rate: epsilon_t = sum of weights of misclassified samples
           c. Calculate classifier weight: alpha_t = 0.5 * ln((1 - epsilon_t) / epsilon_t)
           d. Update sample weights:
              - Increase weights for misclassified samples
              - Decrease weights for correctly classified samples
              - w_i = w_i * exp(alpha_t) if misclassified, else w_i * exp(-alpha_t)
           e. Normalize weights
        
        3. Final prediction: H(x) = sign(sum(alpha_t * h_t(x)))
        
        Key Concepts:
        - Focuses on hard-to-classify examples by increasing their weights
        - Combines weak learners into a strong learner
        - Each weak learner's contribution is weighted by its accuracy
        - Works well with decision stumps (trees with depth=1)
        """
        
        with open('adaboost_explanation.txt', 'w', encoding='utf-8') as f:
            f.write(explanation)
        
        logger.info("AdaBoost explanation saved")
        logger.info("Task 1 completed successfully")
        
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_viola_jones_face_detection():
    """2. Real-time face detection using Viola-Jones Algorithm"""
    try:
        logger.info("Task 2: Viola-Jones Face Detection using OpenCV")
        
        # Load Haar Cascade classifier
        logger.info("Loading Haar Cascade classifier...")
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if face_cascade.empty():
            logger.error("Failed to load Haar Cascade classifier")
            raise Exception("Haar Cascade classifier not found")
        
        logger.info("Haar Cascade classifier loaded successfully")
        
        # Load image
        img = cv2.imread(IMAGE_PATH)
        
        if img is None:
            logger.warning(f"Could not read image from {IMAGE_PATH}")
            logger.info("Creating synthetic image with geometric shapes...")
            img = np.ones((400, 600, 3), dtype=np.uint8) * 255
            cv2.circle(img, (200, 200), 80, (100, 100, 100), -1)
            cv2.circle(img, (175, 180), 15, (0, 0, 0), -1)
            cv2.circle(img, (225, 180), 15, (0, 0, 0), -1)
            cv2.ellipse(img, (200, 230), (40, 20), 0, 0, 180, (0, 0, 0), 2)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        logger.info(f"Image shape: {img.shape}")
        
        # Detect faces
        logger.info("Detecting faces...")
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        logger.info(f"Number of faces detected: {len(faces)}")
        
        # Draw rectangles around faces
        img_with_faces = img.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(img_with_faces, (x, y), (x+w, y+h), (0, 255, 0), 2)
            logger.info(f"Face detected at: x={x}, y={y}, width={w}, height={h}")
        
        cv2.imwrite('viola_jones_face_detection.jpg', img_with_faces)
        logger.info("Face detection result saved")
        
        # Try with different cascade classifiers
        logger.info("\nTrying different Haar Cascade classifiers...")
        
        cascades = {
            'Eye': cv2.data.haarcascades + 'haarcascade_eye.xml',
            'Smile': cv2.data.haarcascades + 'haarcascade_smile.xml',
            'Profile Face': cv2.data.haarcascades + 'haarcascade_profileface.xml'
        }
        
        for name, cascade_path in cascades.items():
            try:
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    detections = cascade.detectMultiScale(gray, 1.1, 5)
                    logger.info(f"{name} - Detected: {len(detections)} objects")
                    
                    img_detect = img.copy()
                    for (x, y, w, h) in detections:
                        cv2.rectangle(img_detect, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    
                    cv2.imwrite(f'viola_jones_{name.lower().replace(" ", "_")}.jpg', 
                              img_detect)
            except Exception as e:
                logger.warning(f"Could not use {name} cascade: {str(e)}")
        
        # Viola-Jones Algorithm Explanation
        explanation = """
        Viola-Jones Face Detection Algorithm:
        
        1. Haar-like Features:
           - Simple rectangular features
           - Edge features, line features, four-rectangle features
           - Computed using integral image for fast calculation
        
        2. Integral Image:
           - Allows rapid feature calculation
           - Sum of rectangle = 4 array references
           - Enables real-time performance
        
        3. AdaBoost Training:
           - Select best features from 180,000+ possible features
           - Combine weak classifiers into strong classifier
           - Typical: 200 features selected from thousands
        
        4. Cascade of Classifiers:
           - Series of increasingly complex classifiers
           - Early rejection of non-face regions
           - Most computation on likely face regions
           - Typical: 38 stages in cascade
        
        5. Detection Process:
           - Slide window across image at multiple scales
           - Apply cascade at each position
           - If all stages pass, classify as face
        
        Advantages:
        - Very fast (real-time on 2001 hardware)
        - High detection rate
        - Low false positive rate with cascade
        
        Parameters in OpenCV:
        - scaleFactor: How much image size is reduced at each scale (1.1 = 10%)
        - minNeighbors: How many neighbors each rectangle should have (higher = fewer detections)
        - minSize: Minimum object size
        - flags: CASCADE_SCALE_IMAGE for faster processing
        """
        
        with open('viola_jones_explanation.txt', 'w') as f:
            f.write(explanation)
        
        logger.info("Viola-Jones explanation saved")
        
        # Visualize detection process
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(cv2.cvtColor(img_with_faces, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f'Detected Faces: {len(faces)}')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig('viola_jones_comparison.png', dpi=150)
        plt.close()
        
        logger.info("Comparison visualization saved")
        logger.info("Task 2 completed successfully")
        
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting AdaBoost and Viola-Jones Tasks")
    logger.info("=" * 60)
    
    try:
        task1_adaboost_understanding()
        task2_viola_jones_face_detection()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 9_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 9_logs.txt for details.")

if __name__ == "__main__":
    main()
