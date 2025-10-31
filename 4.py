"""
Task 4: Image Classification and Segmentation
Date: Friday 22-Aug-2025
"""

import logging
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

# Setup logging
logging.basicConfig(
    filename='4_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def extract_sift_features(image_path):
    """Extract SIFT features from an image"""
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        # Create SIFT detector
        sift = cv2.SIFT_create()
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = sift.detectAndCompute(img, None)
        
        logger.info(f"SIFT: Detected {len(keypoints)} keypoints")
        
        # Draw keypoints
        img_keypoints = cv2.drawKeypoints(cv2.imread(image_path), keypoints, None, 
                                         flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        cv2.imwrite("sift_keypoints.jpg", img_keypoints)
        
        return descriptors, keypoints
    except Exception as e:
        logger.error(f"SIFT feature extraction failed: {str(e)}")
        raise

def task1_sift_classification():
    """1.1 Image classification using SIFT features"""
    try:
        logger.info("Task 1.1: Image classification using SIFT features")
        
        # Extract SIFT features
        descriptors, keypoints = extract_sift_features(IMAGE_PATH)
        
        if descriptors is not None and len(descriptors) > 0:
            # Create feature vector (using bag of words approach)
            # In real scenario, you'd use multiple images and build a codebook
            
            # For demonstration, we'll use k-means on descriptors
            n_clusters = min(50, len(descriptors))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(descriptors)
            
            # Create histogram of visual words
            histogram = np.zeros(n_clusters)
            labels = kmeans.predict(descriptors)
            for label in labels:
                histogram[label] += 1
            
            # Normalize
            histogram = histogram / len(descriptors)
            
            logger.info(f"Created SIFT feature histogram with {n_clusters} visual words")
            logger.info(f"Feature vector shape: {histogram.shape}")
            
            # Save histogram visualization
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 4))
            plt.bar(range(len(histogram)), histogram)
            plt.title('SIFT Visual Words Histogram')
            plt.xlabel('Visual Word')
            plt.ylabel('Frequency')
            plt.savefig('sift_histogram.png')
            plt.close()
            
            logger.info("SIFT features extracted and visualized")
        else:
            logger.warning("No SIFT descriptors found")
        
        logger.info("Task 1.1 completed successfully")
    except Exception as e:
        logger.error(f"Task 1.1 failed: {str(e)}")
        raise

def extract_hog_features(image_path):
    """Extract HOG features from an image"""
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize image for consistency
        img = cv2.resize(img, (128, 128))
        
        # HOG parameters
        win_size = (128, 128)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        
        # Compute HOG features
        features = hog.compute(img)
        
        logger.info(f"HOG: Extracted feature vector of size {features.shape[0]}")
        
        return features.flatten()
    except Exception as e:
        logger.error(f"HOG feature extraction failed: {str(e)}")
        raise

def task2_hog_classification():
    """1.2 Image classification using HOG descriptor"""
    try:
        logger.info("Task 1.2: Image classification using HOG descriptor")
        
        # Extract HOG features
        hog_features = extract_hog_features(IMAGE_PATH)
        
        logger.info(f"HOG feature vector shape: {hog_features.shape}")
        logger.info(f"HOG feature vector sample (first 10): {hog_features[:10]}")
        
        # Visualize HOG features
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 4))
        plt.plot(hog_features[:200])  # Plot first 200 features
        plt.title('HOG Features (first 200 dimensions)')
        plt.xlabel('Feature Index')
        plt.ylabel('Feature Value')
        plt.savefig('hog_features.png')
        plt.close()
        
        logger.info("HOG features extracted and visualized")
        logger.info("Task 1.2 completed successfully")
    except Exception as e:
        logger.error(f"Task 1.2 failed: {str(e)}")
        raise

def task3_mean_shift_segmentation():
    """2. Image Segmentation using Mean Shift"""
    try:
        logger.info("Task 2: Image Segmentation using Mean Shift")
        
        img = cv2.imread(IMAGE_PATH)
        
        # Resize for faster processing
        scale_percent = 50
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        img_resized = cv2.resize(img, (width, height))
        
        logger.info(f"Original image size: {img.shape[:2]}")
        logger.info(f"Resized image size: {img_resized.shape[:2]}")
        
        # Apply Mean Shift filtering
        # Parameters: spatial radius, color radius, max level
        spatial_radius = 7
        color_radius = 25
        max_level = 2
        
        logger.info(f"Mean Shift parameters: spatial_radius={spatial_radius}, "
                   f"color_radius={color_radius}, max_level={max_level}")
        
        segmented = cv2.pyrMeanShiftFiltering(img_resized, spatial_radius, 
                                              color_radius, max_level)
        
        cv2.imwrite("mean_shift_segmented.jpg", segmented)
        logger.info("Mean Shift segmentation applied")
        
        # Convert to grayscale and apply edge detection to see segments
        gray = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        cv2.imwrite("mean_shift_edges.jpg", edges)
        
        # Count unique colors (segments)
        reshaped = segmented.reshape(-1, 3)
        unique_colors = np.unique(reshaped, axis=0)
        logger.info(f"Number of segments (unique colors): {len(unique_colors)}")
        
        # Alternative: K-means based segmentation for comparison
        logger.info("Applying K-means segmentation for comparison")
        pixel_values = img_resized.reshape((-1, 3))
        pixel_values = np.float32(pixel_values)
        
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        k = 5
        _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, 
                                        cv2.KMEANS_RANDOM_CENTERS)
        
        centers = np.uint8(centers)
        segmented_kmeans = centers[labels.flatten()]
        segmented_kmeans = segmented_kmeans.reshape(img_resized.shape)
        
        cv2.imwrite("kmeans_segmented.jpg", segmented_kmeans)
        logger.info(f"K-means segmentation applied with k={k}")
        
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting Image Classification and Segmentation Tasks")
    logger.info("=" * 60)
    
    try:
        task1_sift_classification()
        task2_hog_classification()
        task3_mean_shift_segmentation()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 4_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 4_logs.txt for details.")

if __name__ == "__main__":
    main()
