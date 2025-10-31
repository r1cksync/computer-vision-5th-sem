"""
Task 3: Blob detection, Harris Corner detection, Image Pyramids, Gabor filter banks
Date: Friday 8-Aug-2025
"""

import logging
import cv2
import numpy as np
from skimage import filters
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(
    filename='3_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def task1_blob_detection():
    """1. Blob detection"""
    try:
        logger.info("Task 1: Blob detection")
        img = cv2.imread(IMAGE_PATH)
        
        # Setup SimpleBlobDetector parameters
        params = cv2.SimpleBlobDetector_Params()
        
        # Change thresholds
        params.minThreshold = 10
        params.maxThreshold = 200
        
        # Filter by Area
        params.filterByArea = True
        params.minArea = 100
        
        # Filter by Circularity
        params.filterByCircularity = True
        params.minCircularity = 0.1
        
        # Filter by Convexity
        params.filterByConvexity = True
        params.minConvexity = 0.5
        
        # Filter by Inertia
        params.filterByInertia = True
        params.minInertiaRatio = 0.01
        
        # Create detector
        detector = cv2.SimpleBlobDetector_create(params)
        
        # Detect blobs
        keypoints = detector.detect(img)
        
        # Draw detected blobs
        img_with_keypoints = cv2.drawKeypoints(img, keypoints, np.array([]), 
                                               (0, 0, 255),
                                               cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        
        cv2.imwrite("blob_detection.jpg", img_with_keypoints)
        logger.info(f"Detected {len(keypoints)} blobs")
        logger.info("Task 1 completed successfully")
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_harris_corner_detection():
    """2. Harris Corner detection"""
    try:
        logger.info("Task 2: Harris Corner detection")
        img = cv2.imread(IMAGE_PATH)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = np.float32(gray)
        
        # Harris corner detection
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        
        # Dilate corner image to enhance corner points
        dst = cv2.dilate(dst, None)
        
        # Threshold for an optimal value
        img[dst > 0.01 * dst.max()] = [0, 0, 255]
        
        cv2.imwrite("harris_corners.jpg", img)
        logger.info("Harris corner detection applied")
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def task3_image_pyramids():
    """3. Image Pyramids"""
    try:
        logger.info("Task 3: Image Pyramids")
        img = cv2.imread(IMAGE_PATH)
        
        # Gaussian Pyramid
        logger.info("Creating Gaussian Pyramid")
        layer = img.copy()
        gaussian_pyramid = [layer]
        
        for i in range(3):
            layer = cv2.pyrDown(layer)
            gaussian_pyramid.append(layer)
            cv2.imwrite(f"gaussian_pyramid_level_{i+1}.jpg", layer)
            logger.info(f"Gaussian pyramid level {i+1} size: {layer.shape[:2]}")
        
        # Laplacian Pyramid
        logger.info("Creating Laplacian Pyramid")
        laplacian_pyramid = []
        
        for i in range(len(gaussian_pyramid) - 1):
            expanded = cv2.pyrUp(gaussian_pyramid[i + 1])
            
            # Resize to match dimensions
            if expanded.shape != gaussian_pyramid[i].shape:
                expanded = cv2.resize(expanded, 
                                     (gaussian_pyramid[i].shape[1], 
                                      gaussian_pyramid[i].shape[0]))
            
            laplacian = cv2.subtract(gaussian_pyramid[i], expanded)
            laplacian_pyramid.append(laplacian)
            
            # Normalize for visualization
            laplacian_vis = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX)
            cv2.imwrite(f"laplacian_pyramid_level_{i}.jpg", laplacian_vis)
            logger.info(f"Laplacian pyramid level {i} size: {laplacian.shape[:2]}")
        
        logger.info("Task 3 completed successfully")
    except Exception as e:
        logger.error(f"Task 3 failed: {str(e)}")
        raise

def task4_gabor_filter_banks():
    """4. Gabor filter banks"""
    try:
        logger.info("Task 4: Gabor filter banks")
        img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
        
        # Parameters for Gabor filters
        ksize = 31  # Size of the filter
        sigma = 4.0  # Standard deviation
        lambd = 10.0  # Wavelength
        gamma = 0.5  # Spatial aspect ratio
        
        # Different orientations
        thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        logger.info(f"Creating Gabor filter bank with {len(thetas)} orientations")
        
        for i, theta in enumerate(thetas):
            # Create Gabor kernel
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0, 
                                       ktype=cv2.CV_32F)
            
            # Apply filter
            filtered = cv2.filter2D(img, cv2.CV_8UC3, kernel)
            
            cv2.imwrite(f"gabor_filter_theta_{i}.jpg", filtered)
            logger.info(f"Gabor filter applied with theta={theta:.2f} radians ({np.degrees(theta):.0f} degrees)")
        
        # Create a composite image with multiple Gabor responses
        responses = []
        for theta in thetas:
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0, 
                                       ktype=cv2.CV_32F)
            filtered = cv2.filter2D(img, cv2.CV_32F, kernel)
            responses.append(filtered)
        
        # Combine responses
        composite = np.max(responses, axis=0)
        composite = np.uint8(cv2.normalize(composite, None, 0, 255, cv2.NORM_MINMAX))
        cv2.imwrite("gabor_composite.jpg", composite)
        
        logger.info("Gabor filter bank composite created")
        logger.info("Task 4 completed successfully")
    except Exception as e:
        logger.error(f"Task 4 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting Blob Detection, Harris Corner, Pyramids, and Gabor Tasks")
    logger.info("=" * 60)
    
    try:
        task1_blob_detection()
        task2_harris_corner_detection()
        task3_image_pyramids()
        task4_gabor_filter_banks()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 3_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 3_logs.txt for details.")

if __name__ == "__main__":
    main()
