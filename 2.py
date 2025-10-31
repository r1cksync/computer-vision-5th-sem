"""
Task 2: OpenCV and scikit-image Image Processing Techniques
Date: Friday 1-Aug-2025
"""

import logging
import cv2
import numpy as np
from skimage import filters
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(
    filename='2_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def task1_2d_convolution():
    """1. 2D convolution operation"""
    try:
        logger.info("Task 1: 2D convolution operation")
        img = cv2.imread(IMAGE_PATH)
        
        # Define a kernel
        kernel = np.ones((5, 5), np.float32) / 25
        
        # Apply 2D convolution
        dst = cv2.filter2D(img, -1, kernel)
        cv2.imwrite("2d_convolution.jpg", dst)
        
        logger.info(f"2D convolution applied with kernel shape: {kernel.shape}")
        logger.info("Task 1 completed successfully")
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_box_filter():
    """2. Image smoothing using box filter"""
    try:
        logger.info("Task 2: Image smoothing using box filter")
        img = cv2.imread(IMAGE_PATH)
        
        # Apply box filter
        blur = cv2.boxFilter(img, -1, (5, 5))
        cv2.imwrite("box_filter.jpg", blur)
        
        logger.info("Box filter applied with kernel size (5, 5)")
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def task3_gaussian_blurring():
    """3. Gaussian Blurring"""
    try:
        logger.info("Task 3: Gaussian Blurring")
        img = cv2.imread(IMAGE_PATH)
        
        # Apply Gaussian blur
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        cv2.imwrite("gaussian_blur.jpg", blur)
        
        logger.info("Gaussian blur applied with kernel size (5, 5)")
        logger.info("Task 3 completed successfully")
    except Exception as e:
        logger.error(f"Task 3 failed: {str(e)}")
        raise

def task4_median_blurring():
    """4. Median Blurring"""
    try:
        logger.info("Task 4: Median Blurring")
        img = cv2.imread(IMAGE_PATH)
        
        # Apply median blur
        blur = cv2.medianBlur(img, 5)
        cv2.imwrite("median_blur.jpg", blur)
        
        logger.info("Median blur applied with kernel size 5")
        logger.info("Task 4 completed successfully")
    except Exception as e:
        logger.error(f"Task 4 failed: {str(e)}")
        raise

def task5_bilateral_filtering():
    """5. Bilateral Filtering"""
    try:
        logger.info("Task 5: Bilateral Filtering")
        img = cv2.imread(IMAGE_PATH)
        
        # Apply bilateral filter
        blur = cv2.bilateralFilter(img, 9, 75, 75)
        cv2.imwrite("bilateral_filter.jpg", blur)
        
        logger.info("Bilateral filter applied with d=9, sigmaColor=75, sigmaSpace=75")
        logger.info("Task 5 completed successfully")
    except Exception as e:
        logger.error(f"Task 5 failed: {str(e)}")
        raise

def task6_template_matching_single():
    """6. Template Matching with single object"""
    try:
        logger.info("Task 6: Template Matching with single object")
        img = cv2.imread(IMAGE_PATH)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Create a template (crop from the image)
        h, w = img_gray.shape[:2]
        template = img_gray[h//4:h//2, w//4:w//2]
        cv2.imwrite("template.jpg", template)
        
        # Template matching
        result = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        # Draw rectangle
        top_left = max_loc
        th, tw = template.shape[:2]
        bottom_right = (top_left[0] + tw, top_left[1] + th)
        cv2.rectangle(img, top_left, bottom_right, (0, 255, 0), 2)
        cv2.imwrite("template_match_single.jpg", img)
        
        logger.info(f"Template matching completed. Max correlation: {max_val:.4f}")
        logger.info("Task 6 completed successfully")
    except Exception as e:
        logger.error(f"Task 6 failed: {str(e)}")
        raise

def task7_template_matching_multiple():
    """7. Template Matching with multiple objects"""
    try:
        logger.info("Task 7: Template Matching with multiple objects")
        img = cv2.imread(IMAGE_PATH)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Create a smaller template
        h, w = img_gray.shape[:2]
        template = img_gray[h//4:h//3, w//4:w//3]
        
        # Template matching
        result = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
        threshold = 0.8
        loc = np.where(result >= threshold)
        
        # Draw rectangles for all matches
        th, tw = template.shape[:2]
        for pt in zip(*loc[::-1]):
            cv2.rectangle(img, pt, (pt[0] + tw, pt[1] + th), (0, 255, 0), 2)
        
        cv2.imwrite("template_match_multiple.jpg", img)
        logger.info(f"Template matching completed. Found {len(loc[0])} matches above threshold {threshold}")
        logger.info("Task 7 completed successfully")
    except Exception as e:
        logger.error(f"Task 7 failed: {str(e)}")
        raise

def task8_canny_edge_detection():
    """8. Canny Edge detection"""
    try:
        logger.info("Task 8: Canny Edge detection")
        img = cv2.imread(IMAGE_PATH)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(img_gray, 100, 200)
        cv2.imwrite("canny_edges.jpg", edges)
        
        logger.info("Canny edge detection applied with thresholds (100, 200)")
        logger.info("Task 8 completed successfully")
    except Exception as e:
        logger.error(f"Task 8 failed: {str(e)}")
        raise

def task9_sobel_edge_detection():
    """9. Sobel Edge detection"""
    try:
        logger.info("Task 9: Sobel Edge detection")
        img = cv2.imread(IMAGE_PATH)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Sobel edge detection
        sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=5)
        
        # Combine
        sobel = np.sqrt(sobelx**2 + sobely**2)
        sobel = np.uint8(sobel)
        
        cv2.imwrite("sobel_edges.jpg", sobel)
        logger.info("Sobel edge detection applied with ksize=5")
        logger.info("Task 9 completed successfully")
    except Exception as e:
        logger.error(f"Task 9 failed: {str(e)}")
        raise

def task10_roberts_edge_detection():
    """10. Roberts Edge detection"""
    try:
        logger.info("Task 10: Roberts Edge detection")
        img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
        
        # Apply Roberts edge detection using scikit-image
        edges = filters.roberts(img)
        edges = np.uint8(edges * 255)
        
        cv2.imwrite("roberts_edges.jpg", edges)
        logger.info("Roberts edge detection applied")
        logger.info("Task 10 completed successfully")
    except Exception as e:
        logger.error(f"Task 10 failed: {str(e)}")
        raise

def task11_downsample():
    """11. Down-sample an image"""
    try:
        logger.info("Task 11: Down-sample an image")
        img = cv2.imread(IMAGE_PATH)
        
        # Using pyrDown
        pyr_down = cv2.pyrDown(img)
        cv2.imwrite("downsample_pyrdown.jpg", pyr_down)
        logger.info(f"pyrDown: Original size {img.shape[:2]} -> {pyr_down.shape[:2]}")
        
        # Using resize
        h, w = img.shape[:2]
        resized = cv2.resize(img, (w//2, h//2))
        cv2.imwrite("downsample_resize.jpg", resized)
        logger.info(f"resize: Original size {img.shape[:2]} -> {resized.shape[:2]}")
        
        logger.info("Task 11 completed successfully")
    except Exception as e:
        logger.error(f"Task 11 failed: {str(e)}")
        raise

def task12_upsample():
    """12. Up-sample (Interpolate) an image"""
    try:
        logger.info("Task 12: Up-sample (Interpolate) an image")
        img = cv2.imread(IMAGE_PATH)
        h, w = img.shape[:2]
        
        # Using pyrUp
        pyr_up = cv2.pyrUp(img)
        cv2.imwrite("upsample_pyrup.jpg", pyr_up)
        logger.info(f"pyrUp: Original size {img.shape[:2]} -> {pyr_up.shape[:2]}")
        
        # Nearest neighbour interpolation
        nearest = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite("upsample_nearest.jpg", nearest)
        logger.info(f"Nearest neighbour: {nearest.shape[:2]}")
        
        # Bilinear interpolation
        bilinear = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite("upsample_bilinear.jpg", bilinear)
        logger.info(f"Bilinear interpolation: {bilinear.shape[:2]}")
        
        # Bicubic interpolation
        bicubic = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite("upsample_bicubic.jpg", bicubic)
        logger.info(f"Bicubic interpolation: {bicubic.shape[:2]}")
        
        logger.info("Task 12 completed successfully")
    except Exception as e:
        logger.error(f"Task 12 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting OpenCV and scikit-image Image Processing Tasks")
    logger.info("=" * 60)
    
    try:
        task1_2d_convolution()
        task2_box_filter()
        task3_gaussian_blurring()
        task4_median_blurring()
        task5_bilateral_filtering()
        task6_template_matching_single()
        task7_template_matching_multiple()
        task8_canny_edge_detection()
        task9_sobel_edge_detection()
        task10_roberts_edge_detection()
        task11_downsample()
        task12_upsample()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 2_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 2_logs.txt for details.")

if __name__ == "__main__":
    main()
