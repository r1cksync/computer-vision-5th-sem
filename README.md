# Computer Vision Tasks - Implementation Summary

## Overview
This repository contains 11 comprehensive Python scripts implementing various computer vision and deep learning tasks. Each script includes logging functionality that stores execution details in corresponding `n_logs.txt` files.

## Task Descriptions

### Task 1 (1.py) - Pillow Image Processing
**Date:** Friday 25-July-2025
**Topics Covered:**
1. Using the Image class
2. Converting to JPEG
3. Creating JPEG thumbnails
4. Identifying image files
5. Cutting, pasting, and merging images
6. Geometrical transformations (rotate, resize, flip)
7. Colour transformations (grayscale, RGB)
8. Applying filters (blur, sharpen, contour, edge enhance)
9. Point operations
10. Enhancing images (brightness, contrast, color, sharpness)
11. Image sequences (animated GIF)
12. Printing images as PDF
13. Reading from binary data
14. Reading from URL
15. Reading from tar archive
16. Batch processing

**Dependencies:** Pillow, requests, tarfile

---

### Task 2 (2.py) - OpenCV and scikit-image Techniques
**Date:** Friday 1-Aug-2025
**Topics Covered:**
1. 2D convolution operation
2. Image smoothing using box filter
3. Gaussian blurring
4. Median blurring
5. Bilateral filtering
6. Template matching with single object
7. Template matching with multiple objects
8. Canny edge detection
9. Sobel edge detection
10. Roberts edge detection
11. Down-sampling (pyrDown, resize)
12. Up-sampling with interpolation methods (nearest, bilinear, bicubic)

**Dependencies:** OpenCV, scikit-image, NumPy

---

### Task 3 (3.py) - Advanced Feature Detection
**Date:** Friday 8-Aug-2025
**Topics Covered:**
1. Blob detection using SimpleBlobDetector
2. Harris corner detection
3. Image pyramids (Gaussian and Laplacian)
4. Gabor filter banks with multiple orientations

**Dependencies:** OpenCV, scikit-image, NumPy, matplotlib

---

### Task 4 (4.py) - Image Classification and Segmentation
**Date:** Friday 22-Aug-2025
**Topics Covered:**
1. Image classification using SIFT features
2. Image classification using HOG descriptor
3. Image segmentation using Mean Shift
4. K-means based segmentation comparison

**Dependencies:** OpenCV, scikit-learn, NumPy, matplotlib

---

### Task 5 (5.py) - Shape Context Descriptor
**Date:** Friday 29-Aug-2025
**Topics Covered:**
1. Shape context descriptor implementation
2. Contour point extraction
3. Shape matching using chi-square distance
4. CUDA-enabled version concept (theoretical implementation)

**Dependencies:** OpenCV, NumPy, SciPy, matplotlib

---

### Task 6 (6.py) - Gradient Problems and EfficientNet
**Date:** Friday 11-Sep-2025
**Topics Covered:**
1. Vanishing gradient problem demonstration
2. Exploding gradient problem demonstration
3. Solutions: Batch Normalization, Gradient Clipping, ReLU, He initialization
4. Image classification using EfficientNetB0 on CIFAR-10

**Dependencies:** TensorFlow/Keras, NumPy, matplotlib

---

### Task 7 (7.py) - Depthwise Separable Convolutions
**Date:** Friday 19-Sep-2025
**Topics Covered:**
1. Standard convolution layers
2. Depthwise convolution
3. Pointwise convolution (1x1)
4. Depthwise separable convolution
5. Comparison and training on CIFAR-10
6. Parameter reduction analysis

**Dependencies:** TensorFlow/Keras, NumPy, matplotlib

---

### Task 8 (8.py) - CNN Visualization
**Date:** Friday 26-Sep-2025
**Topics Covered:**
1. Visualizing convolutional filters
2. Visualizing feature maps (activations)
3. Using pre-trained VGG16 for visualization
4. Activation heatmap (Grad-CAM style)

**Dependencies:** TensorFlow/Keras, OpenCV, NumPy, matplotlib

---

### Task 9 (9.py) - AdaBoost and Face Detection
**Date:** Friday 10-Oct-2025
**Topics Covered:**
1. AdaBoost algorithm implementation and understanding
2. Performance comparison with different estimators
3. Feature importance analysis
4. Viola-Jones face detection using Haar Cascades
5. Multiple cascade classifiers (face, eye, smile, profile)

**Dependencies:** scikit-learn, OpenCV, NumPy, matplotlib

---

### Task 10 (10.py) - Bounding Box Regression
**Date:** Friday 17-Oct-2025
**Topics Covered:**
1. Multi-task learning with VGG16 backbone
2. Bounding box regression using MSE loss
3. Object classification
4. Synthetic dataset creation
5. IoU (Intersection over Union) calculation
6. Simultaneous bbox and class prediction

**Dependencies:** TensorFlow/Keras, OpenCV, NumPy, matplotlib

---

### Task 11 (11.py) - TensorFlow Hub Object Detection
**Date:** Friday 24-Oct-2025
**Topics Covered:**
1. SSD MobileNet V2 object detection
2. EfficientDet D0 object detection
3. Faster R-CNN Inception ResNet V2
4. Model comparison and visualization
5. Multiple object detection frameworks

**Dependencies:** TensorFlow, TensorFlow Hub, OpenCV, NumPy, matplotlib

---

## Image Usage
All tasks use the image located at:
```
C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg
```

## Logging
Each script creates a corresponding log file:
- `1_logs.txt` for Task 1
- `2_logs.txt` for Task 2
- ... and so on

## Running the Scripts

### Prerequisites
Install required packages:
```bash
pip install pillow opencv-python scikit-image scikit-learn scipy matplotlib tensorflow tensorflow-hub numpy requests
```

### Execution
Run any script individually:
```bash
python 1.py
python 2.py
# ... etc
```

## Output Files
Each script generates various output files including:
- Processed images (JPG, PNG)
- Visualization plots (PNG)
- Model files (H5)
- Text explanations (TXT)
- Log files (TXT)

## Notes
- Some tasks (6-11) require TensorFlow and may take longer to execute
- Task 11 requires internet connection for TensorFlow Hub model downloads
- GPU acceleration is recommended for deep learning tasks (6-11)
- Some scripts generate synthetic data when the specified image is not found

## Error Handling
All scripts include comprehensive error handling and logging. Check the corresponding `n_logs.txt` file for detailed execution information and any errors encountered.
