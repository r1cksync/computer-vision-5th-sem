"""
Task 11: Object Detection with TensorFlow Hub Models
Date: Friday 24-Oct-2025
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
import cv2

# Setup logging
logging.basicConfig(
    filename='11_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

# COCO class names
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

def load_image(image_path):
    """Load and preprocess image"""
    try:
        logger.info(f"Loading image from {image_path}")
        
        img = cv2.imread(image_path)
        if img is None:
            logger.warning("Could not load image, creating synthetic image")
            # Create synthetic image with objects
            img = np.ones((480, 640, 3), dtype=np.uint8) * 255
            # Draw some shapes
            cv2.rectangle(img, (100, 100), (300, 400), (100, 150, 200), -1)
            cv2.circle(img, (450, 250), 80, (200, 100, 150), -1)
            cv2.imwrite('synthetic_test_image.jpg', img)
            logger.info("Created synthetic test image")
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        logger.info(f"Image shape: {img_rgb.shape}")
        
        return img_rgb
    except Exception as e:
        logger.error(f"Image loading failed: {str(e)}")
        raise

def detect_objects_ssd_mobilenet(image):
    """Object detection using SSD MobileNet V2"""
    try:
        logger.info("=" * 60)
        logger.info("Model 1: SSD MobileNet V2")
        logger.info("=" * 60)
        
        # Load model from TensorFlow Hub
        model_url = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
        logger.info(f"Loading model from {model_url}")
        
        detector = hub.load(model_url)
        logger.info("Model loaded successfully")
        
        # Convert image to tensor
        input_tensor = tf.convert_to_tensor(image)
        input_tensor = input_tensor[tf.newaxis, ...]
        
        # Run detection
        logger.info("Running detection...")
        detections = detector(input_tensor)
        
        # Extract results
        num_detections = int(detections.pop('num_detections'))
        detections = {key: value[0, :num_detections].numpy()
                     for key, value in detections.items()}
        detections['num_detections'] = num_detections
        detections['detection_classes'] = detections['detection_classes'].astype(np.int64)
        
        logger.info(f"Detected {num_detections} objects")
        
        return detections
    except Exception as e:
        logger.error(f"SSD MobileNet detection failed: {str(e)}")
        logger.info("This may fail without internet connection or TF Hub access")
        return None

def detect_objects_efficientdet(image):
    """Object detection using EfficientDet"""
    try:
        logger.info("=" * 60)
        logger.info("Model 2: EfficientDet D0")
        logger.info("=" * 60)
        
        # Load model
        model_url = "https://tfhub.dev/tensorflow/efficientdet/d0/1"
        logger.info(f"Loading model from {model_url}")
        
        detector = hub.load(model_url)
        logger.info("Model loaded successfully")
        
        # Convert image to tensor
        input_tensor = tf.convert_to_tensor(image)
        input_tensor = input_tensor[tf.newaxis, ...]
        
        # Run detection
        logger.info("Running detection...")
        detections = detector(input_tensor)
        
        # Extract results
        num_detections = int(detections['num_detections'][0])
        
        result = {
            'detection_boxes': detections['detection_boxes'][0, :num_detections].numpy(),
            'detection_classes': detections['detection_classes'][0, :num_detections].numpy().astype(np.int64),
            'detection_scores': detections['detection_scores'][0, :num_detections].numpy(),
            'num_detections': num_detections
        }
        
        logger.info(f"Detected {num_detections} objects")
        
        return result
    except Exception as e:
        logger.error(f"EfficientDet detection failed: {str(e)}")
        logger.info("This may fail without internet connection or TF Hub access")
        return None

def detect_objects_faster_rcnn(image):
    """Object detection using Faster R-CNN"""
    try:
        logger.info("=" * 60)
        logger.info("Model 3: Faster R-CNN Inception ResNet V2")
        logger.info("=" * 60)
        
        # Load model
        model_url = "https://tfhub.dev/google/faster_rcnn/openimages_v4/inception_resnet_v2/1"
        logger.info(f"Loading model from {model_url}")
        
        detector = hub.load(model_url)
        logger.info("Model loaded successfully")
        
        # Convert image to tensor
        input_tensor = tf.convert_to_tensor(image)
        input_tensor = input_tensor[tf.newaxis, ...]
        
        # Run detection
        logger.info("Running detection...")
        detections = detector(input_tensor)
        
        # Extract results
        result = {
            'detection_boxes': detections['detection_boxes'][0].numpy(),
            'detection_classes': detections['detection_class_entities'][0].numpy(),
            'detection_scores': detections['detection_scores'][0].numpy(),
            'num_detections': len(detections['detection_scores'][0])
        }
        
        logger.info(f"Detected {result['num_detections']} objects")
        
        return result
    except Exception as e:
        logger.error(f"Faster R-CNN detection failed: {str(e)}")
        logger.info("This may fail without internet connection or TF Hub access")
        return None

def visualize_detections(image, detections, model_name, min_score=0.3):
    """Visualize detection results"""
    try:
        if detections is None:
            logger.warning(f"No detections to visualize for {model_name}")
            return
        
        logger.info(f"Visualizing detections for {model_name}")
        
        img_copy = image.copy()
        height, width = img_copy.shape[:2]
        
        # Filter by score threshold
        scores = detections['detection_scores']
        boxes = detections['detection_boxes']
        classes = detections['detection_classes']
        
        detected_objects = []
        
        for i in range(len(scores)):
            if scores[i] >= min_score:
                # Get box coordinates (ymin, xmin, ymax, xmax)
                ymin, xmin, ymax, xmax = boxes[i]
                
                # Convert to pixel coordinates
                left = int(xmin * width)
                top = int(ymin * height)
                right = int(xmax * width)
                bottom = int(ymax * height)
                
                # Get class name
                class_id = classes[i]
                if isinstance(class_id, bytes):
                    class_name = class_id.decode('utf-8')
                elif class_id < len(COCO_CLASSES):
                    class_name = COCO_CLASSES[class_id - 1]  # COCO classes are 1-indexed
                else:
                    class_name = f"Class {class_id}"
                
                score = scores[i]
                detected_objects.append((class_name, score))
                
                # Draw bounding box
                color = (np.random.randint(0, 255), 
                        np.random.randint(0, 255), 
                        np.random.randint(0, 255))
                
                cv2.rectangle(img_copy, (left, top), (right, bottom), color, 2)
                
                # Draw label
                label = f"{class_name}: {score:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Draw label background
                cv2.rectangle(img_copy, 
                            (left, top - label_size[1] - 10),
                            (left + label_size[0], top),
                            color, -1)
                
                cv2.putText(img_copy, label, (left, top - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                logger.info(f"Detected: {class_name} with score {score:.3f}")
        
        # Save visualization
        output_path = f'detections_{model_name.replace(" ", "_").lower()}.jpg'
        img_bgr = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, img_bgr)
        logger.info(f"Saved visualization to {output_path}")
        
        # Create matplotlib figure
        plt.figure(figsize=(12, 8))
        plt.imshow(img_copy)
        plt.title(f'{model_name} - Detected {len(detected_objects)} objects')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f'plot_{model_name.replace(" ", "_").lower()}.png', dpi=150)
        plt.close()
        
        return detected_objects
    
    except Exception as e:
        logger.error(f"Visualization failed: {str(e)}")
        raise

def compare_models(results_dict, image):
    """Compare detection results from different models"""
    try:
        logger.info("=" * 60)
        logger.info("Comparing Models")
        logger.info("=" * 60)
        
        # Create comparison visualization
        n_models = len([r for r in results_dict.values() if r is not None])
        if n_models == 0:
            logger.warning("No models succeeded, cannot create comparison")
            return
        
        fig, axes = plt.subplots(1, max(n_models, 1), figsize=(6 * n_models, 6))
        if n_models == 1:
            axes = [axes]
        
        idx = 0
        for model_name, detections in results_dict.items():
            if detections is not None:
                ax = axes[idx]
                img_copy = image.copy()
                
                # Draw detections
                scores = detections['detection_scores']
                boxes = detections['detection_boxes']
                
                height, width = img_copy.shape[:2]
                
                for i in range(min(10, len(scores))):  # Show top 10
                    if scores[i] >= 0.3:
                        ymin, xmin, ymax, xmax = boxes[i]
                        left = int(xmin * width)
                        top = int(ymin * height)
                        right = int(xmax * width)
                        bottom = int(ymax * height)
                        
                        cv2.rectangle(img_copy, (left, top), (right, bottom), 
                                    (0, 255, 0), 2)
                
                ax.imshow(img_copy)
                ax.set_title(f'{model_name}\n{detections["num_detections"]} detections')
                ax.axis('off')
                idx += 1
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=150)
        plt.close()
        
        logger.info("Model comparison saved")
        
        # Log summary
        logger.info("\nDetection Summary:")
        for model_name, detections in results_dict.items():
            if detections is not None:
                high_conf = sum(1 for s in detections['detection_scores'] if s >= 0.5)
                logger.info(f"{model_name}: {detections['num_detections']} total, "
                          f"{high_conf} with score >= 0.5")
    
    except Exception as e:
        logger.error(f"Model comparison failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting TensorFlow Hub Object Detection Tasks")
    logger.info("=" * 60)
    
    try:
        # Load image
        image = load_image(IMAGE_PATH)
        
        # Store results
        results = {}
        
        # Model 1: SSD MobileNet V2
        try:
            detections_ssd = detect_objects_ssd_mobilenet(image)
            results['SSD MobileNet V2'] = detections_ssd
            if detections_ssd:
                visualize_detections(image, detections_ssd, 'SSD MobileNet V2')
        except Exception as e:
            logger.error(f"SSD MobileNet V2 failed: {str(e)}")
            results['SSD MobileNet V2'] = None
        
        # Model 2: EfficientDet
        try:
            detections_eff = detect_objects_efficientdet(image)
            results['EfficientDet D0'] = detections_eff
            if detections_eff:
                visualize_detections(image, detections_eff, 'EfficientDet D0')
        except Exception as e:
            logger.error(f"EfficientDet failed: {str(e)}")
            results['EfficientDet D0'] = None
        
        # Model 3: Faster R-CNN (Note: uses different class labels)
        try:
            detections_rcnn = detect_objects_faster_rcnn(image)
            results['Faster R-CNN'] = detections_rcnn
            if detections_rcnn:
                visualize_detections(image, detections_rcnn, 'Faster R-CNN')
        except Exception as e:
            logger.error(f"Faster R-CNN failed: {str(e)}")
            results['Faster R-CNN'] = None
        
        # Compare models
        compare_models(results, image)
        
        logger.info("=" * 60)
        logger.info("All tasks completed!")
        logger.info("Note: Some models may fail without internet or TensorFlow Hub access")
        logger.info("=" * 60)
        print("All tasks completed! Check 11_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 11_logs.txt for details.")

if __name__ == "__main__":
    main()
