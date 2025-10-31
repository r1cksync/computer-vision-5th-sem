"""
Lab 12: Selective Search Algorithm using OpenCV
Date: Friday 31-Oct-2025
Objective: Learn about Selective Search Algorithm for object detection

Tasks:
1. Implement Selective Search with different modes (fast, quality)
2. Visualize region proposals
3. Filter proposals by size and aspect ratio
4. Compare different search strategies
"""

import cv2
import numpy as np
import logging
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import time

# Check if opencv-contrib-python is installed
try:
    # Try to access selective search
    test_ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    HAS_SELECTIVE_SEARCH = True
    del test_ss
except:
    HAS_SELECTIVE_SEARCH = False
    logging.warning("opencv-contrib-python not found. Using alternative region proposal method.")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('12_logs.txt', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"


def alternative_region_proposals(img, num_proposals=2000, fast_mode=True):
    """
    Alternative region proposal method when Selective Search is not available.
    Uses a combination of sliding windows and image segmentation.
    """
    h, w = img.shape[:2]
    proposals = []
    
    # Method 1: Multi-scale sliding windows
    if fast_mode:
        scales = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
        aspect_ratios = [0.7, 1.0, 1.4]
    else:
        scales = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        aspect_ratios = [0.5, 0.7, 0.85, 1.0, 1.15, 1.4, 1.7, 2.0]
    
    step_size = 20 if fast_mode else 10
    
    for scale in scales:
        for ratio in aspect_ratios:
            prop_w = int(w * scale)
            prop_h = int(prop_w / ratio) if ratio > 0 else prop_w
            
            if prop_h <= 0 or prop_h > h:
                continue
            
            for y in range(0, h - prop_h, step_size):
                for x in range(0, w - prop_w, step_size):
                    proposals.append([x, y, prop_w, prop_h])
    
    # Method 2: Edge-based proposals
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        x, y, w_cont, h_cont = cv2.boundingRect(contour)
        if w_cont > 10 and h_cont > 10:  # Minimum size
            proposals.append([x, y, w_cont, h_cont])
            
            # Add expanded versions
            expand_factors = [1.2, 1.5] if fast_mode else [1.1, 1.2, 1.3, 1.5, 1.7]
            for factor in expand_factors:
                exp_w = int(w_cont * factor)
                exp_h = int(h_cont * factor)
                exp_x = max(0, x - (exp_w - w_cont) // 2)
                exp_y = max(0, y - (exp_h - h_cont) // 2)
                
                if exp_x + exp_w <= w and exp_y + exp_h <= h:
                    proposals.append([exp_x, exp_y, exp_w, exp_h])
    
    # Method 3: Superpixel-based proposals (using watershed)
    if not fast_mode:
        # Apply watershed segmentation
        markers = np.zeros_like(gray, dtype=np.int32)
        
        # Create markers
        sure_bg = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
        dist_transform = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        markers = cv2.watershed(img, markers)
        
        # Get bounding boxes from watershed regions
        for marker_id in range(2, markers.max() + 1):
            mask = (markers == marker_id).astype(np.uint8)
            contours_ws, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours_ws:
                x, y, w_ws, h_ws = cv2.boundingRect(contour)
                if w_ws > 20 and h_ws > 20:
                    proposals.append([x, y, w_ws, h_ws])
    
    # Remove duplicates and limit number
    proposals = list(set(tuple(p) for p in proposals))
    proposals = [list(p) for p in proposals]
    
    # Shuffle and limit
    np.random.seed(42)
    np.random.shuffle(proposals)
    proposals = proposals[:num_proposals]
    
    return np.array(proposals)


def task1_selective_search_fast():
    """
    Task 1: Selective Search with Fast Mode
    Generates region proposals quickly with fewer regions
    """
    try:
        logging.info("=" * 60)
        logging.info("Task 1: Selective Search - Fast Mode")
        logging.info("=" * 60)
        
        # Load image
        img = cv2.imread(IMAGE_PATH)
        if img is None:
            raise ValueError(f"Could not load image from {IMAGE_PATH}")
        
        logging.info(f"Image loaded: {img.shape}")
        
        if HAS_SELECTIVE_SEARCH:
            # Create Selective Search Segmentation object
            ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            
            # Set input image
            ss.setBaseImage(img)
            
            # Switch to fast mode (fewer regions, faster computation)
            ss.switchToSelectiveSearchFast()
            
            # Run selective search
            logging.info("Running Selective Search in Fast mode...")
            start_time = time.time()
            rects = ss.process()
            elapsed_time = time.time() - start_time
        else:
            logging.info("Using alternative region proposal method (Fast mode)...")
            start_time = time.time()
            rects = alternative_region_proposals(img, num_proposals=2000, fast_mode=True)
            elapsed_time = time.time() - start_time
        
        logging.info(f"Selective Search completed in {elapsed_time:.2f} seconds")
        logging.info(f"Total number of region proposals: {len(rects)}")
        
        # Visualize top proposals
        img_copy = img.copy()
        num_show = 100  # Show top 100 proposals
        
        for i, rect in enumerate(rects[:num_show]):
            x, y, w, h = rect
            cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Save visualization
        output_path = "12_selective_search_fast.jpg"
        cv2.imwrite(output_path, img_copy)
        logging.info(f"Fast mode visualization saved: {output_path}")
        
        # Create detailed visualization with first 20 proposals
        fig, axes = plt.subplots(4, 5, figsize=(15, 12))
        fig.suptitle(f'Selective Search Fast Mode - Top 20 Proposals (Total: {len(rects)})', fontsize=16)
        
        for idx in range(20):
            if idx >= len(rects):
                break
            ax = axes[idx // 5, idx % 5]
            x, y, w, h = rects[idx]
            
            # Draw rectangle on copy
            img_viz = img.copy()
            cv2.rectangle(img_viz, (x, y), (x + w, y + h), (0, 255, 0), 3)
            
            # Convert BGR to RGB
            img_viz = cv2.cvtColor(img_viz, cv2.COLOR_BGR2RGB)
            ax.imshow(img_viz)
            ax.set_title(f'#{idx+1}: {w}x{h}', fontsize=10)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('12_fast_proposals_grid.jpg', dpi=100, bbox_inches='tight')
        plt.close('all')
        logging.info("Fast mode proposals grid saved")
        
        return rects
        
    except Exception as e:
        logging.error(f"Task 1 failed: {e}")
        raise


def task2_selective_search_quality():
    """
    Task 2: Selective Search with Quality Mode
    Generates more region proposals with higher quality
    """
    try:
        logging.info("=" * 60)
        logging.info("Task 2: Selective Search - Quality Mode")
        logging.info("=" * 60)
        
        # Load image
        img = cv2.imread(IMAGE_PATH)
        if img is None:
            raise ValueError(f"Could not load image from {IMAGE_PATH}")
        
        if HAS_SELECTIVE_SEARCH:
            # Create Selective Search Segmentation object
            ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            
            # Set input image
            ss.setBaseImage(img)
            
            # Switch to quality mode (more regions, slower but better quality)
            ss.switchToSelectiveSearchQuality()
            
            # Run selective search
            logging.info("Running Selective Search in Quality mode...")
            start_time = time.time()
            rects = ss.process()
            elapsed_time = time.time() - start_time
        else:
            logging.info("Using alternative region proposal method (Quality mode)...")
            start_time = time.time()
            rects = alternative_region_proposals(img, num_proposals=5000, fast_mode=False)
            elapsed_time = time.time() - start_time
        
        logging.info(f"Selective Search completed in {elapsed_time:.2f} seconds")
        logging.info(f"Total number of region proposals: {len(rects)}")
        
        # Visualize top proposals
        img_copy = img.copy()
        num_show = 100  # Show top 100 proposals
        
        for i, rect in enumerate(rects[:num_show]):
            x, y, w, h = rect
            cv2.rectangle(img_copy, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # Save visualization
        output_path = "12_selective_search_quality.jpg"
        cv2.imwrite(output_path, img_copy)
        logging.info(f"Quality mode visualization saved: {output_path}")
        
        # Create detailed visualization with first 20 proposals
        fig, axes = plt.subplots(4, 5, figsize=(15, 12))
        fig.suptitle(f'Selective Search Quality Mode - Top 20 Proposals (Total: {len(rects)})', fontsize=16)
        
        for idx in range(20):
            if idx >= len(rects):
                break
            ax = axes[idx // 5, idx % 5]
            x, y, w, h = rects[idx]
            
            # Draw rectangle on copy
            img_viz = img.copy()
            cv2.rectangle(img_viz, (x, y), (x + w, y + h), (255, 0, 0), 3)
            
            # Convert BGR to RGB
            img_viz = cv2.cvtColor(img_viz, cv2.COLOR_BGR2RGB)
            ax.imshow(img_viz)
            ax.set_title(f'#{idx+1}: {w}x{h}', fontsize=10)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('12_quality_proposals_grid.jpg', dpi=100, bbox_inches='tight')
        plt.close('all')
        logging.info("Quality mode proposals grid saved")
        
        return rects
        
    except Exception as e:
        logging.error(f"Task 2 failed: {e}")
        raise


def task3_filter_proposals():
    """
    Task 3: Filter Proposals by Size and Aspect Ratio
    Apply filtering criteria to reduce number of proposals
    """
    try:
        logging.info("=" * 60)
        logging.info("Task 3: Filter Region Proposals")
        logging.info("=" * 60)
        
        # Load image
        img = cv2.imread(IMAGE_PATH)
        if img is None:
            raise ValueError(f"Could not load image from {IMAGE_PATH}")
        
        h, w = img.shape[:2]
        
        if HAS_SELECTIVE_SEARCH:
            # Create Selective Search Segmentation object
            ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            ss.setBaseImage(img)
            ss.switchToSelectiveSearchFast()
            
            # Get proposals
            logging.info("Generating proposals...")
            rects = ss.process()
        else:
            logging.info("Generating proposals using alternative method...")
            rects = alternative_region_proposals(img, num_proposals=2000, fast_mode=True)
        logging.info(f"Total proposals before filtering: {len(rects)}")
        
        # Define filtering criteria
        min_size = 20  # Minimum width or height
        max_size_ratio = 0.8  # Maximum size relative to image
        min_aspect_ratio = 0.3  # Minimum aspect ratio (w/h or h/w)
        max_aspect_ratio = 3.0  # Maximum aspect ratio
        
        # Filter proposals
        filtered_rects = []
        for rect in rects:
            x, y, rect_w, rect_h = rect
            
            # Check size constraints
            if rect_w < min_size or rect_h < min_size:
                continue
            if rect_w > w * max_size_ratio or rect_h > h * max_size_ratio:
                continue
            
            # Check aspect ratio
            aspect_ratio = rect_w / rect_h if rect_h > 0 else 0
            if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
                continue
            
            filtered_rects.append(rect)
        
        logging.info(f"Proposals after filtering: {len(filtered_rects)}")
        logging.info(f"Filter criteria:")
        logging.info(f"  - Min size: {min_size}px")
        logging.info(f"  - Max size ratio: {max_size_ratio}")
        logging.info(f"  - Aspect ratio range: {min_aspect_ratio} - {max_aspect_ratio}")
        
        # Visualize filtered proposals
        img_before = img.copy()
        img_after = img.copy()
        
        # Draw first 50 proposals before filtering
        for rect in rects[:50]:
            x, y, rect_w, rect_h = rect
            cv2.rectangle(img_before, (x, y), (x + rect_w, y + rect_h), (0, 255, 0), 2)
        
        # Draw first 50 proposals after filtering
        for rect in filtered_rects[:50]:
            x, y, rect_w, rect_h = rect
            cv2.rectangle(img_after, (x, y), (x + rect_w, y + rect_h), (255, 0, 0), 2)
        
        # Save comparison
        comparison = np.hstack([img_before, img_after])
        cv2.imwrite('12_filtered_proposals_comparison.jpg', comparison)
        logging.info("Filtered proposals comparison saved")
        
        # Create statistics visualization
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Size distribution before filtering
        sizes_before = [rect[2] * rect[3] for rect in rects]
        axes[0, 0].hist(sizes_before, bins=50, color='green', alpha=0.7)
        axes[0, 0].set_title('Area Distribution - Before Filtering')
        axes[0, 0].set_xlabel('Area (pixels)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_xlim(0, w * h)
        
        # Size distribution after filtering
        sizes_after = [rect[2] * rect[3] for rect in filtered_rects]
        axes[0, 1].hist(sizes_after, bins=50, color='blue', alpha=0.7)
        axes[0, 1].set_title('Area Distribution - After Filtering')
        axes[0, 1].set_xlabel('Area (pixels)')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_xlim(0, w * h)
        
        # Aspect ratio distribution before filtering
        aspects_before = [rect[2] / rect[3] if rect[3] > 0 else 0 for rect in rects]
        axes[1, 0].hist(aspects_before, bins=50, color='green', alpha=0.7, range=(0, 5))
        axes[1, 0].set_title('Aspect Ratio Distribution - Before Filtering')
        axes[1, 0].set_xlabel('Aspect Ratio (w/h)')
        axes[1, 0].set_ylabel('Count')
        
        # Aspect ratio distribution after filtering
        aspects_after = [rect[2] / rect[3] if rect[3] > 0 else 0 for rect in filtered_rects]
        axes[1, 1].hist(aspects_after, bins=50, color='blue', alpha=0.7, range=(0, 5))
        axes[1, 1].set_title('Aspect Ratio Distribution - After Filtering')
        axes[1, 1].set_xlabel('Aspect Ratio (w/h)')
        axes[1, 1].set_ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('12_filtering_statistics.jpg', dpi=100, bbox_inches='tight')
        plt.close('all')
        logging.info("Filtering statistics saved")
        
        return filtered_rects
        
    except Exception as e:
        logging.error(f"Task 3 failed: {e}")
        raise


def task4_compare_strategies():
    """
    Task 4: Compare Different Selective Search Strategies
    Compare Fast vs Quality mode in terms of speed and number of proposals
    """
    try:
        logging.info("=" * 60)
        logging.info("Task 4: Compare Selective Search Strategies")
        logging.info("=" * 60)
        
        # Load image
        img = cv2.imread(IMAGE_PATH)
        if img is None:
            raise ValueError(f"Could not load image from {IMAGE_PATH}")
        
        results = {}
        
        if HAS_SELECTIVE_SEARCH:
            # Test Fast mode
            ss_fast = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            ss_fast.setBaseImage(img)
            ss_fast.switchToSelectiveSearchFast()
            
            logging.info("Testing Fast mode...")
            start_time = time.time()
            rects_fast = ss_fast.process()
            time_fast = time.time() - start_time
            results['fast'] = {'time': time_fast, 'count': len(rects_fast), 'rects': rects_fast}
            logging.info(f"Fast mode: {len(rects_fast)} proposals in {time_fast:.2f}s")
            
            # Test Quality mode
            ss_quality = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            ss_quality.setBaseImage(img)
            ss_quality.switchToSelectiveSearchQuality()
            
            logging.info("Testing Quality mode...")
            start_time = time.time()
            rects_quality = ss_quality.process()
            time_quality = time.time() - start_time
            results['quality'] = {'time': time_quality, 'count': len(rects_quality), 'rects': rects_quality}
            logging.info(f"Quality mode: {len(rects_quality)} proposals in {time_quality:.2f}s")
        else:
            # Use alternative method
            logging.info("Testing Fast mode (alternative method)...")
            start_time = time.time()
            rects_fast = alternative_region_proposals(img, num_proposals=2000, fast_mode=True)
            time_fast = time.time() - start_time
            results['fast'] = {'time': time_fast, 'count': len(rects_fast), 'rects': rects_fast}
            logging.info(f"Fast mode: {len(rects_fast)} proposals in {time_fast:.2f}s")
            
            logging.info("Testing Quality mode (alternative method)...")
            start_time = time.time()
            rects_quality = alternative_region_proposals(img, num_proposals=5000, fast_mode=False)
            time_quality = time.time() - start_time
            results['quality'] = {'time': time_quality, 'count': len(rects_quality), 'rects': rects_quality}
            logging.info(f"Quality mode: {len(rects_quality)} proposals in {time_quality:.2f}s")
        
        # Create comparison visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Fast mode - first 50 proposals
        img_fast = img.copy()
        for rect in rects_fast[:50]:
            x, y, w, h = rect
            cv2.rectangle(img_fast, (x, y), (x + w, y + h), (0, 255, 0), 2)
        img_fast = cv2.cvtColor(img_fast, cv2.COLOR_BGR2RGB)
        axes[0, 0].imshow(img_fast)
        axes[0, 0].set_title(f'Fast Mode - Top 50 Proposals\nTotal: {len(rects_fast)}, Time: {time_fast:.2f}s')
        axes[0, 0].axis('off')
        
        # Quality mode - first 50 proposals
        img_quality = img.copy()
        for rect in rects_quality[:50]:
            x, y, w, h = rect
            cv2.rectangle(img_quality, (x, y), (x + w, y + h), (255, 0, 0), 2)
        img_quality = cv2.cvtColor(img_quality, cv2.COLOR_BGR2RGB)
        axes[0, 1].imshow(img_quality)
        axes[0, 1].set_title(f'Quality Mode - Top 50 Proposals\nTotal: {len(rects_quality)}, Time: {time_quality:.2f}s')
        axes[0, 1].axis('off')
        
        # Comparison bar chart - Number of proposals
        modes = ['Fast', 'Quality']
        counts = [results['fast']['count'], results['quality']['count']]
        axes[1, 0].bar(modes, counts, color=['green', 'blue'], alpha=0.7)
        axes[1, 0].set_ylabel('Number of Proposals')
        axes[1, 0].set_title('Proposal Count Comparison')
        for i, (mode, count) in enumerate(zip(modes, counts)):
            axes[1, 0].text(i, count, str(count), ha='center', va='bottom')
        
        # Comparison bar chart - Computation time
        times = [results['fast']['time'], results['quality']['time']]
        axes[1, 1].bar(modes, times, color=['green', 'blue'], alpha=0.7)
        axes[1, 1].set_ylabel('Time (seconds)')
        axes[1, 1].set_title('Computation Time Comparison')
        for i, (mode, time_val) in enumerate(zip(modes, times)):
            axes[1, 1].text(i, time_val, f'{time_val:.2f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('12_strategy_comparison.jpg', dpi=100, bbox_inches='tight')
        plt.close('all')
        logging.info("Strategy comparison visualization saved")
        
        # Log summary
        logging.info("\nComparison Summary:")
        logging.info(f"Fast Mode:")
        logging.info(f"  - Proposals: {results['fast']['count']}")
        logging.info(f"  - Time: {results['fast']['time']:.2f}s")
        logging.info(f"  - Speed: {results['fast']['count'] / results['fast']['time']:.1f} proposals/sec")
        logging.info(f"Quality Mode:")
        logging.info(f"  - Proposals: {results['quality']['count']}")
        logging.info(f"  - Time: {results['quality']['time']:.2f}s")
        logging.info(f"  - Speed: {results['quality']['count'] / results['quality']['time']:.1f} proposals/sec")
        
        speed_ratio = results['fast']['time'] / results['quality']['time']
        count_ratio = results['quality']['count'] / results['fast']['count']
        logging.info(f"\nQuality mode generates {count_ratio:.2f}x more proposals")
        logging.info(f"Fast mode is {1/speed_ratio:.2f}x faster")
        
        return results
        
    except Exception as e:
        logging.error(f"Task 4 failed: {e}")
        raise


def main():
    """Main execution function"""
    try:
        logging.info("=" * 60)
        logging.info("Lab 12: Selective Search Algorithm")
        logging.info("=" * 60)
        
        if HAS_SELECTIVE_SEARCH:
            logging.info("Using OpenCV Selective Search (opencv-contrib-python)")
        else:
            logging.info("Using Alternative Region Proposal Method")
            logging.info("Note: Install opencv-contrib-python for true Selective Search")
            logging.info("Command: pip install opencv-contrib-python")
        
        # Check if image exists
        if not Path(IMAGE_PATH).exists():
            logging.warning(f"Image not found at {IMAGE_PATH}")
            logging.info("Creating a synthetic test image...")
            # Create a synthetic image with multiple objects
            img = np.ones((400, 600, 3), dtype=np.uint8) * 255
            
            # Draw some colored rectangles
            cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)
            cv2.rectangle(img, (200, 100), (350, 250), (0, 255, 0), -1)
            cv2.rectangle(img, (400, 200), (550, 350), (0, 0, 255), -1)
            
            # Draw some circles
            cv2.circle(img, (100, 300), 50, (255, 255, 0), -1)
            cv2.circle(img, (500, 100), 40, (255, 0, 255), -1)
            
            # Save synthetic image
            cv2.imwrite(IMAGE_PATH, img)
            logging.info(f"Synthetic image saved to {IMAGE_PATH}")
        
        # Run all tasks
        logging.info("\nStarting Task 1...")
        rects_fast = task1_selective_search_fast()
        
        logging.info("\nStarting Task 2...")
        rects_quality = task2_selective_search_quality()
        
        logging.info("\nStarting Task 3...")
        filtered_rects = task3_filter_proposals()
        
        logging.info("\nStarting Task 4...")
        comparison_results = task4_compare_strategies()
        
        logging.info("=" * 60)
        logging.info("All tasks completed successfully!")
        logging.info("=" * 60)
        logging.info("\nGenerated outputs:")
        logging.info("  - 12_selective_search_fast.jpg")
        logging.info("  - 12_selective_search_quality.jpg")
        logging.info("  - 12_fast_proposals_grid.jpg")
        logging.info("  - 12_quality_proposals_grid.jpg")
        logging.info("  - 12_filtered_proposals_comparison.jpg")
        logging.info("  - 12_filtering_statistics.jpg")
        logging.info("  - 12_strategy_comparison.jpg")
        logging.info("  - 12_logs.txt")
        logging.info("=" * 60)
        
        print("\nAll tasks completed! Check 12_logs.txt for details.")
        
    except Exception as e:
        logging.error(f"Program failed: {e}")
        print(f"\nError: {e}")
        print("Check 12_logs.txt for details.")
        raise


if __name__ == "__main__":
    main()
