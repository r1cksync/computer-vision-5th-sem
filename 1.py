"""
Task 1: Pillow Image Processing Tasks
Date: Friday 25-July-2025
"""

import logging
from PIL import Image, ImageFilter, ImageEnhance, ImageOps, ImageDraw, ImageFont, ImageSequence
import requests
import tarfile
import io
import os
from pathlib import Path

# Setup logging
logging.basicConfig(
    filename='1_logs.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

logger = logging.getLogger(__name__)

# Image path
IMAGE_PATH = r"C:\Users\user\Downloads\pepe-png-bbtgx0d9p4xh0c5e.jpg"

def task1_image_class():
    """1. Using the image class"""
    try:
        logger.info("Task 1: Using the image class")
        img = Image.open(IMAGE_PATH)
        logger.info(f"Image format: {img.format}")
        logger.info(f"Image size: {img.size}")
        logger.info(f"Image mode: {img.mode}")
        logger.info("Task 1 completed successfully")
        return img
    except Exception as e:
        logger.error(f"Task 1 failed: {str(e)}")
        raise

def task2_convert_to_jpeg(img):
    """2. Converting to JPEG"""
    try:
        logger.info("Task 2: Converting to JPEG")
        output_path = "output_converted.jpg"
        img.convert('RGB').save(output_path, 'JPEG')
        logger.info(f"Image saved as JPEG: {output_path}")
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {str(e)}")
        raise

def task3_create_thumbnail(img):
    """3. Create JPEG thumbnail"""
    try:
        logger.info("Task 3: Creating JPEG thumbnail")
        thumbnail = img.copy()
        thumbnail.thumbnail((128, 128))
        thumbnail.save("thumbnail.jpg", "JPEG")
        logger.info(f"Thumbnail created with size: {thumbnail.size}")
        logger.info("Task 3 completed successfully")
    except Exception as e:
        logger.error(f"Task 3 failed: {str(e)}")
        raise

def task4_identify_image():
    """4. Identify image file"""
    try:
        logger.info("Task 4: Identifying image file")
        with Image.open(IMAGE_PATH) as img:
            logger.info(f"Format: {img.format}, Size: {img.size}, Mode: {img.mode}")
        logger.info("Task 4 completed successfully")
    except Exception as e:
        logger.error(f"Task 4 failed: {str(e)}")
        raise

def task5_cutting_pasting_merging(img):
    """5. Cutting, pasting, merging images"""
    try:
        logger.info("Task 5: Cutting, pasting, merging images")
        # Cutting (cropping)
        width, height = img.size
        box = (width//4, height//4, 3*width//4, 3*height//4)
        cropped = img.crop(box)
        cropped.save("cropped.jpg")
        logger.info(f"Cropped image saved with size: {cropped.size}")
        
        # Pasting
        img_copy = img.copy()
        img_copy.paste(cropped, (0, 0))
        img_copy.save("pasted.jpg")
        logger.info("Pasted image saved")
        
        # Merging channels
        r, g, b = img.convert('RGB').split()
        merged = Image.merge('RGB', (b, g, r))  # Swap red and blue
        merged.save("merged_channels.jpg")
        logger.info("Merged channels image saved")
        logger.info("Task 5 completed successfully")
    except Exception as e:
        logger.error(f"Task 5 failed: {str(e)}")
        raise

def task6_geometrical_transformation(img):
    """6. Geometrical transformation"""
    try:
        logger.info("Task 6: Geometrical transformation")
        # Rotate
        rotated = img.rotate(45)
        rotated.save("rotated.jpg")
        logger.info("Rotated image saved")
        
        # Transpose
        flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
        flipped.save("flipped.jpg")
        logger.info("Flipped image saved")
        
        # Resize
        resized = img.resize((img.width // 2, img.height // 2))
        resized.save("resized.jpg")
        logger.info(f"Resized image saved with size: {resized.size}")
        logger.info("Task 6 completed successfully")
    except Exception as e:
        logger.error(f"Task 6 failed: {str(e)}")
        raise

def task7_colour_transformation(img):
    """7. Colour transformation"""
    try:
        logger.info("Task 7: Colour transformation")
        # Convert to grayscale
        gray = img.convert('L')
        gray.save("grayscale.jpg")
        logger.info("Grayscale image saved")
        
        # Convert to RGB if needed
        rgb = img.convert('RGB')
        rgb.save("rgb.jpg")
        logger.info("RGB image saved")
        logger.info("Task 7 completed successfully")
    except Exception as e:
        logger.error(f"Task 7 failed: {str(e)}")
        raise

def task8_applying_filters(img):
    """8. Applying Filters"""
    try:
        logger.info("Task 8: Applying Filters")
        # BLUR
        blurred = img.filter(ImageFilter.BLUR)
        blurred.save("blurred.jpg")
        logger.info("Blurred image saved")
        
        # CONTOUR
        contour = img.filter(ImageFilter.CONTOUR)
        contour.save("contour.jpg")
        logger.info("Contour image saved")
        
        # SHARPEN
        sharpened = img.filter(ImageFilter.SHARPEN)
        sharpened.save("sharpened.jpg")
        logger.info("Sharpened image saved")
        
        # EDGE_ENHANCE
        edge = img.filter(ImageFilter.EDGE_ENHANCE)
        edge.save("edge_enhanced.jpg")
        logger.info("Edge enhanced image saved")
        logger.info("Task 8 completed successfully")
    except Exception as e:
        logger.error(f"Task 8 failed: {str(e)}")
        raise

def task9_point_operations(img):
    """9. Point Operations"""
    try:
        logger.info("Task 9: Point Operations")
        # Apply point operation (multiply all pixel values by 1.5)
        img_rgb = img.convert('RGB')
        result = img_rgb.point(lambda p: p * 1.5)
        result.save("point_operation.jpg")
        logger.info("Point operation applied and saved")
        logger.info("Task 9 completed successfully")
    except Exception as e:
        logger.error(f"Task 9 failed: {str(e)}")
        raise

def task10_enhancing_images(img):
    """10. Enhancing Images"""
    try:
        logger.info("Task 10: Enhancing Images")
        # Brightness
        enhancer = ImageEnhance.Brightness(img)
        bright = enhancer.enhance(1.5)
        bright.save("brightness_enhanced.jpg")
        logger.info("Brightness enhanced image saved")
        
        # Contrast
        enhancer = ImageEnhance.Contrast(img)
        contrast = enhancer.enhance(1.5)
        contrast.save("contrast_enhanced.jpg")
        logger.info("Contrast enhanced image saved")
        
        # Color
        enhancer = ImageEnhance.Color(img)
        color = enhancer.enhance(1.5)
        color.save("color_enhanced.jpg")
        logger.info("Color enhanced image saved")
        
        # Sharpness
        enhancer = ImageEnhance.Sharpness(img)
        sharp = enhancer.enhance(2.0)
        sharp.save("sharpness_enhanced.jpg")
        logger.info("Sharpness enhanced image saved")
        logger.info("Task 10 completed successfully")
    except Exception as e:
        logger.error(f"Task 10 failed: {str(e)}")
        raise

def task11_image_sequences():
    """11. Image Sequences (works with GIF)"""
    try:
        logger.info("Task 11: Image Sequences")
        # Create a simple animated GIF
        images = []
        img = Image.open(IMAGE_PATH)
        for angle in range(0, 360, 45):
            rotated = img.rotate(angle)
            images.append(rotated)
        
        images[0].save('animated.gif', save_all=True, append_images=images[1:], 
                      duration=200, loop=0)
        logger.info("Animated GIF created with image sequence")
        logger.info("Task 11 completed successfully")
    except Exception as e:
        logger.error(f"Task 11 failed: {str(e)}")
        raise

def task12_printing_as_pdf(img):
    """12. Printing images as PDF"""
    try:
        logger.info("Task 12: Printing images as PDF")
        img_rgb = img.convert('RGB')
        img_rgb.save("output.pdf", "PDF", resolution=100.0)
        logger.info("Image saved as PDF")
        logger.info("Task 12 completed successfully")
    except Exception as e:
        logger.error(f"Task 12 failed: {str(e)}")
        raise

def task13_reading_from_binary():
    """13. Reading from Binary data"""
    try:
        logger.info("Task 13: Reading from Binary data")
        with open(IMAGE_PATH, 'rb') as f:
            binary_data = f.read()
        
        img = Image.open(io.BytesIO(binary_data))
        img.save("from_binary.jpg")
        logger.info("Image read from binary data and saved")
        logger.info("Task 13 completed successfully")
    except Exception as e:
        logger.error(f"Task 13 failed: {str(e)}")
        raise

def task14_reading_from_url():
    """14. Reading from URL"""
    try:
        logger.info("Task 14: Reading from URL")
        # Using a sample image URL
        url = "https://www.python.org/static/community_logos/python-logo.png"
        response = requests.get(url, timeout=10)
        img = Image.open(io.BytesIO(response.content))
        img.save("from_url.jpg")
        logger.info(f"Image downloaded from URL and saved")
        logger.info("Task 14 completed successfully")
    except Exception as e:
        logger.error(f"Task 14 failed: {str(e)}")
        raise

def task15_reading_from_tar():
    """15. Reading from tar archive"""
    try:
        logger.info("Task 15: Reading from tar archive")
        # Create a tar file first
        with tarfile.open("images.tar", "w") as tar:
            tar.add(IMAGE_PATH, arcname="image.jpg")
        
        # Read from tar
        with tarfile.open("images.tar", "r") as tar:
            member = tar.getmembers()[0]
            f = tar.extractfile(member)
            img = Image.open(f)
            img.save("from_tar.jpg")
        logger.info("Image read from tar archive and saved")
        logger.info("Task 15 completed successfully")
    except Exception as e:
        logger.error(f"Task 15 failed: {str(e)}")
        raise

def task16_batch_processing():
    """16. Batch processing"""
    try:
        logger.info("Task 16: Batch processing")
        # Create output directory
        os.makedirs("batch_output", exist_ok=True)
        
        # Process the image in different ways
        img = Image.open(IMAGE_PATH)
        operations = {
            'thumbnail': lambda x: x.copy().thumbnail((100, 100)) or x,
            'grayscale': lambda x: x.convert('L'),
            'blur': lambda x: x.filter(ImageFilter.BLUR),
            'rotate': lambda x: x.rotate(90)
        }
        
        for name, operation in operations.items():
            result = operation(img.copy())
            output_path = f"batch_output/{name}.jpg"
            result.save(output_path)
            logger.info(f"Batch processed: {name}")
        
        logger.info("Task 16 completed successfully")
    except Exception as e:
        logger.error(f"Task 16 failed: {str(e)}")
        raise

def main():
    logger.info("=" * 60)
    logger.info("Starting Pillow Image Processing Tasks")
    logger.info("=" * 60)
    
    try:
        # Task 1
        img = task1_image_class()
        
        # Task 2
        task2_convert_to_jpeg(img)
        
        # Task 3
        task3_create_thumbnail(img)
        
        # Task 4
        task4_identify_image()
        
        # Task 5
        task5_cutting_pasting_merging(img)
        
        # Task 6
        task6_geometrical_transformation(img)
        
        # Task 7
        task7_colour_transformation(img)
        
        # Task 8
        task8_applying_filters(img)
        
        # Task 9
        task9_point_operations(img)
        
        # Task 10
        task10_enhancing_images(img)
        
        # Task 11
        task11_image_sequences()
        
        # Task 12
        task12_printing_as_pdf(img)
        
        # Task 13
        task13_reading_from_binary()
        
        # Task 14
        task14_reading_from_url()
        
        # Task 15
        task15_reading_from_tar()
        
        # Task 16
        task16_batch_processing()
        
        logger.info("=" * 60)
        logger.info("All tasks completed successfully!")
        logger.info("=" * 60)
        print("All tasks completed successfully! Check 1_logs.txt for details.")
        
    except Exception as e:
        logger.error(f"Program failed: {str(e)}")
        print(f"Program failed: {str(e)}. Check 1_logs.txt for details.")

if __name__ == "__main__":
    main()
