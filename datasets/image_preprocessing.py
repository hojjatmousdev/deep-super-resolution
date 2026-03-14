import os
import cv2
import numpy as np

def load_image_pair(hr_path, scale=2):
    """Loads a high-res image and generates its low-res counterpart."""
    hr_img = cv2.imread(hr_path)
    if hr_img is None:
        return None, None
    
    # Resize to ensure dimensions are divisible by scale
    h, w = hr_img.shape[:2]
    hr_img = hr_img[0:h - (h % scale), 0:w - (w % scale)]
    
    # Generate low-res image via bicubic downsampling
    lr_img = cv2.resize(hr_img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
    
    return lr_img, hr_img

def normalize_image(img):
    """Normalizes image pixel values to [0, 1]."""
    return img.astype(np.float32) / 255.0

if __name__ == "__main__":
    print("Image Preprocessing Module ready.")
