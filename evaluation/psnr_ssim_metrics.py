import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def compute_metrics(img1, img2):
    """Computes PSNR and SSIM between two images."""
    # Ensure images are in the same format
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
    p_val = psnr(img1, img2, data_range=255)
    s_val = ssim(img1, img2, channel_axis=2, data_range=255)
    
    return {"psnr": p_val, "ssim": s_val}

if __name__ == "__main__":
    print("Quality Metrics Module loaded.")
