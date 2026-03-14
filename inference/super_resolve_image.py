import cv2
import numpy as np
import tensorflow as tf

def resolve_image(image_path, model):
    """Applies super-resolution to a single image."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Pre-scale image (SRCNN usually expects pre-upsampled input)
    # This is a common practice for some SR models
    h, w = img.shape[:2]
    upscaled_lr = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    
    input_tensor = upscaled_lr.astype(np.float32) / 255.0
    input_tensor = np.expand_dims(input_tensor, axis=0)
    
    sr_output = model.predict(input_tensor)[0]
    sr_output = (sr_output * 255.0).clip(0, 255).astype(np.uint8)
    
    return sr_output

if __name__ == "__main__":
    print("Inference Module loaded. Ready for image enhancement.")
