import tensorflow as tf
from tensorflow.keras import layers, models

def build_srcnn(input_shape=(None, None, 3)):
    """
    Implements the Super-Resolution Convolutional Neural Network (SRCNN).
    Architecture: 9-1-5 configuration.
    """
    model = models.Sequential([
        # Patch extraction and representation
        layers.Conv2D(64, (9, 9), activation='relu', padding='same', input_shape=input_shape),
        # Non-linear mapping
        layers.Conv2D(32, (1, 1), activation='relu', padding='same'),
        # Reconstruction
        layers.Conv2D(3, (5, 5), padding='same')
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
    return model

if __name__ == "__main__":
    srcnn = build_srcnn()
    srcnn.summary()
    print("SRCNN Architecture defined.")
