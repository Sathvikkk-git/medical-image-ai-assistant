import tensorflow as tf
import numpy as np
import cv2
import os

# --- Configuration (Must match your training script) ---
MODEL_PATH = 'models/lung_xray_diagnosis_model.h5'
IMG_HEIGHT, IMG_WIDTH = 224, 224
# Classes in the exact order they were encoded during training
CLASSES = ['NORMAL', 'Viral Pneumonia', 'COVID', 'Lung Opacity']

def preprocess_image(image_path):
    """
    Loads and preprocesses an image for the model.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return None

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}. Check file corruption or path.")
        return None

    # Convert to RGB (CV2 loads as BGR by default)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))

    # Normalize pixel values to [0, 1]
    img = img.astype('float32') / 255.0

    # Add batch dimension (model expects shape [batch_size, height, width, channels])
    img = np.expand_dims(img, axis=0) # Shape becomes (1, 224, 224, 3)

    return img

def predict_lung_xray(model, image_path):
    """
    Loads an image, preprocesses it, and makes a prediction using the model.
    """
    preprocessed_img = preprocess_image(image_path)
    if preprocessed_img is None:
        return None

    predictions = model.predict(preprocessed_img)
    
    # Get the class with the highest probability
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class_name = CLASSES[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx] * 100

    print(f"\n--- Prediction for: {os.path.basename(image_path)} ---")
    print(f"Predicted Condition: {predicted_class_name} (Confidence: {confidence:.2f}%)")
    print("\nAll Class Probabilities:")
    for i, prob in enumerate(predictions[0]):
        print(f"  {CLASSES[i]}: {prob * 100:.2f}%")
    
    return {"predicted_class": predicted_class_name, "confidence": confidence, "probabilities": predictions[0]}


if __name__ == "__main__":
    print("Loading the trained Lung X-ray model...")
    try:
        loaded_model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model from {MODEL_PATH}: {e}")
        print("Please ensure the model is trained and saved in the correct path.")
        exit()

    # --- Test with some example images ---
    # IMPORTANT: Replace these with paths to YOUR actual images
    # Make sure these paths are correct for your system relative to where you run the script
    example_images = [
        "path/to/your/lung_xray/normal/example_normal.jpeg",
        "path/to/your/lung_xray/opacity/example_opacity.jpeg",
    ]

    for img_path in example_images:
        predict_lung_xray(loaded_model, img_path)

    print("\nManual testing complete. You can modify 'example_images' list to test other files.")