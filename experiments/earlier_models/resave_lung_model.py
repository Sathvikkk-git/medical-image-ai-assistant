import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50V2
import os

print(f"TensorFlow version in current environment: {tf.__version__}")

# --- Model Configuration based on your provided training script ---
IMG_HEIGHT, IMG_WIDTH = 224, 224
IMG_CHANNELS = 3
NUM_CLASSES = 4 # Based on CLASSES = ['NORMAL', 'Viral Pneumonia', 'COVID', 'Lung Opacity']

# --- Path to your ORIGINAL model file (which contains the weights) ---
# Assuming 'lung_xray_resnet50v2_model.h5' is inside the 'models' subfolder,
# AND you are running this script from the parent directory (medical_diagnosis_app).
original_weights_path = 'models/lung_xray_resnet50v2_model.h5'

# --- Define the new path for the re-saved model ---
new_model_path = 'lung_xray_resnet50v2_model_tf2.15_resaved.h5'

print(f"Attempting to rebuild and re-save model using {tf.__version__}")

try:
    # 1. Rebuild the base ResNet50V2 architecture exactly as in your training script
    # Use pooling='avg' as defined in your base_model loading
    base_model = ResNet50V2(
        include_top=False,
        weights=None, # We'll load our custom weights from your .h5 file
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
        pooling='avg' # Matches your original code
    )

    # 2. Add your custom top layers exactly as in your training script
    x = base_model.output # This is the output of the base_model after 'avg' pooling
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    predictions = Dense(NUM_CLASSES, activation='softmax')(x)

    # 3. Create the full model instance
    model = Model(inputs=base_model.input, outputs=predictions)

    # Print model summary to ensure architecture looks correct
    print("\n--- Rebuilt Model Summary ---")
    model.summary()
    print("-----------------------------")

    # 4. Load the weights from your original .h5 file into this new architecture
    if not os.path.exists(original_weights_path):
        print(f"Error: Original weights file not found at {original_weights_path}")
        print("Please ensure 'original_weights_path' is set correctly and the file exists relative to where you run this script.")
        print("It should be in your 'medical_diagnosis_app/models/' folder.")
    else:
        print(f"Loading weights from: {original_weights_path}")
        # When loading weights into a new model, compile=False is appropriate
        # but here we build the model, so we directly load weights.
        model.load_weights(original_weights_path)
        print("Weights loaded successfully into the rebuilt model.")

        # 5. Save the newly constructed model in the current TF 2.15.0 compatible format
        print(f"Saving the rebuilt model to: {new_model_path}")
        # Note: This will save the new .h5 file directly in your medical_diagnosis_app root folder.
        model.save(new_model_path)
        print("Model successfully re-saved!")

except Exception as e:
    print(f"An error occurred during model rebuilding/re-saving: {e}")
    print("Please ensure your original 'lung_xray_resnet50v2_model.h5' is correctly placed.")
    print("If the error persists, there might be a subtle difference in environment dependencies or the original model's save format.")