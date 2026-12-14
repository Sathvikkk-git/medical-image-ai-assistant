"""
Evaluates the router on every image in secondary_data/ (originally pretest.py).

Run from the repository root:   python scripts/evaluate_router_on_secondary_data.py
Expects data in:                secondary_data/<brain_ct|brain_mri|lung_ct|lung_xray>/<class>/
Produces:                       printed classification report + confusion matrix
See docs/TRAINING.md and docs/MODELS.md for details.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # use Keras 2 (tf-keras) when running on TensorFlow >= 2.16

import os
from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import the necessary preprocessing function for EfficientNetV2
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as efficientnet_v2_preprocess_input # <--- ADD THIS LINE


# --- Configuration ---
secondary_data_base_path = 'secondary_data' # <--- IMPORTANT: SET THIS TO YOUR ACTUAL PATH
model_path = 'models/router_efficientnetv2b0.h5' # <--- Verify this path and extension

# Image dimensions used during primary model's training
IMG_HEIGHT = 224
IMG_WIDTH = 224

# Define the *output classes of your primary classifier* and their indices.
# These MUST match the order/mapping used during your EfficientNetV2B0 training.
primary_classifier_output_classes = ['brainct', 'brainmri', 'lungct', 'lungxray']
primary_class_indices_map = {label: i for i, label in enumerate(primary_classifier_output_classes)}

# --- Load Model ---
print(f"Loading model from: {model_path}")
try:
    model = load_model(model_path)
    print("Primary Classifier Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please check the model_path and ensure the model file exists.")
    exit() # Exit if model can't be loaded

# --- Prepare for Evaluation ---
true_primary_labels = []
predicted_primary_labels = []
image_filepaths = [] # Optional: Store paths for debugging if needed

print(f"\nStarting evaluation on secondary data from: {secondary_data_base_path}")

# --- Iterate and Predict ---
# Iterate through the top-level directories in secondary_data_base_path
# These correspond to the primary categories for your primary classifier
for primary_category_dir in os.listdir(secondary_data_base_path):
    primary_category_full_path = os.path.join(secondary_data_base_path, primary_category_dir)

    if not os.path.isdir(primary_category_full_path):
        continue # Skip non-directory files

    # Map the folder name to the primary classifier's expected class index
    # This is critical. Ensure this logic correctly assigns the true primary label.
    true_class_name_for_primary_classifier = None
    if 'brain_ct' in primary_category_dir.lower():
        true_class_name_for_primary_classifier = 'brainct'
    elif 'brain_mri' in primary_category_dir.lower():
        true_class_name_for_primary_classifier = 'brainmri'
    elif 'lung_ct' in primary_category_dir.lower():
        true_class_name_for_primary_classifier = 'lungct'
    elif 'lung_xray' in primary_category_dir.lower():
        true_class_name_for_primary_classifier = 'lungxray'
    else:
        print(f"Skipping unrecognized primary category directory: {primary_category_dir}")
        continue # Skip directories that don't match your 4 primary classes

    # Get the integer index for the true primary class
    true_primary_class_index = primary_class_indices_map[true_class_name_for_primary_classifier]

    # Now iterate through the secondary/nested directories (NO_STROKE, STROKE, healthy, tumor, etc.)
    # All images within these will be considered part of the 'true_primary_class_index'
    for secondary_category_dir in os.listdir(primary_category_full_path):
        secondary_category_full_path = os.path.join(primary_category_full_path, secondary_category_dir)

        if not os.path.isdir(secondary_category_full_path):
            continue

        # Iterate through the actual image files
        for image_file in os.listdir(secondary_category_full_path):
            if image_file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                img_filepath = os.path.join(secondary_category_full_path, image_file)
                image_filepaths.append(img_filepath)

                # Load and preprocess the image
                try:
                    img = image.load_img(img_filepath, target_size=(IMG_HEIGHT, IMG_WIDTH))
                    img_array = image.img_to_array(img)
                    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension (1, H, W, C)
                    # FIX HERE: Use the EfficientNetV2 specific preprocessing function
                    img_array = efficientnet_v2_preprocess_input(img_array) # <--- THIS IS THE FIX

                    # Get prediction from the primary classifier
                    predictions = model.predict(img_array, verbose=0)
                    predicted_class_index = np.argmax(predictions[0]) # predictions[0] because it's a single image batch

                    true_primary_labels.append(true_primary_class_index)
                    predicted_primary_labels.append(predicted_class_index)

                except Exception as e:
                    print(f"Error processing image {img_filepath}: {e}")
                    continue

print(f"\nFinished processing {len(true_primary_labels)} images.")

# --- Generate Reports ---
if not true_primary_labels:
    print("No images were processed. Please check your secondary_data_base_path and directory structure.")
else:
    print("\n--- Primary Classifier Evaluation on Secondary Data ---")
    overall_accuracy = accuracy_score(true_primary_labels, predicted_primary_labels)
    print(f"Overall Accuracy: {overall_accuracy*100:.2f}%")

    # Classification Report
    print("\nClassification Report:")
    report = classification_report(true_primary_labels, predicted_primary_labels, target_names=primary_classifier_output_classes, zero_division=0)
    print(report)

    # Confusion Matrix
    print("\nConfusion Matrix:")
    conf_matrix = confusion_matrix(true_primary_labels, predicted_primary_labels)
    conf_matrix_df = pd.DataFrame(conf_matrix,
                                  index=[f'True {c}' for c in primary_classifier_output_classes],
                                  columns=[f'Pred {c}' for c in primary_classifier_output_classes])
    print(conf_matrix_df)

    # Plot Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=primary_classifier_output_classes,
                yticklabels=primary_classifier_output_classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix for Primary Classifier on Secondary Data')
    plt.show()

print("\nEvaluation complete.")