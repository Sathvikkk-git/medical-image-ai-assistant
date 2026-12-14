"""
Level-2 BRAIN CT specialist: Xception, NO_STROKE vs STROKE.

Run from the repository root:   python training/train_brain_ct_xception.py
Expects data in:                secondary_data/brain_ct/<NO_STROKE|STROKE>/
Produces:                       models/brain_ct_xception.h5
See docs/TRAINING.md and docs/MODELS.md for details.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # use Keras 2 (tf-keras) when running on TensorFlow >= 2.16

# --- Module Imports ---
import pandas as pd
import numpy as np
import os
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from PIL import Image
# Import specific preprocessing function for Xception
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess_input
from tensorflow.keras.applications import Xception
from tensorflow.keras.models import Model
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras
from math import ceil
from sklearn.utils import class_weight

print ('Modules loaded')

# --- GPU Configuration ---
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU devices set to allow memory growth.")
else:
    print("No GPU devices found. Training will proceed on CPU.")

# --- Data Path Definitions and Model Parameters ---
data_root_dir = os.path.join('secondary_data', 'brain_ct')
test_data_dir = data_root_dir # Assuming test data is in the same structure

Img_size=(228,228)
batch_size=34

MODEL_SAVE_DIR = 'models'
os.makedirs(MODEL_SAVE_DIR, exist_ok=True) # Create the models directory if it doesn't exist

# --- Data Loading with ImageDataGenerator (NO general rescaling here) ---
# We will apply model-specific preprocessing via 'preprocessing_function'
# This ensures data is correctly formatted for Xception's pre-trained weights.
common_datagen_params = dict(
    validation_split=0.2,       # Use 20% of data for validation
    rotation_range=20,          # Data augmentation: random rotations
    width_shift_range=0.2,      # Data augmentation: random horizontal shifts
    height_shift_range=0.2,     # Data augmentation: random vertical shifts
    shear_range=0.2,            # Data augmentation: shear transformations
    zoom_range=0.2,             # Data augmentation: random zoom
    horizontal_flip=True,       # Data augmentation: random horizontal flips
    fill_mode='nearest'         # Strategy for filling in new pixels created by transformations
)

# Generators for Xception model (using xception_preprocess_input)
train_datagen_xception = ImageDataGenerator(**common_datagen_params, preprocessing_function=xception_preprocess_input)
valid_datagen_xception = ImageDataGenerator(validation_split=0.2, preprocessing_function=xception_preprocess_input)
test_datagen_xception = ImageDataGenerator(preprocessing_function=xception_preprocess_input) # No augmentation for test

train_ds_xception = train_datagen_xception.flow_from_directory(
    data_root_dir, target_size=Img_size, batch_size=batch_size,
    class_mode='binary', subset='training', seed=123
)
valid_ds_xception = valid_datagen_xception.flow_from_directory(
    data_root_dir, target_size=Img_size, batch_size=batch_size,
    class_mode='binary', subset='validation', seed=123
)
test_ds_xception = test_datagen_xception.flow_from_directory(
    test_data_dir, target_size=Img_size, batch_size=batch_size,
    class_mode='binary', shuffle=False, seed=123
)

# Get the class names from the generator
class_names = list(train_ds_xception.class_indices.keys())
print(f"Detected class names: {class_names}")

# --- Data Visualization (Optional) ---
# Displays sample images. Note: colors might look off due to model-specific preprocessing
print("\nDisplaying sample images from training dataset (colors might look off due to preprocessing)...")
plt.figure(figsize=(10,10))
images, labels = next(train_ds_xception)
for i in range(min(25, len(images))):
    ax=plt.subplot(5,5,i+1)
    # Normalize for display: if preprocessed to [-1, 1], convert to [0,1] for imshow
    display_image = (images[i] - images[i].min()) / (images[i].max() - images[i].min())
    plt.imshow(display_image)
    plt.title(class_names[int(labels[i])])
    plt.axis('off')
plt.show()

# --- Class Distribution Analysis ---
print(f"\nCounting images per class in the main data directory ({data_root_dir})...")
class_counts = {}
for class_name in os.listdir(data_root_dir):
    class_dir = os.path.join(data_root_dir, class_name)
    if os.path.isdir(class_dir):
        num_images = len(os.listdir(class_dir))
        class_counts[class_name] = num_images

for class_name, count in class_counts.items():
    print(f"{class_name}: {count} images")

# Visualize the class distribution
plt.figure(figsize=(10, 6))
plt.bar(class_counts.keys(), class_counts.values(), color='green')
plt.title(f'Image Count per Class ({data_root_dir})')
plt.xlabel('Class Names')
plt.ylabel('Number of Images')
plt.xticks(rotation=45)
plt.show()

# --- Calculate Class Weights ---
train_ds_xception.reset()
true_labels = train_ds_xception.classes

class_weights_array = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(true_labels),
    y=true_labels
)

class_weights_dict = dict(enumerate(class_weights_array))
print(f"\nCalculated Class Weights: {class_weights_dict}")


# --- Callbacks for Training ---
# EarlyStopping and ReduceLROnPlateau will monitor 'val_loss' for both phases.
# The patience will determine when training stops if improvement stalls.
common_callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=2, min_lr=0.0000001, min_delta=0.00001, mode='auto'),
    EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True) # Restore best weights at end of training
]

# --- Xception Model Training (Two Phases) ---

# Phase 1: Feature Extraction (Train only the classifier head)
print("\n--- Training Xception Model (Phase 1: Feature Extraction - Frozen Base) ---")
base_model_xception = Xception(input_shape=(Img_size[0],Img_size[1],3), include_top=False, weights='imagenet')

# Freeze all layers in the base model
for layer in base_model_xception.layers:
    layer.trainable = False

# Add custom classification head
x = base_model_xception.output
x = Flatten()(x)
pred = Dense(1, activation='sigmoid')(x)
model_xception = Model(inputs=base_model_xception.input, outputs=pred)

# Compile for Phase 1 (higher learning rate for new layers)
model_xception.compile(
    optimizer='adam', # Default learning rate (0.001) is often good for this phase
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
)

history_phase1 = model_xception.fit(
    train_ds_xception,
    validation_data=valid_ds_xception,
    epochs=15, # A small number of epochs is usually sufficient for this phase
    callbacks=common_callbacks, # Using common callbacks, EarlyStopping might trigger
    class_weight=class_weights_dict
)

# Phase 2: Fine-tuning (Unfreeze base model and train with lower learning rate)
print("\n--- Training Xception Model (Phase 2: Fine-tuning - Unfrozen Base) ---")

# Unfreeze the entire base model for full fine-tuning
# You could also unfreeze specific layers/blocks for more control
for layer in base_model_xception.layers:
    layer.trainable = True

# Re-compile the model with a much lower learning rate for fine-tuning
# It is CRITICAL to re-compile the model after changing trainable status
model_xception.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Very low learning rate for fine-tuning
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
)

# Continue training for more epochs, relying on EarlyStopping
history_phase2 = model_xception.fit(
    train_ds_xception,
    validation_data=valid_ds_xception,
    epochs=50, # Set a higher max epoch, but EarlyStopping will manage this
    callbacks=common_callbacks,
    class_weight=class_weights_dict
)

model_save_path = os.path.join(MODEL_SAVE_DIR, 'brain_ct_xception.h5')
model_xception.save(model_save_path)
print(f"Xception Brain CT model saved to: {model_save_path}")

# --- Combine histories for plotting ---
history_combined = {}

# Get all unique keys from both histories
all_keys = set(list(history_phase1.history.keys()) + list(history_phase2.history.keys()))

for key in all_keys:
    # Prioritize keys without _1 suffix if they exist in phase1 (e.g., 'precision')
    # and map them to their corresponding _1 suffix keys in phase2 if needed
    if key in history_phase1.history and key in history_phase2.history:
        history_combined[key] = history_phase1.history[key] + history_phase2.history[key]
    elif key in history_phase1.history and f"{key}_1" in history_phase2.history:
        # Special handling for metrics that might change name (e.g. precision -> precision_1)
        history_combined[key] = history_phase1.history[key] + history_phase2.history[f"{key}_1"]
    elif key in history_phase2.history and f"{key.replace('_1', '')}" not in history_phase1.history:
        # If a '_1' key only exists in phase2 and its non-_1 version wasn't in phase1, add it as is
        history_combined[key] = history_phase2.history[key]
    elif key in history_phase1.history:
        history_combined[key] = history_phase1.history[key] # If key only exists in phase1
    elif key in history_phase2.history:
        history_combined[key] = history_phase2.history[key] # If key only exists in phase2 (should be handled by above if logic)


# --- Plotting Training History ---
epochs_range_combined = range(1, len(history_combined['accuracy']) + 1)

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range_combined, history_combined['accuracy'], label='Training Accuracy', marker='o')
plt.plot(epochs_range_combined, history_combined['val_accuracy'], label='Validation Accuracy', marker='x')
plt.title('Xception Training and Validation Accuracy (Two Phases)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range_combined, history_combined['loss'], label='Training Loss', marker='o')
plt.plot(epochs_range_combined, history_combined['val_loss'], label='Validation Loss', marker='x')
plt.title('Xception Training and Validation Loss (Two Phases)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Test Set Evaluation and Classification Reports ---
print("\n--- Evaluating Xception Model on Test Set ---")
test_ds_xception.reset() # Reset generator for evaluation
y_true_test = test_ds_xception.classes

# Make predictions on the test set
y_pred_probs_test = model_xception.predict(test_ds_xception, verbose=1)
y_pred_binary_test = y_pred_probs_test.flatten().round()

# Evaluate the model to get metrics
loss_test, acc_test, prec_test, rec_test = model_xception.evaluate(test_ds_xception)
print(f'\nXception Test Accuracy: {acc_test * 100:.2f}%')

# Generate and print the classification report
report_xception = classification_report(y_true_test, y_pred_binary_test, target_names=class_names, digits=4)
print("\nXception Classification Report (Test Set):")
print(report_xception)

# Display Confusion Matrix
cm = confusion_matrix(y_true_test, y_pred_binary_test)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues)
plt.title('Xception Confusion Matrix (Test Set)')
plt.show()

print("\n--- Training process completed for Xception model. ---")