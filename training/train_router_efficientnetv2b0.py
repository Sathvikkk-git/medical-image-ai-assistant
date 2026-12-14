"""
Level-1 ROUTER: EfficientNetV2B0 image-type classifier (brainct / brainmri / lungct / lungxray).

Run from the repository root:   python training/train_router_efficientnetv2b0.py
Expects data in:                data/<brainct|brainmri|lungct|lungxray>/
Produces:                       models/router_efficientnetv2b0.h5
See docs/TRAINING.md and docs/MODELS.md for details.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # use Keras 2 (tf-keras) when running on TensorFlow >= 2.16

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as efficientnet_v2_preprocess_input

import numpy as np
import pandas as pd
import os
import cv2 # For potential image reading/resizing if not using ImageDataGenerator directly
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# --- GPU Configuration ---
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU devices set to allow memory growth.")
else:
    print("No GPU devices found. Training will proceed on CPU.")

# --- Configuration for Primary Classifier ---
# This DATA_DIR should point to the parent directory containing your modality folders
# e.g., if you have secondary_data/lung_xray, secondary_data/lung_ct etc.,
# then DATA_DIR should be 'secondary_data'
DATA_DIR = 'data' 
IMG_HEIGHT, IMG_WIDTH = 224, 224 # EfficientNetV2B0 recommended input size
BATCH_SIZE = 32

FINE_TUNE_EPOCHS_PHASE1 = 15
FINE_TUNE_EPOCHS_PHASE2 = 70 # You can increase this significantly (e.g., 100-200) and rely on EarlyStopping

# Path to save the trained primary classification model
PRIMARY_MODEL_SAVE_PATH = 'models/router_efficientnetv2b0.h5'

# Define the classes (image types) our primary classifier will distinguish
# Ensure these match the folder names directly under DATA_DIR (e.g., 'lung_xray', 'lung_ct')
PRIMARY_CLASSES = ['brainct', 'brainmri', 'lungct', 'lungxray']


# --- 1. Data Collection for Primary Classifier ---
print("Scanning image directories and collecting labels for Primary Image Type Classifier...")
image_paths = []
labels = []

# Iterate through each primary class (modality type)
for primary_class_name in PRIMARY_CLASSES:
    primary_class_dir = os.path.join(DATA_DIR, primary_class_name)

    if not os.path.exists(primary_class_dir):
        print(f"Warning: Primary class directory '{primary_class_dir}' not found. Skipping '{primary_class_name}'.")
        continue

    # Walk through all subdirectories to find images
    for root, _, files in os.walk(primary_class_dir):
        for img_name in files:
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                image_paths.append(os.path.join(root, img_name))
                labels.append(primary_class_name) # Assign the primary class label

if not image_paths:
    print(f"Error: No images found in {DATA_DIR} for the specified primary classes. Please check your directory structure.")
    exit()

print(f"Found {len(image_paths)} images across {len(set(labels))} primary classes.")
print(f"Primary Classes found: {set(labels)}")

# Create DataFrame
all_data_df = pd.DataFrame({'image_path': image_paths, 'label': labels})

# Label encode for class weights and consistent ordering
label_encoder = LabelEncoder()
all_data_df['encoded_label'] = label_encoder.fit_transform(all_data_df['label'])

print(f"Label mapping for primary classes: {list(label_encoder.classes_)} -> {list(range(len(label_encoder.classes_)))}")

# --- Handle Class Imbalance: Calculate Class Weights ---
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(all_data_df['encoded_label']),
    y=all_data_df['encoded_label']
)
class_weights = {i : class_weights_array[i] for i in range(len(class_weights_array))}

print("\nCalculated Class Weights (Higher weights for minority primary classes):")
for i, weight in class_weights.items():
    print(f"   Class '{label_encoder.inverse_transform([i])[0]}' (encoded: {i}): {weight:.2f}")

# --- 2. Train/Validation/Test Split ---
train_val_df, test_df = train_test_split(
    all_data_df,
    test_size=0.15, # 15% for final test evaluation
    random_state=42,
    stratify=all_data_df['label']
)

print(f"\nTraining+Validation set size: {len(train_val_df)} images")
print(f"Test set size: {len(test_df)} images")

# --- 3. Image Preprocessing & Augmentation with ImageDataGenerator ---
# IMPORTANT: No 'rescale=1./255' here, as EfficientNetV2's preprocess_input handles scaling
train_datagen = ImageDataGenerator(
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.1,
    zoom_range=0.1,
    validation_split=0.2, # 20% of train_val_df for validation
    preprocessing_function=efficientnet_v2_preprocess_input # EfficientNetV2 specific preprocessing
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=efficientnet_v2_preprocess_input # EfficientNetV2 specific preprocessing
)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_val_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb', # Ensure images are processed as RGB for EfficientNet
    subset='training',
    shuffle=True,
    seed=42
)

validation_generator = train_datagen.flow_from_dataframe(
    dataframe=train_val_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    subset='validation',
    shuffle=False, # No need to shuffle validation data
    seed=42
)

test_generator = val_test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=False, # Keep order for evaluation
    seed=42
)

print("\nClass Distribution Across Splits (from generators):")
print(f"Train Generator Classes: {train_generator.class_indices}")
print(f"Validation Generator Classes: {validation_generator.class_indices}")
print(f"Test Generator Classes: {test_generator.class_indices}")
# IMPORTANT: The order of classes in the generator's class_indices (e.g., {'brain_ct': 0, 'brain_mri': 1, ...})
# will define the order of your prediction outputs. Store this for app.py!


# --- 4. Model Definition (EfficientNetV2B0 with Transfer Learning) ---
print("\nBuilding EfficientNetV2B0 Model for Primary Image Type Classification...")

base_model = EfficientNetV2B0(weights='imagenet', include_top=False,
                              input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), pooling='avg') # 'avg' pooling reduces features to a single vector

# Freeze the base model layers initially
base_model.trainable = False
print("EfficientNetV2B0 base model loaded and frozen.")

# Create the new classification head
x = base_model.output
# Add a custom head (can be simpler or more complex based on performance)
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
predictions = Dense(len(PRIMARY_CLASSES), activation='softmax')(x) # Output layer for 4 primary classes

model = Model(inputs=base_model.input, outputs=predictions)

# Compile the model for Phase 1 training (only new top layers)
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()


# --- 5. Phase 1 Training (Training newly added top layers) ---
print("\n--- Phase 1: Training newly added top layers ---")

callbacks_phase1 = [
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1)
]

history_phase1 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=FINE_TUNE_EPOCHS_PHASE1,
    callbacks=callbacks_phase1,
    class_weight=class_weights,
    verbose=1
)

print(f"Phase 1 - Final validation accuracy: {history_phase1.history['val_accuracy'][-1]*100:.2f}%")


# --- 6. Phase 2 Training (Fine-tuning the entire model) ---
print("\n--- Phase 2: Fine-tuning the entire model ---")

base_model.trainable = True # Unfreeze base model for fine-tuning
print("EfficientNetV2B0 base model layers unfrozen for fine-tuning.")

# Recompile with a very low learning rate for fine-tuning
model.compile(optimizer=Adam(learning_rate=0.00001), # Even lower LR for fine-tuning
              loss='categorical_crossentropy',
              metrics=['accuracy'])

os.makedirs(os.path.dirname(PRIMARY_MODEL_SAVE_PATH), exist_ok=True)
checkpoint_callback = ModelCheckpoint(
    PRIMARY_MODEL_SAVE_PATH,
    monitor='val_accuracy',
    save_best_only=True, # Save only the best model based on validation accuracy
    mode='max',
    verbose=1
)
callbacks_phase2 = [
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=7, min_lr=1e-8, verbose=1), # Increased patience
    EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True, verbose=1), # Increased patience
    checkpoint_callback
]

history_phase2 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=FINE_TUNE_EPOCHS_PHASE2,
    callbacks=callbacks_phase2,
    class_weight=class_weights,
    verbose=1
)

print(f"Phase 2 - Final validation accuracy: {history_phase2.history['val_accuracy'][-1]*100:.2f}%")
print(f"Final fine-tuned primary classification model saved as '{PRIMARY_MODEL_SAVE_PATH}' (best weights during training).")


# --- 7. Plot Training History ---
def plot_training_history(history, title_suffix=''):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'Model Accuracy {title_suffix}')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'Model Loss {title_suffix}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_training_history(history_phase1, title_suffix='(Phase 1 - Top Layers)')
plot_training_history(history_phase2, title_suffix='(Phase 2 - Full Model Fine-tuning)')


# --- 8. Evaluate on Test Set ---
print("\n--- Evaluating Fine-Tuned EfficientNetV2B0 Primary Classifier on Test Set ---")

try:
    final_primary_model = tf.keras.models.load_model(PRIMARY_MODEL_SAVE_PATH, compile=False)
    final_primary_model.compile(
        optimizer=Adam(learning_rate=0.00001), # Match Phase 2 LR for evaluation consistency
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("Loaded best model for final evaluation.")
except Exception as e:
    print(f"Could not load saved model, using currently trained model for evaluation (might not be the best weights): {e}")
    final_primary_model = model

test_generator.reset()
predictions = final_primary_model.predict(test_generator, verbose=1)
y_pred_probs = predictions
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes # True labels from the test generator

# Get the ordered class labels from the test generator's class_indices
# This ensures consistency with how the generator mapped labels to indices
class_labels_ordered = [k for k, v in sorted(test_generator.class_indices.items(), key=lambda item: item[1])]


accuracy = accuracy_score(y_true, y_pred) * 100
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100

print("\nEfficientNetV2B0 Primary Classifier Evaluation (Test Set)")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision (Weighted): {precision:.2f}%")
print(f"Recall (Weighted): {recall:.2f}%")
print(f"F1 Score (Weighted): {f1:.2f}%")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels_ordered, zero_division=0))

# --- 9. Visualize Confusion Matrix ---
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels_ordered, yticklabels=class_labels_ordered)
plt.title('Confusion Matrix - EfficientNetV2B0 Primary Classifier (Test Set)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# --- 10. Visualize Sample Predictions (Optional) ---
test_generator.reset()
images_batch, true_labels_batch_one_hot = next(test_generator)
true_labels_batch = np.argmax(true_labels_batch_one_hot, axis=1)

num_samples_to_show = min(8, len(images_batch))
indices = np.random.choice(len(images_batch), num_samples_to_show, replace=False)
pred_probs_batch = final_primary_model.predict(images_batch)
pred_labels_batch = np.argmax(pred_probs_batch, axis=1)

plt.figure(figsize=(20, 8))
for i, idx in enumerate(indices):
    # Denormalize image for display if necessary (efficientnet_v2_preprocess_input scales to [-1, 1])
    # The actual image shown will be in [-1, 1] range, which matplotlib can handle but colors might look off.
    # For perfect visualization, you'd reverse the preprocessing, but for a quick check, this is fine.
    img_display = (images_batch[idx] - images_batch[idx].min()) / (images_batch[idx].max() - images_batch[idx].min())

    true_label = class_labels_ordered[true_labels_batch[idx]]
    pred_label = class_labels_ordered[pred_labels_batch[idx]]
    pred_confidence = np.max(pred_probs_batch[idx]) * 100

    plt.subplot(2, num_samples_to_show // 2 if num_samples_to_show > 4 else 1, i + 1)
    plt.imshow(img_display) # Use the denormalized image for display
    plt.title(f"True: {true_label}\nPred: {pred_label} ({pred_confidence:.2f}%)",
              color="green" if true_label == pred_label else "red")
    plt.axis('off')
plt.tight_layout()
plt.show()