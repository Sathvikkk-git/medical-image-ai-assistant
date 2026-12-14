import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import numpy as np
import pandas as pd
import os
import cv2 # Used for image loading in manual testing, good to keep
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- GPU Configuration (Add this at the very beginning) ---
# This helps TensorFlow manage GPU memory efficiently.
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU devices set to allow memory growth.")
else:
    print("No GPU devices found. Training will proceed on CPU.")

# --- Configuration ---
DATA_DIR = 'secondary_data/brain_mri'
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
INITIAL_EPOCHS = 10 # Train only the head layers for a few epochs
FINE_TUNE_EPOCHS = 20 # Then fine-tune the whole model for more epochs
TOTAL_EPOCHS = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
INITIAL_LEARNING_RATE = 0.0001
FINE_TUNE_LEARNING_RATE = 0.00001 # Start with a moderate fine-tune LR
MODEL_SAVE_PATH = 'models/brain_mri_diagnosis_model.h5'

CLASSES = ['healthy', 'tumor'] # Defined for brain MRI

# --- 1. Data Collection ---
print("Scanning image directories and collecting labels for Brain MRI...")
image_paths = []
labels = []

target_folders = CLASSES

for class_name in target_folders:
    class_dir_path = os.path.join(DATA_DIR, class_name)
    
    if not os.path.exists(class_dir_path):
        print(f"Warning: Directory '{class_dir_path}' not found. Skipping class '{class_name}'.")
        continue

    for img_name in os.listdir(class_dir_path):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
            image_paths.append(os.path.join(class_dir_path, img_name))
            labels.append(class_name)

if not image_paths:
    print(f"Error: No images found in {DATA_DIR} within target class folders. Please check your directory structure and file extensions.")
    exit()

print(f"Found {len(image_paths)} images across {len(set(labels))} classes.")
print(f"Classes found: {set(labels)}")

df = pd.DataFrame({'image_path': image_paths, 'label': labels})

label_encoder = LabelEncoder()
df['encoded_label'] = label_encoder.fit_transform(df['label'])

print(f"Label mapping: {list(label_encoder.classes_)} -> {list(range(len(label_encoder.classes_)))}")

# --- Handle Class Imbalance: Calculate Class Weights ---
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(df['encoded_label']),
    y=df['encoded_label']
)
class_weights = {i : class_weights_array[i] for i in range(len(class_weights_array))}

print("\nCalculated Class Weights (Higher weights for minority classes):")
for i, weight in class_weights.items():
    print(f"  Class '{label_encoder.inverse_transform([i])[0]}' (encoded: {i}): {weight:.2f}")

# --- 2. Train/Validation Split ---
X_train, X_val, y_train, y_val = train_test_split(
    df['image_path'], df['encoded_label'],
    test_size=0.2,
    random_state=42,
    stratify=df['encoded_label']
)

train_df = pd.DataFrame({'image_path': X_train, 'label': y_train})
val_df = pd.DataFrame({'image_path': X_val, 'label': y_val})

print(f"\nTraining set size: {len(train_df)} images")
print(f"Validation set size: {len(val_df)} images")

# --- 3. Image Preprocessing & Augmentation with ImageDataGenerator ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode='rgb',
    class_mode='raw',
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode='rgb',
    class_mode='raw',
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=42
)

# --- 4. Model Definition (Transfer Learning with EfficientNetB0) ---
print("\nBuilding the CNN model using EfficientNetB0 (Transfer Learning)...")

base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))

# --- Phase 1: Train only the top layers (head) ---
print("\n--- Phase 1: Training only the custom head layers ---")
base_model.trainable = False # Freeze the base model

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
# For binary classification (healthy vs. tumor), use 'sigmoid' activation and 'binary_crossentropy' loss
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# For binary classification, use BinaryCrossentropy loss
model.compile(optimizer=Adam(learning_rate=INITIAL_LEARNING_RATE),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

history_phase1 = model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss')],
    verbose=1
)

print("\n--- Phase 1 Training Complete ---")

# --- Phase 2: Fine-tuning selected layers of the base model ---
print("\n--- Phase 2: Fine-tuning selected layers of the base model ---")

# Unfreeze some layers from the base model for fine-tuning.
fine_tune_at = 20 # Number of layers from the end of base_model to unfreeze.
for layer in base_model.layers[-fine_tune_at:]:
    layer.trainable = True
for layer in base_model.layers[:-fine_tune_at]:
    layer.trainable = False

# It's crucial to re-compile the model after changing trainable layers
model.compile(optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
              loss='binary_crossentropy', # Still binary_crossentropy
              metrics=['accuracy'])

model.summary() # Review trainable parameters to confirm unfreezing

initial_epoch_for_phase2 = history_phase1.epoch[-1] + 1 if history_phase1.epoch else 0

history_phase2 = model.fit(
    train_generator,
    epochs=TOTAL_EPOCHS,
    initial_epoch=initial_epoch_for_phase2,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True, monitor='val_loss')], # Patience slightly increased
    verbose=1
)

print("\n--- Phase 2 Fine-tuning Complete ---")


# --- Combine history for plotting ---
acc = history_phase1.history.get('accuracy', []) + history_phase2.history.get('accuracy', [])
val_acc = history_phase1.history.get('val_accuracy', []) + history_phase2.history.get('val_accuracy', [])
loss = history_phase1.history.get('loss', []) + history_phase2.history.get('loss', [])
val_loss = history_phase1.history.get('val_loss', []) + history_phase2.history.get('val_loss', [])


# --- 7. Evaluate and Save the Model ---
print("\nEvaluating model on validation set...")
val_loss_final, val_accuracy_final = model.evaluate(val_generator)
print(f"Validation Loss: {val_loss_final:.4f}")
print(f"Validation Accuracy: {val_accuracy_final:.4f}")

# Generate predictions for a detailed classification report and confusion matrix
val_true_encoded_labels = val_df['label'].tolist()
# For binary classification, model.predict returns probabilities,
# which need to be thresholded (e.g., at 0.5) to get binary class predictions.
val_pred_probabilities = model.predict(val_generator).flatten()
val_pred_encoded_labels = (val_pred_probabilities > 0.5).astype(int)

val_true_string_labels = label_encoder.inverse_transform(val_true_encoded_labels)
val_pred_string_labels = label_encoder.inverse_transform(val_pred_encoded_labels)

print("\nValidation set class distribution:")
print(val_df['label'].value_counts())


# --- DEBUGGING PRINTS (New) ---
print("\nUnique true string labels in validation set:", np.unique(val_true_string_labels))
print("Unique predicted string labels in validation set:", np.unique(val_pred_string_labels))
# --- END DEBUGGING PRINTS ---

print("\nClassification Report (Precision, Recall, F1-score for each class):")
# MODIFIED: Explicitly pass 'labels=CLASSES' to handle cases where one class is not predicted
print(classification_report(val_true_string_labels, val_pred_string_labels, target_names=CLASSES, zero_division=0, labels=CLASSES))

print("\nConfusion Matrix:")
# MODIFIED: Explicitly pass 'labels=CLASSES' to handle cases where one class is not predicted
cm = confusion_matrix(val_true_string_labels, val_pred_string_labels, labels=CLASSES)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
plt.title('Confusion Matrix - Brain MRI Model (Healthy vs. Tumor)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Plot training history (combined for both phases)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
model.save(MODEL_SAVE_PATH)
print(f"\nBrain MRI model saved to {MODEL_SAVE_PATH}")