"""
Level-2 LUNG X-RAY specialist: EfficientNetV2B0, Lung Opacity vs NORMAL.

Run from the repository root:   python training/train_lung_xray_efficientnetv2b0.py
Expects data in:                secondary_data/lung_xray/<NORMAL|Lung Opacity>/
Produces:                       models/lung_xray_efficientnetv2b0.h5
See docs/TRAINING.md and docs/MODELS.md for details.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # use Keras 2 (tf-keras) when running on TensorFlow >= 2.16

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
# --- CHANGE 1: Import the new model ---
from tensorflow.keras.applications import EfficientNetV2B0 # Using EfficientNetV2B0

import numpy as np
import pandas as pd
import os
import cv2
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

# --- Configuration ---
DATA_DIR = 'secondary_data/lung_xray'
IMG_HEIGHT, IMG_WIDTH = 224, 224 # EfficientNetV2B0 works well with 224x224
BATCH_SIZE = 32

FINE_TUNE_EPOCHS_PHASE1 = 15
FINE_TUNE_EPOCHS_PHASE2 = 45 # You can increase this significantly (e.g., 100-200) and rely on EarlyStopping

# --- CHANGE 2: Update model save path name for clarity ---
MODEL_SAVE_PATH_LUNG_FINAL = 'models/lung_xray_efficientnetv2b0.h5'

CLASSES = ['NORMAL', 'Lung Opacity'] # Your 2 classes

# --- 1. Data Collection (No change here) ---
print("Scanning image directories and collecting labels for Lung X-ray...")
image_paths = []
labels = []

for class_name in CLASSES:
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

# Create DataFrame
all_data_df = pd.DataFrame({'image_path': image_paths, 'label': labels})

# Label encode for class weights and consistent ordering
label_encoder = LabelEncoder()
all_data_df['encoded_label'] = label_encoder.fit_transform(all_data_df['label'])

print(f"Label mapping: {list(label_encoder.classes_)} -> {list(range(len(label_encoder.classes_)))}")

# --- Handle Class Imbalance: Calculate Class Weights ---
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(all_data_df['encoded_label']),
    y=all_data_df['encoded_label']
)
class_weights = {i : class_weights_array[i] for i in range(len(class_weights_array))}

print("\nCalculated Class Weights (Higher weights for minority classes):")
for i, weight in class_weights.items():
    print(f"   Class '{label_encoder.inverse_transform([i])[0]}' (encoded: {i}): {weight:.2f}")

# --- 2. Train/Validation/Test Split (No change here) ---
train_val_df, test_df = train_test_split(
    all_data_df,
    test_size=0.15,
    random_state=42,
    stratify=all_data_df['label']
)

print(f"\nTraining+Validation set size: {len(train_val_df)} images")
print(f"Test set size: {len(test_df)} images")

# --- 3. Image Preprocessing & Augmentation with ImageDataGenerator ---
train_datagen = ImageDataGenerator(
    rescale=1./255, # Initial rescale
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=20,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.2,
    zoom_range=0.4,
    validation_split=0.2,
    # --- CHANGE 3: Use the new model's preprocessing function ---
    preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input
)

val_test_datagen = ImageDataGenerator(
    rescale=1./255, # Initial rescale
    # --- CHANGE 4: Use the new model's preprocessing function ---
    preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input
)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_val_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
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
    shuffle=False,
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
    shuffle=False,
    seed=42
)

print("\nClass Distribution Across Splits (from generators):")
print(f"Train Generator Classes: {train_generator.class_indices}")
print(f"Validation Generator Classes: {validation_generator.class_indices}")
print(f"Test Generator Classes: {test_generator.class_indices}")

# --- 4. Model Definition (EfficientNetV2B0 with Transfer Learning) ---
# --- CHANGE 5: Load the new base model ---
print("\nBuilding EfficientNetV2B0 Model for Lung X-ray...")

base_model = EfficientNetV2B0(weights='imagenet', include_top=False,
                              input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), pooling='avg')

# Freeze the base model layers initially
base_model.trainable = False
print("EfficientNetV2B0 base model loaded and frozen.")

# Create the new model on top of the base model
x = base_model.output
# You can stick with your existing head, it's generally good for transfer learning
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.2)(x)
predictions = Dense(len(CLASSES), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile the model for Phase 1 training (only new top layers)
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- 5. Phase 1 Training (No change to logic) ---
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

# --- 6. Phase 2 Training (No change to logic, just adjust total epochs) ---
print("\n--- Phase 2: Fine-tuning the entire model ---")

base_model.trainable = True
print("EfficientNetV2B0 base model layers unfrozen for fine-tuning.")

model.compile(optimizer=Adam(learning_rate=0.00001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

os.makedirs(os.path.dirname(MODEL_SAVE_PATH_LUNG_FINAL), exist_ok=True)
checkpoint_callback = ModelCheckpoint(
    MODEL_SAVE_PATH_LUNG_FINAL,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)
callbacks_phase2 = [
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-8, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, verbose=1),
    checkpoint_callback
]

history_phase2 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=FINE_TUNE_EPOCHS_PHASE2, # Consider increasing this to 100-200
    callbacks=callbacks_phase2,
    class_weight=class_weights,
    verbose=1
)

print(f"Phase 2 - Final validation accuracy: {history_phase2.history['val_accuracy'][-1]*100:.2f}%")
print(f"Final fine-tuned model saved as '{MODEL_SAVE_PATH_LUNG_FINAL}' (best weights during training).")

# --- 7. Plot Training History (No change) ---
def plot_training_history(history, title_prefix=''):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{title_prefix} Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{title_prefix} Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_training_history(history_phase1, title_prefix='Phase 1 (Top Layers)')
plot_training_history(history_phase2, title_prefix='Phase 2 (Full Model Fine-tuning)')

# --- 8. Evaluate on Test Set (No change) ---
print("\n--- Evaluating Fine-Tuned EfficientNetV2B0 Model on Test Set ---")

try:
    final_model = load_model(MODEL_SAVE_PATH_LUNG_FINAL)
except Exception as e:
    print(f"Could not load saved model, using current trained model for evaluation (might not be the best weights): {e}")
    final_model = model

test_generator.reset()
predictions = final_model.predict(test_generator, verbose=1)
y_pred_probs = predictions
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes

class_labels_ordered = list(label_encoder.classes_)

accuracy = accuracy_score(y_true, y_pred) * 100
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100

print("\nEfficientNetV2B0 Lung X-ray Model Evaluation (Test Set)")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision (Weighted): {precision:.2f}%")
print(f"Recall (Weighted): {recall:.2f}%")
print(f"F1 Score (Weighted): {f1:.2f}%")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels_ordered, zero_division=0))

# --- 9. Visualize Confusion Matrix (No change) ---
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels_ordered, yticklabels=class_labels_ordered)
plt.title('Confusion Matrix - EfficientNetV2B0 Lung X-ray (Test Set)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# --- 10. Visualize Sample Predictions (No change) ---
test_generator.reset()
images_batch, true_labels_batch_one_hot = next(test_generator)
true_labels_batch = np.argmax(true_labels_batch_one_hot, axis=1)

num_samples_to_show = min(8, len(images_batch))
indices = np.random.choice(len(images_batch), num_samples_to_show, replace=False)
pred_probs_batch = final_model.predict(images_batch)
pred_labels_batch = np.argmax(pred_probs_batch, axis=1)

plt.figure(figsize=(20, 8))
for i, idx in enumerate(indices):
    img = images_batch[idx]
    true_label = class_labels_ordered[true_labels_batch[idx]]
    pred_label = class_labels_ordered[pred_labels_batch[idx]]
    pred_confidence = np.max(pred_probs_batch[idx]) * 100

    plt.subplot(2, num_samples_to_show // 2 if num_samples_to_show > 4 else 1, i + 1)
    plt.imshow(img)
    plt.title(f"True: {true_label}\nPred: {pred_label} ({pred_confidence:.2f}%)",
              color="green" if true_label == pred_label else "red")
    plt.axis('off')
plt.tight_layout()
plt.show()