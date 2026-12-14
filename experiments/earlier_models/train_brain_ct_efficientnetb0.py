import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam, Adamax
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

import numpy as np
import pandas as pd
import os
import cv2 # Often used for image reading/processing, included for completeness if needed elsewhere
import time
import shutil
import itertools
import seaborn as sns
sns.set_style('darkgrid')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

print ('Modules loaded')

# --- GPU Configuration ---
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU devices set to allow memory growth.")
else:
    print("No GPU devices found. Training will proceed on CPU.")

# --- Configuration for Brain CT Model ---
DATA_DIR = 'secondary_data/brain_ct'
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
CLASSES = ['NO_STROKE', 'STROKE'] # Assuming these are your actual classes. Crucial for matching with data.
FINE_TUNE_EPOCHS_PHASE1 = 15
FINE_TUNE_EPOCHS_PHASE2 = 40
MODEL_SAVE_DIR = 'models'
MODEL_SAVE_PATH_BRAIN_CT = os.path.join(MODEL_SAVE_DIR, 'brain_ct_model.h5')
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# --- 1. Data Collection and DataFrame Creation ---
print(f"Scanning image directories and collecting labels for Brain CT from: {DATA_DIR}")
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
print(f"Classes found: {sorted(list(set(labels)))}")

all_data_df = pd.DataFrame({'image_path': image_paths, 'label': labels})

label_encoder = LabelEncoder()
all_data_df['encoded_label'] = label_encoder.fit_transform(all_data_df['label'])

print(f"Label mapping: {list(label_encoder.classes_)} -> {list(range(len(label_encoder.classes_)))}")

# --- Handle Class Imbalance: Calculate Class Weights ---
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(all_data_df['encoded_label']),
    y=all_data_df['encoded_label']
)
# Ensure values are standard Python floats for class_weights
class_weights = {}
for i, weight_value in enumerate(class_weights_array):
    if hasattr(weight_value, 'numpy'): # Check if it's a TensorFlow EagerTensor
        class_weights[i] = float(weight_value.numpy())
    else: # Assume it's already a standard float or NumPy scalar
        class_weights[i] = float(weight_value)

print("\nCalculated Class Weights (Higher weights for minority classes):")
for i, weight in class_weights.items():
    print(f"  Class '{label_encoder.inverse_transform([i])[0]}' (encoded: {i}): {weight:.2f}")

# --- 2. Train/Validation/Test Split ---
train_val_df, test_df = train_test_split(
    all_data_df,
    test_size=0.15,
    random_state=42,
    stratify=all_data_df['label']
)

train_df, valid_df = train_test_split(
    train_val_df,
    test_size=0.176, # This makes validation ~14.5% of total data (0.176 * 0.85)
    random_state=42,
    stratify=train_val_df['label']
)

print(f"\nTraining set size: {len(train_df)} images")
print(f"Validation set size: {len(valid_df)} images")
print(f"Test set size: {len(test_df)} images")

# --- 3. Image Preprocessing & Augmentation with ImageDataGenerator ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=True,
    seed=42
)

valid_gen = val_test_datagen.flow_from_dataframe(
    dataframe=valid_df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=False,
    seed=42
)

test_gen = val_test_datagen.flow_from_dataframe(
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

print("\nClass Indices from Generators (ensure correct mapping):")
print(f"Train Generator Classes: {train_gen.class_indices}")


# --- Optional: Display Sample Images ---
def show_images(gen):
    g_dict = gen.class_indices
    classes = list(g_dict.keys())
    images, labels = next(gen)

    plt.figure(figsize=(15, 15))
    num_images_to_show = min(len(images), 25)
    for i in range(num_images_to_show):
        plt.subplot(5, 5, i + 1)
        plt.imshow(images[i])
        index = np.argmax(labels[i])
        class_name = classes[index]
        plt.title(class_name, color='blue', fontsize=12)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# You can uncomment this to visualize sample images:
# print("\nDisplaying a sample batch of augmented training images:")
# show_images(train_gen)


# --- 4. Model Definition (EfficientNetB0 with Transfer Learning) ---
print("\nBuilding EfficientNetB0 Model for Brain CT Classification...")

base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    pooling='avg'
)

model = Sequential([
    base_model,
    BatchNormalization(), # This BN layer is outside the base_model and will always be trainable
    Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
    Dropout(rate=0.45, seed=123), # Current dropout rate
    Dense(len(CLASSES), activation='softmax')
])

# --- 5. Phase 1 Training: Train only the top layers ---
base_model.trainable = False
print("EfficientNetB0 base model loaded and frozen for Phase 1 training.")

model.compile(
    optimizer=Adamax(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

print("\n--- Phase 1: Training newly added top layers ---")

callbacks_phase1 = [
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-7, verbose=1)
]

history_phase1 = model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=FINE_TUNE_EPOCHS_PHASE1,
    callbacks=callbacks_phase1,
    class_weight=class_weights,
    verbose=1
)

print(f"Phase 1 - Final validation accuracy: {history_phase1.history['val_accuracy'][-1]*100:.2f}%")


# --- 6. Phase 2 Training: Fine-tune the entire model ---
print("\n--- Phase 2: Fine-tuning the entire model (Unfreeze base model) ---")

base_model.trainable = True
print("EfficientNetB0 base model layers unfrozen for fine-tuning.")

# CRITICAL FIX: Keep BatchNormalization layers in the base_model frozen during fine-tuning
# This often helps stabilize training and prevent catastrophic forgetting in fine-tuning
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
print("BatchNormalization layers within the EfficientNetB0 base model are now frozen.")


model.compile(
    # Learning rate slightly increased to encourage more robust learning
    optimizer=Adam(learning_rate=0.00001), # Changed from 0.000005
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase2 = [
    EarlyStopping(monitor='val_accuracy', patience=25, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=7, min_lr=1e-8, verbose=1),
    # save_weights_only=True to avoid EagerTensor serialization issues
    ModelCheckpoint(
        MODEL_SAVE_PATH_BRAIN_CT,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1,
        save_weights_only=True # Prevents JSON serialization error for optimizer state
    )
]

history_phase2 = model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=FINE_TUNE_EPOCHS_PHASE2,
    callbacks=callbacks_phase2,
    class_weight=class_weights,
    verbose=1
)

print(f"Phase 2 - Final validation accuracy: {history_phase2.history['val_accuracy'][-1]*100:.2f}%")
print(f"Final fine-tuned model (best weights) saved as '{MODEL_SAVE_PATH_BRAIN_CT}'")


# --- 7. Plot Training History ---
def plot_training_history(history, title_prefix=''):
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{title_prefix} Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{title_prefix} Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

print("\nPlotting training history for both phases:")
plot_training_history(history_phase1, title_prefix='Phase 1 (Top Layers)')
plot_training_history(history_phase2, title_prefix='Phase 2 (Full Model Fine-tuning)')


# --- 8. Evaluate on Test Set ---
print("\n--- Evaluating Fine-Tuned EfficientNetB0 Model on Test Set ---")

# REVISED: Re-create the model structure to load weights (since save_weights_only=True)
# Ensure the base_model_eval is configured exactly as it was during Phase 2 training
base_model_eval = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights=None, # Not loading imagenet weights, as we're loading trained weights
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    pooling='avg'
)
base_model_eval.trainable = True # Set base_model trainable
# IMPORTANT: Also freeze BN layers in the base_model_eval, just like during Phase 2 training
for layer in base_model_eval.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
print("BatchNormalization layers in loaded base_model are frozen for evaluation.")


final_model = Sequential([
    base_model_eval,
    BatchNormalization(), # This BN layer is outside the base_model and was trainable
    Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.016)),
    Dropout(rate=0.45, seed=123),
    Dense(len(CLASSES), activation='softmax')
])

try:
    final_model.load_weights(MODEL_SAVE_PATH_BRAIN_CT) # Use load_weights()
    print(f"Loaded best model weights from {MODEL_SAVE_PATH_BRAIN_CT} for evaluation.")
    # Recompile the model after loading weights (essential for evaluation metrics to work)
    final_model.compile(
        optimizer=Adam(learning_rate=0.00001), # Match the optimizer and LR used in Phase 2 fine-tuning
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
except Exception as e:
    print(f"Could not load saved model weights. Using the currently trained model in memory for evaluation (might not be the best weights): {e}")
    final_model = model # Fallback to the model object in memory if loading fails

test_gen.reset()
test_loss, test_accuracy = final_model.evaluate(test_gen, verbose=1)

print("\nEfficientNetB0 Brain CT Model Evaluation (Test Set)")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

test_gen.reset()
predictions = final_model.predict(test_gen, verbose=1)
y_pred = np.argmax(predictions, axis=1)
y_true = test_gen.classes

target_names = list(train_gen.class_indices.keys())
print(f"Target Names (derived from generator): {target_names}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))

accuracy = accuracy_score(y_true, y_pred) * 100
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100

print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision (Weighted): {precision:.2f}%")
print(f"Recall (Weighted): {recall:.2f}%")
print(f"F1 Score (Weighted): {f1:.2f}%")


# --- 9. Plot Confusion Matrix ---
def plot_confusion_matrix_sns(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=classes, yticklabels=classes,
                linewidths=.5, linecolor='black')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

conf_matrix = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
plot_confusion_matrix_sns(cm=conf_matrix, classes=target_names, title='Confusion Matrix - Brain CT Stroke')


# --- 10. Sample Predictions Visualization (Optional) ---
test_gen.reset()
images_batch, true_labels_batch_one_hot = next(test_gen)
true_labels_batch = np.argmax(true_labels_batch_one_hot, axis=1)

num_samples_to_show = min(12, len(images_batch))
indices = np.random.choice(len(images_batch), num_samples_to_show, replace=False)

pred_probs_batch = final_model.predict(images_batch)
pred_labels_batch = np.argmax(pred_probs_batch, axis=1)

plt.figure(figsize=(18, 10))
for i, idx in enumerate(indices):
    img = images_batch[idx]
    true_label = target_names[true_labels_batch[idx]]
    pred_label = target_names[pred_labels_batch[idx]]
    pred_confidence = np.max(pred_probs_batch[idx]) * 100

    plt.subplot(3, 4, i + 1)
    plt.imshow(img)
    plt.title(f"True: {true_label}\nPred: {pred_label} ({pred_confidence:.2f}%)",
              color="green" if true_label == pred_label else "red")
    plt.axis('off')
plt.tight_layout()
plt.show()