"""
Level-2 BRAIN MRI specialist: custom grayscale CNN (stage 1) + fine-tuned deeper head (stage 2), healthy vs tumor.

Run from the repository root:   python training/train_brain_mri_cnn.py
Expects data in:                secondary_data/brain_mri/<healthy|tumor>/
Produces:                       models/brain_mri_custom_cnn.h5 (stage-1 model: models/brain_mri_standard_cnn_stage1.h5)
See docs/TRAINING.md and docs/MODELS.md for details.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # use Keras 2 (tf-keras) when running on TensorFlow >= 2.16

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model # Added Sequential, load_model
from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPool2D, Flatten, Dense, Dropout # Added Conv2D, etc.
from tensorflow.keras.regularizers import l2 # Added l2 for regularization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, LearningRateScheduler # Added callbacks

import numpy as np
import pandas as pd
import os
import cv2 # Used for image loading in manual testing, good to keep
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, LabelBinarizer # Added LabelBinarizer
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix # Added more metrics

# --- GPU Configuration ---
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU devices set to allow memory growth.")
else:
    print("No GPU devices found. Training will proceed on CPU.")

# --- Configuration ---
DATA_DIR = 'secondary_data/brain_mri'
IMG_HEIGHT, IMG_WIDTH = 200, 200 # New image size for this model
BATCH_SIZE = 20 # Batch size from the new code
INITIAL_CNN_EPOCHS = 50 # Epochs for initial CNN training
FINE_TUNE_CNN_EPOCHS = 60 # Epochs for fine-tuning the CNN
MODEL_SAVE_PATH_CNN = 'models/brain_mri_standard_cnn_stage1.h5' # Path for initial CNN model
MODEL_SAVE_PATH_FINE_TUNED_CNN = 'models/brain_mri_custom_cnn.h5' # Path for fine-tuned CNN model

CLASSES = ['healthy', 'tumor'] # Consistent class labels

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

# Create DataFrame compatible with the new code's column names
all_data = pd.DataFrame({'JPG': image_paths, 'TUMOR_CATEGORY': labels})

# Label encode for class weights (if needed, though flow_from_dataframe handles categorical)
label_encoder = LabelEncoder()
all_data['encoded_label'] = label_encoder.fit_transform(all_data['TUMOR_CATEGORY'])

print(f"Label mapping: {list(label_encoder.classes_)} -> {list(range(len(label_encoder.classes_)))}")

# --- Handle Class Imbalance: Calculate Class Weights ---
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(all_data['encoded_label']),
    y=all_data['encoded_label']
)
class_weights = {i : class_weights_array[i] for i in range(len(class_weights_array))}

print("\nCalculated Class Weights (Higher weights for minority classes):")
for i, weight in class_weights.items():
    print(f"  Class '{label_encoder.inverse_transform([i])[0]}' (encoded: {i}): {weight:.2f}")

# --- 2. Train/Validation/Test Split ---
# First split for train_val and test
train_val_data, test_data = train_test_split(
    all_data,
    test_size=0.15, # Using 15% for test as per common practice, adjust if original code had specific split
    random_state=42,
    stratify=all_data['TUMOR_CATEGORY']
)

# train_data will be used for training, validation_generator will be created from train_val_data with validation_split
train_data = train_val_data # Renaming for clarity based on original code's variable names

print(f"\nTraining+Validation set size: {len(train_val_data)} images")
print(f"Test set size: {len(test_data)} images")

# --- 3. Image Preprocessing & Augmentation with ImageDataGenerator ---
# Enhanced data augmentation for training (from the new code)
Data_Generator = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True, # Added vertical flip from new code
    fill_mode="nearest",
    validation_split=0.1112 # This split is applied internally to train_val_data
)

# Separate Data Generator for test set (from the new code)
Data_Generator_Test = ImageDataGenerator(rescale=1./255)

# CNN Generators (from the new code)
train_generator = Data_Generator.flow_from_dataframe(
    dataframe=train_data, # Using train_data from our split
    x_col="JPG",
    y_col="TUMOR_CATEGORY",
    color_mode="grayscale", # Grayscale as per new code
    class_mode="categorical", # Categorical as per new code (softmax output)
    subset="training",
    batch_size=BATCH_SIZE,
    target_size=(IMG_HEIGHT, IMG_WIDTH), # New image size
    shuffle=True,
    seed=42
)

validation_generator = Data_Generator.flow_from_dataframe(
    dataframe=train_data, # Using train_data from our split
    x_col="JPG",
    y_col="TUMOR_CATEGORY",
    color_mode="grayscale", # Grayscale as per new code
    class_mode="categorical", # Categorical as per new code (softmax output)
    subset="validation",
    batch_size=BATCH_SIZE,
    target_size=(IMG_HEIGHT, IMG_WIDTH), # New image size
    shuffle=False,
    seed=42
)

test_generator = Data_Generator_Test.flow_from_dataframe(
    dataframe=test_data, # Using test_data from our split
    x_col="JPG",
    y_col="TUMOR_CATEGORY",
    color_mode="grayscale", # Grayscale as per new code
    class_mode="categorical", # Categorical as per new code (softmax output)
    batch_size=BATCH_SIZE,
    target_size=(IMG_HEIGHT, IMG_WIDTH), # New image size
    shuffle=False,
    seed=42
)

print("\nClass Distribution Across Splits (from generators):")
print(f"Train Generator Classes: {train_generator.class_indices}")
print(f"Validation Generator Classes: {validation_generator.class_indices}")
print(f"Test Generator Classes: {test_generator.class_indices}")

# --- 4. Standard CNN Model Definition ---
print("\nBuilding the Standard CNN Model...")
cnn_model = Sequential([
    Conv2D(32, (5,5), activation="relu", padding='same', kernel_regularizer=l2(0.002), input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    
    Conv2D(64, (3,3), activation="relu", padding='same', kernel_regularizer=l2(0.002)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    
    Conv2D(128, (3,3), activation="relu", padding='same', kernel_regularizer=l2(0.002)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    
    Conv2D(256, (3,3), activation="relu", padding='same', kernel_regularizer=l2(0.002)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    
    Conv2D(512, (3,3), activation="relu", padding='same', kernel_regularizer=l2(0.002)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    
    Flatten(),
    Dense(512, activation="relu", kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(len(CLASSES), activation="softmax") # Output layer for 2 classes
])

# Compile model
cnn_model.compile(
    optimizer=Adam(learning_rate=0.00005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Define callbacks for initial CNN training
callbacks_cnn = [
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-7, mode='max'),
    EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True, mode='max')
]

# Display model summary
cnn_model.summary()

# --- 5. Standard CNN Model Training ---
print("\n--- Phase 1: Training Standard CNN Model ---")
train_generator.reset()
validation_generator.reset()

cnn_history = cnn_model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=INITIAL_CNN_EPOCHS,
    steps_per_epoch=len(train_generator),
    validation_steps=len(validation_generator),
    callbacks=callbacks_cnn,
    class_weight=class_weights, # Apply class weights
    verbose=1
)

print(f"Final validation accuracy (Standard CNN): {cnn_history.history['val_accuracy'][-1]*100:.2f}%")
# Save the trained standard CNN model
os.makedirs(os.path.dirname(MODEL_SAVE_PATH_CNN), exist_ok=True)
cnn_model.save(MODEL_SAVE_PATH_CNN)
print(f"Standard CNN model saved as '{MODEL_SAVE_PATH_CNN}'")

# --- 6. Fine-Tuning the Standard CNN Model ---
print("\n--- Phase 2: Fine-tuning Standard CNN Model ---")

# Load the initially trained model to fine-tune it
base_model = load_model(MODEL_SAVE_PATH_CNN, compile=False) # Compile=False as we recompile below

# Unfreeze all layers of the base_model for fine-tuning
for layer in base_model.layers:
    layer.trainable = True
print("Set all layers of the base model to trainable for fine-tuning.")

# Rebuild the top layers (as per the original code's fine-tuning approach)
# This removes the last softmax layer and adds new dense layers
base_model.pop() # Remove the last Dense(2) softmax layer
print("Removed the last Dense(2) layer.")

base_model.add(Flatten()) # Add Flatten if not already there, ensures compatibility
base_model.add(Dense(1024, activation="relu", kernel_regularizer=l2(0.0005)))
base_model.add(BatchNormalization())
base_model.add(Dropout(0.1))
base_model.add(Dense(512, activation="relu", kernel_regularizer=l2(0.0005)))
base_model.add(BatchNormalization())
base_model.add(Dropout(0.1))
base_model.add(Dense(256, activation="relu", kernel_regularizer=l2(0.0005)))
base_model.add(BatchNormalization())
base_model.add(Dropout(0.1))
base_model.add(Dense(len(CLASSES), activation="softmax")) # New output layer for 2 classes
print("Added new fully connected layers for fine-tuning.")

fine_tuned_cnn = base_model

# Cosine decay scheduler (from the new code)
def lr_schedule(epoch, initial_lr=1e-4):
    epochs_total = FINE_TUNE_CNN_EPOCHS # Use the total epochs for fine-tuning
    lr = initial_lr * (1 + np.cos(epoch * np.pi / epochs_total)) / 2
    return max(lr, 1e-7) # Ensure minimum LR is not too low

# Compile fine-tuned model
fine_tuned_cnn.compile(optimizer=Adam(learning_rate=1e-4), # Initial LR for scheduler
                      loss="categorical_crossentropy",
                      metrics=["accuracy"])
print("Compiled fine-tuned model.")

# Define callbacks for fine-tuning
callbacks_fine_tune = [
    LearningRateScheduler(lr_schedule),
    EarlyStopping(monitor='val_accuracy', patience=25, restore_best_weights=True, mode='max')
]
print("Defined callbacks for fine-tuning.")

fine_tuned_cnn.summary()


# Fine-tune the model
fine_tuned_history = fine_tuned_cnn.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=FINE_TUNE_CNN_EPOCHS,
    steps_per_epoch=len(train_generator),
    validation_steps=len(validation_generator),
    callbacks=callbacks_fine_tune,
    class_weight=class_weights, # Apply class weights
    verbose=1
)

print(f"Final validation accuracy after fine-tuning: {fine_tuned_history.history['val_accuracy'][-1]*100:.2f}%")

# Save the fine-tuned model
os.makedirs(os.path.dirname(MODEL_SAVE_PATH_FINE_TUNED_CNN), exist_ok=True)
fine_tuned_cnn.save(MODEL_SAVE_PATH_FINE_TUNED_CNN)
print(f"Fine-tuned CNN model saved as '{MODEL_SAVE_PATH_FINE_TUNED_CNN}'")

# --- 7. Plot Training History ---
def plot_training_history(history, title='Training History'):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['loss'] # Corrected: should be val_loss from history
    if 'val_loss' in history.history:
        val_loss = history.history['val_loss']
    else:
        print("Warning: 'val_loss' not found in history. Using 'loss' for validation loss plot.")

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, label='Training Accuracy')
    plt.plot(epochs, val_acc, label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, label='Training Loss')
    plt.plot(epochs, val_loss, label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

plot_training_history(cnn_history, title='Standard CNN Training History (Phase 1)')
plot_training_history(fine_tuned_history, title='Fine-Tuned CNN Training History (Phase 2)')


# --- 8. Evaluate on Test Set ---
print("\n--- Evaluating Fine-Tuned CNN Model on Test Set ---")
test_generator.reset()
pred_probs = fine_tuned_cnn.predict(test_generator, verbose=1)
y_pred = np.argmax(pred_probs, axis=1) # Convert softmax to class indices
y_true = test_generator.classes # True labels from generator

# Get the true class names in the order they were encoded (0, 1, ...)
# This relies on LabelEncoder's default alphabetical sorting of classes
class_labels_ordered = list(label_encoder.classes_) # Corrected line

accuracy = accuracy_score(y_true, y_pred) * 100
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100

# ROC AUC for binary classification (assuming 'tumor' is the positive class, index 1)
# You might need to check if 'tumor' is indeed index 1 based on label_encoder.classes_
# If 'healthy' is index 0 and 'tumor' is index 1, then pred_probs[:, 1] is correct for ROC AUC for 'tumor' class.
# If 'tumor' is index 0 and 'healthy' is index 1, you'd use pred_probs[:, 0] and inverse y_true for standard AUC calc.
# For simplicity, assuming 'tumor' is the positive class (index 1) for AUC.
roc_auc = roc_auc_score(y_true, pred_probs[:, 1]) * 100 

print("Fine-Tuned CNN Model Evaluation")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision: {precision:.2f}%")
print(f"Recall: {recall:.2f}%")
print(f"F1 Score: {f1:.2f}%")
print(f"ROC-AUC Score: {roc_auc:.2f}%")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels_ordered, zero_division=0))

# Visualize the Confusion Matrix
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels_ordered, yticklabels=class_labels_ordered)
plt.title('Confusion Matrix - Fine-Tuned CNN (Test Set)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# Rest of the code remains the same...


# --- 9. Save the Final Model ---
fine_tuned_cnn.save(MODEL_SAVE_PATH_FINE_TUNED_CNN)
print(f"Fine-tuned CNN model saved as '{MODEL_SAVE_PATH_FINE_TUNED_CNN}'")

# --- 10. Visualize Sample Predictions (Optional) ---
# This section uses the test_generator to show some sample images with predictions
test_generator.reset()
# Get a batch of images and true labels
images_batch, true_labels_batch_one_hot = next(test_generator)
# Convert one-hot true labels to class indices
true_labels_batch = np.argmax(true_labels_batch_one_hot, axis=1)

num_samples = min(6, len(images_batch)) # Show up to 6 samples from the batch
indices = np.random.choice(len(images_batch), num_samples, replace=False)
pred_probs_batch = fine_tuned_cnn.predict(images_batch)
pred_labels_batch = np.argmax(pred_probs_batch, axis=1)

plt.figure(figsize=(15, 5))
for i, idx in enumerate(indices):
    img = images_batch[idx]
    true_label = class_labels_ordered[true_labels_batch[idx]]
    pred_label = class_labels_ordered[pred_labels_batch[idx]]
    pred_prob = pred_probs_batch[idx][pred_labels_batch[idx]] * 100

    plt.subplot(1, num_samples, i + 1)
    # Ensure image is 2D for grayscale display
    plt.imshow(img.squeeze(), cmap='gray')
    plt.title(f"True: {true_label}\nPred: {pred_label} ({pred_prob:.2f}%)")
    plt.axis('off')
plt.tight_layout()
plt.show()