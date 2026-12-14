"""
Level-2 LUNG CT specialist: MobileNetV2, Normal vs Tumor.

Run from the repository root:   python training/train_lung_ct_mobilenetv2.py
Expects data in:                secondary_data/lung_ct/<Normal|Tumor>/
Produces:                       MobileNetV2_Lung_CT_Model-...-<acc>.h5 in the repo root -> copy it to models/lung_ct_mobilenetv2.h5
See docs/TRAINING.md and docs/MODELS.md for details.
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # use Keras 2 (tf-keras) when running on TensorFlow >= 2.16

import os
import time
import shutil
import pathlib
import itertools
import numpy as np
import pandas as pd
import seaborn as sns
sns.set_style('darkgrid')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.metrics import categorical_crossentropy
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Activation, Dropout, BatchNormalization
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

import warnings
warnings.filterwarnings("ignore")

print('Modules loaded')

# --- GPU Configuration ---
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU devices set to allow memory growth.")
else:
    print("No GPU devices found. Training will proceed on CPU.")

# --- Data Source Setup (UPDATED FOR LOCAL EXECUTION) ---
# IMPORTANT: For local execution, you MUST set the BASE_DATA_PATH correctly!

# --- DEFINE YOUR LOCAL DATASET PATH HERE ---
# Example: If your 'lung_ct' folder is located at 'C:/Users/YourUser/Documents/MedicalData/lung_ct'
# then you should set DATASET_ROOT_DIR = 'C:/Users/YourUser/Documents/MedicalData/lung_ct'
# This assumes 'lung_ct' directly contains 'Tumor' and 'Normal' subfolders.
DATASET_ROOT_DIR = 'secondary_data/lung_ct' # <<< YOU MUST CHANGE THIS LINE if the path is different!
                                            # For example, if 'lung_ct' is directly in your working directory,
                                            # it could be 'lung_ct' or './lung_ct'.

# Define target class names - directly corresponding to folder names
ACTUAL_CLASS_NAMES = ['Normal', 'Tumor'] # Assuming these are the folder names inside DATASET_ROOT_DIR

# --- Data Loading and DataFrame Creation Functions ---
def define_paths_iq_othnccd(base_dir):
    filepaths = []
    labels = []

    # UPDATED: Directly map folder names to their labels
    # These should match the subfolder names within DATASET_ROOT_DIR
    target_folders = ACTUAL_CLASS_NAMES

    for folder_name in target_folders:
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(folder_path):
            print(f"Warning: Directory '{folder_path}' not found. Skipping class '{folder_name}'.")
            continue

        for filename in os.listdir(folder_path):
            fpath = os.path.join(folder_path, filename)
            if os.path.isfile(fpath):
                filepaths.append(fpath)
                labels.append(folder_name) # The label is simply the folder name

    return filepaths, labels

def define_df(files, classes):
    Fseries = pd.Series(files, name= 'filepaths')
    Lseries = pd.Series(classes, name='labels')
    return pd.concat([Fseries, Lseries], axis= 1)

def full_data(data_dir):
    files, classes = define_paths_iq_othnccd(data_dir)
    df = define_df(files, classes)
    strat = df['labels']
    train_df, dummy_df = train_test_split(df, train_size= 0.8, shuffle= True, random_state= 123, stratify= strat)

    strat = dummy_df['labels']
    valid_df, test_df = train_test_split(dummy_df, train_size= 0.5, shuffle= True, random_state= 123, stratify= strat)

    return train_df, valid_df, test_df

def split_data_for_iq_othnccd(main_data_dir):
    return full_data(main_data_dir)

# --- Class Imbalance: Calculate Class Weights ---
def calculate_class_weights(df, class_names):
    # Ensure class_names are sorted to match ImageDataGenerator's internal sorting
    # which is often alphabetical.
    sorted_class_names = sorted(class_names)
    label_to_int = {label: i for i, label in enumerate(sorted_class_names)}
    encoded_labels = df['labels'].map(label_to_int)

    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(encoded_labels),
        y=encoded_labels
    )
    class_weights = {i: weight for i, weight in enumerate(class_weights_array)}
    return class_weights, sorted_class_names


# --- Image Data Generator Creation ---
def create_model_data (train_df, valid_df, test_df, batch_size):
    img_size = (224, 224)
    channels = 3
    color = 'rgb'

    ts_length = len(test_df)
    test_batch_size = max(1, ts_length // 10) # Roughly 10 batches for test set

    tr_gen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    ts_gen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )

    train_gen = tr_gen.flow_from_dataframe(train_df, x_col='filepaths', y_col='labels',
                                           target_size=img_size, class_mode='categorical',
                                           color_mode=color, shuffle=True, batch_size=batch_size)

    valid_gen = ts_gen.flow_from_dataframe(valid_df, x_col='filepaths', y_col='labels',
                                           target_size=img_size, class_mode='categorical',
                                           color_mode=color, shuffle=True, batch_size=batch_size)

    test_gen = ts_gen.flow_from_dataframe(test_df, x_col='filepaths', y_col='labels',
                                          target_size=img_size, class_mode='categorical',
                                          color_mode=color, shuffle=False, batch_size=test_batch_size)

    return train_gen, valid_gen, test_gen, test_batch_size


# --- Display Functions ---
def show_images(gen):
    g_dict = gen.class_indices
    classes = list(g_dict.keys())
    images, labels = next(gen)
    plt.figure(figsize=(20, 20))
    length = len(labels)
    sample = min(length, 25)

    for i in range(sample):
        plt.subplot(5, 5, i + 1)
        image = (images[i] + 1) / 2 # Rescale from [-1, 1] to [0, 1] for display
        plt.imshow(image)
        index = np.argmax(labels[i])
        class_name = classes[index]
        plt.title(class_name, color='blue', fontsize=12)
        plt.axis('off')
    plt.show()

def plot_label_count(df, plot_title):
    vcounts = df['labels'].value_counts()
    labels = vcounts.keys().tolist()
    values = vcounts.tolist()
    lcount = len(labels)

    if lcount > 55:
        print('The number of labels is > 55, no plot will be produced')
    else:
        plot_labels(lcount, labels, values, plot_title)

def plot_labels(lcount, labels, values, plot_title):
    width = lcount * 4
    width = np.min([width, 20])
    plt.figure(figsize=(width, 5))
    form = {'family': 'serif', 'color': 'blue', 'size': 25}
    sns.barplot(x=labels, y=values)
    plt.title(f'Images per Label in {plot_title} data', fontsize=24, color='blue')
    plt.xticks(rotation=90, fontsize=18)
    plt.yticks(fontsize=18)
    plt.xlabel('CLASS', fontdict=form)
    yaxis_label = 'IMAGE COUNT'
    plt.ylabel(yaxis_label, fontdict=form)
    rotation = 'vertical' if lcount >= 8 else 'horizontal'
    for i in range(lcount):
        plt.text(i, values[i] / 2, str(values[i]), fontsize=12,
                 rotation=rotation, color='yellow', ha='center')
    plt.show()

# --- Custom Callback ---
class MyCallback(keras.callbacks.Callback):
    def __init__(self, model, patience, stop_patience, threshold, factor, batches, epochs, ask_epoch):
        super(MyCallback, self).__init__()
        self.model = model
        self.patience = patience
        self.stop_patience = stop_patience
        self.threshold = threshold
        self.factor = factor
        self.batches = batches
        self.epochs = epochs
        self.ask_epoch = ask_epoch
        self.ask_epoch_initial = ask_epoch

        self.count = 0
        self.stop_count = 0
        self.best_epoch = 1
        self.initial_lr = float(tf.keras.backend.get_value(model.optimizer.lr))
        self.highest_tracc = 0.0
        self.lowest_vloss = np.inf
        self.best_weights = self.model.get_weights()
        self.initial_weights = self.model.get_weights()

    def on_train_begin(self, logs=None):
        msg = 'Do you want model asks you to halt the training [y/n] ?'
        print(msg)
        ans = input('')
        if ans.lower() == 'y':
            self.ask_permission = 1
        else:
            self.ask_permission = 0

        msg = '{0:^8s}{1:^10s}{2:^9s}{3:^9s}{4:^9s}{5:^9s}{6:^9s}{7:^10s}{8:10s}{9:^8s}'.format('Epoch', 'Loss', 'Accuracy', 'V_loss', 'V_acc', 'LR', 'Next LR', 'Monitor','% Improv', 'Duration')
        print(msg)
        self.start_time = time.time()

    def on_train_end(self, logs=None):
        stop_time = time.time()
        tr_duration = stop_time - self.start_time
        hours = tr_duration // 3600
        minutes = (tr_duration - (hours * 3600)) // 60
        seconds = tr_duration - ((hours * 3600) + (minutes * 60))

        msg = f'training elapsed time was {str(hours)} hours, {minutes:4.1f} minutes, {seconds:4.2f} seconds)'
        print(msg)
        self.model.set_weights(self.best_weights)

    def on_train_batch_end(self, batch, logs=None):
        acc = logs.get('accuracy') * 100
        loss = logs.get('loss')
        msg = '{0:20s}processing batch {1:} of {2:5s}-   accuracy=   {3:5.3f}   -   loss: {4:8.5f}'.format(' ', str(batch), str(self.batches), acc, loss)
        print(msg, '\r', end= '')

    def on_epoch_begin(self, epoch, logs=None):
        self.ep_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        ep_end = time.time()
        duration = ep_end - self.ep_start

        lr = float(tf.keras.backend.get_value(self.model.optimizer.lr))
        current_lr = lr
        acc = logs.get('accuracy')
        v_acc = logs.get('val_accuracy')
        loss = logs.get('loss')
        v_loss = logs.get('val_loss')

        if acc < self.threshold:
            monitor = 'accuracy'
            pimprov = (acc - self.highest_tracc ) * 100 / self.highest_tracc if self.highest_tracc != 0 else 0.0

            if acc > self.highest_tracc:
                self.highest_tracc = acc
                self.best_weights = self.model.get_weights()
                self.count = 0
                self.stop_count = 0
                if v_loss < self.lowest_vloss:
                    self.lowest_vloss = v_loss
                self.best_epoch = epoch + 1
            else:
                if self.count >= self.patience - 1:
                    lr = lr * self.factor
                    tf.keras.backend.set_value(self.model.optimizer.lr, lr)
                    self.count = 0
                    self.stop_count = self.stop_count + 1
                    if v_loss < self.lowest_vloss:
                        self.lowest_vloss = v_loss
                else:
                    self.count = self.count + 1

        else:
            monitor = 'val_loss'
            pimprov = (self.lowest_vloss - v_loss ) * 100 / self.lowest_vloss if self.lowest_vloss != np.inf else 0.0

            if v_loss < self.lowest_vloss:
                self.lowest_vloss = v_loss
                self.best_weights = self.model.get_weights()
                self.count = 0
                self.stop_count = 0
                self.best_epoch = epoch + 1
            else:
                if self.count >= self.patience - 1:
                    lr = lr * self.factor
                    self.stop_count = self.stop_count + 1
                    self.count = 0
                    tf.keras.backend.set_value(self.model.optimizer.lr, lr)
                else:
                    self.count = self.count + 1
                if acc > self.highest_tracc:
                    self.highest_tracc = acc

        msg = f'{str(epoch + 1):^3s}/{str(self.epochs):4s} {loss:^9.3f}{acc * 100:^9.3f}{v_loss:^9.5f}{v_acc * 100:^9.3f}{current_lr:^9.5f}{lr:^9.5f}{monitor:^11s}{pimprov:^10.2f}{duration:^8.2f}'
        print(msg)

        if self.stop_count > self.stop_patience - 1:
            msg = f' training has been halted at epoch {epoch + 1} after {self.stop_patience} adjustments of learning rate with no improvement'
            print(msg)
            self.model.stop_training = True

        else:
            if self.ask_epoch != None and self.ask_permission != 0:
                if epoch + 1 >= self.ask_epoch:
                    msg = 'enter H to halt training or an integer for number of epochs to run then ask again'
                    print(msg)
                    ans = input('')
                    if ans.lower() == 'h':
                        msg = f'training has been halted at epoch {epoch + 1} due to user input'
                        print(msg)
                        self.model.stop_training = True
                    else:
                        try:
                            ans = int(ans)
                            self.ask_epoch += ans
                            msg = f' training will continue until epoch {str(self.ask_epoch)}'
                            print(msg)
                            msg = '{0:^8s}{1:^10s}{2:^9s}{3:^9s}{4:^9s}{5:^9s}{6:^9s}{7:^10s}{8:10s}{9:^8s}'.format('Epoch', 'Loss', 'Accuracy', 'V_loss', 'V_acc', 'LR', 'Next LR', 'Monitor', '% Improv', 'Duration')
                            print(msg)
                        except Exception:
                            print('Invalid input, continuing without asking.')
                            self.ask_permission = 0

# --- Plotting Functions ---
def plot_training(hist, initial_epochs=0):
    # CORRECTED: Access keys directly from the 'hist' dictionary
    total_epochs = len(hist['accuracy'])
    Epochs = [initial_epochs + i + 1 for i in range(total_epochs)]

    tr_acc = hist['accuracy']
    tr_loss = hist['loss']
    val_acc = hist['val_accuracy']
    val_loss = hist['val_loss']
    
    index_loss = np.argmin(val_loss)
    val_lowest = val_loss[index_loss]
    index_acc = np.argmax(val_acc)
    acc_highest = val_acc[index_acc]
    
    loss_label = f'best epoch= {str(Epochs[index_loss])}'
    acc_label = f'best epoch= {str(Epochs[index_acc])}'

    plt.figure(figsize= (20, 8))
    plt.style.use('fivethirtyeight')

    plt.subplot(1, 2, 1)
    plt.plot(Epochs, tr_loss, 'r', label= 'Training loss')
    plt.plot(Epochs, val_loss, 'g', label= 'Validation loss')
    plt.scatter(Epochs[index_loss], val_lowest, s= 150, c= 'blue', label= loss_label)
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(Epochs, tr_acc, 'r', label= 'Training Accuracy')
    plt.plot(Epochs, val_acc, 'g', label= 'Validation Accuracy')
    plt.scatter(Epochs[index_acc] , acc_highest, s= 150, c= 'blue', label= acc_label)
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(cm, classes, normalize= False, title= 'Confusion Matrix', cmap= plt.cm.Blues):
    plt.figure(figsize= (10, 10))
    plt.imshow(cm, interpolation= 'nearest', cmap= cmap)
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation= 45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis= 1)[:, np.newaxis]
        print('Normalized Confusion Matrix')
    else:
        print('Confusion Matrix, Without Normalization')

    print(cm)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j], horizontalalignment= 'center', color= 'white' if cm[i, j] > thresh else 'black')

    plt.tight_layout()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

# --- Main Execution Block ---

print(f"Please ensure '{DATASET_ROOT_DIR}' exists and contains 'Tumor' and 'Normal' subfolders with images.")
print("Attempting to load data from the specified path...")

try:
    train_df, valid_df, test_df = split_data_for_iq_othnccd(DATASET_ROOT_DIR)

    class_weights, sorted_class_names_for_gen = calculate_class_weights(train_df, ACTUAL_CLASS_NAMES)
    print("\nCalculated Class Weights (based on alphabetical order of classes from generator):")
    for i, weight in class_weights.items():
        print(f"   Class '{sorted_class_names_for_gen[i]}': {weight:.2f}")

    BATCH_SIZE = 40
    train_gen, valid_gen, test_gen, test_batch_size_actual = create_model_data(train_df, valid_df, test_df, BATCH_SIZE)

    print("\nDisplaying sample images from training generator:")
    show_images(train_gen)
    print("\nPlotting label counts for training data:")
    plot_label_count(train_df, 'Train')

    classes_from_generator = list(train_gen.class_indices.keys())
    print(f"\nClasses order as determined by ImageDataGenerator: {classes_from_generator}")

except Exception as e:
    print(f"Error during data loading or splitting: {e}")
    print(f"Please verify your 'DATASET_ROOT_DIR' ('{DATASET_ROOT_DIR}') points directly to the folder containing 'Tumor' and 'Normal' subfolders.")
    print(f"Error details: {e}")
    exit()


# --- Create MobileNetV2 Model Structure ---
IMG_SIZE = (224, 224)
CHANNELS = 3
INPUT_SHAPE = (IMG_SIZE[0], IMG_SIZE[1], CHANNELS)
CLASS_COUNT = len(ACTUAL_CLASS_NAMES)

print(f"\nBuilding MobileNetV2 Model with input shape {INPUT_SHAPE} and {CLASS_COUNT} classes ('Normal', 'Tumor')...")

# Load the MobileNetV2 pre-trained model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=INPUT_SHAPE)

# --- Phase 1: Feature Extraction - Freeze the base model ---
base_model.trainable = False
print("\n--- Phase 1: Feature Extraction (MobileNetV2 base model frozen) ---")

model = Sequential([
    base_model,
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(CLASS_COUNT, activation='softmax')
])

# Use Adamax optimizer for general training
model.compile(optimizer=Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Model plotting functionality is skipped as pydot/graphviz are not found or not required.
print("Model plotting functionality is skipped.")


# --- Training Parameters and Callbacks for Phase 1 ---
INITIAL_EPOCHS = 10 # Initial epochs for training the classification head
PATIENCE = 5
STOP_PATIENCE = 3
THRESHOLD = 0.9 # Accuracy threshold for monitoring
FACTOR = 0.5
ASK_EPOCH = 5 # Ask user to halt after this many epochs

BATCHES_PER_EPOCH_TRAIN = int(np.ceil(len(train_gen.labels) / BATCH_SIZE))

print(f"\n--- Training Phase 1 (Feature Extraction) for {INITIAL_EPOCHS} Epochs ---")
callbacks_phase1 = [MyCallback(model=model, patience=PATIENCE, stop_patience=STOP_PATIENCE, threshold=THRESHOLD,
                               factor=FACTOR, batches=BATCHES_PER_EPOCH_TRAIN, epochs=INITIAL_EPOCHS, ask_epoch=ASK_EPOCH)]

history_phase1 = model.fit(x=train_gen, epochs=INITIAL_EPOCHS, verbose=0, callbacks=callbacks_phase1,
                           validation_data=valid_gen, validation_steps=None, shuffle=False,
                           class_weight=class_weights)

print("\nPhase 1 Training Complete.")


# --- Phase 2: Fine-tuning - Unfreeze top layers of base model ---
base_model.trainable = True

print(f"Number of layers in MobileNetV2 base model: {len(base_model.layers)}")
print("Unfreezing MobileNetV2 base model for fine-tuning...")

print("\n--- Phase 2: Fine-tuning (MobileNetV2 base model unfrozen) ---")
# Recompile the model with a very low learning rate for fine-tuning
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

FINE_TUNE_EPOCHS = 50 # Additional epochs for fine-tuning
TOTAL_EPOCHS = INITIAL_EPOCHS + FINE_TUNE_EPOCHS

callbacks_phase2 = [MyCallback(model=model, patience=PATIENCE, stop_patience=STOP_PATIENCE, threshold=THRESHOLD,
                               factor=FACTOR, batches=BATCHES_PER_EPOCH_TRAIN, epochs=TOTAL_EPOCHS,
                               ask_epoch=INITIAL_EPOCHS + ASK_EPOCH)]

print(f"\n--- Training Phase 2 (Fine-tuning) for {FINE_TUNE_EPOCHS} additional Epochs ---")
history_phase2 = model.fit(x=train_gen, epochs=TOTAL_EPOCHS, initial_epoch=INITIAL_EPOCHS,
                           verbose=0, callbacks=callbacks_phase2,
                           validation_data=valid_gen, validation_steps=None, shuffle=False,
                           class_weight=class_weights)

# Combine history for plotting
history_combined = {}
for key in history_phase1.history.keys():
    history_combined[key] = history_phase1.history[key] + history_phase2.history[key]


# --- Plot Training History ---
print("\nPlotting combined training history:")
plot_training(history_combined, initial_epochs=0)


# --- Evaluate on Test Set ---
print("\n--- Evaluating MobileNetV2 Model on Test Set ---")
ts_length = len(test_df)
test_steps_actual = ts_length // test_batch_size_actual
test_loss, test_accuracy = model.evaluate(test_gen, steps=test_steps_actual, verbose=1)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy*100:.2f}%")

print("\n--- Making Predictions on Test Set for Detailed Report ---")
test_gen.reset()
predictions = model.predict(test_gen, steps=test_steps_actual, verbose=1)
y_pred_encoded = np.argmax(predictions, axis=1)

y_true_encoded = test_gen.classes

idx_to_class = dict((v,k) for k,v in train_gen.class_indices.items())
y_pred_labels = [idx_to_class[idx] for idx in y_pred_encoded]
y_true_labels = [idx_to_class[idx] for idx in y_true_encoded]

print("\nClassification Report:")
print(classification_report(y_true_labels, y_pred_labels, target_names=ACTUAL_CLASS_NAMES))

overall_accuracy = accuracy_score(y_true_labels, y_pred_labels)
print("Overall Accuracy of the Model:","{:.1f}%".format(overall_accuracy*100))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true_labels, y_pred_labels, labels=ACTUAL_CLASS_NAMES)
plot_confusion_matrix(cm=cm, classes=ACTUAL_CLASS_NAMES, title='Confusion Matrix (MobileNetV2 Model)')


# --- Model and Weights Saving ---
MODEL_NAME = "MobileNetV2_Lung_CT_Model"
SUBJECT = "LungCancerClassification_Tumor_Normal"
ACCURACY_PERCENT = test_accuracy * 100
SAVE_PATH = '' # You might want to define a specific path for saving models/weights locally

SAVE_ID = str(f'{MODEL_NAME}-{SUBJECT}-{"%.2f" %round(ACCURACY_PERCENT, 2)}.h5')
MODEL_SAVE_LOC = os.path.join(SAVE_PATH, SAVE_ID)
model.save(MODEL_SAVE_LOC)
print(f'\nModel was saved as {MODEL_SAVE_LOC}')

WEIGHT_SAVE_ID = str(f'{MODEL_NAME}-{SUBJECT}-weights.h5')
WEIGHTS_SAVE_LOC = os.path.join(SAVE_PATH, WEIGHT_SAVE_ID)
model.save_weights(WEIGHTS_SAVE_LOC)
print(f'Weights were saved as {WEIGHTS_SAVE_LOC}')

CLASS_DICT_CSV_NAME = f'{SUBJECT}-class_dict.csv'
CLASS_DICT_SAVE_LOC = os.path.join(SAVE_PATH, CLASS_DICT_CSV_NAME)

class_dict_df = pd.DataFrame({
    'class_index': [i for i in range(len(ACTUAL_CLASS_NAMES))],
    'class': ACTUAL_CLASS_NAMES,
    'height': IMG_SIZE[0],
    'width': IMG_SIZE[1]
})
class_dict_df.to_csv(CLASS_DICT_SAVE_LOC, index= False)
print(f'Class dictionary CSV file was saved as {CLASS_DICT_SAVE_LOC}')