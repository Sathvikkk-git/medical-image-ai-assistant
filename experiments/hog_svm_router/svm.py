import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib # For saving the model and scaler

# --- Configuration ---
TRAIN_CSV_PATH = 'train_hog_features.csv'
VAL_CSV_PATH = 'val_hog_features.csv'

# SVM Hyperparameters (can be tuned with GridSearchCV)
# For a start, we'll use common defaults.
SVM_C = 1.0        # Regularization parameter
SVM_KERNEL = 'rbf' # Kernel type ('linear', 'poly', 'rbf', 'sigmoid')
SVM_GAMMA = 'scale' # Kernel coefficient for 'rbf', 'poly' and 'sigmoid'

# Set to True to perform GridSearchCV for hyperparameter tuning (slower)
PERFORM_GRID_SEARCH = False # Let's start with False, can be set to True later

# --- Helper Functions ---
def load_data(csv_path):
    """Loads data from a CSV file."""
    try:
        df = pd.read_csv(csv_path)
        if 'label' not in df.columns:
            raise ValueError("CSV file must contain a 'label' column.")
        # Ensure all feature columns are numeric, handling potential errors
        feature_cols = [col for col in df.columns if col != 'label']
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df.dropna(inplace=True) # Drop rows with NaN values that might result from coerce
        
        X = df.drop('label', axis=1)
        y = df['label']
        return X, y
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        return None, None
    except Exception as e:
        print(f"Error loading data from {csv_path}: {e}")
        return None, None

def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix'):
    """Plots a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

# --- Main Script ---
def main():
    """
    Main function to load data, train SVM, and evaluate.
    """
    print("Loading training data...")
    X_train_raw, y_train_raw = load_data(TRAIN_CSV_PATH)
    if X_train_raw is None:
        return

    print("Loading validation data...")
    X_val_raw, y_val_raw = load_data(VAL_CSV_PATH)
    if X_val_raw is None:
        return

    if X_train_raw.empty or X_val_raw.empty:
        print("Training or validation data is empty after loading. Exiting.")
        return
        
    print(f"Training data shape: X={X_train_raw.shape}, y={y_train_raw.shape}")
    print(f"Validation data shape: X={X_val_raw.shape}, y={y_val_raw.shape}")

    # 1. Label Encoding
    print("\nEncoding labels...")
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_val = label_encoder.transform(y_val_raw)
    
    # Save the encoder for later use (e.g., if you deploy the model)
    joblib.dump(label_encoder, 'label_encoder.joblib')
    print(f"Labels encoded. Classes: {label_encoder.classes_}")

    # 2. Feature Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw) # Use the scaler fitted on training data

    # Save the scaler for later use
    joblib.dump(scaler, 'feature_scaler.joblib')
    print("Features scaled.")

    # 3. SVM Model Training
    if PERFORM_GRID_SEARCH:
        print("\nPerforming GridSearchCV for hyperparameter tuning...")
        # Define the parameter grid
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.01, 0.001],
            'kernel': ['rbf', 'linear'] # Can add 'poly' but it might be slow
        }
        # Create a GridSearchCV object
        # cv=3 means 3-fold cross-validation. Adjust as needed.
        # n_jobs=-1 uses all available CPU cores.
        grid_search = GridSearchCV(SVC(probability=True), param_grid, cv=3, verbose=2, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters found: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        model = grid_search.best_estimator_
    else:
        print(f"\nTraining SVM model with C={SVM_C}, kernel='{SVM_KERNEL}', gamma='{SVM_GAMMA}'...")
        model = SVC(C=SVM_C, kernel=SVM_KERNEL, gamma=SVM_GAMMA, probability=True, random_state=42)
        model.fit(X_train, y_train)
        print("SVM model trained.")

    # Save the trained model
    joblib.dump(model, 'svm_hog_model.joblib')
    print("Trained SVM model saved to svm_hog_model.joblib")

    # 4. Prediction and Evaluation
    print("\nEvaluating model on validation set...")
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)
    print(f"\nValidation Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    # Use target_names for readable labels in the report
    report = classification_report(y_val, y_pred, target_names=label_encoder.classes_, zero_division=0)
    print(report)

    print("\nConfusion Matrix:")
    # Plotting the confusion matrix
    plot_confusion_matrix(y_val, y_pred, classes=label_encoder.classes_, title='Confusion Matrix - Validation Set')
    
    # To show which original labels correspond to which encoded labels:
    print("\nLabel Encoding Mapping:")
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"{class_name} -> {i}")

if __name__ == '__main__':
    # Before running, ensure you have the CSV files from the HOG extraction step.
    # And install necessary libraries:
    # pip install pandas scikit-learn matplotlib seaborn joblib
    main()
