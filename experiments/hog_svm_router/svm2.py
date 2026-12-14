import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib # For saving/loading the model

# --- Configuration ---
TRAIN_CSV_NAME = 'train_hog_features.csv'
VAL_CSV_NAME = 'val_hog_features.csv'
MODEL_SAVE_PATH = 'svm_hog_model2.joblib'

def load_data(csv_path):
    """
    Loads HOG features and labels from a CSV file.

    Args:
        csv_path (str): Path to the CSV file.

    Returns:
        pandas.DataFrame: Loaded DataFrame.
    """
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} samples from {csv_path}")
        return df
    except FileNotFoundError:
        print(f"Error: {csv_path} not found. Please ensure feature extraction was successful.")
        return pd.DataFrame()

def train_svm_model(X_train, y_train):
    """
    Trains an SVM model using Randomized Search for hyperparameter tuning.

    Args:
        X_train (numpy.ndarray or pandas.DataFrame): Training features.
        y_train (numpy.ndarray or pandas.Series): Training labels.

    Returns:
        sklearn.svm.SVC: The best trained SVM model.
    """
    print("\nStarting SVM training with Randomized Search...")

    # Define the parameter distributions for RandomizedSearchCV
    # C: Inverse of regularization strength; must be strictly positive.
    #    Smaller values specify stronger regularization.
    # gamma: Kernel coefficient for 'rbf', 'poly' and 'sigmoid'.
    #    'scale' uses 1 / (n_features * X.var()) as value of gamma
    #    'auto' uses 1 / n_features
    param_distributions = {
        'C': np.logspace(-2, 2, 5), # Example: 0.01, 0.1, 1, 10, 100
        'gamma': np.logspace(-3, 1, 5), # Example: 0.001, 0.01, 0.1, 1, 10
        'kernel': ['rbf'] # RBF kernel is generally a good starting point for image features
    }

    # Initialize SVC model
    svm = SVC(random_state=42, probability=True) # probability=True for predict_proba if needed later

    # Setup RandomizedSearchCV
    # n_iter: Number of parameter settings that are sampled.
    #         A higher number means a more exhaustive search, but also longer runtime.
    # cv: Number of folds for cross-validation.
    # verbose: Controls the verbosity: higher values mean more messages.
    # n_jobs: Number of jobs to run in parallel. -1 means using all processors.
    random_search = RandomizedSearchCV(
        estimator=svm,
        param_distributions=param_distributions,
        n_iter=50,  # Number of random combinations to try (adjust as needed)
        cv=5,       # 5-fold cross-validation
        verbose=2,  # Print progress messages
        random_state=42, # For reproducibility
        n_jobs=-1   # Use all available CPU cores
    )

    # Perform the search
    random_search.fit(X_train, y_train)

    print("\nRandomized Search complete.")
    print(f"Best parameters found: {random_search.best_params_}")
    print(f"Best cross-validation accuracy: {random_search.best_score_:.4f}")

    return random_search.best_estimator_

def evaluate_model(model, X_test, y_test, dataset_name="Test"):
    """
    Evaluates the trained model on a given dataset.

    Args:
        model (sklearn.svm.SVC): Trained SVM model.
        X_test (numpy.ndarray or pandas.DataFrame): Test features.
        y_test (numpy.ndarray or pandas.Series): Test labels.
        dataset_name (str): Name of the dataset being evaluated (e.g., "Test", "Validation").
    """
    print(f"\nEvaluating model on {dataset_name} dataset...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\n{dataset_name} Accuracy: {accuracy:.4f}")
    print(f"\n{dataset_name} Classification Report:\n{report}")

def main():
    """
    Main function to load data, train, and evaluate the SVM model.
    """
    # Load training data
    train_df = load_data(TRAIN_CSV_NAME)
    if train_df.empty:
        return

    # Load validation data
    val_df = load_data(VAL_CSV_NAME)
    # Note: For typical ML workflows, you'd split your *training* data into train/validation
    # and keep a separate *test* set. Since your HOG script already created train/val CSVs,
    # we'll use 'train_df' for training the model (and internal cross-validation by RandomizedSearchCV)
    # and 'val_df' as our final evaluation set.

    # Prepare data for SVM
    X_train = train_df.drop('label', axis=1)
    y_train = train_df['label']

    X_val = val_df.drop('label', axis=1)
    y_val = val_df['label']

    # Scale features
    # It's crucial to scale features for SVMs, as they are sensitive to feature magnitudes.
    # Fit scaler only on training data to prevent data leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) # Transform validation data using the *same* scaler

    # Train the SVM model with Randomized Search
    best_svm_model = train_svm_model(X_train_scaled, y_train)

    # Evaluate the best model on the validation set
    evaluate_model(best_svm_model, X_val_scaled, y_val, dataset_name="Validation")

    # Save the trained model (including the scaler if you want to use it for new predictions)
    # For simplicity, we'll just save the model here. If you need to predict on new, unscaled data,
    # you'd need to save and load the scaler as well.
    joblib.dump(best_svm_model, MODEL_SAVE_PATH)
    print(f"\nBest SVM model saved to {MODEL_SAVE_PATH}")

    print("\nSVM training and evaluation complete.")

if __name__ == '__main__':
    # Ensure you have the necessary libraries installed:
    # pip install scikit-learn pandas numpy joblib
    main()
