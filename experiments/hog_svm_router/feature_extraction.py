import os
import cv2
import pandas as pd
from skimage.feature import hog
from skimage import exposure
import numpy as np
from pathlib import Path

# --- Configuration ---
# Define the directory containing your dataset
# IMPORTANT: Replace 'path/to/your/data' with the actual path to your 'data' folder.
# For example, if your 'data' folder is in the same directory as this script, you can use '.'
# If it's '/mnt/volume/data', use that.
BASE_DATA_DIR = Path('data') # Or Path('/path/to/your/data')

# Define the image size to resize to (HOG works best with consistent image sizes)
IMG_SIZE = (128, 128)  # (width, height)

# HOG parameters - these might need tuning for optimal performance
ORIENTATIONS = 9         # Number of orientation bins
PIXELS_PER_CELL = (8, 8) # Size of a cell in pixels
CELLS_PER_BLOCK = (2, 2) # Number of cells in each block
VISUALIZE_HOG = False    # Set to True if you want to see HOG images (slows down processing)
TRANSFORM_SQRT = True    # Apply power law compression to normalize the image before HOG
BLOCK_NORM = 'L2-Hys'    # Block normalization method

# Output CSV file names
TRAIN_CSV_NAME = 'train_hog_features.csv'
VAL_CSV_NAME = 'val_hog_features.csv'

def extract_hog_features(image_path):
    """
    Loads an image, preprocesses it, and extracts HOG features.

    Args:
        image_path (str or Path): Path to the image file.

    Returns:
        numpy.ndarray: The HOG feature vector, or None if an error occurs.
    """
    try:
        # Load image in grayscale
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Warning: Could not read image {image_path}. Skipping.")
            return None

        # Resize image
        image_resized = cv2.resize(image, IMG_SIZE)

        # Compute HOG features
        # The hog function returns the feature vector and optionally a visualization image
        if VISUALIZE_HOG:
            features, hog_image = hog(image_resized,
                                      orientations=ORIENTATIONS,
                                      pixels_per_cell=PIXELS_PER_CELL,
                                      cells_per_block=CELLS_PER_BLOCK,
                                      visualize=True, # Must be True to get hog_image
                                      transform_sqrt=TRANSFORM_SQRT,
                                      block_norm=BLOCK_NORM)
            # For debugging/visualization:
            # Rescale histogram for better display
            hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))
            cv2.imshow('Original Image', image_resized)
            cv2.imshow('HOG Image', hog_image_rescaled)
            cv2.waitKey(1) # Display for a short time
        else:
            features = hog(image_resized,
                           orientations=ORIENTATIONS,
                           pixels_per_cell=PIXELS_PER_CELL,
                           cells_per_block=CELLS_PER_BLOCK,
                           visualize=False, # Must be False to only get features
                           transform_sqrt=TRANSFORM_SQRT,
                           block_norm=BLOCK_NORM)

        return features
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

def process_dataset(dataset_type):
    """
    Processes either the 'train' or 'val' dataset.

    Args:
        dataset_type (str): Either 'train' or 'val'.

    Returns:
        pandas.DataFrame: A DataFrame containing labels and HOG features.
    """
    all_features = []
    all_labels = []

    # Define the main categories (organs)
    organ_categories = ['brainimages', 'lungimages']
    
    # Define sub-categories (modalities) for each organ
    # This structure needs to match your folder names
    modality_map = {
        'brainimages': ['ct', 'mri'],
        'lungimages': ['ct', 'xray']
    }

    print(f"\nProcessing {dataset_type} dataset...")

    for organ_folder_name in organ_categories:
        for modality_name in modality_map[organ_folder_name]:
            # Construct the path to the images
            # e.g., data/brainimages/train/ct
            current_path = BASE_DATA_DIR / organ_folder_name / dataset_type / modality_name
            
            label = f"{organ_folder_name.replace('images', '')}_{modality_name}" # e.g., brain_ct

            print(f"   Processing directory: {current_path} with label: {label}")

            if not current_path.is_dir():
                print(f"Warning: Directory not found: {current_path}. Skipping.")
                continue

            image_files = list(current_path.glob('*.[jp][pn]g')) + \
                          list(current_path.glob('*.jpeg')) + \
                          list(current_path.glob('*.bmp')) + \
                          list(current_path.glob('*.tif'))
            
            if not image_files:
                print(f"Warning: No images found in {current_path}. Skipping.")
                continue

            for img_path in image_files:
                features = extract_hog_features(img_path)
                if features is not None:
                    all_features.append(features)
                    all_labels.append(label)
    
    if not all_features:
        print(f"No features extracted for {dataset_type} dataset. Returning empty DataFrame.")
        return pd.DataFrame()

    # Create a DataFrame
    num_features = len(all_features[0])
    feature_columns = [f'feature_{i+1}' for i in range(num_features)]
    df = pd.DataFrame(all_features, columns=feature_columns)
    df.insert(0, 'label', all_labels)

    return df

def main():
    """
    Main function to orchestrate HOG feature extraction and CSV saving.
    """
    if not BASE_DATA_DIR.is_dir():
        print(f"ERROR: Base data directory '{BASE_DATA_DIR}' not found.")
        print("Please ensure BASE_DATA_DIR points to your 'data' folder.")
        print("Example structure expected inside 'data':")
        print("data/")
        print("├── brainimages/")
        print("│   ├── train/")
        print("│   │   ├── ct/ (images here)")
        ("│   │   └── mri/ (images here)")
        print("│   └── val/")
        print("│       ├── ct/ (images here)")
        print("│       └── mri/ (images here)")
        print("└── lungimages/")
        print("    ├── train/")
        print("    │   ├── ct/ (images here)")
        print("    │   └── xray/ (images here)")
        print("    └── val/")
        print("        ├── ct/ (images here)")
        print("        └── xray/ (images here)")
        return

    # Process training data
    train_df = process_dataset('train')
    if not train_df.empty:
        train_df.to_csv(TRAIN_CSV_NAME, index=False)
        print(f"\nTraining features saved to {TRAIN_CSV_NAME}")
        print(f"Shape of training data: {train_df.shape}")

    # Process validation data
    val_df = process_dataset('val')
    if not val_df.empty:
        val_df.to_csv(VAL_CSV_NAME, index=False)
        print(f"\nValidation features saved to {VAL_CSV_NAME}")
        print(f"Shape of validation data: {val_df.shape}")

    if VISUALIZE_HOG:
        cv2.destroyAllWindows()

    print("\nFeature extraction complete.")

if __name__ == '__main__':
    # Before running, make sure you have the necessary libraries installed:
    # pip install opencv-python scikit-image pandas numpy pathlib
    # And ensure your BASE_DATA_DIR is set correctly.
    main()
