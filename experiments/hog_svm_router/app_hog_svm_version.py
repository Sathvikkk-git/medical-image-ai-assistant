import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from PIL import Image
import io
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model # Ensure Model is imported for functional API
from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPool2D, Flatten, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.applications import Xception # Import Xception
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess_input # Import its specific preprocessor
# NEW: Import EfficientNetV2 and its preprocessor
from tensorflow.keras.applications import EfficientNetV2B0 # We only need the preprocessor, but importing the model makes it clear
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as efficientnetv2_preprocess_input
# NEW: Import MobileNetV2 preprocessor for Lung CT
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess_input


# --- Set Streamlit Page Configuration (MUST BE THE FIRST STREAMLIT COMMAND) ---
st.set_page_config(page_title="Medical Image AI Assistant", layout="centered")

# --- Configuration for HOG (MUST MATCH TRAINING CONFIGURATION) ---
SVM_IMG_SIZE = (128,128) # (width, height) - must match the size used during training
ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
TRANSFORM_SQRT = True
BLOCK_NORM = 'L2-Hys'

# --- Paths to saved HOG-SVM model, scaler, and label encoder ---
SVM_MODEL_PATH = 'svm_hog_model.joblib'
SVM_SCALER_PATH = 'feature_scaler.joblib'
SVM_ENCODER_PATH = 'label_encoder.joblib'

# --- Paths and Configuration for Lung X-ray Model ---
LUNG_XRAY_MODEL_PATH = 'models/lung_xray_efficientnetv2b0_model.h5'
LUNG_XRAY_IMG_SIZE = (224, 224)
LUNG_XRAY_CLASSES = ['Lung Opacity', 'NORMAL'] # This is the correct order based on your training generator

# --- UPDATED: Paths and Configuration for Lung CT Model ---
# Make sure this path points to your newly trained MobileNetV2 model .h5 file
LUNG_CT_MODEL_PATH = 'MobileNetV2_Lung_CT_Model-LungCancerClassification_Tumor_Normal-93.64.h5' # <<< VERIFY THIS FILENAME AND PATH
LUNG_CT_IMG_SIZE = (224, 224)
LUNG_CT_CLASSES = ['Normal', 'Tumor'] # <<< UPDATED TO MATCH YOUR NEW MODEL'S CLASSES AND ORDER

# --- Paths and Configuration for Brain MRI Model ---
BRAIN_MRI_MODEL_PATH = 'models/fine_tuned_cnn.h5'
BRAIN_MRI_IMG_SIZE = (200, 200)
BRAIN_MRI_CLASSES = ['healthy', 'tumor'] # As defined in your training script - CHECK YOUR TRAINING SCRIPT FOR EXACT ORDER!

# --- Paths and Configuration for Brain CT Model ---
BRAIN_CT_MODEL_PATH = 'models/brain_ct_xception_model.h5'
BRAIN_CT_IMG_SIZE = (228, 228)
BRAIN_CT_CLASSES = ['NO_STROKE', 'STROKE'] # As defined in your training script - CHECK YOUR TRAINING SCRIPT FOR EXACT ORDER!


# --- Initialize variables defensively ---
svm_model = None
svm_scaler = None
svm_label_encoder = None
lung_xray_model = None
lung_ct_model = None
brain_mri_model = None
brain_ct_model = None

# --- Load pre-trained HOG-SVM assets ---
@st.cache_resource
def load_svm_assets():
    """Loads the pre-trained SVM model, scaler, and label encoder."""
    try:
        print("DEBUG: Starting load_svm_assets function.")
        print(f"DEBUG: Loading SVM model from {SVM_MODEL_PATH}...")
        model = joblib.load(SVM_MODEL_PATH)
        print("DEBUG: SVM model loaded.")

        print(f"DEBUG: Loading feature scaler from {SVM_SCALER_PATH}...")
        scaler = joblib.load(SVM_SCALER_PATH)
        print("DEBUG: Feature scaler loaded.")

        print(f"DEBUG: Loading label encoder from {SVM_ENCODER_PATH}...")
        label_encoder = joblib.load(SVM_ENCODER_PATH)
        print("DEBUG: Label encoder loaded.")

        print("DEBUG: All HOG-SVM assets loaded successfully.")
        return model, scaler, label_encoder
    except FileNotFoundError as e:
        print(f"DEBUG: FileNotFoundError: {e}")
        return {"error_type": "FileNotFound", "filename": e.filename}
    except Exception as e:
        print(f"DEBUG: General Exception during loading: {e}")
        return {"error_type": "GeneralError", "message": str(e)}


# --- Load Lung X-ray Model (Updated for EfficientNetV2B0) ---
@st.cache_resource
def load_lung_xray_model():
    """Loads the pre-trained Lung X-ray classification model."""
    try:
        print(f"DEBUG: Loading Lung X-ray model from {LUNG_XRAY_MODEL_PATH}...")
        model = tf.keras.models.load_model(LUNG_XRAY_MODEL_PATH)
        print("DEBUG: Lung X-ray model loaded.")
        return model
    except FileNotFoundError as e:
        print(f"DEBUG: Lung X-ray FileNotFoundError: {e}")
        return {"error_type": "FileNotFound", "filename": e.filename}
    except Exception as e:
        print(f"DEBUG: General Exception during Lung X-ray loading: {e}")
        return {"error_type": "GeneralError", "message": str(e)}

# --- UPDATED: Load Lung CT Model ---
@st.cache_resource
def load_lung_ct_model():
    """Loads the pre-trained Lung CT classification model (MobileNetV2)."""
    try:
        print(f"DEBUG: Loading Lung CT model from {LUNG_CT_MODEL_PATH}...")
        model = tf.keras.models.load_model(LUNG_CT_MODEL_PATH)
        print("DEBUG: Lung CT model loaded.")
        return model
    except FileNotFoundError as e:
        print(f"DEBUG: Lung CT FileNotFoundError: {e}")
        return {"error_type": "FileNotFound", "filename": e.filename}
    except Exception as e:
        print(f"DEBUG: General Exception during Lung CT loading: {e}")
        return {"error_type": "GeneralError", "message": str(e)}

# --- Load Brain MRI Model ---
@st.cache_resource
def load_brain_mri_model():
    """Loads the Brain MRI classification model directly."""
    try:
        print(f"DEBUG: Loading Brain MRI model directly from {BRAIN_MRI_MODEL_PATH}...")
        model = tf.keras.models.load_model(BRAIN_MRI_MODEL_PATH)
        print("DEBUG: Brain MRI model loaded successfully.")
        return model
    except FileNotFoundError as e:
        print(f"DEBUG: Brain MRI FileNotFoundError: {e}")
        return {"error_type": "FileNotFound", "filename": e.filename}
    except Exception as e:
        print(f"DEBUG: General Exception during Brain MRI loading: {e}")
        return {"error_type": "GeneralError", "message": str(e)}

# --- CORRECTED: Load Brain CT Model ---
@st.cache_resource
def load_brain_ct_model():
    """
    Loads the Brain CT classification model by reconstructing its architecture
    and then loading weights from the existing H5 file.
    This now correctly reflects the Xception architecture from the training script.
    """
    try:
        print(f"DEBUG: Attempting to load Brain CT model from {BRAIN_CT_MODEL_PATH}...")

        # Reconstruct the exact Xception model architecture as defined in your training script
        base_model_ct = Xception(
            input_shape=(BRAIN_CT_IMG_SIZE[0], BRAIN_CT_IMG_SIZE[1], 3),
            include_top=False,
            weights=None, # We're loading our trained weights, not imagenet
        )

        x = base_model_ct.output # This will be (None, 7, 7, 2048)
        x = Flatten()(x) # This flattens to (None, 7*7*2048) = (None, 100352)
        pred = Dense(1, activation='sigmoid')(x) # This layer will now expect 100352 inputs
        model = Model(inputs=base_model_ct.input, outputs=pred)

        # Compile the model - this is crucial to build the graph before loading weights
        # Match the optimizer (Adam with 1e-5 LR) and loss used in Phase 2 fine-tuning.
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Match Phase 2 LR
            loss='binary_crossentropy', # Match training loss
            metrics=['accuracy'] # Can be minimal for inference
        )

        # Load weights into the correctly structured model
        model.load_weights(BRAIN_CT_MODEL_PATH)
        print("DEBUG: Brain CT model weights loaded into reconstructed Xception model.")

        return model
    except FileNotFoundError as e:
        print(f"DEBUG: Brain CT FileNotFoundError: {e}")
        return {"error_type": "FileNotFound", "filename": e.filename}
    except Exception as e:
        print(f"DEBUG: General Exception during Brain CT loading: {e}")
        st.error(f"Error loading Brain CT model: {e}. This often means the model architecture in Streamlit doesn't match the saved model. Check pooling, dense layer input, etc.")
        return {"error_type": "GeneralError", "message": str(e)}
    
# --- Call the loading functions and handle results outside @st.cache ---
st.info("Attempting to load HOG-SVM assets...")
loaded_svm_assets_result = load_svm_assets()
if isinstance(loaded_svm_assets_result, dict) and "error_type" in loaded_svm_assets_result:
    if loaded_svm_assets_result["error_type"] == "FileNotFound":
        st.error(f"ERROR: Required HOG-SVM file not found. Please ensure '{loaded_svm_assets_result['filename']}' is in the same directory as this script.")
    else:
        st.error(f"ERROR: An error occurred while loading HOG-SVM assets: {loaded_svm_assets_result['message']}")
    st.stop() # Stop the app if essential files are missing
else:
    svm_model, svm_scaler, svm_label_encoder = loaded_svm_assets_result
    st.success("HOG-SVM assets loaded successfully.")

st.info(f"Attempting to load Lung X-ray model ({LUNG_XRAY_MODEL_PATH})...")
loaded_lung_xray_model_result = load_lung_xray_model()
if isinstance(loaded_lung_xray_model_result, dict) and "error_type" in loaded_lung_xray_model_result:
    if loaded_lung_xray_model_result["error_type"] == "FileNotFound":
        st.warning(f"Lung X-ray model file not found. Please ensure '{loaded_lung_xray_model_result['filename']}' is in the same directory. Lung X-ray specific classification will not be available.")
    else:
        st.warning(f"An error occurred while loading Lung X-ray model: {loaded_lung_xray_model_result['message']}. Lung X-ray specific classification will not be available.")
    lung_xray_model = None # Ensure it's None if loading failed
else:
    lung_xray_model = loaded_lung_xray_model_result
    st.success("Lung X-ray model loaded successfully.")


# --- UPDATED: Call the loading function for Lung CT model ---
st.info(f"Attempting to load Lung CT model ({LUNG_CT_MODEL_PATH})...")
loaded_lung_ct_model_result = load_lung_ct_model()
if isinstance(loaded_lung_ct_model_result, dict) and "error_type" in loaded_lung_ct_model_result:
    if loaded_lung_ct_model_result["error_type"] == "FileNotFound":
        st.warning(f"Lung CT model file not found. Please ensure '{loaded_lung_ct_model_result['filename']}' is in the same directory. Lung CT specific classification will not be available.")
    else:
        st.warning(f"An error occurred while loading Lung CT model: {loaded_lung_ct_model_result['message']}. Lung CT specific classification will not be available.")
    lung_ct_model = None # Ensure it's None if loading failed
else:
    lung_ct_model = loaded_lung_ct_model_result
    st.success("Lung CT model loaded successfully.") 	 

# --- NEW: Call the loading function for Brain MRI model ---
st.info(f"Attempting to load Brain MRI model ({BRAIN_MRI_MODEL_PATH})...")
loaded_brain_mri_model_result = load_brain_mri_model()
if isinstance(loaded_brain_mri_model_result, dict) and "error_type" in loaded_brain_mri_model_result:
    if loaded_brain_mri_model_result["error_type"] == "FileNotFound":
        st.warning(f"Brain MRI model file not found. Please ensure '{loaded_brain_mri_model_result['filename']}' is in the correct directory. Brain MRI specific classification will not be available.")
    else:
        st.warning(f"An error occurred while loading Brain MRI model: {loaded_brain_mri_model_result['message']}. Brain MRI specific classification will not be available.")
    brain_mri_model = None # Ensure it's None if loading failed
else:
    brain_mri_model = loaded_brain_mri_model_result
    st.success("Brain MRI model loaded successfully.") 	 	 

# --- CORRECTED: Call the loading function for Brain CT model ---
st.info(f"Attempting to load Brain CT model ({BRAIN_CT_MODEL_PATH})...")
loaded_brain_ct_model_result = load_brain_ct_model()
if isinstance(loaded_brain_ct_model_result, dict) and "error_type" in loaded_brain_ct_model_result:
    if loaded_brain_ct_model_result["error_type"] == "FileNotFound":
        st.warning(f"Brain CT model file not found. Please ensure '{loaded_brain_ct_model_result['filename']}' is in the correct directory. Brain CT specific classification will not be available.")
    else:
        st.warning(f"An error occurred while loading Brain CT model: {loaded_brain_ct_model_result['message']}. Brain CT specific classification will not be available.")
    brain_ct_model = None # Ensure it's None if loading failed
else:
    brain_ct_model = loaded_brain_ct_model_result
    st.success("Brain CT model loaded successfully.") 	 


# --- HOG Feature Extraction Function (UNCHANGED) ---
def extract_hog_features(image_array):
    """
    Extracts HOG features from a given image (numpy array) for SVM classification.
    Expects image_array in BGR format if 3 channels, or grayscale (2 channels).
    """
    try:
        # Ensure image is grayscale for HOG
        if len(image_array.shape) == 3:
            if image_array.shape[2] == 3: # Standard RGB image (from PIL.Image.open(io.BytesIO) and np.array)
                image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
                image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            elif image_array.shape[2] == 4: # RGBA image (with alpha channel)
                # Convert RGBA to RGB by discarding the alpha channel
                image_rgb = image_array[:, :, :3]
                image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            else:
                st.error("Unsupported 3-channel image format for HOG. Please upload a 3-channel (RGB/BGR) or 4-channel (RGBA) image.")
                return None
        elif len(image_array.shape) == 2: # Already grayscale
            image_gray = image_array
        else:
            st.error("Unsupported image format for HOG. Please upload a grayscale, 3-channel (RGB/BGR), or 4-channel (RGBA) image.")
            return None

        # Resize image
        image_resized = cv2.resize(image_gray, SVM_IMG_SIZE)

        # Compute HOG features
        features = hog(image_resized,
                       orientations=ORIENTATIONS,
                       pixels_per_cell=PIXELS_PER_CELL,
                       cells_per_block=CELLS_PER_BLOCK,
                       visualize=False,
                       transform_sqrt=TRANSFORM_SQRT,
                       block_norm=BLOCK_NORM)
        return features
    except Exception as e:
        st.error(f"Error during HOG feature extraction: {e}")
        return None

# --- Preprocessing for Lung X-ray Model (UPDATED FOR EFFICIENTNETV2B0) ---
def preprocess_lung_xray_image(image_pil):
    """
    Preprocesses PIL Image for the Lung X-ray EfficientNetV2B0 model.
    Ensures RGB format (3 channels), resizes, and applies EfficientNetV2's specific preprocessing.
    """
    try:
        image_rgb_pil = image_pil.convert('RGB')
        image_resized_pil = image_rgb_pil.resize(LUNG_XRAY_IMG_SIZE)
        image_np = np.array(image_resized_pil)
        image_preprocessed = efficientnetv2_preprocess_input(image_np)
        image_preprocessed = np.expand_dims(image_preprocessed, axis=0)
        return image_preprocessed
    except Exception as e:
        st.error(f"Error during Lung X-ray image preprocessing: {e}")
        return None
    
# --- UPDATED: Preprocessing for Lung CT Model (MobileNetV2) ---
def preprocess_lung_ct_image(image_pil):
    """
    Preprocesses PIL Image for the Lung CT Keras model (MobileNetV2).
    Ensures RGB format (3 channels), resizes, and applies MobileNetV2's specific preprocessing
    (scaling pixel values from [0, 255] to [-1, 1]).
    """
    try:
        image_rgb_pil = image_pil.convert('RGB')
        image_resized_pil = image_rgb_pil.resize(LUNG_CT_IMG_SIZE)
        image_np = np.array(image_resized_pil)
        # Use MobileNetV2's specific preprocessing
        image_preprocessed = mobilenetv2_preprocess_input(image_np)
        image_preprocessed = np.expand_dims(image_preprocessed, axis=0)
        return image_preprocessed
    except Exception as e:
        st.error(f"Error during Lung CT image preprocessing: {e}")
        return None 	 
    
def preprocess_brain_mri_image(image_pil):
    """
    Preprocesses PIL Image for the Brain MRI Keras model (custom CNN).
    Ensures grayscale format (1 channel), resizes, and normalizes values to [0, 1].
    """
    try:
        image_gray_pil = image_pil.convert('L')
        image_resized_pil = image_gray_pil.resize(BRAIN_MRI_IMG_SIZE)
        image_np = np.array(image_resized_pil)
        image_normalized = image_np.astype('float32') / 255.0
        image_preprocessed = np.expand_dims(image_normalized, axis=-1)
        image_preprocessed = np.expand_dims(image_preprocessed, axis=0)
        return image_preprocessed
    except Exception as e:
        st.error(f"Error during Brain MRI image preprocessing: {e}")
        return None 	 
    
# --- CORRECTED: Preprocessing for Brain CT Model ---
def preprocess_brain_ct_image(image_pil):
    """
    Preprocesses PIL Image for the Brain CT Xception model.
    Ensures RGB format (3 channels), resizes, and applies Xception's specific normalization.
    """
    try:
        image_rgb_pil = image_pil.convert('RGB')
        image_resized_pil = image_rgb_pil.resize(BRAIN_CT_IMG_SIZE)
        image_np = np.array(image_resized_pil)
        image_preprocessed = xception_preprocess_input(image_np)
        image_preprocessed = np.expand_dims(image_preprocessed, axis=0)
        return image_preprocessed
    except Exception as e:
        st.error(f"Error during Brain CT image preprocessing: {e}")
        return None 	 

# --- Streamlit App Layout ---
st.title("🧪 Medical Image AI Assistant")
st.markdown("Upload a medical image to test its classification into general types like `brain_ct`, `brain_mri`, `lung_ct`, `lung_xray`, followed by specialized diagnosis.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp", "tif"])

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image_pil = Image.open(io.BytesIO(image_bytes))

    # Convert PIL Image to NumPy array (RGB) for HOG processing (used for SVM)
    # Important: Ensure this handles grayscale inputs if your SVM expects them, or convert.
    # The extract_hog_features function already handles this conversion.
    image_np_rgb = np.array(image_pil)

    st.image(image_pil, caption='Uploaded Image')
    st.write("") # Add a little space

    if st.button("Classify Image"):
        # Explicitly check if the HOG-SVM assets were loaded successfully
        if svm_model is None or svm_scaler is None or svm_label_encoder is None:
            st.error("ERROR: HOG-SVM model assets are not loaded. Please check your setup or try restarting the app.")
            st.stop() # Prevent further execution if critical assets are missing

        with st.spinner("Classifying image type..."):
            # 1. Extract HOG features for the primary SVM classifier
            hog_features = extract_hog_features(image_np_rgb)

            if hog_features is not None:
                # 2. Reshape for SVM scaler
                hog_features_reshaped = hog_features.reshape(1, -1)

                # 3. Scale features
                scaled_features = svm_scaler.transform(hog_features_reshaped)

                # 4. Make primary SVM prediction
                svm_prediction_encoded = svm_model.predict(scaled_features)
                predicted_label = svm_label_encoder.inverse_transform(svm_prediction_encoded)[0]

                st.subheader("Primary Classification Result (HOG-SVM):")
                st.success(f"**Predicted Image Type:** `{predicted_label}`")

                if hasattr(svm_model, 'predict_proba'):
                    probabilities = svm_model.predict_proba(scaled_features)[0]
                    prob_dict = {svm_label_encoder.classes_[i]: prob for i, prob in enumerate(probabilities)}
                    st.subheader("Primary Prediction Probabilities:")
                    sorted_probs = sorted(prob_dict.items(), key=lambda item: item[1], reverse=True)
                    for label, prob in sorted_probs:
                        st.write(f"- `{label}`: `{prob:.4f}`")
                else:
                    st.warning("Primary SVM model was not trained with `probability=True`, so probabilities cannot be displayed.")

                st.markdown("---") # Separator

                # --- Secondary Classification Logic ---
                if predicted_label == 'lung_xray':
                    if lung_xray_model is not None:
                        st.subheader("Secondary Classification (Lung X-ray Model):")
                        with st.spinner("Processing with Lung X-ray model..."):
                            preprocessed_xray_image = preprocess_lung_xray_image(image_pil)

                            if preprocessed_xray_image is not None:
                                # For Softmax output, predict() returns probabilities for each class
                                xray_prediction_probs = lung_xray_model.predict(preprocessed_xray_image)[0]
                                
                                # Use np.argmax to get the index of the class with the highest probability
                                predicted_xray_class_idx = np.argmax(xray_prediction_probs) 
                                predicted_xray_label = LUNG_XRAY_CLASSES[predicted_xray_class_idx]
                                confidence = xray_prediction_probs[predicted_xray_class_idx]

                                st.info(f"**Lung X-ray Diagnosis:** `{predicted_xray_label}` (Confidence: `{confidence:.4f}`)")

                                st.subheader("Lung X-ray Prediction Probabilities:")
                                # Display probabilities for both classes explicitly using the CORRECTED LUNG_XRAY_CLASSES
                                for i, prob in enumerate(xray_prediction_probs):
                                    st.write(f"- `{LUNG_XRAY_CLASSES[i]}`: `{prob:.4f}`")
                            else:
                                st.error("Failed to preprocess image for Lung X-ray model.")
                    else:
                        st.warning(f"Lung X-ray model is not loaded. Cannot perform detailed analysis for `{predicted_label}`.")

                # --- UPDATED: Lung CT Secondary Classification ---
                elif predicted_label == 'lung_ct':
                    if lung_ct_model is not None:
                        st.subheader("Secondary Classification (Lung CT Model):")
                        with st.spinner("Processing with Lung CT model..."):
                            preprocessed_ct_image = preprocess_lung_ct_image(image_pil)

                            if preprocessed_ct_image is not None:
                                # For Softmax output, predict() returns probabilities for each class
                                ct_prediction_probs = lung_ct_model.predict(preprocessed_ct_image)[0]
                                predicted_ct_class_idx = np.argmax(ct_prediction_probs)
                                predicted_ct_label = LUNG_CT_CLASSES[predicted_ct_class_idx]
                                confidence = ct_prediction_probs[predicted_ct_class_idx] # Confidence of the predicted class

                                st.info(f"**Lung CT Diagnosis:** `{predicted_ct_label}` (Confidence: `{confidence:.4f}`)")

                                st.subheader("Lung CT Prediction Probabilities:")
                                # Display probabilities for all classes explicitly
                                ct_prob_dict = {LUNG_CT_CLASSES[i]: prob for i, prob in enumerate(ct_prediction_probs)}
                                sorted_ct_probs = sorted(ct_prob_dict.items(), key=lambda item: item[1], reverse=True)
                                for label, prob in sorted_ct_probs:
                                    st.write(f"- `{label}`: `{prob:.4f}`")
                            else:
                                st.error("Failed to preprocess image for Lung CT model.")
                    else:
                        st.warning(f"Lung CT model is not loaded. Cannot perform detailed analysis for `{predicted_label}`.")

                # --- NEW: Brain MRI Secondary Classification ---
                elif predicted_label == 'brain_mri':
                    if brain_mri_model is not None:
                        st.subheader("Secondary Classification (Brain MRI Model):")
                        with st.spinner("Processing with Brain MRI model..."):
                            preprocessed_mri_image = preprocess_brain_mri_image(image_pil)

                            if preprocessed_mri_image is not None:
                                mri_prediction_probs = brain_mri_model.predict(preprocessed_mri_image)[0] # Assuming softmax or similar outputting array

                                # Assuming Brain MRI model also uses softmax for consistency, if not, adjust here
                                predicted_mri_class_idx = np.argmax(mri_prediction_probs)
                                predicted_mri_label = BRAIN_MRI_CLASSES[predicted_mri_class_idx]
                                confidence = mri_prediction_probs[predicted_mri_class_idx]

                                st.info(f"**Brain MRI Diagnosis:** `{predicted_mri_label}` (Confidence: `{confidence:.4f}`)")

                                st.subheader("Brain MRI Prediction Probabilities:")
                                for i, prob in enumerate(mri_prediction_probs):
                                    st.write(f"- `{BRAIN_MRI_CLASSES[i]}`: `{prob:.4f}`")
                            else:
                                st.error("Failed to preprocess image for Brain MRI model.")
                    else:
                        st.warning(f"Brain MRI model is not loaded. Cannot perform detailed analysis for `{predicted_label}`.")

                # --- CORRECTED: Brain CT Secondary Classification ---
                elif predicted_label == 'brain_ct':
                    if brain_ct_model is not None:
                        st.subheader("Secondary Classification (Brain CT Model):")
                        with st.spinner("Processing with Brain CT model..."):
                            preprocessed_ct_image = preprocess_brain_ct_image(image_pil)

                            if preprocessed_ct_image is not None:
                                # For a sigmoid output (single value 0-1), predict() returns (1,1) array, get scalar
                                ct_prediction_raw_prob = brain_ct_model.predict(preprocessed_ct_image)[0][0]
                                
                                # Determine predicted class based on 0.5 threshold
                                predicted_ct_class_idx = 1 if ct_prediction_raw_prob >= 0.5 else 0
                                predicted_ct_label = BRAIN_CT_CLASSES[predicted_ct_class_idx]
                                
                                # Confidence is the probability of the predicted class
                                confidence = ct_prediction_raw_prob if predicted_ct_label == 'STROKE' else (1 - ct_prediction_raw_prob)

                                st.info(f"**Brain CT Diagnosis:** `{predicted_ct_label}` (Confidence: `{confidence:.4f}`)")

                                st.subheader("Brain CT Prediction Probabilities:")
                                st.write(f"- `{BRAIN_CT_CLASSES[0]}` (NO_STROKE): `{1 - ct_prediction_raw_prob:.4f}`")
                                st.write(f"- `{BRAIN_CT_CLASSES[1]}` (STROKE): `{ct_prediction_raw_prob:.4f}`")
                            else:
                                st.error("Failed to preprocess image for Brain CT model.")
                    else:
                        st.warning(f"Brain CT model is not loaded. Cannot perform detailed analysis for `{predicted_label}`.")

                else: # This 'else' will catch any other predicted_labels not explicitly handled above
                    st.subheader("Secondary Classification:")
                    st.info(f"Detected as `{predicted_label}`. Secondary model for this image type is yet to be integrated.")

            else:
                st.error("Failed to extract HOG features from the image.")