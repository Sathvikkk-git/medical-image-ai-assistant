"""
Two-level medical image diagnosis pipeline (framework code, no UI).

Level 1 - Router:     an EfficientNetV2B0 classifier decides WHAT kind of scan
                      the image is (Brain CT, Brain MRI, Lung CT, Lung X-ray).
Level 2 - Specialist: the image is sent to the diagnosis model that was trained
                      only on that kind of scan, which returns the diagnosis.

This module is shared by:
  * app.py                  - the Streamlit web interface
  * scripts/verify_setup.py - the command-line smoke test

Every preprocessing step below reproduces EXACTLY what the matching training
script did (image size, colour mode, resize method and pixel scaling).
If the preprocessing at inference time differs from training, a model can
still "work" but give wrong answers, so do not change these without retraining.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

# Keep TensorFlow's start-up logs quiet (must be set before TF is imported).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# The models are Keras 2 ".h5" files. TensorFlow >= 2.16 ships Keras 3 by default;
# this flag makes tf.keras use the Keras 2 package ("tf-keras") instead, so the
# files load exactly as they were trained. TensorFlow 2.15 simply ignores it.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf  # noqa: E402

efficientnetv2_preprocess = tf.keras.applications.efficientnet_v2.preprocess_input
mobilenetv2_preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
xception_preprocess = tf.keras.applications.xception.preprocess_input

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


# --------------------------------------------------------------------------- #
#  Pixel-scaling functions (one per training recipe)                           #
# --------------------------------------------------------------------------- #
def _efficientnetv2(x: np.ndarray) -> np.ndarray:
    # EfficientNetV2 has its own Rescaling + Normalization layers inside the
    # network, so it expects raw pixels in [0, 255]. preprocess_input is a no-op.
    return efficientnetv2_preprocess(x)


def _efficientnetv2_rescaled(x: np.ndarray) -> np.ndarray:
    # The Lung X-ray training script used ImageDataGenerator(rescale=1./255,
    # preprocessing_function=efficientnet_v2.preprocess_input). Keras applies the
    # preprocessing_function first (a no-op) and THEN multiplies by 1/255, so the
    # model learned on pixels in [0, 1]. We must feed it the same range.
    return efficientnetv2_preprocess(x) / 255.0


def _mobilenetv2(x: np.ndarray) -> np.ndarray:
    return mobilenetv2_preprocess(x)  # [0, 255] -> [-1, 1]


def _xception(x: np.ndarray) -> np.ndarray:
    return xception_preprocess(x)  # [0, 255] -> [-1, 1]


def _divide_by_255(x: np.ndarray) -> np.ndarray:
    return x / 255.0  # [0, 255] -> [0, 1]


# --------------------------------------------------------------------------- #
#  Model registry                                                              #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    key: str                     # internal id; for specialists = router label
    display_name: str            # human readable name shown in the UI
    filename: str                # file inside models/
    architecture: str            # short description for the UI / docs
    img_size: tuple              # (width, height) the model was trained on
    color_mode: str              # "rgb" or "grayscale"
    preprocess: Callable[[np.ndarray], np.ndarray]
    classes: List[str]           # class names in the model's output order
    output: str = "softmax"      # "softmax" (one prob per class) or "sigmoid"

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename


# Level 1: the router. Class order = alphabetical folder names used by
# flow_from_dataframe in training/train_router_efficientnetv2b0.py
ROUTER = ModelSpec(
    key="router",
    display_name="Image-Type Router",
    filename="router_efficientnetv2b0.h5",
    architecture="EfficientNetV2B0 + Dense(512)-Dense(256) head",
    img_size=(224, 224),
    color_mode="rgb",
    preprocess=_efficientnetv2,
    classes=["brainct", "brainmri", "lungct", "lungxray"],
)

# Level 2: the specialists, keyed by the router label that activates them.
SPECIALISTS: Dict[str, ModelSpec] = {
    "lungxray": ModelSpec(
        key="lungxray",
        display_name="Lung X-ray",
        filename="lung_xray_efficientnetv2b0.h5",
        architecture="EfficientNetV2B0 + Dense(256)-Dense(128) head",
        img_size=(224, 224),
        color_mode="rgb",
        preprocess=_efficientnetv2_rescaled,
        # flow_from_dataframe sorts labels alphabetically: 'L' < 'N'
        classes=["Lung Opacity", "NORMAL"],
    ),
    "lungct": ModelSpec(
        key="lungct",
        display_name="Lung CT",
        filename="lung_ct_mobilenetv2.h5",
        architecture="MobileNetV2 + Flatten-Dense(512)-Dense(256) head",
        img_size=(224, 224),
        color_mode="rgb",
        preprocess=_mobilenetv2,
        classes=["Normal", "Tumor"],
    ),
    "brainmri": ModelSpec(
        key="brainmri",
        display_name="Brain MRI",
        filename="brain_mri_custom_cnn.h5",
        architecture="Custom 5-block CNN (grayscale), fine-tuned with a deeper dense head",
        img_size=(200, 200),
        color_mode="grayscale",
        preprocess=_divide_by_255,
        classes=["healthy", "tumor"],
    ),
    "brainct": ModelSpec(
        key="brainct",
        display_name="Brain CT",
        filename="brain_ct_xception.h5",
        architecture="Xception + Flatten-Dense(1, sigmoid)",
        img_size=(228, 228),
        color_mode="rgb",
        preprocess=_xception,
        classes=["NO_STROKE", "STROKE"],  # sigmoid output = P(STROKE)
        output="sigmoid",
    ),
}

ALL_SPECS: List[ModelSpec] = [ROUTER, *SPECIALISTS.values()]


# --------------------------------------------------------------------------- #
#  Loading                                                                     #
# --------------------------------------------------------------------------- #
def load_model(spec: ModelSpec) -> tf.keras.Model:
    """Load one model for inference (no optimizer / no compile needed)."""
    if not spec.path.exists():
        raise FileNotFoundError(
            f"Model file not found: {spec.path}. If you cloned from GitHub, run "
            f"'git lfs pull' to download the real model files."
        )
    return tf.keras.models.load_model(spec.path, compile=False)


def load_all_models() -> Dict[str, object]:
    """Load every model. Returns {key: model or Exception}."""
    loaded: Dict[str, object] = {}
    for spec in ALL_SPECS:
        try:
            loaded[spec.key] = load_model(spec)
        except Exception as exc:  # keep going so the UI can show what failed
            loaded[spec.key] = exc
    return loaded


# --------------------------------------------------------------------------- #
#  Preprocessing                                                               #
# --------------------------------------------------------------------------- #
def preprocess(image: Image.Image, spec: ModelSpec) -> np.ndarray:
    """
    Turn a PIL image into a (1, H, W, C) float32 batch for `spec`.

    Mirrors keras.preprocessing.image.load_img + img_to_array, which is what
    ImageDataGenerator used during training:
      * colour conversion with PIL (RGBA/L/P -> RGB, or anything -> L)
      * resize with NEAREST interpolation (Keras' default)
    """
    if spec.color_mode == "grayscale":
        if image.mode not in ("L", "I;16", "I"):
            image = image.convert("L")
    else:
        if image.mode != "RGB":
            image = image.convert("RGB")

    if image.size != spec.img_size:
        image = image.resize(spec.img_size, Image.NEAREST)

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:  # grayscale -> add channel axis
        arr = arr[..., np.newaxis]
    arr = spec.preprocess(arr)
    return np.expand_dims(arr, axis=0)


# --------------------------------------------------------------------------- #
#  Prediction                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    model_name: str
    label: str
    confidence: float
    probabilities: Dict[str, float] = field(default_factory=dict)

    def sorted_probabilities(self):
        return sorted(self.probabilities.items(), key=lambda kv: kv[1], reverse=True)


def predict(model: tf.keras.Model, image: Image.Image, spec: ModelSpec) -> Prediction:
    batch = preprocess(image, spec)
    raw = np.asarray(model(batch, training=False))[0]

    if spec.output == "sigmoid":
        p_pos = float(raw[0])
        probs = {spec.classes[0]: 1.0 - p_pos, spec.classes[1]: p_pos}
    else:
        probs = {c: float(p) for c, p in zip(spec.classes, raw)}

    label = max(probs, key=probs.get)
    return Prediction(spec.display_name, label, probs[label], probs)


@dataclass
class DiagnosisResult:
    image_type: Prediction
    diagnosis: Optional[Prediction]
    message: str = ""


def diagnose(image: Image.Image, models: Dict[str, object]) -> DiagnosisResult:
    """Run the full two-level pipeline on one image."""
    router_model = models.get(ROUTER.key)
    if router_model is None or isinstance(router_model, Exception):
        raise RuntimeError("The router model is not loaded, cannot classify the image type.")

    image_type = predict(router_model, image, ROUTER)
    spec = SPECIALISTS.get(image_type.label)
    specialist = models.get(image_type.label)

    if spec is None:
        return DiagnosisResult(image_type, None, f"No specialist model for '{image_type.label}'.")
    if specialist is None or isinstance(specialist, Exception):
        return DiagnosisResult(image_type, None, f"The {spec.display_name} model is not loaded.")

    return DiagnosisResult(image_type, predict(specialist, image, spec))


ROUTER_LABEL_NAMES = {
    "brainct": "Brain CT",
    "brainmri": "Brain MRI",
    "lungct": "Lung CT",
    "lungxray": "Lung X-ray",
}
