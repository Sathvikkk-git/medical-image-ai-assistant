"""
Create the slim, inference-only model files used by the app.

Why this script exists
----------------------
The training scripts saved each model *with* its Adam optimizer state. Adam keeps
two extra numbers for every weight, so those files are roughly 3x bigger than
needed (the five originals add up to ~970 MB; GitHub rejects any file > 100 MB).
For running the app we only need the weights, so this script:

  1. loads each ORIGINAL model from the old working folder,
  2. saves it again into ./models/ with include_optimizer=False,
  3. reloads the new file and checks that its predictions are identical.

It only needs to be run once (it was used to build the models/ folder of this
repository). You need it again only if you retrain a model.

Usage (from the repository root):
    python scripts/export_models.py --source "path/to/original/project"
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # load Keras 2 .h5 files on TF >= 2.16
import tensorflow as tf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import pipeline  # noqa: E402

# original file (relative to --source)  ->  model key in pipeline.py
ORIGINALS = {
    "router": "models/primary_image_type_classifier_efficientnetv2b0.h5",
    "lungxray": "models/lung_xray_efficientnetv2b0_model.h5",
    "lungct": "MobileNetV2_Lung_CT_Model-LungCancerClassification_Tumor_Normal-93.64.h5",
    "brainmri": "models/fine_tuned_cnn.h5",
    "brainct": "models/brain_ct_xception_model.h5",
}


def build_brain_ct_xception(img_size=(228, 228)) -> tf.keras.Model:
    """Re-create the Brain CT architecture from training/train_brain_ct_xception.py."""
    base = tf.keras.applications.Xception(
        input_shape=(img_size[0], img_size[1], 3), include_top=False, weights=None
    )
    x = tf.keras.layers.Flatten()(base.output)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(base.input, out)


def load_original(key: str, path: Path) -> tf.keras.Model:
    if key == "brainct":
        # The original app rebuilt this architecture and loaded weights into it,
        # so we do exactly the same to guarantee identical behaviour.
        model = build_brain_ct_xception()
        model.load_weights(str(path))
        return model
    return tf.keras.models.load_model(str(path), compile=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Folder of the original project (contains models/ and the lung CT .h5)")
    args = parser.parse_args()
    source = Path(args.source).resolve()

    pipeline.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    all_ok = True

    for spec in pipeline.ALL_SPECS:
        src = source / ORIGINALS[spec.key]
        dst = spec.path
        print(f"\n[{spec.display_name}]")
        print(f"  source : {src}  ({src.stat().st_size / 1e6:.1f} MB)")

        original = load_original(spec.key, src)
        original.save(str(dst), include_optimizer=False)
        slim = tf.keras.models.load_model(str(dst), compile=False)

        channels = 1 if spec.color_mode == "grayscale" else 3
        x = rng.uniform(0, 255, size=(4, spec.img_size[1], spec.img_size[0], channels)).astype("float32")
        x = spec.preprocess(x)
        diff = float(np.max(np.abs(original(x, training=False).numpy() - slim(x, training=False).numpy())))
        ok = diff < 1e-5
        all_ok &= ok
        print(f"  saved  : {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
        print(f"  check  : max |original - slim| = {diff:.2e}  -> {'OK' if ok else 'MISMATCH'}")

        del original, slim
        tf.keras.backend.clear_session()

    print("\nALL MODELS EXPORTED AND IDENTICAL" if all_ok else "\nWARNING: at least one model did not match!")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
