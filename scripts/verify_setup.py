"""
Smoke test + evaluation for the two-level diagnosis pipeline.

What it does
------------
1. Loads all five models from models/ and reports size and load time.
2. Runs every image in sample_images/ through the full pipeline
   (router -> specialist) and prints the result.
3. Starts the Streamlit app headlessly (streamlit.testing.AppTest) to make
   sure app.py runs without errors.
4. (Optional, needs the original datasets) --data-root PATH
   Re-creates the exact held-out TEST split that each training script made
   (same file listing, same random_state, same split sizes) and measures
   accuracy on it, using the same preprocessing as the app.

Usage (from the repository root):
    python scripts/verify_setup.py
    python scripts/verify_setup.py --data-root "path/to/folder/with/data/and/secondary_data"
"""

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import pipeline  # noqa: E402

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif")
REPORT_LINES = []


def log(msg=""):
    print(msg, flush=True)
    REPORT_LINES.append(msg)


# --------------------------------------------------------------------------- #
#  Re-creating each training script's held-out split                          #
# --------------------------------------------------------------------------- #
def router_test_split(root: Path):
    """training/train_router_efficientnetv2b0.py: data/<type>/..., 15% test, rs=42."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    paths, labels = [], []
    for cls in pipeline.ROUTER.classes:
        for r, _, files in os.walk(root / "data" / cls):
            for f in files:
                if f.lower().endswith(IMG_EXTS):
                    paths.append(os.path.join(r, f))
                    labels.append(cls)
    df = pd.DataFrame({"image_path": paths, "label": labels})
    _, test = train_test_split(df, test_size=0.15, random_state=42, stratify=df["label"])
    return list(test["image_path"]), list(test["label"])


def listdir_split(class_dirs, test_size, random_state):
    """Pattern used by the Lung X-ray and Brain MRI scripts."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    paths, labels = [], []
    for label, d in class_dirs:
        for f in os.listdir(d):
            if f.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(d, f))
                labels.append(label)
    df = pd.DataFrame({"p": paths, "l": labels})
    _, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df["l"])
    return list(test["p"]), list(test["l"])


def lung_xray_test_split(root: Path):
    d = root / "secondary_data" / "lung_xray"
    # The script used CLASSES = ['NORMAL', 'Lung Opacity']; on Windows the folder
    # 'LUNG OPACITY' matches 'Lung Opacity' because paths are case-insensitive.
    opacity_dir = d / "Lung Opacity" if (d / "Lung Opacity").exists() else d / "LUNG OPACITY"
    return listdir_split([("NORMAL", d / "NORMAL"), ("Lung Opacity", opacity_dir)], 0.15, 42)


def brain_mri_test_split(root: Path):
    d = root / "secondary_data" / "brain_mri"
    return listdir_split([("healthy", d / "healthy"), ("tumor", d / "tumor")], 0.15, 42)


def lung_ct_test_split(root: Path):
    """training/train_lung_ct_mobilenetv2.py: 80/10/10 split, random_state=123."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    d = root / "secondary_data" / "lung_ct"
    paths, labels = [], []
    for cls in ["Normal", "Tumor"]:
        for f in os.listdir(d / cls):
            fp = os.path.join(d / cls, f)
            if os.path.isfile(fp):
                paths.append(fp)
                labels.append(cls)
    df = pd.DataFrame({"filepaths": paths, "labels": labels})
    _, dummy = train_test_split(df, train_size=0.8, shuffle=True, random_state=123, stratify=df["labels"])
    _, test = train_test_split(dummy, train_size=0.5, shuffle=True, random_state=123, stratify=dummy["labels"])
    return list(test["filepaths"]), list(test["labels"])


def brain_ct_validation_split(root: Path):
    """
    training/train_brain_ct_xception.py used flow_from_directory(validation_split=0.2).
    Keras puts the FIRST 20% of each class's sorted file list in the validation
    subset. That script had no separate test set (its 'test' set was the whole
    folder, i.e. mostly training images), so the validation subset is the best
    unseen-by-the-weights data we have.
    """
    d = root / "secondary_data" / "brain_ct"
    paths, labels = [], []
    for cls in sorted(os.listdir(d)):
        files = sorted(f for f in os.listdir(d / cls) if f.lower().endswith(IMG_EXTS + (".ppm", ".tiff")))
        stop = int(0.2 * len(files))
        for f in files[:stop]:
            paths.append(os.path.join(d / cls, f))
            labels.append(cls)
    return paths, labels


SPECIALIST_SPLITS = {
    "lungxray": ("held-out test split (15%)", lung_xray_test_split),
    "lungct": ("held-out test split (10%)", lung_ct_test_split),
    "brainmri": ("held-out test split (15%)", brain_mri_test_split),
    "brainct": ("validation subset (20%, used only for early stopping)", brain_ct_validation_split),
}


# --------------------------------------------------------------------------- #
#  Batched inference helpers                                                   #
# --------------------------------------------------------------------------- #
def batched_predict(model, spec, paths, preprocess_fn=None, batch_size=32):
    """Predict labels for many image files. preprocess_fn overrides spec.preprocess."""
    preprocess_fn = preprocess_fn or spec.preprocess
    raw_spec = _raw_spec(spec)  # same colour/resize handling, no pixel scaling
    out = []
    for i in range(0, len(paths), batch_size):
        batch = []
        for p in paths[i:i + batch_size]:
            with Image.open(p) as im:
                batch.append(preprocess_fn(pipeline.preprocess(im, raw_spec)[0]))
        raw_out = np.asarray(model(np.stack(batch), training=False))
        if spec.output == "sigmoid":
            out.extend(1 if v >= 0.5 else 0 for v in raw_out[:, 0])
        else:
            out.extend(np.argmax(raw_out, axis=1))
    return [spec.classes[int(i)] for i in out]


def _raw_spec(spec):
    from dataclasses import replace
    return replace(spec, preprocess=lambda x: x)


def metrics(y_true, y_pred, classes):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=classes, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return acc, report, cm


def print_cm(cm, classes):
    width = max(len(c) for c in classes) + 2
    log("    confusion matrix (rows = true, cols = predicted)")
    log("    " + " " * width + "".join(f"{c:>{width}}" for c in classes))
    for c, row in zip(classes, cm):
        log("    " + f"{c:<{width}}" + "".join(f"{v:>{width}}" for v in row))


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", help="Folder containing data/ and secondary_data/ (optional)")
    ap.add_argument("--skip-app-test", action="store_true")
    ap.add_argument("--report", default="reports/verification_report.md")
    args = ap.parse_args()

    import tensorflow as tf
    log("# Verification report")
    log("")
    log(f"- Python {sys.version.split()[0]}, TensorFlow {tf.__version__}")

    # ---- 1. load models ----
    log("\n## 1. Loading models\n")
    models = {}
    for spec in pipeline.ALL_SPECS:
        t = time.time()
        models[spec.key] = pipeline.load_model(spec)
        log(f"- {spec.display_name:<18} {spec.filename:<34} {spec.path.stat().st_size / 1e6:7.1f} MB  "
            f"loaded in {time.time() - t:5.1f}s  params={models[spec.key].count_params():,}")

    # ---- 2. sample images ----
    log("\n## 2. Sample images through the full pipeline\n")
    log("File names in sample_images/ start with the true diagnosis (e.g. `tumor_1.jpg`).\n")
    sample_dir = REPO_ROOT / "sample_images"
    samples = sorted(p for p in sample_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    folder_to_type = {"brain_ct": "brainct", "brain_mri": "brainmri", "lung_ct": "lungct", "lung_xray": "lungxray"}
    correct_type = correct_diag = 0
    log("| image | detected type (conf.) | diagnosis (conf.) | type OK | diagnosis OK |")
    log("|---|---|---|:-:|:-:|")
    for p in samples:
        with Image.open(p) as im:
            res = pipeline.diagnose(im, models)
        expected_type = folder_to_type.get(p.parent.name, "?")
        expected_diag = p.stem.rsplit("_", 1)[0].replace("_", " ").lower()
        type_ok = res.image_type.label == expected_type
        diag_ok = bool(res.diagnosis) and res.diagnosis.label.lower().replace("_", " ") == expected_diag
        correct_type += type_ok
        correct_diag += diag_ok
        diag = f"{res.diagnosis.label} ({res.diagnosis.confidence:.1%})" if res.diagnosis else res.message
        log(f"| {p.relative_to(sample_dir).as_posix()} | {res.image_type.label} ({res.image_type.confidence:.1%}) "
            f"| {diag} | {'✅' if type_ok else '❌'} | {'✅' if diag_ok else '❌'} |")
    log(f"\nImage type correct on {correct_type}/{len(samples)} sample images; "
        f"diagnosis correct on {correct_diag}/{len(samples)}.")

    # ---- 3. Streamlit app test ----
    if not args.skip_app_test:
        log("\n## 3. Streamlit app smoke test\n")
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=600).run()
        if at.exception:
            log(f"- FAILED: {[e.value for e in at.exception]}")
        else:
            sidebar = [m.value for m in at.sidebar.markdown]
            log(f"- app.py ran without exceptions; title = {at.title[0].value!r}")
            for m in sidebar:
                if "loaded" in m or "failed" in m:
                    log(f"  - sidebar: {m}")

    # ---- 4. held-out evaluation ----
    if args.data_root:
        root = Path(args.data_root).resolve()
        log("\n## 4. Accuracy on the held-out splits recreated from the training scripts\n")

        # 4a router
        paths, y = router_test_split(root)
        t = time.time()
        pred = batched_predict(models["router"], pipeline.ROUTER, paths)
        acc, rep, cm = metrics(y, pred, pipeline.ROUTER.classes)
        log(f"### Router (EfficientNetV2B0) - {len(paths)} test images ({time.time() - t:.0f}s)\n")
        log(f"**Accuracy: {acc:.2%}**\n")
        log("```\n" + rep + "```")
        print_cm(cm, pipeline.ROUTER.classes)

        # 4b specialists
        for key, (split_name, split_fn) in SPECIALIST_SPLITS.items():
            spec = pipeline.SPECIALISTS[key]
            paths, y = split_fn(root)
            t = time.time()
            pred = batched_predict(models[key], spec, paths)
            acc, rep, cm = metrics(y, pred, spec.classes)
            log(f"\n### {spec.display_name} - {split_name}: {len(paths)} images ({time.time() - t:.0f}s)\n")
            log(f"Class counts: {dict(Counter(y))}\n")
            log(f"**Accuracy: {acc:.2%}**\n")
            log("```\n" + rep + "```")
            print_cm(cm, spec.classes)

            # routing check: does the router send these images to the right specialist?
            routed = batched_predict(models["router"], pipeline.ROUTER, paths)
            routed_ok = [r == key for r in routed]
            e2e = np.mean([ok and p == t_ for ok, p, t_ in zip(routed_ok, pred, y)])
            log(f"\nRouter sends {np.mean(routed_ok):.2%} of these images to the {spec.display_name} model "
                f"(wrong routes: {dict(Counter(r for r in routed if r != key))}).")
            log(f"End-to-end accuracy (correct route AND correct diagnosis): **{e2e:.2%}**")

            if key == "lungxray":
                pred_raw = batched_predict(models[key], spec, paths, preprocess_fn=lambda a: a)
                acc_raw = np.mean([a == b for a, b in zip(pred_raw, y)])
                log(f"\nPreprocessing check for Lung X-ray: pixels scaled to [0,1] (as in training) -> "
                    f"{acc:.2%}; raw [0,255] pixels (old app.py) -> {acc_raw:.2%}; "
                    f"raw predictions: {dict(Counter(pred_raw))}")

    out = REPO_ROOT / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
