# Development journey

This project was built iteratively during my first year of B.Tech (CSE – AI/ML), in
**June 2025**. This page records what was tried, what was kept and why. The
earlier code is preserved in [`experiments/`](../experiments) for reference. Those scripts need
files (datasets, `.joblib` models, old `.h5` models) that are not in this repository.

---

## Phase 1 — Classical router: HOG features + SVM

The first version of the two-level idea used **classical computer vision** for the router:

1. `experiments/hog_svm_router/feature_extraction.py`
   - load each image in grayscale, resize to 128×128
   - extract **HOG** (Histogram of Oriented Gradients) features: 9 orientations, 8×8 pixel
     cells, 2×2 cell blocks, L2-Hys normalisation, square-root transform
   - write all feature vectors to `train_hog_features.csv` / `val_hog_features.csv`
     (≈ 1.9 GB + 0.3 GB of CSV)
2. `experiments/hog_svm_router/svm.py` / `svm2.py`
   - standardise the features (`StandardScaler`) and train an **RBF-kernel SVM**
     (`svm2.py` adds `RandomizedSearchCV` over `C` and `gamma`)
   - save `svm_hog_model.joblib` (≈ 194 MB), `feature_scaler.joblib`, `label_encoder.joblib`
3. `experiments/hog_svm_router/app_hog_svm_version.py`: the Streamlit app at that stage,
   with HOG + SVM routing to the deep-learning specialists.

**Why it was replaced:** the SVM model was large (≈194 MB, because an RBF SVM stores its
support vectors, each with thousands of HOG dimensions). It also needed a separate hand-made feature pipeline, and it does
not benefit from pretrained visual features. A fine-tuned **EfficientNetV2B0** router is much
smaller, uses the same TensorFlow stack as the specialists, and learns its own features
(`training/train_router_efficientnetv2b0.py`).

---

## Phase 2 — Finding the best specialist for each modality

| Modality | Tried | Kept | Notes |
|---|---|---|---|
| Lung X-ray | ResNet50V2, **4 classes** (NORMAL / Viral Pneumonia / COVID / Lung Opacity) | **EfficientNetV2B0, 2 classes** (Lung Opacity vs NORMAL) | The ResNet50V2 file had to be rebuilt and re-saved for TF 2.15 (`experiments/earlier_models/resave_lung_model.py`). The binary EfficientNetV2B0 model is far smaller than the ResNet50V2 file (≈290 MB with optimizer state). |
| Lung CT | "Hybrid" model, **3 classes** Benign / Malignant / Normal (~90.0 %) | **MobileNetV2, 2 classes** Normal / Tumor (93.64 % test) | Merging benign + malignant into "Tumor" gave a cleaner screening question and better accuracy. |
| Brain MRI | EfficientNetB0 transfer learning (224×224 RGB) → "standard CNN" from scratch | **Fine-tuned custom CNN** (200×200 grayscale) | The final choice is a focused grayscale CNN with heavy L2/dropout regularisation, trained in two stages. |
| Brain CT | EfficientNetB0, DenseNet121 | **Xception** (228×228) | Several backbones were trained; Xception with a simple Flatten→sigmoid head was chosen for the final app. |

Model files from these experiments (not included in the repository because of size):
`models/brain_ct_densenet121_model.h5`, `models/brain_ct_efficientnetb0_model.h5`,
`models/brain_ct_model.h5`, `models/standard_cnn.h5`, `models/lung_xray_resnet50v2_model.h5`,
`Hybrid_Lung_CT_Model-LungCancerClassification-90.00.h5`,
`MobileNetV2_Lung_CT_Model-...-90.91.h5` (an earlier run of the final Lung CT recipe).

---

## Phase 3 — Deep-learning router + final app (June 2025)

- Trained the EfficientNetV2B0 router on `data/` (four modality folders).
- Wrote `scripts/evaluate_router_on_secondary_data.py` (originally `pretest.py`) to check the
  router against all specialist datasets.
- Final Streamlit app: router → specialist, with probabilities shown at both levels.

---

## Phase 4 — Clean-up for GitHub (October 2026)

Preparing this repository from the working folder involved:

- **Selecting only the models the app uses** (5 of 15+ `.h5` files).
- **Slimming the model files**: re-saved without optimizer state using
  `scripts/export_models.py` (~970 MB → about a third of that), with an automatic check that the
  predictions are numerically identical. The one file still over 100 MB (Lung CT) is stored
  with **Git LFS**.
- **Moving all ML logic into `pipeline.py`**, so the Streamlit UI and the command-line tests
  share exactly the same preprocessing code.
- **Fixing preprocessing to match training exactly**: nearest-neighbour resizing like Keras'
  `load_img`, and [0, 1] input scaling for the Lung X-ray model (see ARCHITECTURE.md §5).
- **Re-measuring every model** on the held-out split recreated from its own training script
  (`scripts/verify_setup.py`): router 99.19 %, Brain MRI 96.70 %, Lung CT 93.64 %,
  Brain CT 90.19 %, Lung X-ray 86.78 %. Before the preprocessing fix, the Lung X-ray model scored
  50.50 %.
- **Moving to Python 3.12.** The original environment used Python 3.10 + TensorFlow 2.15. The
  app now runs on TensorFlow 2.18 with the `tf-keras` (Keras 2) package, so the same `.h5`
  files load unchanged on current Python versions.
- **Replacing the sample images** with labelled images taken from the held-out test splits.
  The old test images came from web searches and included duplicates and a watermarked stock
  photo.
- Renaming the training scripts and model files to consistent names, and writing this
  documentation.
