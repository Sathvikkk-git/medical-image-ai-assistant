# ⚕️ Medical Image AI Assistant
### A two-level deep learning system: *detect the scan type → route it to a specialist → diagnose*

Upload a **Brain CT, Brain MRI, Lung CT or Lung X-ray** image. A **router** network first works
out what kind of scan it is, then hands the image to a **specialist** network trained only on
that kind of scan, which returns the diagnosis with class probabilities. Everything runs locally
in a Streamlit web app.

<!-- Screenshot: run the app, upload an image from sample_images/, take a screenshot,
     save it as docs/images/app_screenshot.png and uncomment the next three lines.
<p align="center">
  <img src="docs/images/app_screenshot.png" alt="App screenshot" width="85%">
</p>
-->

> ⚠️ **Educational / research project, not a medical device.** Do not use it to make real
> clinical decisions.

---

## Table of contents
1. [Highlights](#-highlights)
2. [How it works](#-how-it-works-the-two-level-architecture)
3. [The models](#-the-models)
4. [Results](#-results)
5. [Quick start](#-quick-start)
6. [Using the app](#-using-the-app)
7. [Project structure](#-project-structure)
8. [Training & datasets](#-training--datasets)
9. [Development journey](#-development-journey)
10. [Limitations & roadmap](#-limitations--roadmap)
11. [Documentation index](#-documentation-index)
12. [Author](#-author)

---

## ✨ Highlights

- **Hierarchical "router → specialist" design.** One model recognises the modality and four
  focused models do the diagnosis. Each specialist uses the input size, colour mode and backbone
  that suit its data best.
- **5 deep-learning models, 4 different architectures:** EfficientNetV2B0 (×2), MobileNetV2,
  Xception, and a custom CNN trained from scratch.
- **Transfer learning in two phases** (frozen backbone first, then full fine-tuning), with
  class-balanced loss weights and data augmentation.
- **Preprocessing that matches training exactly.** `pipeline.py` reproduces each training
  script's image loading and pixel scaling (see [ARCHITECTURE.md §5](docs/ARCHITECTURE.md#5-step-by-step-what-happens-when-you-upload-an-image)).
- **Reproducible evaluation.** `scripts/verify_setup.py` rebuilds every model's held-out test
  split from its training script and re-measures accuracy, including end-to-end routing.
- **Clear interface:** confidence for every image type and every diagnosis class, and live model
  status in the sidebar.

---

## 🧠 How it works: the two-level architecture

```mermaid
flowchart LR
    A[Uploaded image] --> R[Level 1: ROUTER<br/>EfficientNetV2B0<br/>What kind of scan is this?]
    R -- Brain CT --> B1[Xception<br/>Stroke vs No stroke]
    R -- Brain MRI --> B2[Custom CNN<br/>Tumor vs Healthy]
    R -- Lung CT --> B3[MobileNetV2<br/>Tumor vs Normal]
    R -- Lung X-ray --> B4[EfficientNetV2B0<br/>Lung opacity vs Normal]
    B1 & B2 & B3 & B4 --> D[Diagnosis + probabilities]
```

**Why two levels instead of one big model?**

| One flat model | Router + specialists (this project) |
|---|---|
| Learns modality and disease together in one big label space | Each network solves one small, focused problem |
| Adding a scan type means retraining everything | Add one specialist and one router class |
| One input size and backbone for all modalities | Each specialist uses its own optimal setup |
| Hard to tell why it failed | You can see whether **routing** or **diagnosis** went wrong |

For each uploaded image:
1. **Router:** resize to 224×224 RGB → EfficientNetV2B0 → softmax over
   `brainct · brainmri · lungct · lungxray`.
2. **Dispatch:** pick the specialist registered for the predicted type.
3. **Specialist:** re-preprocess the *original* image in exactly the way that specialist was
   trained (size, grayscale/RGB, pixel scaling) → diagnosis.

Full explanation: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## 🧩 The models

| Level | Model | Backbone | Input | Output classes | File |
|---|---|---|---|---|---|
| 1 | **Router** | EfficientNetV2B0 + 512-256 head | 224×224 RGB | Brain CT / Brain MRI / Lung CT / Lung X-ray | `router_efficientnetv2b0.h5` |
| 2 | **Lung X-ray** | EfficientNetV2B0 + 256-128 head | 224×224 RGB | Lung Opacity / Normal | `lung_xray_efficientnetv2b0.h5` |
| 2 | **Lung CT** | MobileNetV2 + Flatten-512-256 head | 224×224 RGB | Normal / Tumor | `lung_ct_mobilenetv2.h5` |
| 2 | **Brain MRI** | Custom 5-block CNN, two-stage training | 200×200 grayscale | Healthy / Tumor | `brain_mri_custom_cnn.h5` |
| 2 | **Brain CT** | Xception + Flatten-sigmoid | 228×228 RGB | No stroke / Stroke | `brain_ct_xception.h5` |

Layer-by-layer details, training recipes and datasets: **[docs/MODELS.md](docs/MODELS.md)**.

---

## 📊 Results

All numbers below were measured by `scripts/verify_setup.py`. For each model it **rebuilds the
exact held-out split that model's training script created** (same file listing, same
`random_state`) and runs it through the app's own preprocessing. As a check, the Lung CT model
scores exactly **93.64 %**, the number recorded when it was trained.

| Model | Evaluation set | Images | Accuracy | End-to-end through router* |
|---|---|---:|---:|---:|
| **Router** (image type) | held-out test (15 %) | 741 | **99.19 %** | – |
| **Brain MRI** – healthy / tumor | held-out test (15 %) | 728 | **96.70 %** | 96.02 % |
| **Lung CT** – normal / tumor | held-out test (10 %) | 110 | **93.64 %** | 90.00 % |
| **Brain CT** – stroke / no stroke | validation subset (20 %)† | 1,234 | **90.19 %** | 90.11 % |
| **Lung X-ray** – opacity / normal | held-out test (15 %) | 3,176 | **86.78 %** | 86.78 % |

\* *End-to-end* = the router sent the image to the right specialist **and** the specialist was
correct. It is the accuracy a user of the app actually gets.
† The Brain CT training script had no separate test split. These validation images were never
used for weight updates, only for early stopping.

**A bug found and fixed while preparing this release:** the Lung X-ray model was trained on
pixels scaled to [0, 1], but the original app fed it raw 0–255 pixels. On the same 3,176 test
images that gives **50.50 %** (a coin flip) compared with **86.78 %** with the correct
preprocessing. `pipeline.py` now matches each model's training preprocessing exactly.

Full classification reports and confusion matrices: [docs/MODELS.md](docs/MODELS.md) and
[reports/verification_report.md](reports/verification_report.md).

> These are results on held-out splits of public datasets, so the images come from the same
> sources as the training data. Real-world performance on images from other hospitals or
> scanners will be lower.

---

## 🚀 Quick start

### Requirements
- **Python 3.10, 3.11 or 3.12 (64-bit)**
- **Git + Git LFS**: the model files are stored with [Git LFS](https://git-lfs.com)
- ~2 GB free disk space (TensorFlow + models), 4 GB+ RAM. No GPU needed.

### 1. Clone (with the models)
```bash
git lfs install
git clone https://github.com/sathvikkk-git/<repository-name>.git
cd <repository-name>
git lfs pull        # makes sure the real .h5 files are downloaded, not LFS pointers
```

### 2. Create a virtual environment and install
**Windows (PowerShell / CMD)**
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. (Optional) check that everything works
```bash
python scripts/verify_setup.py
```
This loads all five models, runs every image in `sample_images/` through the pipeline, and
starts the app headlessly. A report is written to `reports/verification_report.md`.
If you also have the datasets, `--data-root <folder>` re-measures accuracy on the held-out splits
(this takes about an hour on a CPU).

### 4. Run the app
```bash
streamlit run app.py
```
(On Windows you can also double-click **`run_app.bat`** once the `.venv` exists.)

Your browser opens at <http://localhost:8501>. The first load takes 30–60 s while the five models
load; after that, each prediction takes about a second on a normal CPU.

> **Why TensorFlow 2.18 + `tf-keras`?** The models were trained with TensorFlow 2.15 (Keras 2).
> TensorFlow ≥ 2.16 switched to Keras 3, so `requirements.txt` also installs `tf-keras`
> (Keras 2). `pipeline.py` sets `TF_USE_LEGACY_KERAS=1` so the original `.h5` files load
> unchanged. TensorFlow 2.15 also works on Python 3.10/3.11.

---

## 🖥️ Using the app

1. Check the **sidebar**: all five models should show 🟢 *loaded*.
2. **Upload** a JPG / PNG / BMP / TIF image. Try the ones in [`sample_images/`](sample_images):
   each file name starts with its true diagnosis (e.g. `sample_images/brain_ct/stroke_2.jpg`).
3. **Classification Results** shows the detected image type and the router's confidence for all
   four types.
4. **Deep Learning Diagnosis** shows the specialist's prediction, its confidence, and the
   probability of each class.

If the router's confidence is low, or the image is not one of the four supported scan types,
treat the diagnosis with caution: the router always picks one of the four types.

---

## 📁 Project structure

```
.
├── app.py                      # Streamlit web UI
├── run_app.bat                 # Windows shortcut: starts the app from .venv
├── pipeline.py                 # ★ core logic: model registry, preprocessing, router → specialist
├── requirements.txt            # packages to run the app
├── requirements-training.txt   # extra packages for training / experiments
├── models/                     # the 5 trained models (Git LFS)
│   ├── router_efficientnetv2b0.h5
│   ├── lung_xray_efficientnetv2b0.h5
│   ├── lung_ct_mobilenetv2.h5
│   ├── brain_mri_custom_cnn.h5
│   └── brain_ct_xception.h5
├── sample_images/              # 6 labelled test images per modality (3 per class)
│   ├── brain_ct/  brain_mri/  lung_ct/  lung_xray/
├── training/                   # the scripts that produced the 5 models
├── scripts/
│   ├── verify_setup.py         # smoke test + held-out evaluation
│   ├── export_models.py        # re-saves models without optimizer state (smaller files)
│   └── evaluate_router_on_secondary_data.py
├── experiments/                # earlier approaches, kept for reference
│   ├── hog_svm_router/         # v1 router: HOG features + SVM
│   └── earlier_models/         # EfficientNetB0 / ResNet50V2 attempts
├── reports/
│   └── verification_report.md  # output of verify_setup.py
├── docs/                       # detailed documentation
└── .streamlit/config.toml      # upload size limit, telemetry off
```

---

## 🏋️ Training & datasets

The datasets are **not** included (they are several GB). The specialists were trained on public
datasets:

| Specialist | Images | Source |
|---|---|---|
| Lung X-ray | 21,170 (10,192 normal / 10,978 abnormal) | COVID-19 Radiography Database |
| Lung CT | 1,097 (416 normal / 681 tumour) | IQ-OTH/NCCD Lung Cancer Dataset |
| Brain MRI | 4,852 (2,098 healthy / 2,754 tumour) | Public Kaggle brain-tumour MRI collections |
| Brain CT | 6,175 (2,985 no stroke / 3,190 stroke) | Public Kaggle brain-stroke CT set |
| Router | 4,937 (≈1.1–1.4k per modality) | Samples of the four sets above |

Folder layout, how to run each training script, and the gotchas are in
**[docs/TRAINING.md](docs/TRAINING.md)**.

---

## 🛤️ Development journey

1. **v1: classical router.** HOG features + an RBF-kernel SVM decided the image type.
2. **Specialist search.** ResNet50V2, EfficientNetB0, DenseNet121, Xception, MobileNetV2 and
   custom CNNs were tried; 3- and 4-class variants were reduced to focused binary tasks.
3. **v2: deep router.** A fine-tuned EfficientNetV2B0 replaced HOG + SVM.
4. **Release clean-up.** Selected the final models, slimmed the files ~3×, moved all logic into
   `pipeline.py`, matched preprocessing exactly to training, and re-evaluated everything.

The full story is in **[docs/DEVELOPMENT_JOURNEY.md](docs/DEVELOPMENT_JOURNEY.md)**.

---

## 🚧 Limitations & roadmap

**Limitations**
- Trained on public datasets that may not represent real hospital data (scanners, protocols,
  populations). Accuracy on new data will likely be lower.
- The router has no "unknown" class. Any image, even a photo, is routed to one of the four
  specialists.
- Each specialist is binary (e.g. "Tumor" does not distinguish benign from malignant).
- Works on single 2-D images or slices, not full 3-D CT/MRI volumes (DICOM).

**Ideas for the future**
- [ ] Add an "other / not a medical image" class or a confidence threshold to the router
- [ ] Grad-CAM heat-maps to show *where* each specialist is looking
- [ ] DICOM upload support
- [ ] Multi-class specialists (tumour type, pneumonia vs COVID, benign vs malignant)
- [ ] Deploy on Streamlit Community Cloud / Hugging Face Spaces

---

## 📚 Documentation index

| Document | What's inside |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Two-level design, data flow, preprocessing, code structure, how to add a modality |
| [docs/MODELS.md](docs/MODELS.md) | Every model: layers, parameters, data, training recipe, results |
| [docs/TRAINING.md](docs/TRAINING.md) | Dataset layout and how to retrain each model |
| [docs/DEVELOPMENT_JOURNEY.md](docs/DEVELOPMENT_JOURNEY.md) | What was tried, what was kept, and why |
| [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md) | Pushing to GitHub with Git LFS |
| [reports/verification_report.md](reports/verification_report.md) | Latest verification and evaluation output |

---

## 👤 Author

**Sathvik Adimulam**, B.Tech Computer Science (AI & ML), KG Reddy College of Engineering and
Technology, Hyderabad

- GitHub: [@sathvikkk-git](https://github.com/sathvikkk-git)
- LinkedIn: [sathvik-adimulam](https://in.linkedin.com/in/sathvik-adimulam-15096b324)

Built in my first year of B.Tech (June 2025) and prepared for GitHub in October 2026.

---

### Disclaimer
This software is provided for **educational and research purposes only**. It is not a
certified medical device and must not be used for diagnosis or treatment. Always consult a
qualified medical professional.
