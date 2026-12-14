# Architecture: the two-level "router → specialist" design

This document explains **how the system is put together, why it is designed that way,
and what happens to an image from upload to diagnosis.**

---

## 1. The problem

A medical imaging assistant that should handle *several kinds of scans* has two jobs:

1. Figure out **what kind of image** it is looking at (a brain CT looks nothing like a chest X-ray).
2. Make a **diagnosis** that only makes sense for that kind of image
   (stroke for a brain CT, tumour for a brain MRI, opacity for a chest X-ray, and so on).

A single big network trained on everything at once would have to learn
"Brain-CT-with-stroke", "Lung-X-ray-normal", ... as one flat list of classes. That approach has
real drawbacks:

| Single flat model | Two-level router + specialists (this project) |
|---|---|
| One huge label space mixing modalities and diseases | Each model solves one small, focused problem |
| Must be retrained from scratch to add a new scan type | Add a new scan type by training **one** new specialist and adding one class to the router |
| One architecture/input size must fit every modality | Each specialist uses the input size, colour mode and backbone that worked best for **its** data |
| Datasets of very different sizes compete in one loss | Each specialist is trained (and class-balanced) on its own dataset |
| Hard to tell *why* it failed | You can see whether the **routing** or the **diagnosis** went wrong |

So the project uses a **hierarchical (two-level) classification** pipeline.

---

## 2. The pipeline at a glance

```mermaid
flowchart LR
    A[Uploaded image<br/>JPG / PNG / BMP / TIF] --> R

    subgraph L1[Level 1 - Router]
        R[EfficientNetV2B0<br/>224x224 RGB<br/>4-way softmax]
    end

    R -- brainct --> BCT
    R -- brainmri --> BMRI
    R -- lungct --> LCT
    R -- lungxray --> LXR

    subgraph L2[Level 2 - Specialists]
        BCT[Brain CT<br/>Xception 228x228<br/>NO_STROKE / STROKE]
        BMRI[Brain MRI<br/>Custom CNN 200x200 grayscale<br/>healthy / tumor]
        LCT[Lung CT<br/>MobileNetV2 224x224<br/>Normal / Tumor]
        LXR[Lung X-ray<br/>EfficientNetV2B0 224x224<br/>Lung Opacity / NORMAL]
    end

    BCT --> OUT[Diagnosis + class probabilities]
    BMRI --> OUT
    LCT --> OUT
    LXR --> OUT
```

Only **two** networks run for any single image: the router and the one specialist it picks.

---

## 3. Level 1 — the Router

| Property | Value |
|---|---|
| File | `models/router_efficientnetv2b0.h5` |
| Backbone | EfficientNetV2B0 (ImageNet weights, then fully fine-tuned) |
| Head | GlobalAveragePooling → Dense(512, ReLU) → BatchNorm → Dropout(0.4) → Dense(256, ReLU) → BatchNorm → Dropout(0.3) → Dense(4, softmax) |
| Input | 224 × 224 × 3, raw pixels 0–255 (EfficientNetV2 normalises internally) |
| Output classes (in order) | `brainct`, `brainmri`, `lungct`, `lungxray` |
| Training data | `data/<modality>/` – about 1,100–1,450 images per modality |
| Training script | `training/train_router_efficientnetv2b0.py` |

The router answers only one question: *"Which scan type is this?"* It does not need to know
anything about diseases, which makes it a relatively easy task. The four modalities look very
different, and a strong pretrained backbone separates them reliably.

> **History:** the first router was a classical machine-learning model
> (HOG features + SVM). It was replaced by this deep-learning router. See
> [DEVELOPMENT_JOURNEY.md](DEVELOPMENT_JOURNEY.md).

---

## 4. Level 2 — the Specialists

| Router label | Specialist | Backbone | Input | Classes (output order) | Output layer |
|---|---|---|---|---|---|
| `lungxray` | Lung X-ray | EfficientNetV2B0 | 224×224 RGB, pixels **÷255** | `Lung Opacity`, `NORMAL` | softmax(2) |
| `lungct` | Lung CT | MobileNetV2 | 224×224 RGB, MobileNetV2 scaling (−1…1) | `Normal`, `Tumor` | softmax(2) |
| `brainmri` | Brain MRI | Custom 5-block CNN | 200×200 **grayscale**, ÷255 | `healthy`, `tumor` | softmax(2) |
| `brainct` | Brain CT | Xception | 228×228 RGB, Xception scaling (−1…1) | `NO_STROKE`, `STROKE` | sigmoid(1) = P(STROKE) |

Every specialist is a **binary** classifier, trained only on its own modality. Full details of each
model (layers, parameters, training recipe, dataset) are in [MODELS.md](MODELS.md).

---

## 5. Step-by-step: what happens when you upload an image

The code for all of this lives in [`pipeline.py`](../pipeline.py); `app.py` only draws the UI.

1. **Upload** — Streamlit gives the file bytes; PIL opens them (`Image.open`).
2. **Router preprocessing** (`pipeline.preprocess(image, ROUTER)`)
   - convert to RGB (RGBA/greyscale/palette images become 3-channel)
   - resize to 224×224 with **nearest-neighbour** interpolation
   - convert to `float32`, keep 0–255 range, add a batch dimension → shape `(1, 224, 224, 3)`
3. **Router prediction** — softmax over 4 classes; the arg-max is the detected image type.
4. **Specialist lookup** — `SPECIALISTS[detected_type]` gives the model **and its own
   preprocessing recipe**.
5. **Specialist preprocessing** — the *original* image (not the router's 224×224 copy) is
   preprocessed again exactly as that specialist was trained:
   different size, colour mode and pixel scaling for each specialist.
6. **Specialist prediction** — softmax (or sigmoid for Brain CT, turned into two
   probabilities `1-p` and `p`).
7. **Display** — image type with confidence for all 4 types, then the diagnosis with
   probabilities for each class.

### Why "exactly as in training" matters so much

A neural network only knows the pixel distribution it was trained on. During training, Keras'
`ImageDataGenerator` loaded each image with `load_img` (PIL, **nearest** resize) and then applied
the generator's `preprocessing_function` **followed by** its `rescale` factor.
`pipeline.preprocess` reproduces this order for every model. The table in section 4 is the
result of reading each training script line by line.

The most important example is the **Lung X-ray** model. Its training script used
`rescale=1./255` *and* `efficientnet_v2.preprocess_input` (which does nothing). So that model
learned on pixels in **[0, 1]**, while every other EfficientNetV2 model expects **[0, 255]**.
The original `app.py` fed it 0–255. It did not crash, but on the 3,176 held-out test
images the accuracy fell from **86.78 %** (correct [0, 1] input) to **50.50 %** (raw input),
which is no better than chance. The full measurement is in
[`reports/verification_report.md`](../reports/verification_report.md).

---

## 6. Code structure

```
pipeline.py          <- all ML logic (no UI)
 ├─ ModelSpec          dataclass: file, size, colour mode, scaling fn, class names, output type
 ├─ ROUTER             the Level-1 spec
 ├─ SPECIALISTS        dict: router label -> Level-2 spec
 ├─ load_model()       tf.keras.models.load_model(path, compile=False)
 ├─ load_all_models()  loads all 5, returns exceptions instead of crashing
 ├─ preprocess()       PIL image -> (1,H,W,C) float32, mirrors Keras' load_img + scaling
 ├─ predict()          one model -> Prediction(label, confidence, probabilities)
 └─ diagnose()         full router -> specialist pipeline -> DiagnosisResult

app.py               <- Streamlit UI
 ├─ @st.cache_resource get_models()   load the 5 models once per server process
 ├─ sidebar           load status of each model + "How it works"
 └─ main page         upload -> router result -> specialist diagnosis

scripts/verify_setup.py   <- runs the same pipeline from the command line + evaluation
```

### Adding a new scan type (for example "Knee X-ray")

1. Collect images and train a specialist; save it to `models/knee_xray_<backbone>.h5`.
2. Add a folder `data/kneexray/` and **retrain the router** with 5 classes
   (`PRIMARY_CLASSES` in `training/train_router_efficientnetv2b0.py`; keep alphabetical order).
3. In `pipeline.py`, add `"kneexray"` to `ROUTER.classes` (same order as training) and add a
   `ModelSpec` to `SPECIALISTS` with the exact preprocessing used in training.
4. Add a display name to `ROUTER_LABEL_NAMES`. The UI picks it up automatically.

---

## 7. Design decisions and trade-offs

- **Router errors cascade.** If the router picks the wrong modality, the wrong specialist
  answers confidently. In the evaluation the router is right 99.2 % of the time, and the
  end-to-end accuracy (right route **and** right diagnosis) is only 0–3.6 points below each
  specialist's own accuracy. The most common mistake is a lung CT slice being routed to the
  Brain CT model. That is why the UI always shows the router's confidence for all four
  types, so the user can see when routing was uncertain.
- **Out-of-distribution input.** The router has no "none of these" class. A photo of a cat
  will still be routed somewhere. A future improvement is a confidence threshold or a fifth
  "other" class (see the README roadmap).
- **Different input sizes per model** (200, 224, 228) are deliberate. Each value is what that
  model was trained with.
- **Models are loaded once** with `st.cache_resource`, so only the first page load is slow.
- **Inference-only model files.** The `.h5` files in `models/` were re-saved without optimizer
  state (`scripts/export_models.py`). This makes them about 3× smaller and gives identical
  predictions.
