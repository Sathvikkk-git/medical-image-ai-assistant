# The five models in detail

All models are Keras 2 `.h5` files in [`models/`](../models). They were trained with TensorFlow 2.15 using the
scripts in [`training/`](../training), then re-saved for inference with `tf-keras` 2.18 (still Keras 2 format)
(weights only, no optimizer state) by [`scripts/export_models.py`](../scripts/export_models.py).

Test-set numbers on this page come from `scripts/verify_setup.py`, which rebuilds the exact
held-out split each training script created (same file order, same `random_state`) and runs
it through the app's own preprocessing. The full output is in
[`reports/verification_report.md`](../reports/verification_report.md).

| # | Model | File | Size | Parameters | Held-out accuracy |
|---|---|---|---|---|---|
| 1 | Router | `router_efficientnetv2b0.h5` | 27.6 MB | 6.71 M | **99.19 %** |
| 2 | Lung X-ray | `lung_xray_efficientnetv2b0.h5` | 25.9 MB | 6.28 M | **86.78 %** |
| 3 | Lung CT | `lung_ct_mobilenetv2.h5` | 138.4 MB | 34.50 M | **93.64 %** |
| 4 | Brain MRI | `brain_mri_custom_cnn.h5` | 48.9 MB | 12.20 M | **96.70 %** |
| 5 | Brain CT | `brain_ct_xception.h5` | 84.3 MB | 20.96 M | **90.19 %** (validation subset) |

---

## 1. Router — EfficientNetV2B0 image-type classifier

**Task:** classify any input as `brainct`, `brainmri`, `lungct` or `lungxray`.

**Data:** `data/brainct` (1,434 images), `data/brainmri` (1,121), `data/lungct` (1,097),
`data/lungxray` (1,285), about 4,937 images in total, sampled from the four specialist datasets.

**Split:** 85 % train+validation / 15 % test (`train_test_split`, stratified, `random_state=42`);
the generator then holds out 20 % of train+val for validation.

**Architecture**
```
Input 224x224x3 (raw 0-255)
└─ EfficientNetV2B0 (ImageNet, include_top=False, pooling='avg')   -> 1280 features
   └─ Dense 512 ReLU → BatchNorm → Dropout 0.4
      └─ Dense 256 ReLU → BatchNorm → Dropout 0.3
         └─ Dense 4 softmax
```

**Training recipe**
- Augmentation: horizontal + vertical flip, rotation ±20°, width/height shift 20 %, shear 0.1, zoom 0.1
- Class weights: `compute_class_weight('balanced')`
- Phase 1 (frozen backbone): Adam 1e-3, up to 15 epochs, ReduceLROnPlateau + EarlyStopping (patience 10)
- Phase 2 (whole network unfrozen): Adam 1e-5, up to 70 epochs, ReduceLROnPlateau (patience 7),
  EarlyStopping (patience 20), ModelCheckpoint keeps the best `val_accuracy`

**Held-out result:** **99.19 %** on 741 test images (macro F1 0.992).

| true \ predicted | brainct | brainmri | lungct | lungxray |
|---|---|---|---|---|
| brainct | **215** | 0 | 0 | 0 |
| brainmri | 1 | **166** | 0 | 1 |
| lungct | 4 | 0 | **161** | 0 |
| lungxray | 0 | 0 | 0 | **193** |

The only notable confusion: 4 lung CT slices routed to brain CT (both are greyscale axial CT).

---

## 2. Lung X-ray specialist — EfficientNetV2B0

**Task:** `Lung Opacity` vs `NORMAL` on chest X-rays.

**Data:** `secondary_data/lung_xray/` — 10,192 `NORMAL` and 10,978 `LUNG OPACITY` images.
The file names match the public **COVID-19 Radiography Database** (Kaggle). The abnormal folder
merges its *COVID* (3,621), *Lung_Opacity* (6,012) and *Viral Pneumonia* (1,345) images, so
"Lung Opacity" here means "abnormal chest X-ray".

**Architecture**
```
Input 224x224x3
└─ EfficientNetV2B0 (ImageNet, pooling='avg')
   └─ Dense 256 ReLU → BatchNorm → Dropout 0.3
      └─ Dense 128 ReLU → BatchNorm → Dropout 0.2
         └─ Dense 2 softmax      classes: ['Lung Opacity', 'NORMAL']
```

**Training recipe:** stronger augmentation (shift 25 %, shear 0.2, zoom 0.4, both flips, ±20°),
balanced class weights, Phase 1 Adam 1e-3 (≤15 epochs), Phase 2 full fine-tune Adam 1e-5
(≤45 epochs) with best-checkpoint saving. 85/15 train/test split, `random_state=42`.

**Important preprocessing detail:** the generator used `rescale=1./255` **and**
`efficientnet_v2.preprocess_input`. Keras applies `preprocessing_function` first (a no-op for
EfficientNetV2) and then `rescale`, so this model was trained on pixels in **[0, 1]**.
`pipeline.py` therefore divides by 255 for this model only.

Measured on the 3,176 held-out test images:

| Input given to the model | Accuracy | What happens |
|---|---|---|
| pixels ÷ 255, as in training (**current app**) | **86.78 %** | works as intended |
| raw 0–255 pixels (original `app.py`) | 50.50 % | predicts "NORMAL" for 71 % of all images, which is no better than a coin flip |

So the original app's Lung X-ray results were effectively random. This mismatch is now fixed.

**Held-out result:** **86.78 %** on 3,176 test images.

| | precision | recall | F1 |
|---|---|---|---|
| Lung Opacity | 0.827 | **0.942** | 0.881 |
| NORMAL | 0.926 | 0.788 | 0.852 |

The model leans towards "Lung Opacity" (324 of 1,529 normal X-rays are flagged as abnormal, but
only 96 of 1,647 abnormal ones are missed). For a screening tool, high recall on the abnormal
class is the safer kind of error. It is still the weakest specialist and the best candidate for
retraining (see TRAINING.md).

---

## 3. Lung CT specialist — MobileNetV2

**Task:** `Normal` vs `Tumor` on chest CT slices.

**Data:** `secondary_data/lung_ct/` — 416 `Normal` and 681 `Tumor` images. This is the
**IQ-OTH/NCCD lung cancer dataset**: its *Benign* (120) and *Malignant* (561) cases were merged
into one `Tumor` class. (An earlier 3-class Benign/Malignant/Normal model reached ~90 %; see the
development journey.)

**Split:** 80 % train / 10 % validation / 10 % test (`random_state=123`, stratified).

**Architecture**
```
Input 224x224x3 (MobileNetV2 scaling: x/127.5 - 1)
└─ MobileNetV2 (ImageNet, include_top=False)        -> 7x7x1280
   └─ Flatten                                       -> 62,720
      └─ Dense 512 ReLU → Dropout 0.5
         └─ Dense 256 ReLU → Dropout 0.5
            └─ Dense 2 softmax       classes: ['Normal', 'Tumor']
```
The `Flatten → Dense(512)` layer alone has about 32 million weights. That is why this is the
largest file and the only one that is still over 100 MB after slimming.

**Training recipe:** augmentation (±20°, shift 10 %, shear/zoom 0.1, horizontal flip), balanced
class weights. Phase 1: frozen backbone, Adamax 1e-3, 10 epochs. Phase 2: full fine-tune,
Adam 1e-5, up to 50 more epochs. Both phases use a custom callback that halves the learning rate
after 5 stagnant epochs, stops after 3 reductions, and restores the best weights (monitoring
train accuracy until 90 %, then validation loss). The training run reported **93.64 % test
accuracy**, which is where the original file name `...-93.64.h5` comes from.

**Held-out result (re-measured):** **93.64 %** on 110 test images, exactly the number recorded
in the original file name, which confirms that the evaluation script rebuilds the same test
split.

| | precision | recall | F1 |
|---|---|---|---|
| Normal | 0.872 | 0.976 | 0.921 |
| Tumor | 0.984 | 0.912 | 0.947 |

The router sent 4 of these 110 images to the Brain CT model, so the end-to-end accuracy through the whole app is 90.00 %.

---

## 4. Brain MRI specialist — custom CNN (trained from scratch, then fine-tuned)

**Task:** `healthy` vs `tumor` on brain MRI slices.

**Data:** `secondary_data/brain_mri/` — 2,098 `healthy` and 2,754 `tumor` images, combined from
several public MRI sets (file names show glioma / meningioma / pituitary tumour images,
`Y*`/`N*` style images and `mri_healthy` images).

**Architecture (stage 1, "standard CNN")**
```
Input 200x200x1 (grayscale, x/255)
└─ 5 × [Conv2D (32→64→128→256→512 filters, 5x5 then 3x3, L2 0.002) → BatchNorm → MaxPool 2x2]
   └─ Flatten → Dense 512 (L2 0.01) → BatchNorm → Dropout 0.5 → Dense 2 softmax
```
**Stage 2 ("fine-tuned CNN", the model used by the app):** the stage-1 model is reloaded, its
final softmax is removed, and a deeper head is added:
`Dense 1024 → BN → Dropout 0.1 → Dense 512 → BN → Dropout 0.1 → Dense 256 → BN → Dropout 0.1 → Dense 2 softmax`
(all with L2 5e-4). The whole network is then trained again with a **cosine-decay learning
rate** (starting at 1e-4).

**Training recipe:** batch 20; augmentation (±20°, shift 15 %, shear/zoom 0.2, both flips);
balanced class weights; stage 1 Adam 5e-5 up to 50 epochs; stage 2 up to 60 epochs with
EarlyStopping (patience 25). 85/15 split, `random_state=42`.

This is the only specialist that does **not** use transfer learning, and it is also the most
accurate specialist (96.7 %). A well-regularised CNN trained from scratch can do very well on a
focused task.

**Held-out result:** **96.70 %** on 728 test images.

| | precision | recall | F1 |
|---|---|---|---|
| healthy | 0.971 | 0.952 | 0.962 |
| tumor | 0.964 | **0.978** | 0.971 |

End-to-end through the router: 96.02 % (8 of 728 images were routed to another model).

---

## 5. Brain CT specialist — Xception (stroke detection)

**Task:** `NO_STROKE` vs `STROKE` on brain CT slices.

**Data:** `secondary_data/brain_ct/` — 2,985 `NO_STROKE` and 3,190 `STROKE` images.

**Architecture**
```
Input 228x228x3 (Xception scaling: x/127.5 - 1)
└─ Xception (ImageNet, include_top=False)     -> 8x8x2048
   └─ Flatten → Dense 1 sigmoid               output = P(STROKE)
```

**Training recipe:** `flow_from_directory` with `validation_split=0.2`, batch 34, augmentation
(±20°, shift 20 %, shear/zoom 0.2, horizontal flip), balanced class weights.
Phase 1: frozen backbone, Adam 1e-3, up to 15 epochs. Phase 2: everything unfrozen,
Adam 1e-5, up to 50 epochs. Both phases use ReduceLROnPlateau (val_loss) and EarlyStopping
(patience 20, restore best weights).

**Note on evaluation:** that script's "test" generator pointed at the *same* folder as training,
so its reported test accuracy mostly measured training images. The fairest number available is
the **validation subset** (the first 20 % of each class's sorted files). Those images were never
used for gradient updates, only for early stopping and learning-rate decisions.

**Validation result:** **90.19 %** on 1,234 images.

| | precision | recall | F1 |
|---|---|---|---|
| NO_STROKE | 0.886 | 0.915 | 0.900 |
| STROKE | 0.918 | 0.890 | 0.904 |

End-to-end through the router: 90.11 %.

---

## Class order — why it is what it is

Keras' `flow_from_dataframe` / `flow_from_directory` **sorts class names alphabetically** to
assign output indices. That is why:

- the router outputs `brainct, brainmri, lungct, lungxray`
- the Lung X-ray model outputs `Lung Opacity` (L) before `NORMAL` (N)
- the Brain CT sigmoid output is P(`STROKE`), because `NO_STROKE` = index 0

If you retrain with different folder names, update `classes=[...]` in `pipeline.py` to match
the `class_indices` printed by the training script.
