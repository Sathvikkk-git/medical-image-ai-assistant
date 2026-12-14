# Training the models yourself

You **do not need to train anything to run the app**. The trained models are already in
`models/`. This guide is for reproducing or improving them.

> Hardware note: all models were trained on a Windows PC with TensorFlow 2.15. A GPU helps a
> lot (EfficientNet/Xception fine-tuning on CPU takes hours). The scripts turn on GPU memory
> growth automatically if a GPU is visible.

---

## 1. Install the training dependencies

```bash
pip install -r requirements-training.txt
```

## 2. Datasets — expected folder layout

The datasets are **not** in this repository (several GB). Put them next to the scripts like this,
in the **repository root**:

```
data/                         <- router training data (one folder per modality)
├── brainct/      *.jpg|png   (~1.4k images)
├── brainmri/                 (~1.1k)
├── lungct/                   (~1.1k)
└── lungxray/                 (~1.3k)

secondary_data/               <- specialist training data
├── brain_ct/
│   ├── NO_STROKE/            (2,985)
│   └── STROKE/               (3,190)
├── brain_mri/
│   ├── healthy/              (2,098)
│   └── tumor/                (2,754)
├── lung_ct/
│   ├── Normal/               (416)
│   └── Tumor/                (681)   <- IQ-OTH/NCCD benign + malignant
└── lung_xray/
    ├── NORMAL/               (10,192)
    └── LUNG OPACITY/         (10,978) <- COVID-19 Radiography DB: COVID + Lung_Opacity + Viral Pneumonia
```

Public sources the images come from (confirmed from file names where possible):

| Folder | Source |
|---|---|
| `lung_xray` | COVID-19 Radiography Database (Kaggle) |
| `lung_ct` | IQ-OTH/NCCD Lung Cancer Dataset (Kaggle) |
| `brain_mri` | Combination of public Kaggle brain-tumour MRI sets (glioma/meningioma/pituitary + healthy) |
| `brain_ct` | Public Kaggle brain-stroke CT image set |
| `data/*` | Subsets of the four folders above, used to teach the router the four modalities |

> ⚠️ **Case sensitivity:** the Lung X-ray script asks for a folder called `Lung Opacity`, but the
> folder on disk is `LUNG OPACITY`. This works on Windows (case-insensitive paths). On
> Linux/macOS, rename the folder to `Lung Opacity` or change `CLASSES` in the script.

## 3. Run the scripts (always from the repository root)

| Order | Script | Produces |
|---|---|---|
| 1 | `python training/train_router_efficientnetv2b0.py` | `models/router_efficientnetv2b0.h5` |
| 2 | `python training/train_lung_xray_efficientnetv2b0.py` | `models/lung_xray_efficientnetv2b0.h5` |
| 3 | `python training/train_lung_ct_mobilenetv2.py` | `MobileNetV2_Lung_CT_Model-LungCancerClassification_Tumor_Normal-<acc>.h5` (repo root), plus a weights file and a class-dict CSV |
| 4 | `python training/train_brain_mri_cnn.py` | `models/brain_mri_standard_cnn_stage1.h5` then `models/brain_mri_custom_cnn.h5` |
| 5 | `python training/train_brain_ct_xception.py` | `models/brain_ct_xception.h5` |

Things to know about each script:

- **All scripts** show matplotlib windows (sample images, training curves, confusion matrices).
  Training pauses until you close each window.
- **Lung CT:** the custom callback **asks questions in the terminal**
  (`Do you want model asks you to halt the training [y/n]?`, then every few epochs
  "enter H to halt or an integer"). Answer `n` at the start to train without prompts.
  When it finishes, rename/copy the produced `...-<accuracy>.h5` to `models/lung_ct_mobilenetv2.h5`.
- **Brain CT:** its "test" generator reads the same folder as training, so the test accuracy it
  prints is optimistic. Use `scripts/verify_setup.py` for a fairer number.
- **Lung X-ray:** keep the `rescale=1./255` line in mind. If you remove it to "fix" the
  double-preprocessing, also remove the `/ 255.0` in `_efficientnetv2_rescaled()` in
  `pipeline.py`. Preprocessing at inference must always match training.

## 4. After retraining

1. *(Optional, recommended)* make the files smaller for GitHub:
   ```bash
   python scripts/export_models.py --source <folder-with-your-new-models>
   ```
   (edit the `ORIGINALS` dictionary at the top if your file names differ).
2. If a class order changed, update `classes=[...]` in `pipeline.py`.
3. Check everything:
   ```bash
   python scripts/verify_setup.py --data-root .
   ```

## 5. Extra evaluation script

`scripts/evaluate_router_on_secondary_data.py` runs the router over **every** image in
`secondary_data/` (about 38,000 images) and prints a classification report and confusion
matrix. Note: many of those images were also in the router's training data.
