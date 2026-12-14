# Sample images

24 images for trying the app: 3 per class for each of the four scan types. Each file name starts
with the **true diagnosis**, so you can check whether the app is right.

| Folder | Files | Taken from |
|---|---|---|
| `brain_ct/` | `no_stroke_*`, `stroke_*` | Brain CT validation subset (never used for weight updates) |
| `brain_mri/` | `healthy_*`, `tumor_*` | Brain MRI held-out test split |
| `lung_ct/` | `normal_*`, `tumor_*` | IQ-OTH/NCCD lung cancer dataset, held-out test split |
| `lung_xray/` | `lung_opacity_*`, `normal_*` | COVID-19 Radiography Database, held-out test split |

The images were picked **at random** (`random.Random(7)`), not hand-picked. With the current
models, the image type is correct for 24/24 and the diagnosis for 21/24, close to the measured
accuracies (see [`reports/verification_report.md`](../reports/verification_report.md)).

All images belong to the public datasets listed above and are included only to demonstrate the
app. Their original licences and terms apply.
