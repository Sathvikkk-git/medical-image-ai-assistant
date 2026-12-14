# Publishing this project to GitHub (step by step)

These are the exact steps for pushing this folder to a new GitHub repository on Windows.
They need **Git** and **Git LFS** (Git for Windows already includes Git LFS. Check with
`git lfs version`).

## Why Git LFS?

GitHub rejects any single file larger than **100 MB**, and warns above 50 MB. The Lung CT model
(`models/lung_ct_mobilenetv2.h5`) is still over 100 MB after slimming, and the others are tens
of MB. Git LFS stores the `.h5` files outside the normal Git history and keeps a small
pointer file in the repository. The `.gitattributes` file in this folder already tells Git to
use LFS for `*.h5`.

GitHub Free includes **10 GiB of LFS storage and 10 GiB of LFS bandwidth per month**, and this
project uses about 0.3 GB. Each fresh clone downloads the models once and counts against the
bandwidth.

## 1. Create the empty repository on GitHub

1. Go to <https://github.com/new>
2. Name: e.g. `medical-image-diagnosis` (any name works)
3. Description: *Two-level deep learning system that detects the medical image type and routes
   it to a specialised diagnosis model (Brain CT/MRI, Lung CT/X-ray).*
4. **Do not** tick "Add a README", ".gitignore" or "license", because this folder already
   has them.
5. Click **Create repository** and copy its URL (`https://github.com/sathvikkk-git/<name>.git`).

## 2. Push from this folder

Open **Command Prompt** or **PowerShell** inside the `final` folder
(in File Explorer: open the folder, click the address bar, type `cmd`, press Enter):

```bat
git init
git lfs install
git add .
git status
```

Check the `git status` output: `.venv/` must **not** be listed
(it is in `.gitignore`). You should see `models/*.h5`, `app.py`, `pipeline.py`, `docs/` and so on.

Check that the models are tracked by LFS:

```bat
git lfs ls-files
```

All five `models/*.h5` files should appear. Then:

```bat
git commit -m "Medical image diagnosis: two-level router + specialist models"
git branch -M main
git remote add origin https://github.com/sathvikkk-git/<repository-name>.git
git push -u origin main
```

The first push uploads about 300 MB of models, so it can take a few minutes. A browser
window may ask you to sign in to GitHub the first time.

## 3. Check the result

- Open the repository page: the README should render with the architecture diagram.
- Click `models/lung_ct_mobilenetv2.h5`: GitHub should say *"Stored with Git LFS"*.

## 4. Cloning it later (or on another PC)

```bat
git lfs install
git clone https://github.com/sathvikkk-git/<repository-name>.git
cd <repository-name>
```

If the `.h5` files in `models/` are only ~130 bytes, LFS did not download them. Run
`git lfs pull`.

## Common problems

| Problem | Fix |
|---|---|
| `remote: error: File models/... is 1xx MB; this exceeds GitHub's file size limit` | The file was committed **before** `git lfs install`/`.gitattributes`. Run `git lfs migrate import --include="*.h5" --everything`, then push again. |
| `This repository is over its data quota` | The LFS bandwidth for the month is used up (too many clones). Wait for the monthly reset, or attach the models to a GitHub **Release** instead. |
| `OSError: Unable to open file (file signature not found)` when running the app | The `.h5` files are LFS pointer files. Run `git lfs pull`. |
