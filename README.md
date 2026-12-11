# NeuroScan AD

**Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN**
Major project, Department of CSE, CVR College of Engineering, IV Year Section H, 2026-27.
Team: Mogali Sri Charan (23B81A05GY), Almareddy Sriram Reddy (23B81A05GZ), Gujjula Yatin Reddy (23B81A05HE).

NeuroScan AD reads axial MRI brain slices and sorts them into four stages of Alzheimer's disease
(Non-Demented, Very Mild, Mild, Moderate, following the Clinical Dementia Rating). It explains each result
with Grad-CAM heat maps and keeps each patient's scans so changes can be followed over time.

| Result (5-fold cross-validation, split by person, 720 visits from 497 people) | |
|---|---|
| Four-stage accuracy | 77.4% |
| Dementia vs no dementia | 83.3% (sensitivity 72.6%, specificity 89.0%) |

Model: EfficientNetB3 (ImageNet weights) fine-tuned on 2.5D input (three neighbouring slices), trained on OASIS-1 and OASIS-2.

---

## What is in this repository

| Folder | Contents |
|---|---|
| `app/` | The Flask web app (code, templates, styles, tests) |
| `app_test_samples/` | Demo MRI slices: 8 people, one folder each, 5 slices per person, with expected results |
| `notebooks/` | Training notebooks run on Kaggle (01 to 07; 05 is the final recipe, 07 trains the final model) |
| `results/` | Test predictions and training histories for every fold and model we tried |
| `scripts/` | Scripts that build the notebooks, the data folds, the project log and the study guide |
| `data/` | Fold assignments (which person is in which fold) |
| `Project_Log.docx` | Day-by-day log of everything we did |
| `Project_Study_Guide.docx` | Explanation of the whole project for review preparation |

Not in the repository (too big for GitHub or private): the trained model (see the Releases page), the
dataset zip files (only needed to retrain), each person's `.venv`, `.env` and local database.

---

## Run the app on Windows (about 10 minutes the first time)

You need **Python 3.12, 3.13 or 3.14** (64-bit) and **Git**. On Windows the `python` command often does
not work; the commands below use the `py` launcher and the app's own Python inside `.venv`, which always work.

### 1. Get the code
Open **Command Prompt** and run:
```
cd /d D:\
git clone https://github.com/yatinreddyG/neuroscan-ad.git
cd neuroscan-ad\app
```

### 2. Get the trained model
Open https://github.com/yatinreddyG/neuroscan-ad/releases, download **`model.keras`** (about 125 MB) and put it here:
```
app\model\model.keras
```
Without it the app opens, but scan analysis is switched off.

### 3. Install the packages (first time only, takes a few minutes)
```
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
If you have several Python versions, pick one explicitly, e.g. `py -3.13 -m venv .venv`.

### 4. Create the settings file
```
copy .env.example .env
.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
notepad .env
```
In Notepad:
- set `SECRET_KEY=` to the long random text printed by the second command;
- set `GEOAPIFY_API_KEY=` to the team's key (ask on the group) or your own free key from
  https://myprojects.geoapify.com/ . Only the hospital map needs it.

Save and close. Never upload `.env` to GitHub.

### 5. Admin login
The team's admin accounts come with the repository (`app/team_admins.json`). When the app starts for the
first time, they are created automatically, so just log in with the email and password shared on the team
group. Patients, other users and scans you add stay on your own laptop.

To make an extra admin only on your laptop: `.venv\Scripts\python.exe -m flask --app run create-admin`

### 6. Start the app (every time)
```
cd /d D:\neuroscan-ad\app
.venv\Scripts\python.exe run.py
```
Open **http://127.0.0.1:5000** in the browser. Keep the Command Prompt window open while using the app;
press **Ctrl+C** in it to stop. After pulling new changes, press **Ctrl+F5** in the browser.

### 7. Run the tests (optional)
```
.venv\Scripts\python.exe -m pytest -q
```
All 13 tests should pass. They use synthetic images and a stand-in model, so they work without the real model.

### Getting the latest changes later
```
cd /d D:\neuroscan-ad
git pull
cd app
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

---

## Managing the team admins (project owner)

Run these in the `app` folder. Passwords are typed hidden and saved only as one-way scrypt hashes, so
`team_admins.json` can go to GitHub safely. Share each password privately, never in the repository.
```
.venv\Scripts\python.exe -m flask --app run add-team-admin          (add or change an admin; asks email, name, password)
.venv\Scripts\python.exe -m flask --app run list-team-admins        (show who is in the file)
.venv\Scripts\python.exe -m flask --app run remove-team-admin       (take someone out of the file)
```
Then commit and push `app/team_admins.json`. Teammates get the new admins after `git pull` and restarting the app.
Admins already created on a laptop are not changed by later edits; to block one, disable it on the User accounts page.

## Using the demo slices

Open a folder in `app_test_samples`, select **all 5 files** in it and upload them together, either on
**Try a scan** (no login, nothing saved) or on **New scan** (saved to the patient's record).
Never mix files from two folders. `app_test_samples\READ ME - expected results.txt` lists the expected
result for each person. These people were in the final model's training data, so the demo shows that the
app works; the accuracy for new people is the cross-validation result above.

## Features

- **Try a scan** without an account; nothing is stored
- Patient and admin accounts, patient records with an ID, scan history, a progress timeline and a warning when the stage gets worse
- One or many slices per scan, averaged; slices are auto-rotated if the nose points up or down
- Confidence for all four stages on the CDR scale, chance of any dementia, Grad-CAM heat map with a fade slider
- **Slice by slice** view: each slice's own vote and heat map
- **What this result means**: plain-language meaning and suggested next steps
- Low-confidence results flagged for specialist review; admin review queue with confirm or correct
- PDF report for every scan, side-by-side comparison of two scans, CSV export
- Hospital and neurology centre finder with place suggestions, anywhere in the world (Geoapify + OpenStreetMap)
- Rejects photos, screenshots and colour images that are not MRI slices
- Light and dark mode, works on phones, works offline except for the map

## Retraining (not needed to run the app)

The notebooks in `notebooks/` run on Kaggle with a T4 GPU. They need the dataset packages
(`oasis1_package.zip`, `oasis2_part1_slices.zip`, `oasis2_part2_slices.zip`), which are too large for GitHub
and are shared on the team's Google Drive. `notebooks/07_final_model_all_data.ipynb` produces `model.keras`.

## Data and credits

MRI data: **OASIS** (Open Access Series of Imaging Studies), Washington University in St. Louis.
- OASIS-1: Cross-Sectional. Marcus et al., 2007. https://doi.org/10.1162/jocn.2007.19.9.1498
- OASIS-2: Longitudinal. Marcus et al., 2010. https://doi.org/10.1162/jocn.2009.21407

The demo and home page images are 2D brain slices from these studies. They cannot identify anyone.

Fonts: Atkinson Hyperlegible Next (Braille Institute) and Bricolage Grotesque, both under the SIL Open Font License.
Map data © OpenStreetMap contributors; place search powered by Geoapify.

NeuroScan AD is an academic decision-support project, not a medical diagnosis.
