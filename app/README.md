# NeuroScan AD: web app

Setup and run instructions are in the **main README in the repository root** (one folder up).

Quick start, once set up:
```
.venv\Scripts\python.exe run.py
```
then open http://127.0.0.1:5000.

## Developer notes

- **Structure:** `run.py` starts the app; `alz_app/` holds the code (`main.py` pages and API, `auth.py` login,
  `ml.py` preprocessing, prediction, auto-rotate and Grad-CAM, `hospitals.py` Geoapify search, `reports.py` PDF,
  `guidance.py` plain-language stage text, `models.py` database tables), `templates/`, and `static/`
  (`css/app.css` holds the whole design; `vendor/` holds Bootstrap, icons, Chart.js, Leaflet and fonts, so the app works offline).
- **Model files:** `model/model.keras` (download from the GitHub Release), `model/model_info.json`
  (cross-validation results shown on the About the model page), `model/final_info.json` (how the final model was trained).
- **Stand-in model for tests:** `tools/make_standin_model.py` builds a model with the same architecture and random
  weights. The tests build it automatically if no trained model is installed. It predicts about 25% for every
  class, so never use it for a demo.
- **Local data:** `instance/` holds the SQLite database and uploaded scans. It is not uploaded to GitHub.
- **Team admins:** `team_admins.json` (emails, names, scrypt password hashes) is shared through GitHub; `alz_app/team.py` creates missing ones at startup. Manage with `flask --app run add-team-admin`, `list-team-admins`, `remove-team-admin`.
- **Settings:** `.env` (copied from `.env.example`) holds `SECRET_KEY` and `GEOAPIFY_API_KEY`. Never upload it.
- **Tests:** `.venv\Scripts\python.exe -m pytest -q` (13 tests, synthetic images only).
- Map tiles come from OpenStreetMap; place search is powered by Geoapify (attribution is shown under the map).
