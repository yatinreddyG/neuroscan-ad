"""App settings. Secrets come from the environment or a local .env file (never commit .env)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # .../app


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me")
    INSTANCE_DIR = Path(os.environ.get("INSTANCE_DIR", BASE_DIR / "instance"))
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{(INSTANCE_DIR / 'app.db').as_posix()}")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_DIR = INSTANCE_DIR / "uploads"
    MAX_CONTENT_LENGTH = 40 * 1024 * 1024                    # up to ~40 MB per request (several slices)
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
    MAX_SLICES_PER_SCAN = 40

    # Model
    MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "model" / "model.keras"))
    MODEL_INFO_PATH = BASE_DIR / "model" / "model_info.json"
    TEAM_ADMINS_FILE = BASE_DIR / "team_admins.json"          # team admin logins shared through GitHub
    REVIEW_CONFIDENCE = float(os.environ.get("REVIEW_CONFIDENCE", 0.60))   # below this -> "needs review"

    # Hospital finder (Geoapify free plan; key goes in .env as GEOAPIFY_API_KEY)
    GEOAPIFY_API_KEY = os.environ.get("GEOAPIFY_API_KEY", "")
    HOSPITAL_RADIUS_M = int(os.environ.get("HOSPITAL_RADIUS_M", 10000))

    WTF_CSRF_TIME_LIMIT = None


class TestConfig(Config):
    TEAM_ADMINS_FILE = None                                     # tests start with no team admins
    TESTING = True
    WTF_CSRF_ENABLED = False
