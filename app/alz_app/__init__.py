"""Alzheimer's MRI classification web app (Flask application factory)."""
import json
import os

# Hide TensorFlow's start-up chatter (info and warning lines) in the terminal; errors still show.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import click
from dotenv import load_dotenv
from flask import Flask, render_template
from flask_login import LoginManager
from flask_wtf.csrf import CSRFProtect

from .models import CLASSES, SHORT, User, db

login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message_category = "warning"
csrf = CSRFProtect()


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def start_warmup(app):
    """Load the model in the background so the first scan is fast. Called only when the web server starts
    (run.py), never for command-line tasks such as add-team-admin, where it would interrupt the prompts."""
    if not app.config.get("TESTING") and os.environ.get("MODEL_WARMUP", "1") == "1":
        import threading
        threading.Thread(target=app.extensions["predictor"].warmup, daemon=True).start()


def create_app(config_object=None):
    load_dotenv()                                   # reads app/.env if present
    from .config import Config
    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(config_object or Config)
    for d in (app.config["INSTANCE_DIR"], app.config["UPLOAD_DIR"]):
        os.makedirs(d, exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    from .ml import Predictor
    app.extensions["predictor"] = Predictor(app.config["MODEL_PATH"], app.config["MODEL_INFO_PATH"])

    from .auth import bp as auth_bp
    from .main import bp as main_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)

    # globals (not a context processor) so imported macros can use them too
    from .guidance import GUIDE, NOT_A_DIAGNOSIS
    app.jinja_env.globals.update(GUIDE=GUIDE, NOT_A_DIAGNOSIS=NOT_A_DIAGNOSIS)
    app.jinja_env.globals.update(CLASSES=CLASSES, SHORT=SHORT, APP_NAME="NeuroScan AD",
                                 STAGE_COLOURS=["#3A74A8", "#C98F14", "#B53A6B", "#5A1E55"])

    @app.context_processor
    def nav_counts():
        from flask_login import current_user
        from .models import Scan
        n = 0
        if current_user.is_authenticated and current_user.is_admin:
            n = Scan.query.filter_by(review_status="pending", needs_review=True).count()
        return {"nav_pending_reviews": n}

    @app.template_filter("pct")
    def pct(v, digits=1):
        return f"{100 * float(v):.{digits}f}%"

    @app.errorhandler(403)
    def forbidden(e):
        return render_template("errors/error.html", code=403, message="You do not have access to this page."), 403

    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/error.html", code=404, message="Page not found."), 404

    @app.errorhandler(413)
    def too_large(e):
        return render_template("errors/error.html", code=413,
                               message="Upload too large (limit 40 MB per scan)."), 413

    @app.errorhandler(500)
    def server_error(e):
        return render_template("errors/error.html", code=500, message="Something went wrong on the server."), 500

    with app.app_context():
        db.create_all()
        from .team import seed_team_admins, register_commands
        seed_team_admins(app)
    register_commands(app)

    @app.cli.command("create-admin")
    @click.option("--email", prompt=True)
    @click.option("--name", prompt=True, default="Administrator")
    @click.password_option()
    def create_admin(email, name, password):
        """Create (or reset) an admin account."""
        email = email.strip().lower()
        u = User.query.filter_by(email=email).first() or User(email=email)
        u.name, u.role, u.is_active_account = name, "admin", True
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        click.echo(f"Admin ready: {email}")

    return app
