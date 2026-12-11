"""Login, patient self-registration, logout. Admin accounts are created with `flask create-admin`."""
import re
from functools import wraps
from urllib.parse import urlparse

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from .models import Patient, User, db

bp = Blueprint("auth", __name__)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*a, **kw):
        if not current_user.is_admin:
            abort(403)
        return view(*a, **kw)
    return wrapped


def _safe_next(target):
    if not target:
        return None
    p = urlparse(target)
    return target if not p.netloc and not p.scheme and target.startswith("/") else None


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(request.form.get("password", "")):
            if not user.is_active:
                flash("This account has been disabled. Contact the administrator.", "danger")
            else:
                login_user(user, remember=bool(request.form.get("remember")))
                return redirect(_safe_next(request.args.get("next")) or url_for("main.dashboard"))
        else:
            flash("Incorrect email or password.", "danger")
    return render_template("auth/login.html")


@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    form = request.form
    if request.method == "POST":
        errors = []
        name = form.get("full_name", "").strip()
        email = form.get("email", "").strip().lower()
        pw, pw2 = form.get("password", ""), form.get("confirm", "")
        age = form.get("age", "").strip()
        if len(name) < 2:
            errors.append("Enter your full name.")
        if not EMAIL_RE.match(email):
            errors.append("Enter a valid email address.")
        elif User.query.filter_by(email=email).first():
            errors.append("An account with this email already exists.")
        if len(pw) < 8:
            errors.append("Password must be at least 8 characters.")
        if pw != pw2:
            errors.append("Passwords do not match.")
        if age and (not age.isdigit() or not 1 <= int(age) <= 120):
            errors.append("Age must be a number between 1 and 120.")
        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("auth/register.html", form=form)
        user = User(email=email, name=name, role="patient")
        user.set_password(pw)
        db.session.add(user)
        db.session.flush()
        patient = Patient(patient_code=Patient.next_code(), user_id=user.id, full_name=name,
                          age=int(age) if age else None, sex=form.get("sex") or None,
                          phone=form.get("phone", "").strip() or None)
        db.session.add(patient)
        db.session.commit()
        login_user(user)
        flash(f"Welcome, {name}. Your patient ID is {patient.patient_code}.", "success")
        return redirect(url_for("main.dashboard"))
    return render_template("auth/register.html", form=form)


@bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("main.index"))
