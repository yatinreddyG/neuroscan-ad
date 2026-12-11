"""Database tables: users (patient / admin), patient records, scans."""
import json
from datetime import datetime, timezone

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()

CLASSES = ["Non Demented", "Very Mild Dementia", "Mild Dementia", "Moderate Dementia"]
SHORT = ["Non-Demented", "Very Mild", "Mild", "Moderate"]


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    name = db.Column(db.String(120), nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), nullable=False, default="patient")      # "patient" | "admin"
    is_active_account = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=now)
    patient = db.relationship("Patient", back_populates="user", uselist=False)

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)

    @property
    def is_admin(self):
        return self.role == "admin"

    @property
    def is_active(self):
        return bool(self.is_active_account)


class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_code = db.Column(db.String(20), unique=True, nullable=False, index=True)   # e.g. ALZ-000012
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), unique=True, nullable=True)
    full_name = db.Column(db.String(120), nullable=False)
    age = db.Column(db.Integer)
    sex = db.Column(db.String(10))
    phone = db.Column(db.String(30))
    address = db.Column(db.String(255))
    medical_notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=now)
    user = db.relationship("User", back_populates="patient")
    scans = db.relationship("Scan", back_populates="patient", order_by="Scan.created_at",
                            cascade="all, delete-orphan")

    @staticmethod
    def next_code():
        last = db.session.query(db.func.max(Patient.id)).scalar() or 0
        return f"ALZ-{last + 1:06d}"


class Scan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"), nullable=False, index=True)
    uploaded_by_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    created_at = db.Column(db.DateTime, default=now, index=True)
    n_slices = db.Column(db.Integer, default=1)
    mode = db.Column(db.String(20))                       # "single" | "multi-slice (2.5D)"
    pred_index = db.Column(db.Integer, nullable=False)
    probs_json = db.Column(db.Text, nullable=False)       # [p0, p1, p2, p3]
    confidence = db.Column(db.Float, nullable=False)
    needs_review = db.Column(db.Boolean, default=False)
    image_path = db.Column(db.String(255))                # relative to UPLOAD_DIR: representative slice
    overlay_path = db.Column(db.String(255))              # Grad-CAM overlay
    model_version = db.Column(db.String(80))
    # Admin review
    review_status = db.Column(db.String(12), default="pending")   # pending | confirmed | corrected
    corrected_index = db.Column(db.Integer)
    admin_note = db.Column(db.Text)
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    reviewed_at = db.Column(db.DateTime)

    patient = db.relationship("Patient", back_populates="scans")
    uploaded_by = db.relationship("User", foreign_keys=[uploaded_by_id])
    reviewed_by = db.relationship("User", foreign_keys=[reviewed_by_id])

    @property
    def probs(self):
        return json.loads(self.probs_json)

    @property
    def final_index(self):
        """Stage after admin review (corrected label wins)."""
        return self.corrected_index if self.review_status == "corrected" else self.pred_index

    @property
    def stage(self):
        return CLASSES[self.final_index]

    @property
    def stage_short(self):
        return SHORT[self.final_index]

    @property
    def dementia_probability(self):
        p = self.probs
        return float(sum(p[1:]))
