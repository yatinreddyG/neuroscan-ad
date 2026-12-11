"""Pages and API: dashboards, patient records, scans, review, reports, comparison, hospitals, info pages."""
import base64
import csv
import io
import json
from datetime import datetime
from pathlib import Path

from flask import (Blueprint, Response, abort, current_app, flash, jsonify, redirect, render_template,
                   request, send_file, url_for)
from flask_login import current_user, login_required
from sqlalchemy import func, or_

from . import hospitals as hosp
from .auth import admin_required
from .ml import analyse
from .models import CLASSES, Patient, Scan, User, db, now
from .reports import scan_report_pdf

bp = Blueprint("main", __name__)


# ------------------------------------------------------------------ helpers
def predictor():
    return current_app.extensions["predictor"]


def model_info():
    p = Path(current_app.config["MODEL_INFO_PATH"])
    return json.loads(p.read_text()) if p.exists() else {}


def get_patient_or_403(pid):
    p = db.session.get(Patient, pid) or abort(404)
    if not current_user.is_admin and (p.user_id != current_user.id):
        abort(403)
    return p


def get_scan_or_403(sid):
    s = db.session.get(Scan, sid) or abort(404)
    get_patient_or_403(s.patient_id)
    return s


def allowed(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in current_app.config["ALLOWED_EXTENSIONS"]


def progression(patient):
    """Timeline data and a warning if the latest scan is at a worse stage than the one before."""
    scans = patient.scans
    data = {"labels": [s.created_at.strftime("%d %b %Y %H:%M") for s in scans],
            "stage": [s.final_index for s in scans],
            "dementia": [round(100 * s.dementia_probability, 1) for s in scans],
            "ids": [s.id for s in scans]}
    alert = None
    if len(scans) >= 2 and scans[-1].final_index > scans[-2].final_index:
        alert = (f"Stage worsened from {CLASSES[scans[-2].final_index]} to {CLASSES[scans[-1].final_index]} "
                 f"between {scans[-2].created_at:%d %b %Y} and {scans[-1].created_at:%d %b %Y}. "
                 "Clinical follow-up is recommended.")
    return data, alert


def patient_for_current_user():
    if current_user.is_admin:
        return None
    return current_user.patient


# ------------------------------------------------------------------ public pages
@bp.route("/")
def index():
    return render_template("index.html", model_ready=predictor().available, info=model_info())


@bp.route("/about")
def about():
    return render_template("about.html", info=model_info())


@bp.route("/contact")
def contact():
    return render_template("contact.html")


@bp.route("/model-info")
def model_info_page():
    return render_template("model_info.html", info=model_info())


@bp.route("/health")
def health():
    return jsonify(status="ok", model_file_present=predictor().available)


# ------------------------------------------------------------------ dashboards
@bp.route("/dashboard")
@login_required
def dashboard():
    if current_user.is_admin:
        return admin_dashboard()
    patient = current_user.patient
    if patient is None:
        abort(403)
    data, alert = progression(patient)
    return render_template("dashboard_patient.html", patient=patient, scans=list(reversed(patient.scans)),
                           timeline=data, alert=alert)


def admin_dashboard():
    stage_counts = [0, 0, 0, 0]
    # stage of each patient's latest scan
    latest_ids = db.session.query(func.max(Scan.id)).group_by(Scan.patient_id).all()
    for (sid,) in latest_ids:
        stage_counts[db.session.get(Scan, sid).final_index] += 1
    stats = {"patients": Patient.query.count(), "scans": Scan.query.count(),
             "users": User.query.filter_by(role="patient").count(),
             "review": Scan.query.filter_by(needs_review=True, review_status="pending").count()}
    recent = Scan.query.order_by(Scan.created_at.desc()).limit(10).all()
    per_day = db.session.query(func.date(Scan.created_at), func.count(Scan.id)) \
        .group_by(func.date(Scan.created_at)).order_by(func.date(Scan.created_at)).all()[-30:]
    return render_template("admin/dashboard.html", stats=stats, stage_counts=stage_counts, recent=recent,
                           per_day={"labels": [str(d) for d, _ in per_day], "counts": [c for _, c in per_day]},
                           model_ready=predictor().available)


# ------------------------------------------------------------------ patients
@bp.route("/patients")
@admin_required
def patients():
    q = request.args.get("q", "").strip()
    query = Patient.query
    if q:
        like = f"%{q}%"
        query = query.filter(or_(Patient.full_name.ilike(like), Patient.patient_code.ilike(like),
                                 Patient.phone.ilike(like)))
    rows = query.order_by(Patient.created_at.desc()).all()
    return render_template("patients/list.html", patients=rows, q=q)


def _fill_patient(p, form):
    errors = []
    name = form.get("full_name", "").strip()
    age = form.get("age", "").strip()
    if len(name) < 2:
        errors.append("Enter the patient's full name.")
    if age and (not age.isdigit() or not 1 <= int(age) <= 120):
        errors.append("Age must be a number between 1 and 120.")
    if errors:
        return errors
    p.full_name = name
    p.age = int(age) if age else None
    p.sex = form.get("sex") or None
    p.phone = form.get("phone", "").strip() or None
    p.address = form.get("address", "").strip() or None
    if current_user.is_admin:
        p.medical_notes = form.get("medical_notes", "").strip() or None
    return []


@bp.route("/patients/new", methods=["GET", "POST"])
@admin_required
def patient_new():
    if request.method == "POST":
        p = Patient(patient_code=Patient.next_code())
        errors = _fill_patient(p, request.form)
        if not errors:
            db.session.add(p)
            db.session.commit()
            flash(f"Patient {p.patient_code} created.", "success")
            return redirect(url_for("main.patient_detail", pid=p.id))
        for e in errors:
            flash(e, "danger")
    return render_template("patients/form.html", patient=None, form=request.form)


@bp.route("/patients/<int:pid>")
@login_required
def patient_detail(pid):
    p = get_patient_or_403(pid)
    data, alert = progression(p)
    return render_template("patients/detail.html", patient=p, scans=list(reversed(p.scans)),
                           timeline=data, alert=alert)


@bp.route("/patients/<int:pid>/edit", methods=["GET", "POST"])
@login_required
def patient_edit(pid):
    p = get_patient_or_403(pid)
    if request.method == "POST":
        errors = _fill_patient(p, request.form)
        if not errors:
            if p.user and p.user.name != p.full_name:
                p.user.name = p.full_name
            db.session.commit()
            flash("Details saved.", "success")
            return redirect(url_for("main.patient_detail", pid=p.id))
        for e in errors:
            flash(e, "danger")
    return render_template("patients/form.html", patient=p, form=request.form)


@bp.route("/profile")
@login_required
def profile():
    if current_user.is_admin or not current_user.patient:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("main.patient_edit", pid=current_user.patient.id))


@bp.route("/patients/<int:pid>/compare")
@login_required
def compare(pid):
    p = get_patient_or_403(pid)
    if len(p.scans) < 2:
        flash("At least two scans are needed for a comparison.", "warning")
        return redirect(url_for("main.patient_detail", pid=pid))
    ids = {s.id for s in p.scans}
    a = request.args.get("a", type=int) or p.scans[-2].id
    b = request.args.get("b", type=int) or p.scans[-1].id
    if a not in ids or b not in ids:
        abort(404)
    sa, sb = db.session.get(Scan, a), db.session.get(Scan, b)
    if sa.created_at > sb.created_at:
        sa, sb = sb, sa
    return render_template("patients/compare.html", patient=p, a=sa, b=sb, scans=list(reversed(p.scans)))


# ------------------------------------------------------------------ scans
@bp.route("/scans/new", methods=["GET", "POST"])
@login_required
def scan_new():
    if current_user.is_admin:
        patient_id = request.values.get("patient_id", type=int)
        patient = db.session.get(Patient, patient_id) if patient_id else None
        all_patients = Patient.query.order_by(Patient.full_name).all()
    else:
        patient, all_patients = current_user.patient, None
        if patient is None:
            abort(403)

    if request.method == "POST":
        if patient is None:
            flash("Choose a patient first.", "danger")
            return redirect(request.url)
        if not predictor().available:
            flash("The model file is not installed yet (model/model.keras). Ask the administrator.", "danger")
            return redirect(request.url)
        files, problem = uploaded_slices()
        if problem:
            flash(problem, "danger")
            return redirect(request.url)
        try:
            result = analyse(predictor(), [(f.filename, f.read()) for f in files],
                             current_app.config["REVIEW_CONFIDENCE"])
        except ValueError as e:
            flash(f"Upload rejected. {e}", "danger")
            return redirect(request.url)

        scan = Scan(patient_id=patient.id, uploaded_by_id=current_user.id, n_slices=result["n_slices"],
                    mode=result["mode"], pred_index=result["pred_index"],
                    probs_json=json.dumps(result["probs"]), confidence=result["confidence"],
                    needs_review=result["needs_review"], model_version=predictor().version)
        db.session.add(scan)
        db.session.flush()
        folder = Path(current_app.config["UPLOAD_DIR"]) / "scans" / str(scan.id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "slice.png").write_bytes(result["representative_png"])
        (folder / "gradcam.png").write_bytes(result["overlay_png"])
        for i, sl in enumerate(result["slices"]):                 # slice-by-slice viewer
            (folder / f"s{i:02d}_slice.png").write_bytes(sl["slice_png"])
            (folder / f"s{i:02d}_cam.png").write_bytes(sl["cam_png"])
        (folder / "slices.json").write_text(json.dumps(
            [{k: sl[k] for k in ("name", "number", "probs", "pred", "is_default")} for sl in result["slices"]]))
        scan.image_path = f"scans/{scan.id}/slice.png"
        scan.overlay_path = f"scans/{scan.id}/gradcam.png"
        db.session.commit()
        if result["rotated"]:
            flash("The slices were turned 90° to the standard view before analysis.", "info")
        return redirect(url_for("main.scan_detail", sid=scan.id, new=1))

    return render_template("scans/new.html", patient=patient, all_patients=all_patients,
                           model_ready=predictor().available)


def uploaded_slices():
    """The image files of an upload form, or an error message."""
    files = [f for f in request.files.getlist("slices") if f and f.filename]
    if not files:
        return None, "Choose at least one MRI slice image."
    if len(files) > current_app.config["MAX_SLICES_PER_SCAN"]:
        return None, f"At most {current_app.config['MAX_SLICES_PER_SCAN']} slices per scan."
    bad = [f.filename for f in files if not allowed(f.filename)]
    if bad:
        return None, "Only PNG or JPG images are accepted: " + ", ".join(bad)
    return files, None


@bp.route("/try", methods=["GET", "POST"])
def try_scan():
    """Quick scan without an account: the full result is shown once and nothing is saved
    (no database row, no files on disk). Accounts add history, reports and specialist review."""
    result = None
    if request.method == "POST":
        if not predictor().available:
            flash("The model file is not installed yet (model/model.keras). Ask the administrator.", "danger")
            return redirect(request.url)
        files, problem = uploaded_slices()
        if problem:
            flash(problem, "danger")
            return redirect(request.url)
        try:
            r = analyse(predictor(), [(f.filename, f.read()) for f in files], current_app.config["REVIEW_CONFIDENCE"])
        except ValueError as e:
            flash(f"Upload rejected. {e}", "danger")
            return redirect(request.url)
        as_url = lambda png: "data:image/png;base64," + base64.b64encode(png).decode()
        result = {**{k: r[k] for k in ("probs", "pred_index", "confidence", "needs_review", "n_slices", "mode", "rotated")},
                  "dementia_probability": 1.0 - r["probs"][0],
                  "slice_url": as_url(r["representative_png"]), "gradcam_url": as_url(r["overlay_png"]),
                  "slices": [{"number": sl["number"], "probs": sl["probs"], "pred": sl["pred"], "is_default": sl["is_default"],
                              "slice_url": as_url(sl["slice_png"]), "cam_url": as_url(sl["cam_png"])} for sl in r["slices"]]}
    return render_template("scans/try.html", result=result, model_ready=predictor().available,
                           model_version=predictor().version)


@bp.route("/scans/<int:sid>")
@login_required
def scan_detail(sid):
    s = get_scan_or_403(sid)
    previous = [x for x in s.patient.scans if x.created_at < s.created_at]
    prev = previous[-1] if previous else None
    worsened = prev is not None and s.final_index > prev.final_index
    return render_template("scans/detail.html", scan=s, prev=prev, worsened=worsened,
                           is_new=request.args.get("new") == "1", slices=saved_slices(s))


@bp.route("/media/<int:sid>/<kind>")
@login_required
def media(sid, kind):
    s = get_scan_or_403(sid)
    rel = {"slice": s.image_path, "gradcam": s.overlay_path}.get(kind) or abort(404)
    path = Path(current_app.config["UPLOAD_DIR"]) / rel
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)


@bp.route("/media/<int:sid>/slice/<int:i>/<kind>")
@login_required
def slice_media(sid, i, kind):
    get_scan_or_403(sid)
    if kind not in ("slice", "cam") or not 0 <= i < 100:
        abort(404)
    path = Path(current_app.config["UPLOAD_DIR"]) / "scans" / str(sid) / f"s{i:02d}_{kind}.png"
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)


def saved_slices(scan):
    """Slice-by-slice data of a saved scan (empty for scans made before this feature)."""
    meta = Path(current_app.config["UPLOAD_DIR"]) / "scans" / str(scan.id) / "slices.json"
    if not meta.exists():
        return []
    items = json.loads(meta.read_text())
    for i, it in enumerate(items):
        it["slice_url"] = url_for("main.slice_media", sid=scan.id, i=i, kind="slice")
        it["cam_url"] = url_for("main.slice_media", sid=scan.id, i=i, kind="cam")
    return items


@bp.route("/scans/<int:sid>/report.pdf")
@login_required
def scan_report(sid):
    s = get_scan_or_403(sid)
    up = Path(current_app.config["UPLOAD_DIR"])
    img = (up / s.image_path).read_bytes() if s.image_path and (up / s.image_path).exists() else None
    ov = (up / s.overlay_path).read_bytes() if s.overlay_path and (up / s.overlay_path).exists() else None
    pdf = scan_report_pdf(s, img, ov, s.model_version or "unknown", "NeuroScan AD", slices=saved_slices(s))
    name = f"{s.patient.patient_code}_scan{s.id}_{s.created_at:%Y%m%d}.pdf"
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True, download_name=name)


@bp.route("/scans/<int:sid>/review", methods=["POST"])
@admin_required
def scan_review(sid):
    s = db.session.get(Scan, sid) or abort(404)
    action = request.form.get("action")
    if action == "confirm":
        s.review_status, s.corrected_index = "confirmed", None
    elif action == "correct":
        idx = request.form.get("corrected_index", type=int)
        if idx is None or not 0 <= idx < len(CLASSES):
            flash("Choose the correct stage.", "danger")
            return redirect(url_for("main.scan_detail", sid=sid))
        s.review_status, s.corrected_index = ("confirmed", None) if idx == s.pred_index else ("corrected", idx)
    elif action != "note":
        abort(400)
    s.admin_note = request.form.get("admin_note", "").strip() or s.admin_note
    s.reviewed_by_id, s.reviewed_at = current_user.id, now()
    db.session.commit()
    flash("Review saved.", "success")
    return redirect(url_for("main.scan_detail", sid=sid))


@bp.route("/scans/<int:sid>/delete", methods=["POST"])
@admin_required
def scan_delete(sid):
    s = db.session.get(Scan, sid) or abort(404)
    pid = s.patient_id
    folder = Path(current_app.config["UPLOAD_DIR"]) / "scans" / str(s.id)
    for f in folder.glob("*"):
        f.unlink()
    if folder.exists():
        folder.rmdir()
    db.session.delete(s)
    db.session.commit()
    flash("Scan deleted.", "info")
    return redirect(url_for("main.patient_detail", pid=pid))


@bp.route("/review-queue")
@admin_required
def review_queue():
    rows = Scan.query.filter_by(review_status="pending").order_by(Scan.needs_review.desc(),
                                                                  Scan.created_at.desc()).all()
    return render_template("admin/review_queue.html", scans=rows)


# ------------------------------------------------------------------ admin: users & export
@bp.route("/admin/users")
@admin_required
def admin_users():
    q = request.args.get("q", "").strip()
    query = User.query
    if q:
        like = f"%{q}%"
        query = query.filter(or_(User.name.ilike(like), User.email.ilike(like)))
    return render_template("admin/users.html", users=query.order_by(User.created_at.desc()).all(), q=q)


@bp.route("/admin/users/<int:uid>/toggle", methods=["POST"])
@admin_required
def admin_user_toggle(uid):
    u = db.session.get(User, uid) or abort(404)
    if u.id == current_user.id:
        flash("You cannot disable your own account.", "warning")
    else:
        u.is_active_account = not u.is_active_account
        db.session.commit()
        flash(f"{u.email} {'enabled' if u.is_active_account else 'disabled'}.", "success")
    return redirect(url_for("main.admin_users"))


@bp.route("/admin/export.csv")
@admin_required
def export_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["scan_id", "date_utc", "patient_code", "patient_name", "age", "sex", "n_slices",
                "predicted_stage", "confidence", "p_non", "p_very_mild", "p_mild", "p_moderate",
                "needs_review", "review_status", "final_stage", "admin_note", "model_version"])
    for s in Scan.query.order_by(Scan.created_at).all():
        p = s.patient
        w.writerow([s.id, s.created_at.strftime("%Y-%m-%d %H:%M"), p.patient_code, p.full_name, p.age or "",
                    p.sex or "", s.n_slices, CLASSES[s.pred_index], f"{s.confidence:.4f}",
                    *[f"{v:.4f}" for v in s.probs], int(s.needs_review), s.review_status, s.stage,
                    s.admin_note or "", s.model_version or ""])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=scans_{datetime.now():%Y%m%d}.csv"})


# ------------------------------------------------------------------ hospital finder
@bp.route("/hospitals")
def hospitals_page():
    return render_template("hospitals.html", configured=bool(current_app.config["GEOAPIFY_API_KEY"]),
                           q=request.args.get("q", ""))


def map_centre():
    """The map's current centre sent by the browser (blat/blon), used to rank nearby places first."""
    blat, blon = request.args.get("blat", type=float), request.args.get("blon", type=float)
    if blat is None or blon is None or not (-90 <= blat <= 90 and -180 <= blon <= 180):
        return None
    return (blat, blon)


@bp.route("/api/hospitals")
def api_hospitals():
    try:
        lat = request.args.get("lat", type=float)
        lon = request.args.get("lon", type=float)
        radius = min(max(request.args.get("radius", current_app.config["HOSPITAL_RADIUS_M"], type=int), 1000), 50000)
        data = hosp.find_hospitals(current_app.config["GEOAPIFY_API_KEY"], text=request.args.get("q"),
                                   lat=lat, lon=lon, radius_m=radius, label=request.args.get("label"),
                                   near=map_centre())
        return jsonify(ok=True, **data)
    except hosp.HospitalFinderError as e:
        return jsonify(ok=False, error=str(e)), 400
    except Exception as e:                                   # network errors etc.
        current_app.logger.warning("hospital search failed: %s", e)
        return jsonify(ok=False, error="The map service could not be reached. Try again in a minute."), 502


@bp.route("/api/places/suggest")
def api_place_suggest():
    q = request.args.get("q", "").strip()
    if len(q) < 3:
        return jsonify(ok=True, items=[])
    try:
        return jsonify(ok=True, items=hosp.suggest(q[:80], current_app.config["GEOAPIFY_API_KEY"], near=map_centre()))
    except hosp.HospitalFinderError as e:
        return jsonify(ok=False, error=str(e), items=[]), 400
    except Exception as e:
        current_app.logger.warning("place suggest failed: %s", e)
        return jsonify(ok=False, error="Suggestions are unavailable right now.", items=[]), 502


# ------------------------------------------------------------------ JSON prediction API (logged-in users)
@bp.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    if not predictor().available:
        return jsonify(ok=False, error="Model not installed"), 503
    files = [f for f in request.files.getlist("slices") if f and f.filename and allowed(f.filename)]
    if not files:
        return jsonify(ok=False, error="Send one or more PNG/JPG files in the 'slices' field."), 400
    try:
        r = analyse(predictor(), [(f.filename, f.read()) for f in files], current_app.config["REVIEW_CONFIDENCE"])
    except ValueError as e:
        return jsonify(ok=False, error=str(e)), 422
    return jsonify(ok=True, stage=CLASSES[r["pred_index"]], confidence=r["confidence"],
                   probabilities=dict(zip(CLASSES, r["probs"])), needs_review=r["needs_review"],
                   n_slices=r["n_slices"], mode=r["mode"], auto_rotated=r["rotated"])
