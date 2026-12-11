"""End-to-end tests. Run from the app folder:  python -m pytest -q
Uses model/model.keras (the real model, or the stand-in with the same architecture) and synthetic
'phantom' slices, so no patient data is needed."""
import io
import json

import cv2
import numpy as np
import pytest

from alz_app import create_app
from alz_app import hospitals as hosp
from alz_app.config import TestConfig
from alz_app.models import Scan, User, db


def phantom(k=0, w=496, h=248):
    """Brain-like greyscale ellipse on black, PNG bytes."""
    img = np.zeros((h, w), np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (int(w * 0.18), int(h * 0.40)), 0, 0, 360, 150, -1)
    cv2.ellipse(img, (w // 2, h // 2), (int(w * 0.05), int(h * 0.12) + k), 0, 0, 360, 40, -1)
    return cv2.imencode(".png", img)[1].tobytes()


def screenshot():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 500, 3), np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


STANDIN = TestConfig.MODEL_PATH.parent / "standin_random_weights.keras"


@pytest.fixture(scope="session", autouse=True)
def model_file():
    """Use the trained model if installed; otherwise build the random-weight stand-in once."""
    if not TestConfig.MODEL_PATH.exists() and not STANDIN.exists():
        import subprocess, sys
        tool = TestConfig.MODEL_PATH.parent.parent / "tools" / "make_standin_model.py"
        subprocess.run([sys.executable, str(tool), str(STANDIN)], check=True)


@pytest.fixture()
def app(tmp_path):
    class Cfg(TestConfig):
        INSTANCE_DIR = tmp_path
        UPLOAD_DIR = tmp_path / "uploads"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
        # the trained model if installed, otherwise the random-weight stand-in (same architecture)
        MODEL_PATH = TestConfig.MODEL_PATH if TestConfig.MODEL_PATH.exists() else STANDIN
    app = create_app(Cfg)
    yield app


@pytest.fixture()
def client(app):
    return app.test_client()


def register(c, email="p1@test.com", name="Patient One"):
    return c.post("/register", data={"full_name": name, "email": email, "password": "password123",
                                      "confirm": "password123", "age": "70", "sex": "Female"},
                  follow_redirects=True)


def login(c, email, pw="password123"):
    return c.post("/login", data={"email": email, "password": pw}, follow_redirects=True)


def make_admin(app, email="admin@test.com"):
    r = app.test_cli_runner().invoke(args=["create-admin", "--email", email, "--name", "Admin",
                                           "--password", "adminpass1"])
    assert "Admin ready" in r.output


def upload(c, files, patient_id=None):
    data = {"slices": [(io.BytesIO(b), n) for n, b in files]}
    if patient_id:
        data["patient_id"] = str(patient_id)
    return c.post("/scans/new", data=data, content_type="multipart/form-data", follow_redirects=True)


def test_public_pages(client):
    for url in ["/", "/about", "/contact", "/model-info", "/hospitals", "/login", "/register", "/health"]:
        assert client.get(url).status_code == 200, url
    assert client.get("/nope").status_code == 404
    assert client.get("/dashboard").status_code == 302          # login required


def test_register_login_logout(client):
    r = register(client)
    assert b"ALZ-000001" in r.data
    client.post("/logout", follow_redirects=True)
    assert b"Incorrect" in login(client, "p1@test.com", "wrong").data
    assert b"Hello, Patient One" in login(client, "p1@test.com").data
    assert b"already exists" in register(client.application.test_client()).data


def test_single_and_multi_slice_scan_report(client, app):
    register(client)
    r = upload(client, [("slice_130.png", phantom())])
    assert r.status_code == 200 and b"Scan result" in r.data and b"single slice" in r.data
    r = upload(client, [(f"slice_{n}.png", phantom(i)) for i, n in enumerate([126, 128, 130, 132, 134])])
    assert b"multi-slice (2.5D)" in r.data
    with app.app_context():
        scans = Scan.query.all()
        assert len(scans) == 2 and scans[1].n_slices == 5
        assert abs(sum(scans[0].probs) - 1) < 1e-4
        sid = scans[1].id
    assert client.get(f"/media/{sid}/gradcam").data[:4] == b"\x89PNG"
    pdf = client.get(f"/scans/{sid}/report.pdf")
    assert pdf.status_code == 200 and pdf.data[:4] == b"%PDF"
    assert client.get("/patients/1/compare").status_code == 200


def test_rejects_non_mri_and_wrong_type(client):
    register(client)
    assert b"Upload rejected" in upload(client, [("photo.png", screenshot())]).data
    assert b"Only PNG or JPG" in upload(client, [("notes.txt", b"hello")]).data


def test_patient_isolation(client, app):
    register(client)
    upload(client, [("s.png", phantom())])
    client.post("/logout")
    register(client, "p2@test.com", "Patient Two")
    assert client.get("/scans/1").status_code == 403
    assert client.get("/patients/1").status_code == 403
    assert client.get("/media/1/slice").status_code == 403
    assert client.get("/admin/users").status_code == 403
    assert client.get("/admin/export.csv").status_code == 403


def test_admin_flow_review_alert_export(client, app):
    make_admin(app)
    login(client, "admin@test.com", "adminpass1")
    r = client.post("/patients/new", data={"full_name": "Walk In", "age": "80", "sex": "Male"}, follow_redirects=True)
    assert b"ALZ-000001" in r.data
    upload(client, [("a.png", phantom())], patient_id=1)
    upload(client, [("b.png", phantom(3))], patient_id=1)
    with app.app_context():                                   # force a worsening for the alert
        s1, s2 = Scan.query.order_by(Scan.id).all()
        s1.probs_json, s1.pred_index = json.dumps([0.9, 0.05, 0.03, 0.02]), 0
        s2.probs_json, s2.pred_index = json.dumps([0.1, 0.2, 0.6, 0.1]), 2
        db.session.commit()
    assert b"Stage worsened" in client.get("/patients/1").data
    r = client.post("/scans/2/review", data={"action": "correct", "corrected_index": "1",
                                              "admin_note": "Reviewed by neurologist"}, follow_redirects=True)
    assert b"Corrected" in r.data and b"Reviewed by neurologist" in r.data
    with app.app_context():
        assert db.session.get(Scan, 2).stage == "Very Mild Dementia"
    assert b"Admin dashboard" in client.get("/dashboard").data
    assert client.get("/review-queue").status_code == 200
    assert b"Walk In" in client.get("/patients?q=walk").data
    csv = client.get("/admin/export.csv").data.decode()
    assert csv.count("\n") == 3 and "Very Mild Dementia" in csv
    # user management
    client.post("/logout")
    register(client, "p9@test.com", "Nine")
    client.post("/logout")
    login(client, "admin@test.com", "adminpass1")
    with app.app_context():
        uid = User.query.filter_by(email="p9@test.com").first().id
    client.post(f"/admin/users/{uid}/toggle")
    client.post("/logout")
    assert b"disabled" in login(client, "p9@test.com").data


def test_hospitals_api(client, app, monkeypatch):
    r = client.get("/api/hospitals?q=LB Nagar")
    assert r.status_code == 400 and "GEOAPIFY_API_KEY" in r.get_json()["error"]
    app.config["GEOAPIFY_API_KEY"] = "test-key"

    class Resp:
        def __init__(self, j): self.j, self.status_code = j, 200
        def json(self): return self.j
        def raise_for_status(self): pass

    def fake_get(url, params, timeout):
        assert params["apiKey"] == "test-key"
        if "geocode" in url:
            return Resp({"results": [{"lat": 17.35, "lon": 78.55, "formatted": "LB Nagar, Hyderabad"}]})
        return Resp({"features": [
            {"properties": {"name": "City General Hospital", "lat": 17.36, "lon": 78.56, "distance": 1500,
                            "formatted": "Road 1", "categories": ["healthcare", "healthcare.hospital"]}},
            {"properties": {"name": "Sunrise Neuro Centre", "lat": 17.34, "lon": 78.54, "distance": 900,
                            "formatted": "Road 2", "categories": ["healthcare", "healthcare.clinic_or_praxis"]}},
            {"properties": {"name": "Mind Care", "lat": 17.37, "lon": 78.57, "distance": 2500, "formatted": "Road 3",
                            "categories": ["healthcare.clinic_or_praxis.psychiatry"]}}]})
    monkeypatch.setattr(hosp.requests, "get", fake_get)
    j = client.get("/api/hospitals?q=LB Nagar").get_json()
    assert j["ok"] and j["centre"]["label"] == "LB Nagar, Hyderabad"
    assert [p["name"] for p in j["specialist"]] == ["Sunrise Neuro Centre", "Mind Care"]
    assert [p["name"] for p in j["general"]] == ["City General Hospital"]
    assert j["general"][0]["directions"].startswith("https://www.google.com/maps/dir/")
    j = client.get("/api/hospitals?lat=17.3&lon=78.5").get_json()
    assert j["ok"] and j["centre"]["label"] == "your location"


def test_hospitals_fallback_to_large_hospitals(client, app, monkeypatch):
    app.config["GEOAPIFY_API_KEY"] = "test-key"
    calls = []

    class Resp:
        def __init__(self, j): self.j, self.status_code = j, 200
        def json(self): return self.j
        def raise_for_status(self): pass

    def fake_get(url, params, timeout):
        calls.append(params.get("filter"))
        return Resp({"features": [
            {"properties": {"name": "Lotus Children's Clinic", "lat": 17.36, "lon": 78.56, "distance": 800,
                            "formatted": "Road 1", "categories": ["healthcare.clinic_or_praxis"]}},
            {"properties": {"name": "Sunshine Super Speciality Hospital", "lat": 17.40, "lon": 78.50, "distance": 6000,
                            "formatted": "Road 2", "categories": ["healthcare", "healthcare.hospital"]}}]})
    monkeypatch.setattr(hosp.requests, "get", fake_get)
    j = client.get("/api/hospitals?lat=17.3&lon=78.5&radius=5000").get_json()
    assert j["ok"] and j["specialist_fallback"] is True and j["specialist_radius_km"] == 30
    assert [p["name"] for p in j["specialist"]] == ["Sunshine Super Speciality Hospital"]
    assert "neurology" in j["specialist"][0]["note"]
    assert any(f.endswith(",5000") for f in calls) and any(f.endswith(",30000") for f in calls)


def test_place_suggestions(client, app, monkeypatch):
    assert client.get("/api/places/suggest?q=ma").get_json()["items"] == []     # under 3 letters: no request
    app.config["GEOAPIFY_API_KEY"] = "test-key"
    hosp._suggest_cache.clear()
    seen = []

    class Resp:
        status_code = 200
        def json(self): return {"results": [
            {"address_line1": "Manikonda", "address_line2": "Hyderabad, Telangana, India", "formatted": "Manikonda, Hyderabad",
             "lat": 17.40, "lon": 78.38},
            {"address_line1": "Manikonda Jagir", "address_line2": "Rangareddy, Telangana, India", "formatted": "Manikonda Jagir",
             "lat": 17.41, "lon": 78.37}]}
        def raise_for_status(self): pass

    def fake_get(url, params, timeout):
        seen.append(params)
        assert "autocomplete" in url and "filter" not in params                       # worldwide, no country limit
        return Resp()
    monkeypatch.setattr(hosp.requests, "get", fake_get)
    client.get("/api/places/suggest?q=dallas&blat=17.385&blon=78.4867")
    assert seen[-1]["bias"] == "proximity:78.4867,17.3850"                          # nearby places ranked first
    seen.clear()

    def fake_get(url, params, timeout):
        seen.append(url)
        return Resp()
    monkeypatch.setattr(hosp.requests, "get", fake_get)
    j = client.get("/api/places/suggest?q=Mani").get_json()
    assert [i["label"] for i in j["items"]] == ["Manikonda", "Manikonda Jagir"]
    client.get("/api/places/suggest?q=mani")                       # same text again: served from cache
    assert len(seen) == 1


def test_auto_rotate():
    from alz_app.ml import head_ratio, standardise_orientation
    def head(k):                                                 # OASIS-like slice: 248 x 496, head h/w 0.6
        img = np.zeros((248, 496), np.uint8)
        cv2.ellipse(img, (248, 124), (165, 99), 0, 0, 360, 150, -1)
        cv2.ellipse(img, (248, 124), (40, 20 + k), 0, 0, 360, 40, -1)
        return img
    train = [head(k) for k in range(3)]
    same, view = standardise_orientation(train)
    assert view == {"rotated": False, "resized": False}
    assert all(np.array_equal(a, b) for a, b in zip(train, same))   # training-style slices untouched
    natural = [cv2.resize(g, None, fx=0.75, fy=1.0) for g in train]
    up = [cv2.rotate(g, cv2.ROTATE_90_COUNTERCLOCKWISE) for g in natural]  # hospital view: nose up
    fixed, view = standardise_orientation(up)
    assert view == {"rotated": True, "resized": True}
    assert all(0.50 <= head_ratio(g) <= 0.72 for g in fixed)


def test_guest_quick_scan_saves_nothing(client, app):
    assert client.get("/try").status_code == 200
    r = client.post("/try", data={"slices": [(io.BytesIO(phantom(k)), f"s_{120 + k}.png") for k in range(3)]},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    page = r.get_data(as_text=True)
    assert "This result is not saved" in page and "data:image/png;base64," in page
    with app.app_context():
        assert Scan.query.count() == 0


def test_slice_viewer_and_guidance(client, app):
    register(client)
    r = upload(client, [(f"slice_{120 + k}.png", phantom(k)) for k in range(4)])
    page = r.get_data(as_text=True)
    with app.app_context():
        sid = Scan.query.one().id
    assert "Slice by slice" in page and "What this result means" in page and "Suggested next steps" in page
    assert page.count('class="slice-thumb') == 4
    assert client.get(f"/media/{sid}/slice/0/cam").status_code == 200
    assert client.get(f"/media/{sid}/slice/9/cam").status_code == 404
    pdf = client.get(f"/scans/{sid}/report.pdf")
    assert pdf.status_code == 200 and pdf.data[:4] == b"%PDF"


def test_team_admins_seeded_from_file(tmp_path):
    import json
    from werkzeug.security import generate_password_hash
    from alz_app import create_app
    from alz_app.config import TestConfig
    team = tmp_path / "team_admins.json"
    team.write_text(json.dumps({"admins": [{"email": "friend@test.com", "name": "Friend",
                                            "password_hash": generate_password_hash("friendpass1")}]}))
    class C(TestConfig):
        TEAM_ADMINS_FILE = team
        INSTANCE_DIR = tmp_path / "inst"
        SQLALCHEMY_DATABASE_URI = "sqlite:///" + str(tmp_path / "team.db")
        UPLOAD_DIR = tmp_path / "up"
    app = create_app(C)
    with app.app_context():
        u = User.query.filter_by(email="friend@test.com").one()
        assert u.is_admin and u.check_password("friendpass1")
    c = app.test_client()
    r = c.post("/login", data={"email": "friend@test.com", "password": "friendpass1"}, follow_redirects=True)
    assert "Admin dashboard" in r.get_data(as_text=True)
    # starting again does not duplicate or change the account
    app2 = create_app(C)
    with app2.app_context():
        assert User.query.filter_by(email="friend@test.com").count() == 1
