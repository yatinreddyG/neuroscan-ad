"""Nearby hospital finder using the Geoapify free plan (no credit card; requires 'Powered by Geoapify'
attribution, shown under the map). Two lists: general hospitals, and neurology / memory / psychiatry
related centres (no dedicated "Alzheimer's" tag exists, so names and the psychiatry category are used)."""
import math
import re

import requests

GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"
AUTOCOMPLETE_URL = "https://api.geoapify.com/v1/geocode/autocomplete"
PLACES_URL = "https://api.geoapify.com/v2/places"
SPECIALIST_WORDS = re.compile(
    r"neuro|brain|memory|alzheim|dementia|geriatr|psychiat|mental|nimhans|cognit|stroke", re.I)
TIMEOUT = 15


class HospitalFinderError(Exception):
    pass


def _km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _bias(near):
    """Worldwide search that prefers places close to `near` (lat, lon), usually the map's current centre."""
    if near and all(isinstance(v, (int, float)) and math.isfinite(v) for v in near):
        return {"bias": f"proximity:{near[1]:.4f},{near[0]:.4f}"}
    return {}


def geocode(text, api_key, near=None):
    params = {"text": text, "limit": 1, "format": "json", "apiKey": api_key, **_bias(near)}
    r = requests.get(GEOCODE_URL, params=params, timeout=TIMEOUT)
    if r.status_code in (401, 403):
        raise HospitalFinderError("The Geoapify API key was rejected. Check GEOAPIFY_API_KEY in .env.")
    r.raise_for_status()
    res = r.json().get("results", [])
    if not res:
        raise HospitalFinderError(f"Could not find the location '{text}'. Try adding the city, e.g. 'LB Nagar, Hyderabad'.")
    top = res[0]
    return float(top["lat"]), float(top["lon"]), top.get("formatted", text)


def _places(lat, lon, categories, radius_m, api_key, limit=40):
    params = {"categories": categories, "filter": f"circle:{lon},{lat},{radius_m}",
              "bias": f"proximity:{lon},{lat}", "limit": limit, "apiKey": api_key}
    r = requests.get(PLACES_URL, params=params, timeout=TIMEOUT)
    if r.status_code in (401, 403):
        raise HospitalFinderError("The Geoapify API key was rejected. Check GEOAPIFY_API_KEY in .env.")
    r.raise_for_status()
    out = []
    for f in r.json().get("features", []):
        p = f.get("properties", {})
        name = p.get("name")
        if not name or "lat" not in p:
            continue
        out.append({
            "name": name,
            "address": p.get("formatted") or p.get("address_line2") or "",
            "lat": float(p["lat"]), "lon": float(p["lon"]),
            "distance_km": round((p["distance"] / 1000.0) if "distance" in p else _km(lat, lon, p["lat"], p["lon"]), 2),
            "categories": p.get("categories", []),
            "directions": f"https://www.google.com/maps/dir/?api=1&destination={p['lat']},{p['lon']}",
        })
    return out


SPECIALIST_RADIUS_M = 30000          # neuro / memory centres are rarer, so search wider than the chosen distance
LARGE_HOSPITAL_WORDS = re.compile(
    r"super ?-?special|multi ?-?special|institute of medical|medical sciences|medical college|"
    r"teaching hospital|general hospital|government hospital|district hospital|area hospital|osmania|gandhi hospital", re.I)


def _is_specialist(p):
    return bool(SPECIALIST_WORDS.search(p["name"])) or any(c.endswith(".psychiatry") for c in p["categories"])


def _dedupe(places):
    seen, out = set(), []
    for p in sorted(places, key=lambda x: x["distance_km"]):
        key = (p["name"].lower(), round(p["lat"], 3), round(p["lon"], 3))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


_suggest_cache = {}


def suggest(text, api_key, near=None, limit=8):
    """Place-name suggestions while the user types, from anywhere in the world, nearby places first
    (1 Geoapify credit per request, cached)."""
    if not api_key:
        raise HospitalFinderError("Hospital finder is not configured: add GEOAPIFY_API_KEY to the .env file.")
    key = (text.strip().lower(), tuple(round(v, 1) for v in near) if _bias(near) else None)
    if key in _suggest_cache:
        return _suggest_cache[key]
    params = {"text": text.strip(), "limit": limit, "format": "json", "apiKey": api_key, **_bias(near)}
    r = requests.get(AUTOCOMPLETE_URL, params=params, timeout=TIMEOUT)
    if r.status_code in (401, 403):
        raise HospitalFinderError("The Geoapify API key was rejected. Check GEOAPIFY_API_KEY in .env.")
    r.raise_for_status()
    out, seen = [], set()
    for res in r.json().get("results", []):
        if "lat" not in res:
            continue
        label = res.get("address_line1") or res.get("formatted", "")
        sub = res.get("address_line2", "")
        if (label, sub) in seen:
            continue
        seen.add((label, sub))
        out.append({"label": label, "sub": sub, "full": res.get("formatted", label),
                    "lat": float(res["lat"]), "lon": float(res["lon"])})
    if len(_suggest_cache) > 500:
        _suggest_cache.clear()
    _suggest_cache[key] = out
    return out


def find_hospitals(api_key, text=None, lat=None, lon=None, radius_m=10000, label=None, near=None):
    if not api_key:
        raise HospitalFinderError("Hospital finder is not configured: add GEOAPIFY_API_KEY to the .env file.")
    if lat is None or lon is None:
        if not text or not text.strip():
            raise HospitalFinderError("Enter a location, e.g. 'LB Nagar, Hyderabad'.")
        lat, lon, label = geocode(text.strip(), api_key, near)
    else:
        label = (label or "your location")[:120]
    near = _places(lat, lon, "healthcare.hospital", radius_m, api_key, limit=60)
    wide_r = max(radius_m, SPECIALIST_RADIUS_M)
    wide = _places(lat, lon, "healthcare.hospital,healthcare.clinic_or_praxis", wide_r, api_key, limit=200)
    every = _dedupe(near + wide)
    specialist = [dict(p, type="specialist") for p in every if _is_specialist(p)][:15]
    spec_keys = {(p["name"].lower(), round(p["lat"], 3), round(p["lon"], 3)) for p in specialist}
    general = [dict(p, type="hospital") for p in _dedupe(near)
               if (p["name"].lower(), round(p["lat"], 3), round(p["lon"], 3)) not in spec_keys][:15]
    large = []
    if not specialist:   # no dedicated centre listed: point to big hospitals, which usually have neurology
        large = [dict(p, type="large", note="Large hospital; usually has a neurology department")
                 for p in every if "healthcare.hospital" in p["categories"] and LARGE_HOSPITAL_WORDS.search(p["name"])][:8]
    return {"centre": {"lat": lat, "lon": lon, "label": label}, "radius_km": radius_m / 1000,
            "specialist_radius_km": wide_r / 1000, "general": general,
            "specialist": specialist or large, "specialist_fallback": not specialist}
