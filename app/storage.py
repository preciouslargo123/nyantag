"""Saved listings for the "My Listings" dashboard, kept in a small SQLite file (data/app/listings.db).
On the web version every visitor gets a private copy of it (see db_path).

Two kinds of listing:
  saved  cats a rescuer checked in the Listing Checker and chose to save
  demo   real past cat listings from the TEST set (never used for training or tuning), scored by
         the models, so the dashboard has something to show at the booth. Their names are invented
         (real names were removed for privacy), and their real adoption outcome is kept so the
         dashboard can show how the model's risk compared with what really happened.
"""
import hashlib
import io
import json
import re
import shutil
import sqlite3
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import core
from src import config
from src.features import not_for_adoption

DB_PATH = config.DATA_PROCESSED.parent / "app" / "listings.db"
# The web version (made by scripts/24_prepare_deploy.py) has this file: then every visitor gets a private
# copy of the listings, starting from the demo cats, so nobody sees what another visitor saved.
PER_VISITOR_FLAG = DB_PATH.parent / "PER_VISITOR"
VISITOR_DIR = Path(tempfile.gettempdir()) / "nyantag_visitors"
VISITOR_ID = re.compile(r"[0-9a-f]{32}")
VISITOR_DAYS = 2  # private copies are deleted after this many days without use
DEMO_SIZE = 30
DEMO_VERSION = 5  # 2: no cats already adopted; 3: no "wanted" posts; 4: new fix wording; 5: real-outcome dates
# Days a demo cat has been listed so far, from its REAL adoption speed (the dashboard is a snapshot taken
# while every demo cat is still waiting): a cat adopted in 8-30 days has been listed 3-29 days, a cat that
# waited over 100 days has been listed 30-140 days. So the waits match what really happened to these cats.
DEMO_DAYS = {0: (0, 1), 1: (0, 7), 2: (3, 30), 3: (10, 90), 4: (30, 141)}
DEMO_NAMES = ["Mochi", "Oreo", "Kiki", "Simba", "Luna", "Bobo", "Tiger", "Coco", "Nala", "Momo", "Ginger", "Snowy",
              "Pepper", "Kitty", "Leo", "Mimi", "Comel", "Oyen", "Putih", "Tompok", "Bella", "Max", "Cleo", "Milo",
              "Socks", "Shadow", "Peach", "Bubu", "Lulu", "Ah Boy", "Belang", "Manja"]
COLUMNS = ["id", "source", "name", "age_months", "breed", "gender", "listed_on", "status", "adopted_on", "risk", "band",
           "photo_checks_passed", "photo_checks_total", "photo_issues", "top_fix", "top_fix_delta", "n_photos",
           "has_video", "thumbnail", "actual_outcome", "pet_id", "form_json", "features_json"]
EXTRA_COLUMNS = {"form_json": "TEXT", "features_json": "TEXT"}  # added for editing; older files get them on open


def per_visitor():
    return PER_VISITOR_FLAG.exists()


def db_path():
    """This computer: the one listings file. Web version: the current visitor's private copy."""
    if not per_visitor():
        return DB_PATH
    import streamlit as st
    visitor = st.session_state.get("visitor", "")
    if not VISITOR_ID.fullmatch(visitor):
        return DB_PATH
    path = VISITOR_DIR / f"{visitor}.db"
    if not path.exists():
        VISITOR_DIR.mkdir(parents=True, exist_ok=True)
        if DB_PATH.exists():
            shutil.copy(DB_PATH, path)
        _clean_old_visitors()
    return path


def _clean_old_visitors():
    cutoff = time.time() - VISITOR_DAYS * 86400
    for old in VISITOR_DIR.glob("*.db"):
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            pass


def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS listings (
        id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, name TEXT, age_months INTEGER, breed TEXT,
        gender TEXT, listed_on TEXT, status TEXT, adopted_on TEXT, risk REAL, band TEXT,
        photo_checks_passed INTEGER, photo_checks_total INTEGER, photo_issues TEXT, top_fix TEXT,
        top_fix_delta REAL, n_photos INTEGER, has_video INTEGER, thumbnail BLOB, actual_outcome TEXT, pet_id TEXT)""")
    have = {r[1] for r in con.execute("PRAGMA table_info(listings)")}
    for col, kind in EXTRA_COLUMNS.items():
        if col not in have:
            con.execute(f"ALTER TABLE listings ADD COLUMN {col} {kind}")
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    return con


# ---------------------------------------------------------------------------- model changes
_HASHES = {}


def _file_hash(path):
    """Content fingerprint of a file (cached until the file changes), so copies on another computer match."""
    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if key not in _HASHES:
        _HASHES[key] = hashlib.md5(path.read_bytes()).hexdigest()[:12]
    return _HASHES[key]


def model_stamp():
    """Changes whenever the adoption model or the English descriptions are rebuilt."""
    files = [config.MODELS / "adoption_model.joblib", config.DESCRIPTIONS_EN]
    return "|".join([f"{f.name}:{_file_hash(f)}" for f in files if f.exists()] + [f"demo:{DEMO_VERSION}"])


def _get_meta(key):
    with connect() as con:
        row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta(key, value):
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def needs_refresh():
    return has_demo() and _get_meta("model_stamp") != model_stamp()


def mark_fresh():
    _set_meta("model_stamp", model_stamp())


def refresh_for_model(models, progress=None):
    """After the model (or the data) is rebuilt: re-score every listing with the current model.
    Demo cats also get their details again from the data (e.g. the English description);
    saved cats are re-scored from the details the rescuer entered. Dates and adopted marks are kept."""
    data = models.reference.set_index("PetID")
    with connect() as con:
        demo_ids = [r[0] for r in con.execute("SELECT pet_id FROM listings WHERE source='demo'")]
    rebuilt = (any(p in data.index and not_for_adoption(data.at[p, "Description"]) for p in demo_ids)
               or _get_meta("demo_dates") != "real outcome")  # demo made before dates followed real outcomes
    if rebuilt:  # a demo cat whose description says it was already adopted: pick the demo cats again
        build_demo(models)
    with connect() as con:
        rows = con.execute("SELECT id, source, name, pet_id, form_json, features_json, n_photos FROM listings"
                           + (" WHERE source != 'demo'" if rebuilt else "")).fetchall()
    colours = colour_name_map(models.reference)
    cols = core.model_columns(models, data)
    for k, (listing_id, source, name, pet_id, form_json, features_json, n_photos) in enumerate(rows):
        if source == "demo" and pet_id in data.index:
            one = data.loc[[pet_id]].reset_index()
            if "is_dog" in cols:
                one = one.assign(is_dog=0)
            form = demo_form(one.iloc[0], name, colours)
            listing = one  # the full row: the "what if" changes also need fields the model does not use (Fee)
            n = int(one.iloc[0]["PhotoAmt"])
        elif form_json:
            form = json.loads(form_json)
            stored = core.features_from_json(features_json) if features_json else None
            listing = core.rebuild_listing(models, form, stored)
            n = int(n_photos or 0)
        else:
            continue  # saved before details were kept: nothing to re-score from
        result = core.assess(models, listing)
        _, helpful = core.what_if(models, listing, form, n)
        update_listing(listing_id, {"risk": result["risk"], "band": result["band"],
                                    "top_fix": helpful[0][0] if helpful else None,
                                    "top_fix_delta": helpful[0][1] if helpful else None,
                                    "form_json": json.dumps(form),
                                    "features_json": core.features_to_json(listing[[c for c in cols if c in listing]])})
        if progress:
            progress((k + 1) / len(rows))
    mark_fresh()


def thumbnail_bytes(image, size=320):
    if image is None:
        return None
    im = image.copy()
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def add_listing(record):
    with connect() as con:
        cols = [c for c in COLUMNS if c != "id" and c in record]
        con.execute(f"INSERT INTO listings ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [record[c] for c in cols])


def _no_brackets(text):
    """Older saved fixes were worded with brackets: 'Make the adoption free (or lower the fee)'."""
    text = re.sub(r"\s*\((or [^()]*)\)", r" \1", text)
    return re.sub(r"\s*\(([^()]*)\)", r": \1", text)


def load_listings():
    with connect() as con:
        df = pd.read_sql_query("SELECT * FROM listings ORDER BY risk DESC", con)
    df["photo_issues"] = df["photo_issues"].map(lambda s: json.loads(s) if s else [])
    df["top_fix"] = df["top_fix"].astype(object).where(df["top_fix"].notna(), None)  # NaN -> None (no fix found)
    df["top_fix"] = df["top_fix"].map(lambda t: _no_brackets(t) if isinstance(t, str) else t)
    today = date.today()
    df["days_listed"] = df["listed_on"].map(lambda d: (today - date.fromisoformat(d)).days if d else None)
    return df


def get_listing(listing_id):
    """One saved listing as a dict, with its form and model features decoded (None if not stored)."""
    with connect() as con:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM listings WHERE id=?", (listing_id,)).fetchone()
    if row is None:
        return None
    rec = dict(row)
    rec["form"] = json.loads(rec["form_json"]) if rec.get("form_json") else None
    rec["features"] = core.features_from_json(rec["features_json"]) if rec.get("features_json") else None
    return rec


def update_listing(listing_id, record):
    cols = [c for c in COLUMNS if c != "id" and c in record]
    with connect() as con:
        con.execute(f"UPDATE listings SET {', '.join(c + '=?' for c in cols)} WHERE id=?",
                    [record[c] for c in cols] + [listing_id])


def mark_adopted(listing_id):
    with connect() as con:
        con.execute("UPDATE listings SET status='Adopted', adopted_on=? WHERE id=?", (date.today().isoformat(), listing_id))


def mark_listed(listing_id):
    with connect() as con:
        con.execute("UPDATE listings SET status='Listed', adopted_on=NULL WHERE id=?", (listing_id,))


def remove(listing_id):
    with connect() as con:
        con.execute("DELETE FROM listings WHERE id=?", (listing_id,))


def clear_demo():
    with connect() as con:
        con.execute("DELETE FROM listings WHERE source='demo'")


def has_demo():
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM listings WHERE source='demo'").fetchone()[0] > 0


# ---------------------------------------------------------------------------------- records
def record_from_check(models, form, listing, photos, probs, result, helpful, name):
    """A saved listing from the Listing Checker's results."""
    issues = core.photo_issues(models, probs.iloc[0]) if probs is not None else []
    total = len([t for t in core.MAIN_PHOTO_CHECKS if t in models.photo.thresholds])
    return {"source": "saved", "name": name or "Unnamed cat", "age_months": form["age_months"], "breed": form["breed"],
            "gender": {1: "Male", 2: "Female", 3: "Mixed group"}[form["gender"]],
            "listed_on": date.today().isoformat(), "status": "Listed", "risk": result["risk"], "band": result["band"],
            "photo_checks_passed": (total - len(issues)) if photos else 0, "photo_checks_total": total,
            "photo_issues": json.dumps(issues if photos else ["No photos"]),
            "top_fix": helpful[0][0] if helpful else None, "top_fix_delta": helpful[0][1] if helpful else None,
            "n_photos": len(photos), "has_video": int(form["videos"] > 0),
            "thumbnail": thumbnail_bytes(photos[0]) if photos else None,
            "form_json": json.dumps({**form, "name": name or ""}), "features_json": core.features_to_json(listing)}


def demo_form(row, name, colour_names):
    """The Listing Checker form a rescuer would have filled in for a real (test-set) listing."""
    colours = [colour_names.get(int(row[c])) for c in ("Color1", "Color2", "Color3") if int(row[c]) > 0]
    return {"name": name, "description": "" if pd.isna(row["Description"]) else str(row["Description"]),
            "breed": row["breed_main"], "gender": int(row["Gender"]), "age_months": int(row["Age"]),
            "colors": [c for c in colours if c] or [row["color_main"]], "fur_length": int(row["FurLength"]),
            "maturity_size": int(row["MaturitySize"]), "health": int(row["Health"]),
            "vaccinated": int(row["Vaccinated"]), "dewormed": int(row["Dewormed"]), "sterilized": int(row["Sterilized"]),
            "quantity": int(row["Quantity"]), "fee": int(row["Fee"]), "videos": int(row["VideoAmt"]),
            "state": row["state"], "rescuer_listings": int(row["rescuer_listings"])}


def colour_name_map(data):
    return dict(zip(data["Color1"].astype(int), data["color_main"]))


def fill_missing_details(models):
    """Demo cats saved before editing existed: add their form and features from the data (by PetID)."""
    with connect() as con:
        todo = con.execute("SELECT id, name, pet_id FROM listings WHERE features_json IS NULL AND pet_id IS NOT NULL").fetchall()
    if not todo:
        return
    data = models.reference.set_index("PetID")
    colours = colour_name_map(models.reference)
    cols = core.model_columns(models, data)
    for listing_id, name, pet_id in todo:
        if pet_id not in data.index:
            continue
        one = data.loc[[pet_id]].reset_index()
        if "is_dog" in cols:
            one = one.assign(is_dog=0)
        update_listing(listing_id, {"form_json": json.dumps(demo_form(one.iloc[0], name, colours)),
                                    "features_json": core.features_to_json(one[cols])})


def build_demo(models, progress=None):
    """Score DEMO_SIZE random test-set cats and store them as demo listings."""
    data = models.reference
    pool = data[(data["split"] == "test") & ~data["Description"].map(not_for_adoption)]  # offered for adoption, not adopted already
    test = pool.sample(DEMO_SIZE, random_state=config.SEED)
    if "is_dog" in models.adoption["numeric"]:
        test = test.assign(is_dog=0)
    folders = [d for d in config.ADOPTION_RAW.rglob("train_images") if d.is_dir()]
    paths = [folders[0] / f"{pid}-1.jpg" if folders else None for pid in test["PetID"]]
    images = [Image.open(p).convert("RGB") if p is not None and p.exists() else None for p in paths]
    with_photo = [i for i, im in enumerate(images) if im is not None]
    probs = models.check_photos([images[i] for i in with_photo]) if with_photo else None
    risks = models.risk(test)
    rng = np.random.default_rng(config.SEED)
    total = len([t for t in core.MAIN_PHOTO_CHECKS if t in models.photo.thresholds])
    colours = colour_name_map(data)
    cols = core.model_columns(models, test)
    clear_demo()
    for k, (idx, row) in enumerate(test.iterrows()):
        one = test.loc[[idx]]
        form = {"videos": int(row["VideoAmt"]), "fee": int(row["Fee"]), "vaccinated": int(row["Vaccinated"]),
                "dewormed": int(row["Dewormed"]), "sterilized": int(row["Sterilized"])}
        _, helpful = core.what_if(models, one, form, int(row["PhotoAmt"]))
        issues = ["No photos"]
        if k in with_photo:
            issues = core.photo_issues(models, probs.iloc[with_photo.index(k)])
        add_listing({
            "source": "demo", "name": DEMO_NAMES[k % len(DEMO_NAMES)], "age_months": int(row["Age"]),
            "breed": row["breed_main"], "gender": {"1": "Male", "2": "Female", "3": "Mixed group"}.get(str(row["Gender"]), "-"),
            "listed_on": (date.today() - timedelta(days=int(rng.integers(*DEMO_DAYS.get(int(row[config.TARGET]), (1, 60))))))
            .isoformat(), "status": "Listed",
            "risk": float(risks[k]), "band": models.band(float(risks[k])),
            "photo_checks_passed": total - len(issues) if images[k] is not None else 0, "photo_checks_total": total,
            "photo_issues": json.dumps(issues), "top_fix": helpful[0][0] if helpful else None,
            "top_fix_delta": helpful[0][1] if helpful else None, "n_photos": int(row["PhotoAmt"]),
            "has_video": int(row["VideoAmt"] > 0), "thumbnail": thumbnail_bytes(images[k]),
            "actual_outcome": config.SPEED_LABELS.get(int(row[config.TARGET]), str(row[config.TARGET])),
            "pet_id": row["PetID"], "form_json": json.dumps(demo_form(row, DEMO_NAMES[k % len(DEMO_NAMES)], colours)),
            "features_json": core.features_to_json(one[cols])})
        if progress:
            progress((k + 1) / len(test))
    _set_meta("demo_dates", "real outcome")
    mark_fresh()
    return datetime.now()