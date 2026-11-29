"""Everything the app needs to score a NEW cat listing, kept apart from the Streamlit pages so it
can be tested on its own.

It turns what a rescuer types and uploads into exactly the features the adoption model was trained
on (the same steps as scripts 02, 05 and 13), then asks the two models:
  * photo model    -> 8 photo-quality tags for each uploaded photo
  * adoption model -> long-stay risk, the chance of each adoption-speed bucket, and what-if tips
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.adoption import CATEGORICAL, T, load_data  # noqa: E402
from src.features import IMAGE_COMPONENTS, N_IMAGE_COMPONENTS, text_stats  # noqa: E402

_spec = importlib.util.spec_from_file_location("cleaning", ROOT / "scripts" / "02_clean_adoption.py")
_clean = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_clean)

ADOPTION_MODEL = config.MODELS / "adoption_model.joblib"
SPEED_SHORT = {0: "Same day", 1: "1-7 days", 2: "8-30 days", 3: "31-90 days", 4: "Over 100 days"}
BANDS = ["Low risk", "Medium risk", "High risk"]
# How long a cat in each risk band usually waits at most (from the test cats: 70% of low-risk cats are adopted
# within 30 days, about half of medium-risk cats within 30 and most within 60). A listed cat waiting longer than
# this is "longer than expected": something outside the listing may be holding it back, so review it.
EXPECTED_DAYS = {"Low risk": 30, "Medium risk": 60}  # high-risk cats are already flagged by their band


def longer_than_expected(band, days_listed):
    try:
        return band in EXPECTED_DAYS and days_listed is not None and int(days_listed) > EXPECTED_DAYS[band]
    except (TypeError, ValueError):
        return False

# How each photo tag is shown to a rescuer. kind: "good" = we want it present, "problem" = we want
# it absent, "info" = neutral. soft = shown as a gentle suggestion (weaker tags: Blur, Focus).
TAG_ADVICE = {
    "Face": ("good", False, "Face clearly visible", "The cat's face is not clearly visible. Use a photo where the face is the focus."),
    "Eyes": ("good", False, "Eyes visible", "The cat's eyes are not visible. Photos where the cat looks at the camera connect best with adopters."),
    "Near": ("good", False, "Cat fills the frame", "The cat looks small or far away. Move closer so the cat fills most of the frame."),
    "Blur": ("problem", True, "Sharp photo", "The photo may be blurry. Hold the camera steady or use more light."),
    "Occlusion": ("problem", False, "Nothing blocking the view", "Something blocks the view of the cat, such as cage bars or a hand. Try an unobstructed shot."),
    "Human": ("problem", True, "No person in the photo", "A person appears in the photo. Consider a photo of the cat on its own."),
    "Subject Focus": ("good", True, "Cat stands out from the background", None),  # rare tag: only praised, never criticised
    "Group": ("info", False, "Only one animal in the photo", "More than one animal appears in the photo."),
}


# --------------------------------------------------------------------------------- loading
class Models:
    """Loads both models and the encoders once (the app caches this object)."""

    def __init__(self):
        from src.photo import PhotoChecker, load_network
        self.photo = PhotoChecker()
        self.adoption = joblib.load(ADOPTION_MODEL)
        self.text_encoder = joblib.load(config.TEXT_ENCODER)
        # English-only topics (step 22), needed when the adoption model uses them
        self.text_encoder_en = joblib.load(config.TEXT_ENCODER_EN) if config.TEXT_ENCODER_EN.exists() else None
        self.uses_state = "state" in self.adoption.get("categorical", CATEGORICAL)
        pca_file = config.MODELS / self.adoption.get("image_pca", config.IMAGE_PCA.name)
        pca_info = joblib.load(pca_file)
        self.pca = pca_info["pca"]
        members = self.photo.bundle["members"]
        if pca_info["network"] in members:  # re-use the network the photo model already loaded
            self.embed_net = self.photo.networks[members.index(pca_info["network"])]
        else:
            self.embed_net = load_network(config.MODELS / pca_info["network"], self.photo.device)
        data, _, self.top_breeds = load_data()
        self.reference = data
        # Real photos of 50 other listings (their photo checks and embeddings): used to estimate what
        # adding photos would do for a listing that has none, as the average over these 50.
        photo_cols = [c for c in data.columns
                      if c.startswith(PHOTO_COLUMNS_PREFIX) and pd.api.types.is_numeric_dtype(data[c])]
        with_photos = data[(data["PhotoAmt"] > 0) & data[photo_cols].notna().all(axis=1)]
        self.photo_samples = with_photos[photo_cols].sample(min(50, len(with_photos)), random_state=0) \
            .reset_index(drop=True) if len(with_photos) else None
        self.typical_photo = self.photo_samples.mean().to_dict() if self.photo_samples is not None else None
        self.bands = self.adoption.get("risk_bands") or self._bands_from_validation(data)

    def _bands_from_validation(self, data):
        """Fallback if step 18 was not run: same rule (top 20% high, next 40% medium) on validation."""
        va = data[data["split"] == "val"]
        r = self.risk(va)
        return {"medium": float(np.quantile(r, 0.4)), "high": float(np.quantile(r, 0.8)), "labels": BANDS}

    # ------------------------------------------------------------------------- predictions
    def risk(self, X):
        m = self.adoption["model"]
        return m.risk(X) if hasattr(m, "risk") else m.predict_proba(X)[:, 4]

    def speed_probabilities(self, X):
        m = self.adoption["model"]
        try:
            return m.predict_proba(X)
        except AttributeError:  # a regression model has no class probabilities
            return None

    def band(self, risk):
        return BANDS[int(np.digitize(risk, [self.bands["medium"], self.bands["high"]]))]

    def check_photos(self, images):
        """8 tag probabilities per photo -> DataFrame (one row per photo)."""
        probs = self.photo.predict(images)
        return pd.DataFrame(probs, columns=self.photo.tags)

    def embed(self, image):
        from src.photo import embed
        model, tfm, _ = self.embed_net
        vector = embed(model, tfm, [image], self.photo.device)
        out = np.full(N_IMAGE_COMPONENTS, np.nan)
        out[:self.pca.n_components_] = self.pca.transform(vector)[0]
        return out


# ------------------------------------------------------------------------ building a listing
def open_image(file):
    """An uploaded file -> RGB image the right way up (phone photos store rotation separately)."""
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB")


def build_listing(models, form, photos, photo_probs=None):
    """One-row DataFrame with every feature the adoption model expects.

    form: dict from the app's input form. photos: list of PIL images (the first is the main photo).
    """
    name = form.get("name", "").strip()
    desc = _clean.mask_contacts(form.get("description", "") or "")
    breed = form["breed"]
    vacc, dew, ster = form["vaccinated"], form["dewormed"], form["sterilized"]
    row = {
        "Age": form["age_months"], "Fee": form["fee"], "PhotoAmt": float(len(photos)), "VideoAmt": form["videos"],
        "Quantity": form["quantity"], "desc_words": len(desc.split()), "color_count": len(form["colors"]),
        "MaturitySize": form["maturity_size"], "FurLength": form["fur_length"], "Health": form["health"],
        "has_name": int(bool(name) and not re.match(_clean.PLACEHOLDER_NAME, name)),
        "is_free": int(form["fee"] == 0), "is_group_listing": int(form["quantity"] > 1), "has_video": int(form["videos"] > 0),
        "is_domestic_breed": int(bool(re.search("Domestic|Tabby|Mixed", breed, re.IGNORECASE))),
        "fully_vet_checked": int(vacc == 1 and dew == 1 and ster == 1),
        "rescuer_listings": max(int(form["rescuer_listings"]), 1),
        "Gender": str(form["gender"]), "Vaccinated": str(vacc), "Dewormed": str(dew), "Sterilized": str(ster),
        "breed_group": breed if breed in models.top_breeds else "Other",
        "color_main": form["colors"][0] if form["colors"] else "Unknown", "state": form["state"],
        "is_dog": 0,
    }
    row.update(text_stats([desc]).iloc[0].to_dict())
    row.update(models.text_encoder.transform([desc]).iloc[0].to_dict())
    if models.text_encoder_en is not None:
        row.update(models.text_encoder_en.transform([desc]).iloc[0].to_dict())
    tags = models.photo.tags
    if photos:
        main = photo_probs.iloc[0] if photo_probs is not None else models.check_photos(photos[:1]).iloc[0]
        row.update({f"photo_{t.lower().replace(' ', '_')}": float(main[t]) for t in tags})
        row.update(dict(zip(IMAGE_COMPONENTS, models.embed(photos[0]))))
    else:
        row.update({f"photo_{t.lower().replace(' ', '_')}": np.nan for t in tags})
        row.update({c: np.nan for c in IMAGE_COMPONENTS})
    frame = pd.DataFrame([row])
    for col in CATEGORICAL:
        frame[col] = frame[col].astype(str)
    return frame


# ------------------------------------------------------------------------ editing saved listings
PHOTO_COLUMNS_PREFIX = ("photo_", "img_emb_")


def model_columns(models, frame):
    """The columns of a listing that the models (and editing) need."""
    numeric = list(models.adoption["numeric"])
    keep = set(numeric) | set(CATEGORICAL) | {"PhotoAmt"} | {c for c in frame.columns if c.startswith(PHOTO_COLUMNS_PREFIX)}
    return [c for c in frame.columns if c in keep]


def features_to_json(listing):
    return listing.to_json(orient="records")


def features_from_json(text):
    frame = pd.DataFrame(json.loads(text))
    for col in frame.columns:
        if col in CATEGORICAL:
            frame[col] = frame[col].astype(str)
        elif frame[col].dtype == object:  # empty photo columns come back as None: make them numeric NaN
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def rebuild_listing(models, form, stored, photos=None, photo_probs=None):
    """Features for an edited listing. New photos -> everything is recomputed. No new photos -> the form
    fields are recomputed and the photo features (count, checks, embeddings) are kept from the stored listing."""
    if photos:
        return build_listing(models, form, photos, photo_probs)
    listing = build_listing(models, form, [])
    if stored is not None:
        for col in listing.columns:
            if (col == "PhotoAmt" or col.startswith(PHOTO_COLUMNS_PREFIX)) and col in stored:
                listing[col] = pd.to_numeric(stored[col], errors="coerce").to_numpy(dtype=float)
    return listing


def assess(models, listing):
    """Risk, risk band and (if available) the chance of each adoption-speed bucket."""
    risk = float(models.risk(listing)[0])
    probs = models.speed_probabilities(listing)
    return {"risk": risk, "band": models.band(risk),
            "speed_probs": None if probs is None else dict(zip(SPEED_SHORT.values(), probs[0]))}


# Changes a rescuer can actually make ("what if?"). Each is tested on its own; apply_changes can
# also combine several for the before/after view.
def apply_changes(listing, updates_list):
    """Copy of the listing with all the given updates applied, keeping derived fields consistent."""
    alt = listing.copy()
    for updates in updates_list:
        for k, v in updates.items():
            alt[k] = v
    for col in alt.columns:  # photo columns of a photo-less listing can be empty (object) columns
        if col.startswith(PHOTO_COLUMNS_PREFIX) or col == "PhotoAmt":
            alt[col] = pd.to_numeric(alt[col], errors="coerce")
    alt["is_free"] = (alt["Fee"] == 0).astype(int)
    alt["has_video"] = (alt["VideoAmt"] > 0).astype(int)
    alt["fully_vet_checked"] = ((alt["Vaccinated"] == "1") & (alt["Dewormed"] == "1") & (alt["Sterilized"] == "1")).astype(int)
    return alt


def candidate_changes(listing, form, n_photos, typical_photo=None):
    """(label, updates) for every realistic change that applies to this listing."""
    out = []
    if n_photos == 0 and typical_photo:  # no photos yet: 3 photos like other rescuers' photos
        out.append(("Add at least 3 photos", {"PhotoAmt": 3.0, **typical_photo}))
    if 0 < n_photos < 5:
        out.append((f"Upload 5 photos instead of {n_photos}", {"PhotoAmt": 5.0}))
    words = int(listing["desc_words"].iloc[0])
    if words < 60:
        out.append((f"Write a fuller description of about 80 words instead of {words}", {"desc_words": 80}))
    if not listing["has_name"].iloc[0]:
        out.append(("Give the cat a name", {"has_name": 1}))
    if form["fee"] > 0:
        out.append(("Make the adoption free or lower the fee", {"Fee": 0}))
    vet = {"Vaccinated": form["vaccinated"], "Dewormed": form["dewormed"], "Sterilized": form["sterilized"]}
    for col, label in (("Vaccinated", "Vaccinate the cat"), ("Dewormed", "Deworm the cat"), ("Sterilized", "Sterilise the cat")):
        if vet[col] != 1:
            out.append((label, {col: "1"}))
    return out


def add_photos_delta(models, listing, base, n_photos=3.0):
    """Risk change from adding photos to a listing that has none: the listing is scored once with each of
    50 real photos from other listings, and the risks are averaged."""
    samples = models.photo_samples
    alt = pd.concat([listing] * len(samples), ignore_index=True)
    for col in samples.columns:
        alt[col] = samples[col].to_numpy()
    alt = apply_changes(alt, [{"PhotoAmt": float(n_photos)}])
    return float(np.mean(models.risk(alt))) - base


def what_if(models, listing, form, n_photos):
    """Base risk and the helpful changes, best first: list of (label, risk change, updates)."""
    base = float(models.risk(listing)[0])
    changes = []
    for label, updates in candidate_changes(listing, form, n_photos, getattr(models, "typical_photo", None)):
        if label.startswith(("Add at least", "Add photos")) and getattr(models, "photo_samples", None) is not None:
            delta = add_photos_delta(models, listing, base, updates["PhotoAmt"])
        else:
            delta = float(models.risk(apply_changes(listing, [updates]))[0]) - base
        if delta < -0.005:
            changes.append((label, delta, updates))
    return base, sorted(changes, key=lambda x: x[1])


MAIN_PHOTO_CHECKS = ["Face", "Eyes", "Near", "Blur", "Occlusion", "Human"]
ISSUE_NAMES = {"Face": "Face not visible", "Eyes": "Eyes not visible", "Near": "Cat too far away",
               "Blur": "Possibly blurry", "Occlusion": "View blocked", "Human": "Person in photo"}


def photo_issues(models, probs_row):
    """Short names of the main checks a photo fails (for the dashboard)."""
    thr, issues = models.photo.thresholds, []
    for tag in MAIN_PHOTO_CHECKS:
        if tag not in thr:
            continue
        kind = TAG_ADVICE[tag][0]
        present = probs_row[tag] >= thr[tag]
        if (kind == "good" and not present) or (kind == "problem" and present):
            issues.append(ISSUE_NAMES[tag])
    return issues


def listing_checklist(listing, form, n_photos):
    """The listing-detail checks shown on the report card: list of (passed, text)."""
    return [
        (n_photos >= 3, f"At least 3 photos, has {n_photos}"),
        (int(listing["desc_words"].iloc[0]) >= 40, f"Description of 40+ words, has {int(listing['desc_words'].iloc[0])}"),
        (bool(listing["has_name"].iloc[0]), "Cat has a name"),
        (form["vaccinated"] == 1, "Vaccinated"),
        (form["dewormed"] == 1, "Dewormed"),
    ]


def photo_feedback(models, probs_row):
    """For one photo: list of (status, text). status: 'good', 'tip', 'soft' or 'info'."""
    thr = models.photo.thresholds
    out = []
    for tag in models.photo.tags:
        kind, soft, ok_text, fix_text = TAG_ADVICE.get(tag, ("info", True, tag, None))
        present = probs_row[tag] >= thr[tag]
        if kind == "good":
            if present:
                out.append(("good", ok_text))
            elif fix_text:
                out.append(("soft" if soft else "tip", fix_text))
        elif kind == "problem":
            if present:
                out.append(("soft" if soft else "tip", fix_text))
            else:
                out.append(("good", ok_text))
        elif present and fix_text:
            out.append(("info", fix_text))
    return out


# --------------------------------------------------------------------------- choices for the form
def cat_breed_names():
    """Breed names PetFinder lists for cats (Type 2 in breed_labels.csv). The cat data also holds a few
    dog breeds (e.g. Shih Tzu) because some rescuers picked the wrong breed code; the form hides those."""
    matches = [m for m in sorted(config.ADOPTION_RAW.rglob("breed_labels.csv")) if "test" not in m.parent.name.lower()]
    if not matches:
        return None
    labels = pd.read_csv(matches[0])
    return set(labels.loc[labels["Type"] == 2, "BreedName"])


def form_choices(models):
    df = models.reference
    cat_breeds = cat_breed_names()
    breeds = [b for b in df["breed_main"].dropna().unique()
              if cat_breeds is None or b in cat_breeds]
    return {
        "breeds": sorted(breeds, key=lambda b: (b not in models.top_breeds, b)),
        "colors": sorted(df["color_main"].dropna().unique()),
        "states": sorted(df["state"].dropna().unique(), key=lambda s: (-(df["state"] == s).sum(), s)),
    }


def model_facts(models):
    """Headline numbers saved with the two models (for the results page)."""
    a = models.adoption
    final = a.get("final_test_metrics") or {}
    saved = a.get("test_metrics", {})
    return {
        "photo_name": models.photo.name,
        "photo_test_f1": models.photo.bundle.get("test_macro_f1"),
        "photo_val_f1": models.photo.bundle.get("val_macro_f1"),
        "adoption_name": a.get("model_name"),
        "adoption_features": a.get("features_name"),
        "qwk": final.get("qwk", saved.get("test_qwk")),
        "accuracy": final.get("accuracy", saved.get("test_accuracy")),
        "macro_f1": final.get("macro_f1", saved.get("test_macro_f1")),
        "auc": final.get("long_stay_auc", saved.get("test_long_stay_auc")),
        "high_rate": final.get("high_band_long_stay_rate"), "low_rate": final.get("low_band_long_stay_rate"),
        "base_rate": final.get("overall_long_stay_rate"),
        "long_stay_share": float((models.reference[T] == 4).mean()),
    }