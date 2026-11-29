"""Shared settings: folder paths, random seed and label maps.

Every script imports this file, so paths and settings live in one place.
Set the DATA_ROOT environment variable to point the scripts at another data folder.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", ROOT / "data"))

# Raw downloads (one folder per Kaggle competition)
DATA_RAW = DATA_ROOT / "raw"
ADOPTION_RAW = DATA_RAW / "petfinder-adoption-prediction"
PAWPULARITY_RAW = DATA_RAW / "petfinder-pawpularity-score"

# Outputs
DATA_PROCESSED = DATA_ROOT / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

CATS_CLEAN = DATA_PROCESSED / "cats_clean.csv"

# Listings removed after a manual check: their animal type says cat (Type = 2), but the listing is a dog.
# Found by checking the 12 cat listings with a dog breed code (11 were cats with the wrong breed; kept).
EXCLUDED_PETS = {
    "6c399cb06": "Bobby The Smiling Shih Tzu: description says 'friendly dog', needs daily walks",
}
PHOTO_SPLITS = DATA_PROCESSED / "pawpularity_splits.csv"
PHOTO_MODEL = MODELS / "photo_quality_model.pt"          # active EfficientNet-B0 (tuned)
PHOTO_CONVNEXT = MODELS / "photo_model_convnext.pt"       # ConvNeXt-Tiny (step 9)
PHOTO_ENSEMBLE = MODELS / "photo_ensemble.joblib"         # ACTIVE photo model (steps 10/12)
PHOTO_FINAL = MODELS / "photo_model_final.pt"             # ConvNeXt-Tiny with 8 tags (step 12)
EXTRA_FEATURES = DATA_ROOT / "processed" / "extra_features.csv"  # text + photo embeddings (step 13)
DESCRIPTIONS_EN = DATA_PROCESSED / "descriptions_english.csv"  # every description in English (step 23)
ENGLISH_TEXT_FEATURES = DATA_ROOT / "processed" / "text_english_features.csv"  # English-only topics (step 22)
TEXT_ENCODER = MODELS / "text_encoder.joblib"
TEXT_ENCODER_EN = MODELS / "text_encoder_english.joblib"  # English-only topics (step 22)
IMAGE_PCA = MODELS / "image_pca.joblib"

# Reproducibility: every random step uses this seed
SEED = 42

# Target variable
TARGET = "AdoptionSpeed"
SPEED_LABELS = {
    0: "Same day",
    1: "1-7 days",
    2: "8-30 days",
    3: "31-90 days",
    4: "Not adopted after 100 days",
}

# Coded columns in the Adoption Prediction data (from the Kaggle data description)
CODE_MAPS = {
    "Gender": {1: "Male", 2: "Female", 3: "Mixed group"},
    "MaturitySize": {0: "Not specified", 1: "Small", 2: "Medium", 3: "Large", 4: "Extra large"},
    "FurLength": {0: "Not specified", 1: "Short", 2: "Medium", 3: "Long"},
    "Vaccinated": {1: "Yes", 2: "No", 3: "Not sure"},
    "Dewormed": {1: "Yes", 2: "No", 3: "Not sure"},
    "Sterilized": {1: "Yes", 2: "No", 3: "Not sure"},
    "Health": {0: "Not specified", 1: "Healthy", 2: "Minor injury", 3: "Serious injury"},
}

# Photo-quality tags from the Pawpularity data used by the photo model.
# Face/Eyes = visible; Near = pet fills the frame; Blur/Occlusion/Human = problems.
PHOTO_TAGS = ["Face", "Eyes", "Near", "Blur", "Occlusion", "Human"]
# Final model (step 12) adds two more official tags:
#   Subject Focus = pet stands out against an uncluttered background, not too close / far
#   Group         = more than one pet in the photo
PHOTO_TAGS_FULL = PHOTO_TAGS + ["Subject Focus", "Group"]
TAG_NAMES = {"Subject Focus": "Focus"}  # shorter display names

for folder in (DATA_PROCESSED, REPORTS, FIGURES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)