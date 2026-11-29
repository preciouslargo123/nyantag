"""Shared code for the adoption-speed models (used by scripts 06 and 08 and by the app).

Keeping the model class here (not inside a script) means a saved model file can be loaded
from any script or from the Streamlit app.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

PHOTO_FEATURES = config.DATA_PROCESSED / "photo_features.csv"
T = config.TARGET
CLASSES = [0, 1, 2, 3, 4]

NUMERIC = ["Age", "Fee", "PhotoAmt", "VideoAmt", "Quantity", "desc_words", "color_count",
           "MaturitySize", "FurLength", "Health", "has_name", "is_free", "is_group_listing",
           "has_video", "is_domestic_breed", "fully_vet_checked"]
CATEGORICAL = ["Gender", "Vaccinated", "Dewormed", "Sterilized", "breed_group", "color_main", "state"]

# Baseline LightGBM settings (common defaults; the tuning script searches around these)
DEFAULT_LGBM_PARAMS = {
    "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.8,
    "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0, "max_depth": -1,
}


def english_descriptions(df):
    """Replace each Description with its English version from step 23 (if that step has been run),
    and recompute the word count from it. Listings not in the file keep their original text."""
    if not config.DESCRIPTIONS_EN.exists() or "Description" not in df.columns:
        return df
    en = pd.read_csv(config.DESCRIPTIONS_EN, usecols=["PetID", "description_en"])
    english = dict(zip(en["PetID"], en["description_en"].fillna("")))
    missing = (~df["PetID"].isin(english)).sum()
    if missing:
        print(f"Warning: {missing} descriptions are not translated yet; run scripts/23_translate_descriptions.py")
    df = df.copy()
    df["Description"] = [english.get(p, d) for p, d in zip(df["PetID"], df["Description"])]
    if "desc_words" in df.columns:
        df["desc_words"] = df["Description"].fillna("").astype(str).str.split().str.len().astype(int)
    return df


def load_data():
    """cats_clean.csv + breed grouping + every extra feature group that has been built.

    Returns (data, groups, top_breeds); groups maps a feature group to its columns:
      rescuer : rescuer activity (step 2)          photo : photo-quality tag scores (step 5)
      text    : description statistics + topics   image : photo embeddings (step 13)
    """
    from src.features import IMAGE_COMPONENTS, TEXT_STATS, TEXT_TOPICS, text_stats
    if not config.CATS_CLEAN.exists():
        sys.exit("cats_clean.csv not found. Run scripts/02_clean_adoption.py first.")
    df = pd.read_csv(config.CATS_CLEAN)
    df = df[~df["PetID"].isin(config.EXCLUDED_PETS)].reset_index(drop=True)  # dogs listed as cats
    df = english_descriptions(df)  # English versions of Malay / Chinese descriptions (step 23)
    top = df.loc[df["split"] == "train", "breed_main"].value_counts().head(10).index
    df["breed_group"] = df["breed_main"].where(df["breed_main"].isin(top), "Other")
    groups = {"rescuer": ["rescuer_listings"] if "rescuer_listings" in df.columns else [],
              "text": [], "photo": [], "image": []}
    if PHOTO_FEATURES.exists():
        photo = pd.read_csv(PHOTO_FEATURES)
        groups["photo"] = [c for c in photo.columns if c.startswith("photo_")]
        df = df.merge(photo[["PetID"] + groups["photo"]], on="PetID", how="left")
    if config.EXTRA_FEATURES.exists():
        extra = pd.read_csv(config.EXTRA_FEATURES)
        groups["text"] = [c for c in TEXT_STATS + TEXT_TOPICS if c in extra.columns]
        groups["image"] = [c for c in IMAGE_COMPONENTS if c in extra.columns]
        df = df.merge(extra[["PetID"] + groups["text"] + groups["image"]], on="PetID", how="left")
        if config.DESCRIPTIONS_EN.exists():  # description statistics from the English text, as in the app
            stats = text_stats(df["Description"])
            for col in TEXT_STATS:
                if col in df.columns:
                    df[col] = stats[col].to_numpy()
    groups["text_en"] = []
    if config.ENGLISH_TEXT_FEATURES.exists():  # English-only topics (step 22); not part of feature_sets()
        en = pd.read_csv(config.ENGLISH_TEXT_FEATURES)
        groups["text_en"] = [c for c in en.columns if c.startswith("text_en_topic_")]
        df = df.merge(en[["PetID"] + groups["text_en"]], on="PetID", how="left")
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df, groups, list(top)


GROUP_LABELS = {"rescuer": "+ rescuer activity", "text": "+ description text",
                "photo": "+ photo quality tags", "image": "+ photo embeddings"}


def feature_sets(groups):
    """Feature sets to compare: listing details alone, + each extra group, and everything together."""
    sets = {"Listing details only": list(NUMERIC)}
    available = [g for g in GROUP_LABELS if groups.get(g)]
    for g in available:
        sets[GROUP_LABELS[g]] = NUMERIC + groups[g]
    if len(available) > 1:
        sets["All features"] = NUMERIC + [c for g in available for c in groups[g]]
    return sets


def sklearn_pipeline(model, numeric, scale, categorical=None):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20),
         list(CATEGORICAL if categorical is None else categorical)),
    ])
    return Pipeline([("prep", pre), ("model", model)])


class LGBMModel:
    """LightGBM with early stopping on a validation set and native categorical handling."""

    def __init__(self, numeric, params=None, categorical=None):
        self.numeric = numeric
        self.categorical = list(CATEGORICAL if categorical is None else categorical)
        self.columns = numeric + self.categorical
        self.params = {**DEFAULT_LGBM_PARAMS, **(params or {})}

    @property
    def cats(self):  # models saved before step 22 have no 'categorical' attribute
        return getattr(self, "categorical", CATEGORICAL)

    def _frame(self, X):
        out = X[self.columns].copy()
        for col in self.cats:
            known = self.categories[col]
            # A value never seen in training becomes missing
            out[col] = pd.Categorical(out[col].where(out[col].isin(known)), categories=known)
        return out

    def fit(self, X, y, X_val, y_val):
        import lightgbm as lgb
        self.categories = {c: sorted(X[c].unique()) for c in self.cats}
        settings = {"random_state": config.SEED, **self.params}  # params may set its own random_state
        self.model = lgb.LGBMClassifier(objective="multiclass", n_estimators=3000, verbose=-1, **settings)
        self.model.fit(self._frame(X), y, eval_set=[(self._frame(X_val), y_val)],
                       callbacks=[lgb.early_stopping(150, verbose=False)])
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._frame(X))

    def score(self, X):
        """Expected adoption-speed score (0-4); cut-offs turn it into a class."""
        return expected_score(self.predict_proba(X))

    def risk(self, X):
        """Long-stay risk: probability of 'not adopted after 100 days'."""
        return self.predict_proba(X)[:, 4]


class LGBMRegModel(LGBMModel):
    """LightGBM that predicts adoption speed as a number (0-4) instead of 5 separate classes.
    Top Kaggle solutions used this: being off by one class costs less than being off by three."""

    def fit(self, X, y, X_val, y_val):
        import lightgbm as lgb
        self.categories = {c: sorted(X[c].unique()) for c in self.cats}
        settings = {"random_state": config.SEED, **self.params}
        self.model = lgb.LGBMRegressor(objective="regression", n_estimators=3000, verbose=-1, **settings)
        self.model.fit(self._frame(X), y, eval_set=[(self._frame(X_val), y_val)],
                       callbacks=[lgb.early_stopping(150, verbose=False)])
        return self

    def predict_proba(self, X):
        raise AttributeError("a regression model gives a score, not class probabilities")

    def score(self, X):
        return self.model.predict(self._frame(X))

    def risk(self, X):
        return self.score(X)  # higher predicted score = slower adoption


class SeedAverage:
    """Average of the same model trained with different random seeds (steadier predictions)."""

    def __init__(self, members):
        self.members = members
        self.numeric = members[0].numeric

    def score(self, X):
        return np.mean([m.score(X) for m in self.members], axis=0)

    def risk(self, X):
        return np.mean([m.risk(X) for m in self.members], axis=0)

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)


class SklearnMember:
    """A scikit-learn pipeline with the 'numeric' attribute the blend and the app expect (step 20)."""

    def __init__(self, pipe, numeric):
        self.pipe, self.numeric = pipe, numeric

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)


class CatBoostMember:
    """CatBoost: boosted trees like LightGBM, but it builds symmetric trees and turns categories
    (breed, state, colour...) into numbers with ordered target statistics, so it makes different
    mistakes. Early stopping on the validation set, like the LightGBM model (step 20)."""

    def __init__(self, numeric, params=None, categorical=None):
        self.numeric = numeric
        self.categorical = list(CATEGORICAL if categorical is None else categorical)
        self.columns = numeric + self.categorical
        self.params = {"iterations": 3000, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 3.0,
                       **(params or {})}

    def _frame(self, X):
        out = X[self.columns].copy()
        for col in getattr(self, "categorical", CATEGORICAL):
            out[col] = out[col].astype(str)
        return out

    def fit(self, X, y, X_val, y_val):
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier(loss_function="MultiClass", random_seed=config.SEED, verbose=False,
                                        od_type="Iter", od_wait=150, use_best_model=True,
                                        cat_features=getattr(self, "categorical", CATEGORICAL),
                                        allow_writing_files=False, **self.params)
        self.model.fit(self._frame(X), y, eval_set=(self._frame(X_val), y_val))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._frame(X))


class ModelBlend:
    """Average of the class probabilities of different kinds of models (step 20).
    The first member is the tuned LightGBM, so step 18 can still explain it with SHAP."""

    def __init__(self, members, names):
        self.members, self.names = members, names
        self.numeric = members[0].numeric

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def score(self, X):
        return expected_score(self.predict_proba(X))

    def risk(self, X):
        return self.predict_proba(X)[:, 4]


def build_models(numeric):
    return {
        "Baseline (most common class)": sklearn_pipeline(DummyClassifier(strategy="most_frequent"), numeric, False),
        "Logistic regression": sklearn_pipeline(
            LogisticRegression(max_iter=2000, C=0.5, random_state=config.SEED), numeric, True),
        "Random forest": sklearn_pipeline(
            RandomForestClassifier(n_estimators=500, min_samples_leaf=5, n_jobs=-1,
                                   random_state=config.SEED), numeric, False),
        "LightGBM": LGBMModel(numeric),
    }


def qwk(y_true, y_pred):
    with np.errstate(invalid="ignore", divide="ignore"):
        value = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    return 0.0 if np.isnan(value) else value  # a constant prediction scores 0


def expected_score(proba):
    return proba @ np.arange(proba.shape[1])


def apply_cuts(score, cuts):
    return np.digitize(score, cuts)


def tune_cuts(score, y, rounds=4, metric=None):
    """Find 4 cut-offs on the expected score that maximise QWK (coordinate search on val).
    metric: another score(y_true, y_pred) to maximise instead, e.g. accuracy (step 20 --target accuracy)."""
    metric = metric or qwk
    cuts = np.array([0.5, 1.5, 2.5, 3.5])
    for _ in range(rounds):
        for i in range(4):
            low = cuts[i - 1] + 1e-3 if i > 0 else 0.0
            high = cuts[i + 1] - 1e-3 if i < 3 else 4.0
            if high <= low:
                continue
            grid = np.linspace(low, high, 80)
            cuts[i] = max(grid, key=lambda c: metric(y, apply_cuts(score, np.r_[cuts[:i], c, cuts[i + 1:]])))
    return cuts


def metrics(y, pred, proba):
    long_stay = (y == 4).astype(int)
    return {"qwk": qwk(y, pred), "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "long_stay_auc": roc_auc_score(long_stay, proba[:, 4]) if long_stay.any() else np.nan}