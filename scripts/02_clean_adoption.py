"""Step 2: clean the PetFinder.my Adoption Prediction data and keep cats only.

Outputs:
  data/processed/cats_clean.csv   cleaned cat listings with engineered features and a 'split' column
  reports/cleaning_log.md         every cleaning step and how many rows it kept
  reports/data_dictionary.md      every column in cats_clean.csv explained

Run:  python scripts/02_clean_adoption.py            (split grouped by rescuer, recommended)
      python scripts/02_clean_adoption.py --split random
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

LOG: list[dict] = []


def log(step: str, df: pd.DataFrame, detail: str = "") -> None:
    LOG.append({"step": step, "rows": len(df), "detail": detail})
    print(f"[{len(df):>6} rows] {step}" + (f" - {detail}" if detail else ""))


def find_file(name: str) -> Path:
    matches = sorted(config.ADOPTION_RAW.rglob(name))
    # The competition ships test/test.csv too; prefer the file inside a 'train' folder or the root
    matches = [m for m in matches if "test" not in m.parent.name.lower()]
    if not matches:
        sys.exit(f"Could not find {name} under {config.ADOPTION_RAW}. Run scripts/01_download_data.py first.")
    return matches[0]


# Names that mean "no real name" (checked case-insensitively against the whole name)
PLACEHOLDER_NAME = re.compile(
    r"^\s*(no\s*name(\s*yet)?|unknown|unnamed|nameless|not\s*named(\s*yet)?|none|nil|n/?a|-+|\?+|tba|tbc)\s*$",
    re.IGNORECASE,
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\+?\d[\d\s\-]{7,}\d")


def mask_contacts(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    return PHONE.sub("[PHONE]", text)


def age_group(months: float) -> str:
    if months <= 3:
        return "Kitten (0-3 mo)"
    if months <= 12:
        return "Young (4-12 mo)"
    if months <= 72:
        return "Adult (1-6 yr)"
    return "Senior (over 6 yr)"


def make_splits(df: pd.DataFrame, how: str) -> pd.Series:
    """About 70/15/15 train/validation/test, stratified by AdoptionSpeed.

    'group' keeps every listing from the same rescuer in one split. Rescuers write
    similar listings, so a random split lets the model 'recognise' a rescuer and
    look more accurate than it really is.
    """
    y = df[config.TARGET].to_numpy()
    idx = np.arange(len(df))
    split = np.full(len(df), "train", dtype=object)
    if how == "group":
        groups = df["rescuer_code"].to_numpy()
        outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=config.SEED)
        rest, test = next(outer.split(idx, y, groups))
        inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=config.SEED)
        tr, va = next(inner.split(rest, y[rest], groups[rest]))
    else:
        outer = StratifiedKFold(n_splits=7, shuffle=True, random_state=config.SEED)
        rest, test = next(outer.split(idx, y))
        inner = StratifiedKFold(n_splits=6, shuffle=True, random_state=config.SEED)
        tr, va = next(inner.split(rest, y[rest]))
    split[test] = "test"
    split[rest[va]] = "val"
    return pd.Series(split, index=df.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["group", "random"], default="group")
    args = parser.parse_args()

    train_csv = find_file("train.csv")
    breeds = pd.read_csv(find_file("breed_labels.csv"))
    colors = pd.read_csv(find_file("color_labels.csv"))
    states = pd.read_csv(find_file("state_labels.csv"))

    df = pd.read_csv(train_csv)
    log("Load Adoption Prediction train.csv", df, f"{df.shape[1]} columns, cats and dogs")

    df = df.drop_duplicates(subset="PetID")
    log("Remove duplicate PetIDs", df)

    # Rescuer activity: how many pets (cats AND dogs) each rescuer listed. Counted before filtering,
    # because a rescuer's dog listings also show how active they are. Uses no outcome information.
    rescuer_listings = df.groupby("RescuerID")["PetID"].count()

    df = df[df["Type"] == 2].copy()
    log("Keep cats only (Type = 2)", df)

    df = df[df[config.TARGET].between(0, 4)]
    log("Keep rows with a valid AdoptionSpeed (0-4)", df)

    # --- Map coded columns to readable names -------------------------------------------
    breed_map = dict(zip(breeds["BreedID"], breeds["BreedName"]))
    color_map = dict(zip(colors["ColorID"], colors["ColorName"]))
    state_map = dict(zip(states["StateID"], states["StateName"]))
    df["breed_main"] = df["Breed1"].map(breed_map).fillna("Unknown")
    df["breed_second"] = df["Breed2"].map(breed_map).fillna("None")
    df["color_main"] = df["Color1"].map(color_map).fillna("Unknown")
    df["color_count"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    df["state"] = df["State"].map(state_map).fillna("Unknown")
    for col, mapping in config.CODE_MAPS.items():
        df[col.lower() + "_label"] = df[col].map(mapping).fillna("Unknown")
    log("Map breed, color, state and coded columns to readable labels", df)

    # --- Missing values ------------------------------------------------------------------
    n_no_desc = int(df["Description"].isna().sum())
    df["Description"] = df["Description"].fillna("")
    n_no_name = int(df["Name"].isna().sum())
    df["Name"] = df["Name"].fillna("")
    log("Fill missing descriptions and names with empty text", df,
        f"{n_no_desc} missing descriptions, {n_no_name} missing names")

    # --- Engineered features (each with a stated reason; see data_dictionary.md) ----------
    df["has_name"] = (~df["Name"].str.match(PLACEHOLDER_NAME) & (df["Name"].str.strip() != "")).astype(int)
    df["desc_words"] = df["Description"].str.split().str.len().fillna(0).astype(int)
    df["is_free"] = (df["Fee"] == 0).astype(int)
    df["age_group"] = df["Age"].apply(age_group)
    df["is_group_listing"] = (df["Quantity"] > 1).astype(int)
    df["has_video"] = (df["VideoAmt"] > 0).astype(int)
    df["is_domestic_breed"] = df["breed_main"].str.contains("Domestic|Tabby|Mixed", case=False).astype(int)
    df["fully_vet_checked"] = ((df["Vaccinated"] == 1) & (df["Dewormed"] == 1) & (df["Sterilized"] == 1)).astype(int)
    df["rescuer_listings"] = df["RescuerID"].map(rescuer_listings).astype(int)
    log("Engineer features", df,
        "has_name, desc_words, is_free, age_group, is_group_listing, has_video, "
        "is_domestic_breed, color_count, fully_vet_checked, rescuer_listings")

    # --- Privacy -----------------------------------------------------------------------
    df["Description"] = df["Description"].map(mask_contacts)
    codes = {rid: f"R{i:05d}" for i, rid in enumerate(df["RescuerID"].unique())}
    df["rescuer_code"] = df["RescuerID"].map(codes)
    df = df.drop(columns=["Name", "RescuerID"])
    log("Protect privacy", df,
        "masked emails and phone numbers in descriptions; dropped names; replaced RescuerID with a neutral code")

    # --- Split ---------------------------------------------------------------------------
    df["split"] = make_splits(df, args.split)
    sizes = df["split"].value_counts(normalize=True).mul(100).round(1).to_dict()
    log(f"Split into train/val/test ({args.split})", df,
        ", ".join(f"{k} {v}%" for k, v in sizes.items()))

    df["adoption_speed_label"] = df[config.TARGET].map(config.SPEED_LABELS)
    df.to_csv(config.CATS_CLEAN, index=False)
    print(f"\nSaved {config.CATS_CLEAN} ({len(df)} cat listings)")

    # Class balance per split, to check the stratification worked
    balance = pd.crosstab(df["split"], df[config.TARGET], normalize="index").mul(100).round(1)
    print("\nAdoptionSpeed share (%) per split:\n", balance)

    write_log(balance, args.split)
    write_dictionary(df)


def table_md(table: pd.DataFrame) -> str:
    """Markdown table without extra packages."""
    header = "| " + " | ".join([str(table.index.name or "")] + [str(c) for c in table.columns]) + " |"
    rule = "| " + " | ".join(["---"] * (len(table.columns) + 1)) + " |"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(table.index, table.values)]
    return "\n".join([header, rule, *rows])


def write_log(balance: pd.DataFrame, split_how: str) -> None:
    lines = ["# Cleaning log", "", "| # | Step | Rows after | Detail |", "| --- | --- | --- | --- |"]
    for i, row in enumerate(LOG, 1):
        lines.append(f"| {i} | {row['step']} | {row['rows']} | {row['detail']} |")
    lines += ["", f"Split method: **{split_how}**.", "",
              "AdoptionSpeed share (%) per split:", "", table_md(balance)]
    (config.REPORTS / "cleaning_log.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {config.REPORTS / 'cleaning_log.md'}")


DICTIONARY = {
    "PetID": "Unique listing ID (used to find the listing's photos: <PetID>-1.jpg)",
    "Type": "Animal type (2 = cat; only cats are kept)",
    "Age": "Age in months when listed",
    "Breed1": "Primary breed code", "Breed2": "Secondary breed code (0 = none)",
    "Gender": "1 Male, 2 Female, 3 Mixed group of pets",
    "Color1": "Main color code", "Color2": "Second color code", "Color3": "Third color code",
    "MaturitySize": "Size at maturity (0 not specified to 4 extra large)",
    "FurLength": "Fur length (0 not specified, 1 short, 2 medium, 3 long)",
    "Vaccinated": "1 Yes, 2 No, 3 Not sure", "Dewormed": "1 Yes, 2 No, 3 Not sure",
    "Sterilized": "1 Yes, 2 No, 3 Not sure",
    "Health": "0 not specified, 1 healthy, 2 minor injury, 3 serious injury",
    "Quantity": "Number of pets in the listing",
    "Fee": "Adoption fee in Malaysian ringgit (0 = free)",
    "State": "Malaysian state code",
    "VideoAmt": "Number of videos uploaded", "PhotoAmt": "Number of photos uploaded",
    "Description": "Listing text, with emails and phone numbers masked",
    "AdoptionSpeed": "TARGET: 0 same day, 1 within 1-7 days, 2 within 8-30 days, 3 within 31-90 days, 4 not adopted after 100 days",
    "adoption_speed_label": "Readable version of AdoptionSpeed",
    "breed_main": "Primary breed name", "breed_second": "Secondary breed name",
    "color_main": "Main color name", "state": "State name",
    "gender_label": "Readable Gender", "maturitysize_label": "Readable MaturitySize",
    "furlength_label": "Readable FurLength", "vaccinated_label": "Readable Vaccinated",
    "dewormed_label": "Readable Dewormed", "sterilized_label": "Readable Sterilized",
    "health_label": "Readable Health",
    "has_name": "ENGINEERED: 1 if the cat has a real name (not blank or 'No Name'). Reason: a name may make a cat feel more personal to adopters",
    "desc_words": "ENGINEERED: word count of the description. Reason: more detail may build adopter trust",
    "is_free": "ENGINEERED: 1 if Fee = 0. Reason: cost is a common adoption barrier",
    "age_group": "ENGINEERED: Kitten, Young, Adult or Senior. Reason: kittens are often adopted faster; groups are easier to read than raw months",
    "is_group_listing": "ENGINEERED: 1 if the listing has more than one pet. Reason: adoption speed then covers the whole group",
    "has_video": "ENGINEERED: 1 if any video was uploaded. Reason: video may increase engagement",
    "is_domestic_breed": "ENGINEERED: 1 for domestic/tabby/mixed cats. Reason: pure breeds may attract more interest",
    "color_count": "ENGINEERED: number of listed colors (1-3)",
    "fully_vet_checked": "ENGINEERED: 1 if vaccinated, dewormed and sterilized. Reason: lower cost and risk for the adopter",
    "rescuer_listings": "ENGINEERED: number of pets (cats and dogs) this rescuer listed in the dataset. Reason: active rescue groups and one-off owners behave differently; uses no outcome information",
    "rescuer_code": "Neutral code replacing RescuerID (privacy); used to keep each rescuer in one split",
    "split": "train, val or test",
}


def write_dictionary(df: pd.DataFrame) -> None:
    lines = ["# Data dictionary: cats_clean.csv", "",
             "| Column | Type | Description | Example |", "| --- | --- | --- | --- |"]
    for col in df.columns:
        example = str(df[col].iloc[0])[:40].replace("|", "/").replace("\n", " ")
        lines.append(f"| {col} | {df[col].dtype} | {DICTIONARY.get(col, '')} | {example} |")
    (config.REPORTS / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {config.REPORTS / 'data_dictionary.md'}")


if __name__ == "__main__":
    main()