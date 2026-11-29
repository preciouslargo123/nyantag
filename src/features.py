"""Extra adoption features that can also be computed for a NEW listing in the app:
description text statistics, description topics (TF-IDF + SVD) and photo embeddings (+ PCA).

Kaggle also supplies Google sentiment scores and Google Vision labels, but the app could not
produce those for a new listing without paid Google APIs, so they are deliberately not used.
"""
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

TEXT_STATS = ["desc_chars", "desc_sentences", "desc_exclaims", "desc_upper_ratio", "desc_non_ascii_ratio"]
N_TEXT_TOPICS = 20
N_IMAGE_COMPONENTS = 16
TEXT_TOPICS = [f"text_topic_{i}" for i in range(N_TEXT_TOPICS)]
EN_TOPICS = [f"text_en_topic_{i}" for i in range(N_TEXT_TOPICS)]  # English-only topics (step 22)
IMAGE_COMPONENTS = [f"img_emb_{i}" for i in range(N_IMAGE_COMPONENTS)]


# Descriptions edited AFTER the cat was adopted ("Thank you for adoption", "already adopted"). PetFinder
# kept these listings, so a few past listings say the cat is gone. Used to keep them out of the app's demo.
ADOPTED_TEXT = re.compile(
    r"\b(?:has|have|had)\s+(?:already\s+)?been\s+(?:already\s+)?adopted\b"
    r"|\b(?:is|are|was|were)\s+(?:already\s+|now\s+|successfully\s+)?adopted\b(?!\s+(?:before|previously|together))"
    r"|\b(?:already|successfully)\s+adopted\b|(?<!be\s)\badopted\s+(?:by|on)\b"
    r"|\bthank(?:s|\s+you)\s+(?:so\s+much\s+)?for\s+(?:the\s+)?adopt(?:ion|ing)\b"
    r"|\b(?:dah|sudah|telah)\s+(?:di)?adopt", re.IGNORECASE)


def says_adopted(text) -> bool:
    return bool(ADOPTED_TEXT.search(str(text))) if isinstance(text, str) else False


# "Wanted" posts: someone LOOKING for a cat to adopt, not offering one ("I am looking for a little
# kitten to adopt ... whatsapp me if you have one"). Also kept out of the app's demo.
WANTED_TEXT = re.compile(
    r"\b(?:i|we)\s+(?:am\s+|are\s+|'m\s+|'re\s+)?(?:looking|searching)\s+for\s+(?:a\s+|an\s+|some\s+)?(?:\w+\s+){0,2}"
    r"(?:kitten|cat|kitty)s?\s+to\s+(?:adopt|buy|keep)\b"
    r"|\b(?:i|we)\s+(?:want|would\s+like|wish)\s+to\s+(?:adopt|buy)\s+(?:a\s+|an\s+)?(?:\w+\s+){0,2}(?:kitten|cat|kitty)"
    r"|\bif\s+you\s+have\s+(?:one|a\s+(?:kitten|cat))\s+(?:for|to)\s+(?:adoption|give)", re.IGNORECASE)


def not_for_adoption(text) -> bool:
    """True for descriptions saying the cat is already adopted, or posts looking FOR a cat."""
    return isinstance(text, str) and bool(ADOPTED_TEXT.search(text) or WANTED_TEXT.search(text))


def text_stats(descriptions) -> pd.DataFrame:
    """Simple, explainable statistics of each description."""
    rows = []
    for text in pd.Series(descriptions).fillna("").astype(str):
        letters = [c for c in text if c.isalpha()]
        rows.append({
            "desc_chars": len(text),
            "desc_sentences": len(re.findall(r"[.!?]+", text)) or (1 if text.strip() else 0),
            "desc_exclaims": text.count("!"),
            "desc_upper_ratio": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
            # Malay is written in Latin letters; this mainly catches Chinese text
            "desc_non_ascii_ratio": sum(ord(c) > 127 for c in text) / len(text) if text else 0.0,
        })
    return pd.DataFrame(rows, columns=TEXT_STATS)


class TextEncoder:
    """TF-IDF word and word-pair weights compressed into a few 'topics' with truncated SVD.
    Fitted on TRAINING descriptions only."""

    def fit(self, texts):
        texts = pd.Series(texts).fillna("").astype(str)
        self.tfidf = TfidfVectorizer(min_df=5, max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
                                     stop_words="english", strip_accents="unicode")
        matrix = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(N_TEXT_TOPICS, matrix.shape[1] - 1), random_state=42)
        self.svd.fit(matrix)
        return self

    def transform(self, texts) -> pd.DataFrame:
        texts = pd.Series(texts).fillna("").astype(str)
        values = self.svd.transform(self.tfidf.transform(texts))
        out = np.full((len(texts), N_TEXT_TOPICS), 0.0)
        out[:, :values.shape[1]] = values
        return pd.DataFrame(out, columns=TEXT_TOPICS)

    def top_words(self, n=8):
        """The words that define each topic (for the report)."""
        vocab = np.array(self.tfidf.get_feature_names_out())
        return {f"text_topic_{i}": list(vocab[np.argsort(-comp)[:n]]) for i, comp in enumerate(self.svd.components_)}


# ----------------------------------------------------------------------- English-only text (step 22)
# Pet-care words that general English word lists miss (often British spellings or shelter jargon).
PET_WORDS = {
    "sterilised", "sterilized", "sterilise", "sterilize", "sterilisation", "sterilization", "spayed", "spay",
    "neutered", "neuter", "dewormed", "dewormer", "deworming", "deworm", "vaccinated", "vaccination", "vaccinations",
    "vaccine", "vaccines", "deflead", "defleaed", "flea", "fleas", "litter", "littered", "kitten", "kittens",
    "kitty", "kitties", "tabby", "calico", "tortoiseshell", "tuxedo", "purr", "purrs", "purring", "meow",
    "meows", "playful", "cuddly", "affectionate", "adoptable", "adopter", "adopters", "fosterer", "rehome",
    "rehoming", "rehomed", "furball", "kibble", "microchipped", "microchip",
}
# Words that point to Malaysia (places, currency) or are common Malay words that also appear in English lists.
LOCAL_WORDS = {
    "malaysia", "malaysian", "rm", "ringgit", "kl", "kuala", "lumpur", "selangor", "penang", "pinang", "johor",
    "klang", "ipoh", "melaka", "malacca", "kedah", "perak", "pahang", "sabah", "sarawak", "kelantan", "terengganu",
    "perlis", "putrajaya", "labuan", "seremban", "kajang", "petaling", "jaya", "subang", "shah", "alam", "cheras",
    "puchong", "kepong", "ampang", "bangsar", "dan", "ada", "yang", "ini", "itu", "tak", "nak", "je", "lah",
    "la", "pun", "kat", "dia", "ni", "tu", "dah", "jom",
}


def english_words(size=60000):
    """English vocabulary for the filter (needs the wordfreq package only when building it)."""
    from wordfreq import top_n_list
    return (set(top_n_list("en", size)) | PET_WORDS) - LOCAL_WORDS


class EnglishFilter:
    """Lower-cases a description and keeps only English words (drops Malay words, Chinese text and
    Malaysian place names). The word list is stored inside, so the app does not need wordfreq."""

    def __init__(self, words):
        self.words = frozenset(words)

    def __call__(self, text):
        tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", str(text).lower())
        return " ".join(t for t in tokens if t in self.words)


class EnglishTextEncoder(TextEncoder):
    """The same TF-IDF + SVD topics, but built from the English words of each description only,
    so the topics carry no Malay vocabulary or Malaysian place names. Fitted on TRAINING descriptions."""

    columns = EN_TOPICS

    def fit(self, texts, words=None):
        texts = pd.Series(texts).fillna("").astype(str)
        self.filter = EnglishFilter(words if words is not None else english_words())
        self.tfidf = TfidfVectorizer(min_df=5, max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
                                     stop_words="english", preprocessor=self.filter)
        matrix = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(N_TEXT_TOPICS, matrix.shape[1] - 1), random_state=42)
        self.svd.fit(matrix)
        return self

    def transform(self, texts) -> pd.DataFrame:
        out = super().transform(texts)
        out.columns = EN_TOPICS
        return out

    def english_share(self, texts):
        """Share of each description's words that are kept as English (for the report)."""
        shares = []
        for text in pd.Series(texts).fillna("").astype(str):
            words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
            shares.append(len(self.filter(text).split()) / len(words) if words else 0.0)
        return np.array(shares)

    def top_words(self, n=8):
        return {k.replace("text_topic", "text_en_topic"): v for k, v in super().top_words(n).items()}