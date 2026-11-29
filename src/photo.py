"""Shared photo-quality code: load the trained networks, score photos, compute classic image
measures, and apply the chosen combination (used by scripts 05 and 10 and by the app)."""

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import config

MEASURES = ["log_sharpness", "brightness", "contrast", "log_pixels"]


# ------------------------------------------------------------------------------- networks
def load_network(path, device):
    """Load a saved photo network (EfficientNet-B0 or ConvNeXt-Tiny) with its settings."""
    import timm
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(ckpt["tags"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tfm = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, tfm, ckpt


class _Images(Dataset):
    def __init__(self, items, tfm):
        self.items, self.tfm = list(items), tfm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        image = item if isinstance(item, Image.Image) else Image.open(item)
        return self.tfm(image.convert("RGB"))


@torch.no_grad()
def predict_probs(model, tfm, items, device, batch_size=64, workers=0, progress=False, tta=False):
    """Tag probabilities for a list of image paths or PIL images -> array (n_images, n_tags).

    tta=True (test-time augmentation): each photo is also scored as a mirror image and the two
    predictions are averaged, which smooths out small, position-dependent errors.
    """
    loader = DataLoader(_Images(items, tfm), batch_size=batch_size, num_workers=workers)
    out = []
    for i, x in enumerate(loader, 1):
        x = x.to(device)
        prob = torch.sigmoid(model(x).float())
        if tta:
            prob = (prob + torch.sigmoid(model(torch.flip(x, dims=[3])).float())) / 2
        out.append(prob.cpu().numpy())
        if progress and i % 20 == 0:
            print(f"  scored {min(i * batch_size, len(items)):,} photos")
    return np.concatenate(out) if out else np.zeros((0, 0))


# ------------------------------------------------------------------------ classic measures
def image_measures(item):
    """Classic image-processing measures for one photo.

    log_sharpness: variance of the Laplacian (edge strength); low values mean a blurry photo
    brightness / contrast: mean and spread of grey levels (0-1)
    log_pixels: image resolution; small, low-resolution photos often look soft
    """
    image = item if isinstance(item, Image.Image) else Image.open(item)
    gray = image.convert("L")
    width, height = gray.size
    gray.thumbnail((512, 512))  # same scale for every photo, so sharpness is comparable
    a = np.asarray(gray, dtype=np.float32) / 255.0
    lap = ndimage.laplace(a)
    return [float(np.log(lap.var() + 1e-8)), float(a.mean()), float(a.std()), float(np.log(width * height))]


def measures_matrix(items):
    return np.array([image_measures(i) for i in items], dtype=np.float32)


# Background-clutter measures for the Focus tag ("pet stands out against an uncluttered
# background"). The photo is split into a centre box (middle half of width and height, where the
# pet usually is) and the border around it (mostly background).
CLUTTER = ["center_sharpness", "border_sharpness", "sharpness_gap", "border_edge_density",
           "edge_density_gap", "border_colour_spread", "subject_colour_contrast", "border_entropy"]


def clutter_measures(item):
    """center/border_sharpness: edge strength (log Laplacian variance) in each region
    sharpness_gap: centre minus border; high when the pet is sharp and the background soft
    border_edge_density: share of strong edges in the border (busy background = many edges)
    edge_density_gap: centre minus border edge density
    border_colour_spread: colour variety in the border (plain wall = low)
    subject_colour_contrast: colour difference between centre and border (pet stands out = high)
    border_entropy: variety of grey levels in the border
    """
    image = item if isinstance(item, Image.Image) else Image.open(item)
    rgb = image.convert("RGB")
    rgb.thumbnail((512, 512))
    a = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = a.mean(axis=2)
    h, w = gray.shape
    center = np.zeros((h, w), dtype=bool)
    center[h // 4: h - h // 4, w // 4: w - w // 4] = True
    border = ~center
    lap = ndimage.laplace(gray)
    edges = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)) > 0.25
    sharp_c = float(np.log(lap[center].var() + 1e-8))
    sharp_b = float(np.log(lap[border].var() + 1e-8))
    dens_c, dens_b = float(edges[center].mean()), float(edges[border].mean())
    hist, _ = np.histogram(gray[border], bins=32, range=(0, 1))
    p = hist / max(hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    return [sharp_c, sharp_b, sharp_c - sharp_b, dens_b, dens_c - dens_b,
            float(a[border].std(axis=0).mean()),
            float(np.linalg.norm(a[center].mean(axis=0) - a[border].mean(axis=0))), entropy]


def clutter_matrix(items):
    return np.array([clutter_measures(i) for i in items], dtype=np.float32)


def focus_inputs(probs, items, use_clutter):
    """Inputs for the Focus stacking model (step 14): the network's logits for all tags, plus
    (optionally) the classic image measures and the background-clutter measures."""
    parts = [logit(probs)]
    if use_clutter:
        items = list(items)
        parts += [measures_matrix(items), clutter_matrix(items)]
    return np.column_stack(parts)


# ---------------------------------------------------------------------------- thresholds
def tune_thresholds(prob, true, tags):
    """Per tag, the probability cut-off with the best F1 on the given (validation) photos."""
    grid = np.linspace(0.05, 0.95, 19)
    best = {}
    for j, tag in enumerate(tags):
        scores = [f1_score(true[:, j], prob[:, j] >= t, zero_division=0) for t in grid]
        best[tag] = float(grid[int(np.argmax(scores))])
    return best


def score_tags(prob, true, thresholds, tags):
    """Precision, recall, F1 and AUC per tag."""
    import pandas as pd
    rows = []
    for j, tag in enumerate(tags):
        pred = prob[:, j] >= thresholds[tag]
        both = len(np.unique(true[:, j])) == 2
        rows.append({"tag": tag, "threshold": thresholds[tag],
                     "precision": precision_score(true[:, j], pred, zero_division=0),
                     "recall": recall_score(true[:, j], pred, zero_division=0),
                     "f1": f1_score(true[:, j], pred, zero_division=0),
                     "auc": roc_auc_score(true[:, j], prob[:, j]) if both else np.nan,
                     "positives": int(true[:, j].sum())})
    return pd.DataFrame(rows)


def macro_f1(prob, true, thresholds, tags):
    cut = np.array([thresholds[t] for t in tags])
    return f1_score(true, prob >= cut, average="macro", zero_division=0)


@torch.no_grad()
def embed(model, tfm, items, device, batch_size=64, workers=0):
    """The network's internal photo description (pooled features before the last layer)."""
    loader = DataLoader(_Images(items, tfm), batch_size=batch_size, num_workers=workers)
    out = []
    for x in loader:
        feats = model.forward_head(model.forward_features(x.to(device)), pre_logits=True)
        out.append(feats.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------------------ ensemble
def stack_features(member_probs, measures, j):
    """Inputs for tag j's stacking model: each network's logit for that tag + the image measures."""
    return np.column_stack([logit(p[:, j]) for p in member_probs] + [measures])


class PhotoChecker:
    """The chosen photo model from step 10 (or the EfficientNet alone if step 10 was not run)."""

    def __init__(self, device=None):
        import joblib
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if config.PHOTO_ENSEMBLE.exists():
            self.bundle = joblib.load(config.PHOTO_ENSEMBLE)
        else:
            ckpt = torch.load(config.PHOTO_MODEL, map_location="cpu", weights_only=False)
            self.bundle = {"method": "single", "members": [config.PHOTO_MODEL.name], "tags": ckpt["tags"],
                           "thresholds": ckpt["thresholds"], "name": "EfficientNet-B0"}
        self.tags = self.bundle["tags"]
        self.thresholds = self.bundle["thresholds"]
        self.networks = [load_network(config.MODELS / name, self.device) for name in self.bundle["members"]]
        # Step 14 may add a better Focus check. It is used only with refine=True (the app), so the
        # photo features for the adoption model (step 5) stay exactly as the model was trained on.
        self.focus_refiner = self.bundle.get("focus_refiner")
        self.refined_thresholds = dict(self.thresholds)
        if self.focus_refiner:
            self.refined_thresholds["Subject Focus"] = self.focus_refiner["threshold"]

    @property
    def name(self):
        name = self.bundle.get("name", self.bundle["method"])
        return name + (" + TTA" if self.bundle.get("tta") else "")

    def predict(self, items, batch_size=64, workers=0, progress=False, refine=False):
        """Tag probabilities. refine=True applies the step-14 Focus improvement (for the app)."""
        items = list(items)
        tta = self.bundle.get("tta", False)
        member_probs = [predict_probs(m, t, items, self.device, batch_size, workers, progress, tta)
                        for m, t, _ in self.networks]
        method = self.bundle["method"]
        if method == "single":
            probs = member_probs[0]
        elif method == "average":
            probs = np.mean(member_probs, axis=0)
        else:
            measures = measures_matrix(items)
            probs = np.column_stack([self.bundle["stackers"][tag].predict_proba(stack_features(member_probs, measures, j))[:, 1]
                                     for j, tag in enumerate(self.tags)])
        r = self.focus_refiner
        if refine and r and r["model"] is not None:
            probs = probs.copy()
            probs[:, self.tags.index("Subject Focus")] = r["model"].predict_proba(
                focus_inputs(probs, items, r["use_clutter"]))[:, 1]
        return probs

    def flags(self, probs, refined=False):
        """Yes/no per tag using the tuned thresholds (refined=True for probabilities from refine=True)."""
        cut = self.refined_thresholds if refined else self.thresholds
        return {tag: bool(probs[j] >= cut[tag]) for j, tag in enumerate(self.tags)}