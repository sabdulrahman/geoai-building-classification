"""
rev_data.py - dataset indexing, metadata, grouped split, leakage checks,
Label Studio parsing (masks + inter-annotator kappa), segmentation
post-processing, and resolution estimates.

No PyTorch needed in this module.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ----------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------
CLASSES = [
    "Commercial",
    "High-Rise",
    "Hospital",
    "Industrial",
    "Multi-unit Residential",
    "School",
    "Single-unit Residential",
]
SHORT = {
    "Commercial": "Commercial",
    "High-Rise": "High",
    "Hospital": "Hospital",
    "Industrial": "Industrial",
    "Multi-unit Residential": "Multi",
    "School": "Schools",
    "Single-unit Residential": "Single",
}
CLASS_CODES = {
    "CO": "Commercial",
    "HB": "High-Rise",
    "HL": "Hospital",
    "IN": "Industrial",
    "MU": "Multi-unit Residential",
    "SC": "School",
    "SU": "Single-unit Residential",
}
CODE_OF = {v: k for k, v in CLASS_CODES.items()}
IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def text_to_class(s) -> str | None:
    """Map a folder name / annotation label to a canonical class name."""
    if s is None:
        return None
    t = str(s).strip().lower()
    if t.upper() in CLASS_CODES:
        return CLASS_CODES[t.upper()]
    rules = [
        ("comm", "Commercial"),
        ("high", "High-Rise"),
        ("hosp", "Hospital"),
        ("indus", "Industrial"),
        ("multi", "Multi-unit Residential"),
        ("school", "School"),
        ("single", "Single-unit Residential"),
    ]
    for k, v in rules:
        if k in t:
            return v
    return None


# ----------------------------------------------------------------------------
# Geography
# ----------------------------------------------------------------------------
REGION = {}
for _r, _states in {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
    "Territory": "PR GU VI AS MP",
}.items():
    for _s in _states.split():
        REGION[_s] = _r
US_STATES = set(REGION)

STATE_NAMES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Washington, D.C.": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
    "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI",
    "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
    "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "Puerto Rico": "PR",
}


def _reverse_geocode(lat_lon_list):
    """Optional offline state lookup (pip install reverse_geocoder)."""
    try:
        import reverse_geocoder as rg
    except Exception:
        return [None] * len(lat_lon_list)
    if not lat_lon_list:
        return []
    res = rg.search(lat_lon_list, mode=1, verbose=False)
    out = []
    for r in res:
        if r.get("cc") == "US":
            out.append(STATE_NAMES.get(r.get("admin1"), None))
        elif r.get("cc") in ("PR", "GU", "VI"):
            out.append(r["cc"])
        else:
            out.append(None)
    return out


# ----------------------------------------------------------------------------
# File names
# ----------------------------------------------------------------------------
def name_key(fn: str) -> str:
    """Normalised key used to join files with CSV rows (handles '.tif.tif')."""
    b = Path(str(fn).strip()).name
    while Path(b).suffix.lower() in IMG_EXT:
        b = b[: -len(Path(b).suffix)]
    return b.lower()


_FLOAT = re.compile(r"-?\d+\.\d+")
_TOKEN = re.compile(r"(?<![A-Za-z])([A-Z]{2})(?![A-Za-z])")


def parse_filename(fn: str, label: str):
    """Return (lat, lon, state) parsed from names such as
    '39.238709_-77.282424_CO_MD_121.tif', '25.75_-80.19_FL_HB_137.tif',
    '45.87_-96.62__IN_301.tif', '292__35.23_-80.84_MU__292.tif'."""
    stem = Path(fn).name
    while Path(stem).suffix.lower() in IMG_EXT:
        stem = stem[: -len(Path(stem).suffix)]
    nums = _FLOAT.findall(stem)
    lat = lon = None
    if len(nums) >= 2:
        lat, lon = float(nums[0]), float(nums[1])
        rest = stem[stem.find(nums[1]) + len(nums[1]):]
    else:
        rest = stem
    tokens = _TOKEN.findall(rest)
    state = None
    non_class = [t for t in tokens if t in US_STATES and t not in CLASS_CODES]
    if non_class:
        state = non_class[0]
    else:
        toks = list(tokens)
        own = CODE_OF.get(label)
        if own in toks:
            toks.remove(own)
        cand = [t for t in toks if t in US_STATES]
        if cand:
            state = cand[0]
    # many names drop the minus sign on longitude; all US states (excl. GU) are W
    if lon is not None and lon > 0 and state not in ("GU", "AS", "MP"):
        lon = -lon
    return lat, lon, state


# ----------------------------------------------------------------------------
# Metadata CSVs
# ----------------------------------------------------------------------------
def _norm_col(c: str):
    c = (c or "").replace("﻿", "").strip().lower()
    if not c:
        return None
    if c == "uid":
        return "uid"
    if "image" in c:
        return "image_name"
    if "updated" in c and ("coord" in c or "location" in c):
        return "updated_coords"
    if c.startswith("location_coord") or c.startswith("location coord"):
        return "coords"
    if c == "state":
        return "state"
    if "class" in c:
        return "class_code"
    if "zip" in c:
        return "zip"
    if c == "city":
        return "city"
    if c == "region":
        return "region_csv"
    if "location type" in c or "location_type" in c:
        return "location_type"
    if "zoom" in c:
        return "zoom"
    if "pixel" in c or "pixle" in c:
        return "pixel_per_side"
    return None


def read_metadata_csvs(data_root) -> pd.DataFrame:
    """Read every CSV under data_root, tolerating repeated header rows,
    BOMs, junk title rows and differing column names."""
    rows = []
    for f in sorted(Path(data_root).rglob("*.csv")):
        try:
            text = f.read_text(encoding="utf-8-sig", errors="ignore")
        except Exception:
            continue
        header = None
        for r in csv.reader(text.splitlines()):
            cells = [c.replace("﻿", "").strip() for c in r]
            low = [c.lower() for c in cells]
            if any(c == "uid" for c in low) and any("image" in c for c in low):
                header = [_norm_col(c) for c in cells]
                continue
            if header is None or not any(cells):
                continue
            d = {}
            for h, v in zip(header, cells):
                if h and v and h not in d:
                    d[h] = v
            if d.get("image_name"):
                d["source_csv"] = str(f.relative_to(data_root))
                rows.append(d)
    md = pd.DataFrame(rows)
    if md.empty:
        return md
    md["key"] = md["image_name"].map(name_key)
    md = md.groupby("key", as_index=False).first()
    return md


def _parse_coords(s):
    if not isinstance(s, str):
        return None, None
    nums = _FLOAT.findall(s)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None, None


# ----------------------------------------------------------------------------
# Index
# ----------------------------------------------------------------------------
def _md5(path, chunk=1 << 20):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def dedup_images(df, exclude_dirs=("removed",)):
    """Keep one copy of each byte-identical image (MD5). Images that also appear in an excluded folder
    (e.g. 'Removed') are dropped, as are images filed under two different classes. File-name keys are made
    unique afterwards. Prints an audit so the dataset count in the paper can be traced."""
    excl = {e.lower() for e in exclude_dirs}
    n0 = len(df)
    print(f"Hashing {n0} files (MD5) to remove exact duplicates...")
    df = df.copy()
    df["md5"] = [_md5(p) for p in df["path"]]
    df["_excluded_dir"] = df["folder"].map(lambda f: any(part.lower() in excl for part in Path(f).parts))
    bad_hash = set(df.loc[df["_excluded_dir"], "md5"])
    nlab = df.groupby("md5")["label"].nunique()
    conflict = set(nlab[nlab > 1].index)
    kept = df[~df["md5"].isin(bad_hash | conflict)]
    n_unique_all = df["md5"].nunique()
    kept = kept.sort_values("path").drop_duplicates("md5", keep="first").copy()
    dup = kept.groupby("key").cumcount()
    kept.loc[dup > 0, "key"] = kept.loc[dup > 0, "key"] + "__" + dup[dup > 0].astype(str)
    print(f"  files: {n0} | unique images: {n_unique_all} | in excluded folders ({', '.join(exclude_dirs)}): "
          f"{len(bad_hash)} | filed under two classes: {len(conflict)} | kept: {len(kept)}")
    DEDUP_AUDIT.update(files=n0, unique=n_unique_all, excluded=len(bad_hash), label_conflicts=len(conflict),
                       kept=len(kept))
    return kept.drop(columns=["_excluded_dir"]).reset_index(drop=True)


DEDUP_AUDIT = {}


def build_index(data_root, group_mode="grid", grid_deg=0.25, default_zoom=None,
                dedup=False, exclude_dirs=("removed",)) -> pd.DataFrame:
    data_root = Path(data_root)
    recs = []
    for p in sorted(data_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        rel = p.relative_to(data_root)
        label = None
        for part in rel.parts[:-1]:
            label = text_to_class(part)
            if label:
                break
        if label is None:
            continue
        recs.append({"path": str(p), "filename": p.name, "key": name_key(p.name),
                     "folder": str(rel.parent), "label": label})
    df = pd.DataFrame(recs)
    if df.empty:
        raise FileNotFoundError(f"No class folders with images found under {data_root}")
    if dedup:
        df = dedup_images(df, exclude_dirs=exclude_dirs)

    md = read_metadata_csvs(data_root)
    if not md.empty:
        df = df.merge(md, on="key", how="left")
    for c in ["coords", "updated_coords", "state", "city", "zoom", "pixel_per_side",
              "class_code", "source_csv", "location_type"]:
        if c not in df:
            df[c] = None

    lats, lons, states, conflicts = [], [], [], []
    for _, r in df.iterrows():
        flat, flon, fstate = parse_filename(r["filename"], r["label"])
        clat, clon = _parse_coords(r["updated_coords"])
        if clat is None:
            clat, clon = _parse_coords(r["coords"])
        lat = clat if clat is not None else flat
        lon = clon if clon is not None else flon
        if lon is not None and lon > 0 and (fstate not in ("GU", "AS", "MP")):
            lon = -lon
        cst = r["state"].strip().upper() if isinstance(r["state"], str) and r["state"].strip().upper() in US_STATES else None
        conflict = False
        if cst and fstate and cst != fstate:
            # e.g. a CSV row with the class and state columns swapped ("DE,IN")
            if cst in CLASS_CODES and fstate not in CLASS_CODES:
                st = fstate
            elif fstate in CLASS_CODES and cst not in CLASS_CODES:
                st = cst
            else:
                st, conflict = cst, True
        else:
            st = cst or fstate
        lats.append(lat)
        lons.append(lon)
        states.append(st)
        conflicts.append(conflict)
    df["lat"], df["lon"], df["state"] = lats, lons, states
    df["state_conflict"] = conflicts

    # reverse geocoding (offline) fills missing states and arbitrates conflicts
    ask = (df["state"].isna() | df["state_conflict"]) & df["lat"].notna()
    if ask.any():
        found = _reverse_geocode(list(zip(df.loc[ask, "lat"], df.loc[ask, "lon"])))
        found = pd.Series(found, index=df.index[ask])
        ok = found.notna()
        df.loc[found.index[ok], "state"] = found[ok]
        df.loc[found.index[ok], "state_conflict"] = False
    df["state"] = df["state"].fillna("UNK")
    df["region"] = df["state"].map(REGION).fillna("Unknown")
    df["zoom"] = pd.to_numeric(df["zoom"], errors="coerce")
    if default_zoom is not None:
        df["zoom"] = df["zoom"].fillna(default_zoom)
    df["pixel_per_side"] = pd.to_numeric(df["pixel_per_side"], errors="coerce")
    df["city"] = df["city"].where(df["city"].notna(), None)

    def grid_group(r):
        if r["lat"] is None or (isinstance(r["lat"], float) and math.isnan(r["lat"])):
            return f"{r['state']}_nogeo_{r['key']}"
        return f"{r['state']}_{math.floor(r['lat'] / grid_deg)}_{math.floor(r['lon'] / grid_deg)}"

    if group_mode == "city":
        df["group"] = [
            f"{r['state']}_{str(r['city']).strip().upper()}" if isinstance(r["city"], str) and r["city"].strip()
            else grid_group(r) for _, r in df.iterrows()
        ]
    else:
        df["group"] = [grid_group(r) for _, r in df.iterrows()]
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    return df.reset_index(drop=True)


def audit(df) -> dict:
    """Counts and consistency checks used to correct Tables 2 and 3."""
    out = {}
    out["n_images"] = len(df)
    out["per_class"] = df["label"].value_counts().reindex(CLASSES).fillna(0).astype(int)
    out["state_by_class"] = (pd.crosstab(df["state"], df["label"]).reindex(columns=CLASSES).fillna(0).astype(int))
    out["state_by_class"]["Total"] = out["state_by_class"].sum(1)
    out["metadata_coverage"] = pd.Series({
        "has_csv_row": df["source_csv"].notna().mean(),
        "has_state": (df["state"] != "UNK").mean(),
        "state_unresolved_conflict": df.get("state_conflict", pd.Series([False] * len(df))).mean(),
        "has_latlon": df["lat"].notna().mean(),
        "has_zoom": df["zoom"].notna().mean(),
        "has_pixel_per_side": df["pixel_per_side"].notna().mean(),
    }).round(3)
    dup = df[df.duplicated("key", keep=False)].sort_values("key")
    out["duplicate_names"] = dup[["key", "label", "path"]]
    rc = df.dropna(subset=["lat", "lon"]).copy()
    rc["ll"] = rc["lat"].round(4).astype(str) + "," + rc["lon"].round(4).astype(str)
    g = rc.groupby("ll")["label"].nunique()
    conflict = rc[rc["ll"].isin(g[g > 1].index)].sort_values("ll")
    out["same_location_different_label"] = conflict[["ll", "label", "filename"]]
    return out


# ----------------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------------
def _split_score(df, split):
    """Lower is better: the largest share of any single state among a class's val or test images,
    plus twice the largest deviation of a class's val/test fractions from 10%."""
    worst = 0.0
    for part in ("test", "val"):
        d = df[split == part]
        for _, g in d.groupby("y"):
            if "state" in g and g["state"].notna().any():
                worst = max(worst, g["state"].value_counts(normalize=True).iloc[0])
    dev = max(abs((split[df["y"] == c] == "test").mean() - 0.1) + abs((split[df["y"] == c] == "val").mean() - 0.1)
              for c in df["y"].unique())
    return worst + 2 * dev, worst, dev


def make_split(df, seed=42, n_folds=10, search_seeds=30):
    """Grouped + stratified split: ~80/10/10, no group in two splits. Among `search_seeds` shuffles and all
    fold pairs, keep the split whose val/test sets are most geographically diverse within each class
    (see _split_score), so that no class is evaluated on a single state."""
    from sklearn.model_selection import StratifiedGroupKFold

    n_groups = df["group"].nunique()
    min_class = int(df["y"].value_counts().min())
    n_folds = max(3, min(n_folds, n_groups, min_class))
    best = None
    for s in range(seed, seed + max(1, search_seeds)):
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=s)
        folds = [te for _, te in sgkf.split(np.zeros(len(df)), df["y"].values, df["group"].values)]
        for a in range(n_folds):
            split = np.array(["train"] * len(df), dtype=object)
            split[folds[a]] = "test"
            split[folds[(a + 1) % n_folds]] = "val"
            sc = _split_score(df.reset_index(drop=True), split)
            if best is None or sc[0] < best[0][0]:
                best = (sc, split, s, a)
    (sc, worst, dev), split, s, a = best
    print(f"Split chosen from {search_seeds} shuffles x {n_folds} folds (seed {s}, fold {a}): "
          f"largest single-state share of any class in val/test {worst:.0%}, "
          f"largest class-fraction deviation {dev:.3f}")
    return pd.Series(split, index=df.index, name="split")


def load_or_make_split(df, split_csv, seed=42, original_split_csv=None):
    split_csv = Path(split_csv)
    if original_split_csv:
        o = pd.read_csv(original_split_csv)
        fcol = [c for c in o.columns if "file" in c.lower() or "image" in c.lower() or "path" in c.lower()][0]
        scol = [c for c in o.columns if "split" in c.lower() or "subset" in c.lower()][0]
        m = dict(zip(o[fcol].map(name_key), o[scol].str.lower().str.strip()))
        df["split"] = df["key"].map(m)
        missing = df["split"].isna().sum()
        if missing:
            print(f"WARNING: {missing} images not in the original split file -> excluded")
        df = df[df["split"].notna()].copy()
        df["split"] = df["split"].replace({"validation": "val", "training": "train", "testing": "test"})
        source = "original split file"
    elif split_csv.exists():
        s = pd.read_csv(split_csv)
        m = dict(zip(s["key"], s["split"]))
        df["split"] = df["key"].map(m)
        new = df["split"].isna().sum()
        if new:
            raise RuntimeError(
                f"{new} images are not in {split_csv}. The dataset changed since the split was made. "
                "Delete the split file to make a new one (and re-run all experiments).")
        source = f"saved split ({split_csv.name})"
    else:
        df["split"] = make_split(df, seed=seed)
        split_csv.parent.mkdir(parents=True, exist_ok=True)
        df[["key", "filename", "label", "state", "group", "split"]].to_csv(split_csv, index=False)
        source = "new grouped split"
    leak = df.groupby("group")["split"].nunique()
    n_leak = int((leak > 1).sum())
    print(f"Split source: {source}. Groups spanning >1 split: {n_leak}")
    return df.reset_index(drop=True)


def split_table(df):
    t = pd.crosstab(df["label"], df["split"]).reindex(index=CLASSES, columns=["train", "val", "test"]).fillna(0).astype(int)
    t["Total"] = t.sum(1)
    t.loc["Total"] = t.sum(0)
    return t


# ----------------------------------------------------------------------------
# Near-duplicate check (difference hash)
# ----------------------------------------------------------------------------
def dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits).view(">u8")[0] if size == 8 else np.packbits(bits)


def _popcount64(x):
    x = x.astype(np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    b = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1)
    return b.sum(1)


def near_duplicates(df, cache_csv=None, max_dist=3):
    """Find test/val images whose dHash is within max_dist bits of a train image."""
    if cache_csv and Path(cache_csv).exists():
        h = pd.read_csv(cache_csv)
        hm = dict(zip(h["key"], h["hash"].astype("uint64")))
    else:
        hm = {}
    todo = [r for r in df.itertuples() if r.key not in hm]
    for r in todo:
        try:
            hm[r.key] = np.uint64(dhash(r.path))
        except Exception:
            pass
    if cache_csv:
        pd.DataFrame({"key": list(hm), "hash": [int(v) for v in hm.values()]}).to_csv(cache_csv, index=False)
    d = df[df["key"].isin(hm)].copy()
    d["hash"] = d["key"].map(hm).astype("uint64")
    tr = d[d["split"] == "train"]
    trh = tr["hash"].values.astype(np.uint64)
    out = []
    for r in d[d["split"] != "train"].itertuples():
        dist = _popcount64(np.bitwise_xor(trh, np.uint64(r.hash)))
        idx = np.where(dist <= max_dist)[0]
        for i in idx:
            out.append({"eval_split": r.split, "eval_file": r.filename, "eval_label": r.label,
                        "train_file": tr.iloc[i]["filename"], "train_label": tr.iloc[i]["label"],
                        "hamming": int(dist[i])})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Label Studio exports: masks + inter-annotator agreement
# ----------------------------------------------------------------------------
_LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def _task_key(task, keys: set):
    cands = []
    for v in (task.get("data") or {}).values():
        if isinstance(v, str):
            b = Path(v.split("?")[0]).name
            cands += [b, _LS_PREFIX.sub("", b)]
    for c in cands:
        k = name_key(c)
        if k in keys:
            return k
    for c in cands:
        k = name_key(_LS_PREFIX.sub("", c))
        for kk in keys:
            if k.endswith(kk) or kk.endswith(k):
                return kk
    return None


def _annotator(ann):
    cb = ann.get("completed_by")
    if isinstance(cb, dict):
        return str(cb.get("email") or cb.get("id"))
    return str(cb)


def _shapes(ann, H, W):
    """Return list of (label, binary mask) for one annotation."""
    from skimage.draw import polygon as draw_polygon

    shapes = []
    for r in ann.get("result", []) or []:
        v = r.get("value", {}) or {}
        t = r.get("type", "")
        labels = v.get("polygonlabels") or v.get("rectanglelabels") or v.get("brushlabels") or v.get("labels") or []
        lab = text_to_class(labels[0]) if labels else None
        m = np.zeros((H, W), bool)
        if "points" in v:
            pts = np.asarray(v["points"], float)
            if len(pts) < 3:
                continue
            rr, cc = draw_polygon(pts[:, 1] / 100 * H, pts[:, 0] / 100 * W, (H, W))
            m[rr, cc] = True
        elif t.startswith("rectangle") and "width" in v:
            x0, y0 = v["x"] / 100 * W, v["y"] / 100 * H
            x1, y1 = x0 + v["width"] / 100 * W, y0 + v["height"] / 100 * H
            m[int(max(0, y0)):int(min(H, y1)), int(max(0, x0)):int(min(W, x1))] = True
        elif "rle" in v:
            try:
                from label_studio_converter.brush import decode_rle
                oh, ow = r.get("original_height", H), r.get("original_width", W)
                arr = decode_rle(v["rle"]).reshape(oh, ow, 4)[:, :, 3] > 0
                m = np.asarray(Image.fromarray(arr.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
            except Exception:
                continue
        else:
            continue
        if m.any():
            shapes.append((lab, m))
    return shapes


def _image_label(shapes, H, W):
    """Class of the building at the image centre (or the largest one)."""
    labeled = [(l, m) for l, m in shapes if l]
    if not labeled:
        return None
    cy, cx = H // 2, W // 2
    for l, m in labeled:
        if m[cy, cx]:
            return l
    return max(labeled, key=lambda s: s[1].sum())[0]


def parse_label_studio(export_paths, df, mask_dir):
    """Write a binary footprint mask per image and collect per-annotator labels.

    Returns (masks_df, annotations_df)."""
    mask_dir = Path(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    keys = set(df["key"])
    size_of = {}
    path_of = dict(zip(df["key"], df["path"]))
    masks, anns = [], []
    unmatched = 0
    for ep in export_paths:
        tasks = json.loads(Path(ep).read_text(encoding="utf-8"))
        if isinstance(tasks, dict):
            tasks = tasks.get("tasks", [tasks])
        for task in tasks:
            k = _task_key(task, keys)
            if k is None:
                unmatched += 1
                continue
            if k not in size_of:
                with Image.open(path_of[k]) as im:
                    size_of[k] = (im.height, im.width)
            H, W = size_of[k]
            good = [a for a in (task.get("annotations") or []) if not a.get("was_cancelled")]
            best_mask, best_rank = None, None
            for a in good:
                shp = _shapes(a, H, W)
                lab = _image_label(shp, H, W)
                anns.append({"key": k, "annotator": _annotator(a), "label": lab,
                             "n_shapes": len(shp), "updated_at": a.get("updated_at", ""),
                             "ground_truth": bool(a.get("ground_truth"))})
                if shp:
                    rank = (bool(a.get("ground_truth")), str(a.get("updated_at", "")))
                    if best_rank is None or rank > best_rank:
                        best_rank = rank
                        best_mask = np.any([m for _, m in shp], axis=0)
            if best_mask is not None:
                mp = mask_dir / f"{k}.png"
                Image.fromarray(best_mask.astype(np.uint8) * 255).save(mp)
                masks.append({"key": k, "mask_path": str(mp), "mask_frac": float(best_mask.mean())})
    print(f"Label Studio: {len(masks)} masks written, {len(anns)} annotations read, "
          f"{unmatched} tasks could not be matched to an image file")
    return pd.DataFrame(masks), pd.DataFrame(anns)


def kappa_pairs_from_annotations(anns: pd.DataFrame) -> pd.DataFrame:
    """One row per image with labels from two different annotators."""
    rows = []
    if anns is None or anns.empty:
        return pd.DataFrame(columns=["key", "label_a", "label_b"])
    for k, g in anns.dropna(subset=["label"]).groupby("key"):
        g = g.sort_values("updated_at").drop_duplicates("annotator")
        if len(g) >= 2:
            rows.append({"key": k, "label_a": g.iloc[0]["label"], "label_b": g.iloc[1]["label"]})
    return pd.DataFrame(rows)


def kappa_pairs_from_csv(path):
    k = pd.read_csv(path)
    cols = list(k.columns)
    fcol = cols[0]
    a, b = cols[1], cols[2]
    return pd.DataFrame({"key": k[fcol].map(name_key), "label_a": k[a].map(text_to_class),
                         "label_b": k[b].map(text_to_class)}).dropna()


def per_class_kappa(pairs: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import cohen_kappa_score

    rows = []
    a, b = pairs["label_a"].values, pairs["label_b"].values
    for c in CLASSES:
        xa, xb = a == c, b == c
        if xa.sum() + xb.sum() == 0:
            continue
        rows.append({"class": c, "n_either": int((xa | xb).sum()), "n_both": int((xa & xb).sum()),
                     "positive_agreement": round(2 * (xa & xb).sum() / max(1, xa.sum() + xb.sum()), 3),
                     "kappa_one_vs_rest": round(cohen_kappa_score(xa, xb), 3)})
    rows.append({"class": "Overall (7-class)", "n_either": len(pairs), "n_both": int((a == b).sum()),
                 "positive_agreement": round(float((a == b).mean()), 3),
                 "kappa_one_vs_rest": round(cohen_kappa_score(a, b, labels=CLASSES), 3)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Segmentation post-processing (shared by every segmenter)
# ----------------------------------------------------------------------------
def postprocess(prob, watershed=False, thr=0.5, area_range=(500, 100_000), ref_side=512):
    """prob: HxW float map. Returns an instance label image.

    watershed=False: connected components of the thresholded mask.
    watershed=True : morphological opening + distance-transform watershed (Sec 3.4).
    The 500-100,000 px area filter from the paper is rescaled to the image size."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.measure import label as cc_label
    from skimage.morphology import disk
    from skimage.segmentation import watershed as ws

    H, W = prob.shape
    scale = (H * W) / (ref_side * ref_side)
    amin, amax = area_range[0] * scale, area_range[1] * scale
    binary = prob > thr
    if watershed:
        binary = ndi.binary_opening(binary, structure=disk(3))
        dist = ndi.distance_transform_edt(binary)
        cc = cc_label(binary)
        md = max(5, int(round(15 * math.sqrt(scale))))
        peaks = peak_local_max(dist, min_distance=md, labels=cc, exclude_border=False)
        markers = np.zeros_like(cc)
        for i, (r, c) in enumerate(peaks, 1):
            markers[r, c] = i
        if len(peaks) == 0:
            lab = cc
        else:
            lab = ws(-dist, markers, mask=binary)
    else:
        lab = cc_label(binary)
    if lab.max() > 0:
        areas = np.bincount(lab.ravel())
        bad = np.where((areas < amin) | (areas > amax))[0]
        bad = bad[bad != 0]
        if len(bad):
            lab[np.isin(lab, bad)] = 0
    return lab


def select_target(lab):
    """The building at the image centre (or the segment closest to it)."""
    if lab.max() == 0:
        return None
    H, W = lab.shape
    c = lab[H // 2, W // 2]
    if c > 0:
        return lab == c
    from skimage.measure import regionprops

    best, bd = None, 1e18
    for rp in regionprops(lab):
        cy, cx = rp.centroid
        d = (cy - H / 2) ** 2 + (cx - W / 2) ** 2
        if d < bd:
            bd, best = d, rp.label
    return lab == best


def focus_image(img: np.ndarray, mask, margin=0.3, min_box=0.25, bg_dim=0.35):
    """Crop around the selected footprint (with context margin) and dim the
    background so the classifier attends to the target building.
    Returns (uint8 image, used_fallback)."""
    if mask is None or not mask.any():
        return img, True
    from scipy import ndimage as ndi

    H, W = mask.shape
    m = ndi.binary_dilation(mask, iterations=max(2, H // 70))
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0) * (1 + 2 * margin)
    side = int(min(max(side, min_box * max(H, W)), max(H, W)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ty = int(np.clip(cy - side // 2, 0, max(0, H - side)))
    tx = int(np.clip(cx - side // 2, 0, max(0, W - side)))
    out = img.astype(np.float32).copy()
    out[~m] *= bg_dim
    out = out[ty:ty + side, tx:tx + side]
    return out.clip(0, 255).astype(np.uint8), False


# ----------------------------------------------------------------------------
# Resolution
# ----------------------------------------------------------------------------
def web_mercator_gsd(zoom, lat):
    """Ground metres per pixel of a 256-px web-map tile at this zoom and latitude."""
    return 156543.03392 * np.cos(np.radians(lat)) / (2.0 ** zoom)


def resolution_table(df, image_side=500):
    """Native GSD from zoom+latitude; effective GSD after the source crop
    (pixel_per_side source pixels) was resampled to image_side pixels."""
    d = df.copy()
    d["native_gsd_m"] = web_mercator_gsd(d["zoom"], d["lat"].astype(float))
    d["effective_gsd_m"] = d["native_gsd_m"] * d["pixel_per_side"] / image_side
    return d
