"""
rev_osm.py - building-footprint reference masks from OpenStreetMap (comment 14).

1. Each tile is centred on its (updated) coordinate and covers `pixel_per_side`
   source pixels at a web-map zoom level, resampled to the saved image size.
2. OSM building polygons are downloaded once per ~2 km cell through the Overpass API
   (cached as JSON), projected to Web Mercator and rasterised onto each tile.
3. The zoom level is calibrated automatically: the candidate zoom whose rasterised
   OSM footprints agree best with an independent segmenter is reported.
4. A review gallery lets you mark test tiles whose OSM footprints are wrong or
   incomplete before IoU is computed.

No PyTorch needed in this module.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

R = 6378137.0
ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter",
             "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


def merc(lon, lat):
    lat = max(min(lat, 85.0), -85.0)
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def res_m(zoom):
    """Web-Mercator metres per pixel of a 256-px tile pyramid at this zoom."""
    return 2 * math.pi * R / (256 * 2 ** zoom)


def tile_box(lat, lon, pixel_per_side, zoom):
    """Mercator bounds (x0, y0, x1, y1) of a tile centred at lat/lon."""
    cx, cy = merc(lon, lat)
    half = pixel_per_side * res_m(zoom) / 2
    return cx - half, cy - half, cx + half, cy + half


def tile_lonlat_bounds(lat, lon, pixel_per_side, zoom):
    x0, y0, x1, y1 = tile_box(lat, lon, pixel_per_side, zoom)

    def inv(x, y):
        return math.degrees(x / R), math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)

    (w, s), (e, n) = inv(x0, y0), inv(x1, y1)
    return s, w, n, e


# ----------------------------------------------------------------------------- Overpass
def _query(s, w, n, e):
    return (f"[out:json][timeout:90];(way[\"building\"]({s},{w},{n},{e});"
            f"relation[\"building\"]({s},{w},{n},{e}););out geom;")


def parse_overpass(js):
    """Return list of polygons, each a list of (lon, lat) rings' outer ring."""
    polys = []
    for el in js.get("elements", []):
        if el.get("type") == "way" and el.get("geometry"):
            ring = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(ring) >= 3:
                polys.append(ring)
        elif el.get("type") == "relation":
            for m in el.get("members", []):
                if m.get("role") == "outer" and m.get("geometry"):
                    ring = [(p["lon"], p["lat"]) for p in m["geometry"]]
                    if len(ring) >= 3:
                        polys.append(ring)
    return polys


def fetch_cell(s, w, n, e, cache_file, pause=1.0, max_tries=4, verbose=False):
    cache_file = Path(cache_file)
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    import requests

    last = None
    for attempt in range(max_tries):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        try:
            r = requests.post(url, data={"data": _query(s, w, n, e)}, timeout=120,
                              headers={"User-Agent": "building-classification-revision/1.0"})
            if r.status_code == 200:
                polys = parse_overpass(r.json())
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(polys))
                time.sleep(pause)
                return polys
            last = f"HTTP {r.status_code}"
        except Exception as ex:  # network hiccup
            last = repr(ex)
        time.sleep(5 * (attempt + 1))
    if verbose:
        print("  Overpass failed for cell", (s, w, n, e), last)
    return None


def cell_of(lat, lon, deg=0.02):
    return int(math.floor(lat / deg)), int(math.floor(lon / deg))


def download_osm(tiles: pd.DataFrame, cache_dir, cell_deg=0.02, margin_deg=0.003, verbose=True):
    """tiles: DataFrame with lat, lon. Returns {cell: polygons}."""
    cache_dir = Path(cache_dir)
    tiles = tiles.dropna(subset=["lat", "lon"])
    cells = sorted({cell_of(a, b, cell_deg) for a, b in zip(tiles["lat"], tiles["lon"])})
    out, failed = {}, 0
    t0 = time.time()
    for i, (ci, cj) in enumerate(cells):
        s, w = ci * cell_deg - margin_deg, cj * cell_deg - margin_deg
        n, e = (ci + 1) * cell_deg + margin_deg, (cj + 1) * cell_deg + margin_deg
        polys = fetch_cell(s, w, n, e, cache_dir / f"cell_{ci}_{cj}.json", verbose=verbose)
        if polys is None:
            failed += 1
            continue
        out[(ci, cj)] = polys
        if verbose and (i + 1) % 50 == 0:
            print(f"  OSM cells {i + 1}/{len(cells)} ({time.time() - t0:.0f}s, {failed} failed)")
    if verbose:
        print(f"OSM: {len(out)}/{len(cells)} cells downloaded ({failed} failed; re-run to retry)")
    return out


# ----------------------------------------------------------------------------- rasterising
def rasterise(lat, lon, pixel_per_side, zoom, polys, size=(500, 500)):
    """Return (mask, n_polygons, center_polygon_mask or None)."""
    W, H = size
    x0, y0, x1, y1 = tile_box(lat, lon, pixel_per_side, zoom)
    sx, sy = W / (x1 - x0), H / (y1 - y0)
    full = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(full)
    center = None
    n = 0
    for ring in polys:
        pts = [merc(lo, la) for lo, la in ring]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
            continue
        pix = [((x - x0) * sx, (y1 - y) * sy) for x, y in pts]
        dr.polygon(pix, fill=255)
        n += 1
        one = Image.new("L", (W, H), 0)
        ImageDraw.Draw(one).polygon(pix, fill=255)
        m = np.asarray(one) > 0
        if m[H // 2, W // 2]:
            center = m
    return np.asarray(full) > 0, n, center


def _usable(r):
    try:
        return not any(math.isnan(float(v)) for v in (r.lat, r.lon, r.pixel_per_side))
    except (TypeError, ValueError):
        return False


def usable_tiles(df):
    """Rows with coordinates and a recorded source crop size (needed to place OSM polygons)."""
    return df[[_usable(r) for r in df.itertuples()]]


def build_masks(df, osm_by_cell, zoom, out_dir, size=(500, 500), cell_deg=0.02, zoom_col=None):
    """Write <key>.png (all buildings) and <key>_center.png (building at tile centre)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in df.itertuples():
        if not _usable(r):
            continue
        cell = cell_of(r.lat, r.lon, cell_deg)
        if cell not in osm_by_cell:
            continue
        z = getattr(r, zoom_col, None) if zoom_col else None
        z = zoom if z is None or (isinstance(z, float) and math.isnan(z)) else z
        mask, n, center = rasterise(r.lat, r.lon, r.pixel_per_side, z, osm_by_cell[cell], size)
        mp = out_dir / f"{r.key}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mp)
        cp = None
        if center is not None:
            cp = out_dir / f"{r.key}_center.png"
            Image.fromarray(center.astype(np.uint8) * 255).save(cp)
        rows.append(dict(key=r.key, mask_path=str(mp), center_mask_path=str(cp) if cp else None,
                         n_buildings=n, building_frac=float(mask.mean()), zoom_used=z))
    return pd.DataFrame(rows)


def calibrate_zoom(df, osm_by_cell, pred_masks: dict, candidates=(17, 18, 19, 20, 21, 22), size=(500, 500), cell_deg=0.02):
    """IoU between rasterised OSM footprints and an independent segmenter's masks, per
    candidate zoom. pred_masks: {key: bool array (H, W)}. The best zoom has the highest IoU."""
    rows = []
    for z in candidates:
        tp = fp = fn = 0
        n = 0
        for r in df.itertuples():
            if r.key not in pred_masks or not _usable(r):
                continue
            cell = cell_of(r.lat, r.lon, cell_deg)
            if cell not in osm_by_cell:
                continue
            p = pred_masks[r.key]
            # images are 500x500 or 512x512: rasterise at the predicted mask's own size
            m, k, _ = rasterise(r.lat, r.lon, r.pixel_per_side, z, osm_by_cell[cell], (p.shape[1], p.shape[0]))
            if k == 0:
                continue
            tp += np.sum(m & p)
            fp += np.sum(~m & p)
            fn += np.sum(m & ~p)
            n += 1
        rows.append(dict(zoom=z, tiles=n, agreement_IoU=tp / max(1, tp + fp + fn)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- review gallery
def review_gallery(df_masks, path_of, out_dir, per_page=20, ncol=5):
    """PNG pages with OSM outlines (red) over each tile, plus review.csv (keep=1).
    Set keep=0 for tiles whose footprints are misaligned or missing buildings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    d = df_masks.reset_index(drop=True)
    for page, start in enumerate(range(0, len(d), per_page), 1):
        chunk = d.iloc[start:start + per_page]
        nrow = int(np.ceil(len(chunk) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.6, nrow * 2.8))
        axes = np.atleast_1d(axes).ravel()
        for a in axes:
            a.axis("off")
        for i, (a, r) in enumerate(zip(axes, chunk.itertuples()), 1):
            img = np.asarray(Image.open(path_of[r.key]).convert("RGB")).copy()
            with Image.open(r.mask_path) as mi:
                if mi.size != (img.shape[1], img.shape[0]):
                    mi = mi.resize((img.shape[1], img.shape[0]), Image.NEAREST)
                m = np.asarray(mi) > 0
            b = find_boundaries(m, mode="outer")
            img[b] = (255, 0, 0)
            a.imshow(img)
            a.set_title(f"{page}-{i}", fontsize=8)
            rows.append(dict(key=r.key, page=page, index=i, keep=1))
        fig.suptitle(f"OSM footprints, page {page} (mark bad tiles keep=0 in review.csv)", x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out_dir / f"page_{page:03d}.png", dpi=110)
        plt.close(fig)
    rv = pd.DataFrame(rows)
    rp = out_dir / "review.csv"
    if rp.exists():   # keep earlier decisions
        old = pd.read_csv(rp)[["key", "keep"]]
        rv = rv.drop(columns="keep").merge(old, on="key", how="left").fillna({"keep": 1})
    rv.to_csv(rp, index=False)
    return rp


# ----------------------------------------------------------------------------- metrics
def target_iou(pred_label_or_bool, center_gt):
    """IoU of the predicted segment at the tile centre vs the OSM building at the centre."""
    from skimage.measure import label

    p = pred_label_or_bool
    lab = label(p > 0) if p.dtype == bool or p.max() <= 1 else p
    H, W = center_gt.shape
    c = lab[H // 2, W // 2]
    if c == 0:
        return 0.0
    seg = lab == c
    inter = np.sum(seg & center_gt)
    return inter / max(1, np.sum(seg | center_gt))
