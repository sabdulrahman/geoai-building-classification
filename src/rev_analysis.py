"""
rev_analysis.py - aggregate finished runs into the tables/figures the
reviewers asked for. No PyTorch needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import rev_data as RD

CLASSES = RD.CLASSES
SHORTS = [RD.SHORT[c] for c in CLASSES]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, ACCENT, GRID = "#1f2937", "#9ca3af", "#2563eb", "#e5e7eb"


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_runs(runs_dir) -> pd.DataFrame:
    rows = []
    for f in Path(runs_dir).glob("*/metrics.json"):
        m = json.loads(f.read_text())
        pc = m.pop("per_class")
        for c, d in pc.items():
            m[f"F1_{c}"] = d["f1"]
            m[f"P_{c}"] = d["precision"]
            m[f"R_{c}"] = d["recall"]
        m["dir"] = str(f.parent)
        rows.append(m)
    return pd.DataFrame(rows)


def load_preds(run_dir) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "test_preds.csv")


def _pm(s, pct=True, nd=2):
    k = 100 if pct else 1
    if len(s) == 0:
        return ""
    if len(s) == 1:
        return f"{s.iloc[0] * k:.{nd}f}"
    return f"{s.mean() * k:.{nd}f} ± {s.std(ddof=1) * k:.{nd}f}"


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def summary_table(runs, by=("model_label", "recipe", "pipeline"), per_class=True, gap=False):
    """mean ± sd over seeds."""
    out = []
    for keys, g in runs.groupby(list(by), sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["seeds"] = len(g)
        row["Test accuracy (%)"] = _pm(g["test_acc"])
        row["Macro F1 (%)"] = _pm(g["test_macro_f1"])
        if gap:
            row["Train acc (%)"] = _pm(g["train_clean_acc"])
            row["Val acc (%)"] = _pm(g["best_val_acc"])
            row["Train-val gap (pts)"] = _pm(g["gap_train_val"])
        if per_class:
            for c in SHORTS:
                row[f"F1 {c}"] = _pm(g[f"F1_{c}"], pct=False)
        row["_mean_acc"] = g["test_acc"].mean()
        out.append(row)
    t = pd.DataFrame(out).sort_values("_mean_acc", ascending=False).drop(columns="_mean_acc")
    return t.reset_index(drop=True)


def classification_report_table(runs_subset):
    """Precision/recall/F1 per class (mean over seeds), as in Table 5."""
    rows = []
    for c in SHORTS:
        rows.append({"Class": c, "Precision": runs_subset[f"P_{c}"].mean(), "Recall": runs_subset[f"R_{c}"].mean(),
                     "F1-Score": runs_subset[f"F1_{c}"].mean()})
    t = pd.DataFrame(rows)
    t.loc[len(t)] = {"Class": "macro avg", "Precision": t["Precision"].mean(), "Recall": t["Recall"].mean(),
                     "F1-Score": t["F1-Score"].mean()}
    t.loc[len(t)] = {"Class": "accuracy", "Precision": np.nan, "Recall": np.nan,
                     "F1-Score": runs_subset["test_acc"].mean()}
    return t.round(3)


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def mcnemar_exact(ref_correct, other_correct):
    from scipy.stats import binomtest

    b = int(np.sum(ref_correct & ~other_correct))  # ref right, other wrong
    c = int(np.sum(~ref_correct & other_correct))  # ref wrong, other right
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def mcnemar_table(runs, ref_model, recipe=None, pipeline="raw"):
    """Paired McNemar test of each model vs ref_model on the shared test set,
    for every seed present for both, plus Holm correction within each seed,
    plus a test on the seed-majority-vote predictions."""
    r = runs[runs["pipeline"] == pipeline]
    if recipe is not None:
        r = r[r["recipe"] == recipe]
    ref = r[r["model"] == ref_model]
    rows = []
    for seed in sorted(ref["seed"].unique()):
        rp = load_preds(ref[ref["seed"] == seed]["dir"].iloc[0]).set_index("key")
        block = []
        for m, g in r[(r["model"] != ref_model) & (r["seed"] == seed)].groupby("model"):
            op = load_preds(g["dir"].iloc[0]).set_index("key").reindex(rp.index)
            b, c, p = mcnemar_exact((rp["pred"] == rp["y"]).values, (op["pred"] == op["y"]).values)
            block.append(dict(comparison=f"{g['model_label'].iloc[0]} vs {ref['model_label'].iloc[0]}", seed=seed,
                              ref_right_other_wrong=b, ref_wrong_other_right=c, p_value=p))
        if block:
            adj = holm([x["p_value"] for x in block])
            for x, a in zip(block, adj):
                x["p_holm"] = a
            rows += block

    # majority vote across seeds
    def vote(dirs):
        P = [load_preds(d).set_index("key") for d in dirs]
        keys = P[0].index
        probs = np.mean([p.reindex(keys)[[f"p_{s}" for s in SHORTS]].values for p in P], axis=0)
        return pd.DataFrame({"y": P[0]["y"].values, "pred": probs.argmax(1)}, index=keys)

    if ref["seed"].nunique() > 1:
        rv = vote(ref["dir"])
        block = []
        for m, g in r[r["model"] != ref_model].groupby("model"):
            if g["seed"].nunique() < 2:
                continue
            ov = vote(g["dir"]).reindex(rv.index)
            b, c, p = mcnemar_exact((rv["pred"] == rv["y"]).values, (ov["pred"] == ov["y"]).values)
            block.append(dict(comparison=f"{g['model_label'].iloc[0]} vs {ref['model_label'].iloc[0]}",
                              seed="ensemble", ref_right_other_wrong=b, ref_wrong_other_right=c, p_value=p))
        if block:
            for x, a in zip(block, holm([x["p_value"] for x in block])):
                x["p_holm"] = a
            rows += block
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_value"] = t["p_value"].map(lambda v: f"{v:.2g}")
        t["p_holm"] = t["p_holm"].map(lambda v: f"{v:.2g}")
    return t


# ----------------------------------------------------------------------------
# Confusion, regions, resolution
# ----------------------------------------------------------------------------
def mean_confusion(dirs):
    from sklearn.metrics import confusion_matrix

    cms = [confusion_matrix(load_preds(d)["y"], load_preds(d)["pred"], labels=range(len(CLASSES))) for d in dirs]
    return np.mean(cms, axis=0)


def commercial_flow(dirs, cls="Commercial"):
    """Where Commercial test images go (out) and what gets called Commercial (in)."""
    cm = mean_confusion(dirs)
    i = CLASSES.index(cls)
    n_true = cm[i].sum()
    rows = []
    for j, c in enumerate(CLASSES):
        if j == i:
            continue
        rows.append({"Other class": RD.SHORT[c],
                     f"{RD.SHORT[cls]} predicted as other (n)": round(cm[i, j], 1),
                     f"% of true {RD.SHORT[cls]}": round(100 * cm[i, j] / max(1, n_true), 1),
                     f"Other predicted as {RD.SHORT[cls]} (n)": round(cm[j, i], 1)})
    t = pd.DataFrame(rows).sort_values(f"{RD.SHORT[cls]} predicted as other (n)", ascending=False)
    return t.reset_index(drop=True), cm


def region_table(runs_subset, index_df):
    """Accuracy and macro-F1 by census region (mean ± sd over seeds)."""
    from sklearn.metrics import f1_score

    reg = dict(zip(index_df["key"], index_df["region"]))
    per = []
    for d, seed in zip(runs_subset["dir"], runs_subset["seed"]):
        p = load_preds(d)
        p["region"] = p["key"].map(reg).fillna("Unknown")
        for rgn, g in p.groupby("region"):
            per.append(dict(region=rgn, seed=seed, n=len(g), acc=(g["y"] == g["pred"]).mean(),
                            f1=f1_score(g["y"], g["pred"], average="macro", labels=sorted(g["y"].unique()),
                                        zero_division=0)))
    per = pd.DataFrame(per)
    rows = []
    for rgn, g in per.groupby("region"):
        rows.append({"Census region": rgn, "Test images": int(g["n"].iloc[0]),
                     "Accuracy (%)": _pm(g["acc"]), "Macro F1 (%)": _pm(g["f1"]), "_m": g["acc"].mean(),
                     "_s": g["acc"].std(ddof=1) if len(g) > 1 else 0})
    order = ["Northeast", "Midwest", "South", "West", "Territory", "Unknown"]
    t = pd.DataFrame(rows)
    t["_o"] = t["Census region"].map({r: i for i, r in enumerate(order)})
    return t.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def region_class_counts(index_df):
    t = pd.crosstab(index_df[index_df["split"] == "test"]["region"],
                    index_df[index_df["split"] == "test"]["label"]).reindex(columns=CLASSES).fillna(0).astype(int)
    t.columns = SHORTS
    return t


def accuracy_by_bin(runs_subset, index_df, col, bins=4, label=None):
    v = dict(zip(index_df["key"], index_df[col]))
    rows = []
    for d, seed in zip(runs_subset["dir"], runs_subset["seed"]):
        p = load_preds(d)
        p["v"] = p["key"].map(v)
        p = p.dropna(subset=["v"])
        if p.empty:
            return pd.DataFrame()
        p["bin"] = pd.qcut(p["v"], q=bins, duplicates="drop")
        for b, g in p.groupby("bin", observed=True):
            rows.append(dict(bin=str(b), seed=seed, n=len(g), acc=(g["y"] == g["pred"]).mean()))
    r = pd.DataFrame(rows)
    return r.groupby("bin", sort=False).agg(n=("n", "first"), acc_mean=("acc", "mean"),
                                            acc_sd=("acc", "std")).reset_index().rename(
        columns={"bin": label or col})


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_model_bars(runs, path, title="Test accuracy over seeds (mean ± SD)"):
    g = runs.groupby("model_label")["test_acc"].agg(["mean", "std", "count"]).sort_values("mean")
    f1 = runs.groupby("model_label")["test_macro_f1"].agg(["mean", "std"]).reindex(g.index)
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(g) + 1.2))
    y = np.arange(len(g))
    ax.barh(y + 0.2, g["mean"] * 100, 0.38, xerr=g["std"].fillna(0) * 100, color=ACCENT, label="Accuracy",
            error_kw=dict(ecolor=INK, lw=1, capsize=3))
    ax.barh(y - 0.2, f1["mean"] * 100, 0.38, xerr=f1["std"].fillna(0) * 100, color=MUTED, label="Macro F1",
            error_kw=dict(ecolor=INK, lw=1, capsize=3))
    ax.set_yticks(y)
    ax.set_yticklabels(g.index)
    lo = max(0, min(g["mean"].min(), f1["mean"].min()) * 100 - 10)
    ax.set_xlim(lo, 100)
    ax.set_xlabel("%")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_confusion(cm, path, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fmt = ".0f" if np.allclose(cm, np.round(cm)) else ".1f"
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:{fmt}}\n{cmn[i, j] * 100:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(SHORTS, rotation=35, ha="right")
    ax.set_yticklabels(SHORTS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_curves(history_csvs: dict, path, title="Training curves"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    colors = plt.cm.tab10.colors
    history_csvs = {k: v for k, v in history_csvs.items() if Path(v).exists()}
    for k, (name, f) in enumerate(history_csvs.items()):
        h = pd.read_csv(f)
        c = colors[k % 10]
        axes[0].plot(h["epoch"], h["train_acc_aug"], color=c, ls="--", lw=1)
        axes[0].plot(h["epoch"], h["val_acc"], color=c, lw=1.6, label=name)
        axes[1].plot(h["epoch"], h["train_loss"], color=c, ls="--", lw=1)
        axes[1].plot(h["epoch"], h["val_loss"], color=c, lw=1.6, label=name)
    axes[0].set_ylabel("Accuracy (dashed = train, solid = val)")
    axes[1].set_ylabel("Loss (dashed = train, solid = val)")
    for a in axes:
        a.set_xlabel("Epoch")
        a.grid(color=GRID)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_region(table, path, title):
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    x = np.arange(len(table))
    ax.bar(x, table["_m"] * 100, yerr=table["_s"].fillna(0) * 100, color=ACCENT,
           error_kw=dict(ecolor=INK, capsize=3))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(table["Census region"], table["Test images"])])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(max(0, table["_m"].min() * 100 - 20), 100)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_image_grid(items, path, title, ncol=6, size=2.0):
    """items: list of (image_path, caption)."""
    if not items:
        return
    n = len(items)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * size, nrow * (size + 0.35)))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, (p, cap) in zip(axes, items):
        with Image.open(p) as im:
            a.imshow(im.convert("RGB"))
        a.set_title(cap, fontsize=7)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_resolution(res_df, path):
    have_gsd = res_df["effective_gsd_m"].notna().sum() > 0
    fig, axes = plt.subplots(1, 2 if have_gsd else 1, figsize=(9 if have_gsd else 4.8, 3.0))
    axes = np.atleast_1d(axes)
    pps = res_df["pixel_per_side"].dropna()
    axes[0].hist(pps, bins=30, color=ACCENT)
    axes[0].set_xlabel("Source crop size (pixel_per_side)")
    axes[0].set_ylabel("Images")
    axes[0].set_title(f"Footprint scale (n={len(pps)})", loc="left")
    if have_gsd:
        g = res_df["effective_gsd_m"].dropna()
        axes[1].hist(g, bins=30, color=ACCENT)
        axes[1].set_xlabel("Effective ground sampling distance (m/pixel)")
        axes[1].set_title(f"Effective GSD (n={len(g)}, median {g.median():.2f} m)", loc="left")
    for a in axes:
        a.grid(axis="y", color=GRID)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_gradcam(rows, path, title):
    """rows: list of (image np.uint8 HxWx3, cam HxW, caption)."""
    if not rows:
        return
    ncol = 7
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.9, nrow * 2.25))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, (img, cam, cap) in zip(axes, rows):
        a.imshow(img)
        a.imshow(cam, cmap="jet", alpha=0.42, vmin=0, vmax=1)
        a.set_title(cap, fontsize=6.5)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def to_markdown(df, floatfmt=".3f"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return df.to_string(index=False)
