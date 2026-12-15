"""
rev_train.py - classifiers (DenseNet-201, ConvNeXt V2, ViT-B/16, Swin, DINOv3),
training with optional Label Smoothing / MixUp / CutMix, segmentation models
(U-Net, DeepLabV3+, RefineNet), the segmentation->classification pipeline,
and Grad-CAM.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import rev_data as RD

CLASSES = RD.CLASSES
PRECISION = "auto"   # "auto" = bf16/fp16 mixed precision on CUDA; "fp32" = off (use on GTX 16xx cards)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# ----------------------------------------------------------------------------
# Model zoo. `names` are tried in order (first that loads wins).
# lr = peak learning rate at effective batch 32. layer_decay=None -> uniform lr.
# cam = module whose activations Grad-CAM uses; fmt = activation layout.
# ----------------------------------------------------------------------------
MODEL_ZOO = {
    "densenet201": dict(kind="timm", names=["densenet201.tv_in1k", "densenet201"],
                        lr=1e-4, layer_decay=None, batch=32, cam="backbone.features", fmt="nchw",
                        label="DenseNet-201"),
    "convnextv2_base": dict(kind="timm", names=["convnextv2_base.fcmae_ft_in22k_in1k", "convnextv2_base"],
                            lr=1e-4, layer_decay=0.8, batch=32, cam="backbone.stages.-1", fmt="nchw",
                            label="ConvNeXt V2-B"),
    "vit_base_in21k": dict(kind="timm", names=["vit_base_patch16_224.augreg_in21k",
                                               "vit_base_patch16_224.augreg2_in21k_ft_in1k"],
                           lr=5e-5, layer_decay=0.75, batch=32, cam="backbone.blocks.-1.norm1", fmt="tokens",
                           img_size_arg=True, label="ViT-B/16 (IN-21k)"),
    "swin_tiny": dict(kind="timm", names=["swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
                                          "swin_tiny_patch4_window7_224.ms_in1k"],
                      lr=1e-4, layer_decay=0.85, batch=32, cam="backbone.layers.-1", fmt="nhwc",
                      img_size_arg=True, label="Swin-T"),
    "swin_small": dict(kind="timm", names=["swin_small_patch4_window7_224.ms_in22k_ft_in1k",
                                           "swin_small_patch4_window7_224.ms_in1k"],
                       lr=1e-4, layer_decay=0.85, batch=32, cam="backbone.layers.-1", fmt="nhwc",
                       img_size_arg=True, label="Swin-S"),
    "dinov3_vitl_sat": dict(kind="hf", names=["facebook/dinov3-vitl16-pretrain-sat493m"],
                            lr=5e-5, layer_decay=0.8, batch=16, cam="auto", fmt="tokens",
                            label="DINOv3 ViT-L/16 (SAT-493M)"),
    "dinov3_vitl_sat_frozen": dict(kind="hf", names=["facebook/dinov3-vitl16-pretrain-sat493m"],
                                   lr=1e-3, layer_decay=None, batch=16, cam="auto", fmt="tokens", freeze=True,
                                   label="DINOv3 ViT-L/16 (SAT-493M, frozen)"),
    "dinov3_vitl_web": dict(kind="hf", names=["facebook/dinov3-vitl16-pretrain-lvd1689m"],
                            lr=5e-5, layer_decay=0.8, batch=16, cam="auto", fmt="tokens",
                            label="DINOv3 ViT-L/16 (web)"),
}

RECIPES = {
    # paper-faithful baseline (Dropout 0.5 head + weight decay, no extra regularisers)
    "base": dict(label_smoothing=0.0, mixup=0.0, cutmix=0.0),
    "ls": dict(label_smoothing=0.1, mixup=0.0, cutmix=0.0),
    "mixup": dict(label_smoothing=0.0, mixup=0.2, cutmix=0.0),
    "cutmix": dict(label_smoothing=0.0, mixup=0.0, cutmix=1.0),
    "all": dict(label_smoothing=0.1, mixup=0.2, cutmix=1.0),
}
RECIPE_LABEL = {"base": "Baseline", "ls": "+ Label Smoothing", "mixup": "+ MixUp",
                "cutmix": "+ CutMix", "all": "+ LS + MixUp + CutMix"}


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def device_info():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        bf16 = torch.cuda.is_bf16_supported()
        return dict(device="cuda", name=name, mem_gb=round(mem, 1), bf16=bf16)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return dict(device="mps", name="Apple MPS", mem_gb=None, bf16=False)
    return dict(device="cpu", name="CPU", mem_gb=None, bf16=False)


def _amp_dtype(info):
    if info["device"] != "cuda" or PRECISION == "fp32":
        return None
    return torch.bfloat16 if info["bf16"] else torch.float16


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def build_transforms(img_size, mean, std, train):
    from torchvision import transforms as T

    if train:
        # augmentations described in Sec 3.3 of the paper
        return T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomAffine(degrees=15, scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return T.Compose([
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class ImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_rgb(self.paths[i])), int(self.labels[i])


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class Net(nn.Module):
    """Backbone + the paper's head (Dense 768 -> ReLU -> Dropout 0.5 -> 7)."""

    def __init__(self, backbone, feat_dim, n_classes, kind="timm", n_prefix=1, hidden=768, drop=0.5):
        super().__init__()
        self.backbone = backbone
        self.kind = kind
        self.n_prefix = n_prefix
        self.head = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(drop), nn.Linear(hidden, n_classes))

    def features(self, x):
        if self.kind == "hf":
            h = self.backbone(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, self.n_prefix:].mean(1)], dim=1)
        return self.backbone(x)

    def forward(self, x):
        if getattr(self, "frozen", False):
            with torch.no_grad():
                f = self.features(x)
            return self.head(f.float())
        return self.head(self.features(x))


def build_model(model_key, img_size, n_classes=len(CLASSES), pretrained=True, hf_token=None):
    spec = MODEL_ZOO[model_key]
    errors = []
    if spec["kind"] == "timm":
        import timm

        for name in spec["names"]:
            try:
                kw = dict(pretrained=pretrained, num_classes=0)
                if spec.get("img_size_arg"):
                    kw["img_size"] = img_size
                bb = timm.create_model(name, **kw)
                cfg = timm.data.resolve_model_data_config(bb)
                net = Net(bb, bb.num_features, n_classes, kind="timm")
                return net, dict(mean=tuple(cfg["mean"]), std=tuple(cfg["std"]), source=name)
            except Exception as e:  # try next tag
                errors.append(f"{name}: {e}")
    else:
        from transformers import AutoConfig, AutoImageProcessor, AutoModel

        for name in spec["names"]:
            try:
                tok = hf_token or os.environ.get("HF_TOKEN")
                if pretrained:
                    bb = AutoModel.from_pretrained(name, token=tok)
                else:
                    bb = AutoModel.from_config(AutoConfig.from_pretrained(name, token=tok))
                try:
                    proc = AutoImageProcessor.from_pretrained(name, token=tok)
                    mean, std = tuple(proc.image_mean), tuple(proc.image_std)
                except Exception:
                    mean, std = IMAGENET_MEAN, IMAGENET_STD
                c = bb.config
                n_prefix = 1 + int(getattr(c, "num_register_tokens", 0) or 0)
                net = Net(bb, 2 * c.hidden_size, n_classes, kind="hf", n_prefix=n_prefix)
                return net, dict(mean=mean, std=std, source=name)
            except Exception as e:
                errors.append(f"{name}: {e}")
        errors.append("DINOv3 weights are gated: accept the licence on the Hugging Face model page "
                      "and set HF_TOKEN (or run `huggingface-cli login`).")
    raise RuntimeError(f"Could not build {model_key}:\n" + "\n".join(errors))


_BLOCK_RE = re.compile(r"(?:^|\.)(blocks|layer|layers|stages)\.(\d+)(?:\.(?:blocks)\.(\d+))?")


def param_groups(model: Net, lr, weight_decay, layer_decay):
    """AdamW groups with layer-wise lr decay (earlier blocks get smaller lr)
    and no weight decay on norms/biases/tokens."""
    names = [n for n, _ in model.backbone.named_parameters()]
    order = []
    for n in names:
        m = _BLOCK_RE.search(n)
        if m:
            k = m.group(0)
            if k not in order:
                order.append(k)
    L = len(order)
    seen_block = False
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head."):
            lid = L + 1
        else:
            bn = n[len("backbone."):]
            m = _BLOCK_RE.search(bn)
            if m:
                lid = order.index(m.group(0)) + 1
                seen_block = True
            else:
                lid = L + 1 if seen_block else 0
        scale = 1.0 if (layer_decay is None or L == 0) else layer_decay ** (L + 1 - lid)
        no_wd = p.ndim <= 1 or n.endswith(".bias") or "token" in n or "pos_embed" in n
        key = (round(scale, 8), no_wd)
        if key not in groups:
            groups[key] = dict(params=[], lr_scale=scale, weight_decay=0.0 if no_wd else weight_decay)
        groups[key]["params"].append(p)
    out = list(groups.values())
    for g in out:
        g["lr"] = lr * g["lr_scale"]
    return out


# ----------------------------------------------------------------------------
# Regularisers
# ----------------------------------------------------------------------------
def soft_targets(y, n, eps):
    t = F.one_hot(y, n).float()
    return t * (1 - eps) + eps / n


def mix_batch(x, y, n, recipe, rng, prob=0.8):
    t = soft_targets(y, n, recipe["label_smoothing"])
    use_mix = recipe["mixup"] > 0
    use_cut = recipe["cutmix"] > 0
    if not (use_mix or use_cut) or rng.random() > prob:
        return x, t
    perm = torch.randperm(x.size(0), device=x.device)
    if use_cut and (not use_mix or rng.random() < 0.5):
        lam = rng.beta(recipe["cutmix"], recipe["cutmix"])
        H, W = x.shape[-2:]
        rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = rng.integers(H), rng.integers(W)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    else:
        lam = rng.beta(recipe["mixup"], recipe["mixup"])
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * t + (1 - lam) * t[perm]


def weighted_soft_ce(logits, targets, class_w):
    logp = F.log_softmax(logits.float(), dim=1)
    return -(targets * logp * class_w[None, :]).sum(1).mean()


# ----------------------------------------------------------------------------
# Train / evaluate one configuration
# ----------------------------------------------------------------------------
def run_id(model_key, recipe, pipeline, seed):
    return f"{model_key}__{recipe}__{pipeline}__s{seed}"


@torch.no_grad()
def predict(model, loader, device, amp_dtype=None):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        probs.append(out.float().softmax(1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def train_eval(df, model_key, recipe, seed, out_root, *, pipeline="raw", image_col="path",
               img_size=448, epochs=25, patience=6, warmup_epochs=1, weight_decay=0.05,
               eff_batch=32, num_workers=4, max_train_eval=2000, save_ckpt=False,
               pretrained=True, hf_token=None, verbose=True):
    """Train on split=='train', select on 'val', report on 'test'.
    Writes metrics.json, history.csv and test_preds.csv to out_root/<run_id>/.
    Skips (and returns cached metrics) if the run already finished."""
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    rid = run_id(model_key, recipe, pipeline, seed)
    out = Path(out_root) / rid
    if (out / "metrics.json").exists():
        if verbose:
            print(f"[skip] {rid} already done")
        return json.loads((out / "metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    info = device_info()
    device = info["device"]
    amp_dtype = _amp_dtype(info)
    spec = MODEL_ZOO[model_key]
    rcp = RECIPES[recipe]
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    model, dcfg = build_model(model_key, img_size, pretrained=pretrained, hf_token=hf_token)
    if spec.get("freeze"):   # train only the head on frozen backbone features
        model.frozen = True
        for prm in model.backbone.parameters():
            prm.requires_grad_(False)
    model.to(device)
    tf_train = build_transforms(img_size, dcfg["mean"], dcfg["std"], True)
    tf_eval = build_transforms(img_size, dcfg["mean"], dcfg["std"], False)

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    batch = min(spec["batch"], eff_batch)
    accum = max(1, eff_batch // batch)
    g = torch.Generator()
    g.manual_seed(seed)
    pin = device == "cuda"
    kw = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)
    dl_tr = DataLoader(ImageDataset(tr[image_col], tr["y"], tf_train), batch_size=batch, shuffle=True,
                       drop_last=len(tr) > batch, generator=g, **kw)
    dl_va = DataLoader(ImageDataset(va[image_col], va["y"], tf_eval), batch_size=batch * 2, **kw)
    dl_te = DataLoader(ImageDataset(te[image_col], te["y"], tf_eval), batch_size=batch * 2, **kw)
    sub = tr.sample(min(len(tr), max_train_eval), random_state=seed)
    dl_trc = DataLoader(ImageDataset(sub[image_col], sub["y"], tf_eval), batch_size=batch * 2, **kw)

    counts = np.bincount(tr["y"], minlength=len(CLASSES)).astype(float)
    w = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    class_w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    groups = param_groups(model, spec["lr"], weight_decay, spec["layer_decay"])
    opt = torch.optim.AdamW(groups, lr=spec["lr"], betas=(0.9, 0.999))
    steps_per_epoch = max(1, len(dl_tr) // accum)
    total = epochs * steps_per_epoch
    warm = warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        p = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    hist, best, best_state, bad = [], (-1, 1e9), None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if getattr(model, "frozen", False):
            model.backbone.eval()
        tl, tc, tn = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl_tr):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            xm, tgt = mix_batch(x, y, len(CLASSES), rcp, rng)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(xm)
            loss = weighted_soft_ce(logits, tgt, class_w) / accum
            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tl += loss.item() * accum * x.size(0)
            tc += (logits.argmax(1) == y).sum().item()
            tn += x.size(0)
        pv, yv = predict(model, dl_va, device, amp_dtype)
        vloss = float(F.nll_loss(torch.log(torch.tensor(pv).clamp_min(1e-8)), torch.tensor(yv)))
        vacc = float((pv.argmax(1) == yv).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / tn, train_acc_aug=tc / tn, val_loss=vloss, val_acc=vacc,
                         lr=opt.param_groups[0]["lr"], time_s=round(time.time() - t0, 1)))
        if verbose:
            print(f"  {rid} ep{ep + 1:02d} train_loss {tl / tn:.3f} train_acc {tc / tn:.3f} "
                  f"val_loss {vloss:.3f} val_acc {vacc:.4f}")
        if (vacc, -vloss) > (best[0], -best[1]):
            best, bad = (vacc, vloss), 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_epoch = ep + 1
        else:
            bad += 1
            if bad >= patience:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    pt, yt = predict(model, dl_te, device, amp_dtype)
    pc, yc = predict(model, dl_trc, device, amp_dtype)
    pred = pt.argmax(1)
    p, r, f, s = precision_recall_fscore_support(yt, pred, labels=range(len(CLASSES)), zero_division=0)
    preds = pd.DataFrame({"key": te["key"].values, "filename": te["filename"].values,
                          "y": yt, "pred": pred})
    for j, c in enumerate(CLASSES):
        preds[f"p_{RD.SHORT[c]}"] = pt[:, j]
    preds.to_csv(out / "test_preds.csv", index=False)
    train_clean = float((pc.argmax(1) == yc).mean())
    m = dict(run_id=rid, model=model_key, model_label=spec["label"], weights=dcfg["source"],
             recipe=recipe, pipeline=pipeline, seed=seed, img_size=img_size,
             n_train=len(tr), n_val=len(va), n_test=len(te),
             best_epoch=best_epoch, epochs_run=len(hist), train_time_min=round(train_time / 60, 2),
             best_val_acc=best[0], train_clean_acc=train_clean, gap_train_val=train_clean - best[0],
             test_acc=float(accuracy_score(yt, pred)),
             test_macro_f1=float(f1_score(yt, pred, average="macro", zero_division=0)),
             per_class={RD.SHORT[c]: dict(precision=float(p[j]), recall=float(r[j]), f1=float(f[j]),
                                          support=int(s[j])) for j, c in enumerate(CLASSES)})
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    if save_ckpt:
        torch.save(best_state, out / "best.pt")
    if verbose:
        print(f"[done] {rid}: test_acc {m['test_acc']:.4f} macro_F1 {m['test_macro_f1']:.4f} "
              f"(train {train_clean:.3f} / val {best[0]:.3f}) in {m['train_time_min']} min")
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return m


def load_trained(run_dir, model_key, img_size, hf_token=None):
    """Rebuild a trained classifier from <run_dir>/best.pt (for Grad-CAM)."""
    model, dcfg = build_model(model_key, img_size, pretrained=False, hf_token=hf_token)
    sd = torch.load(Path(run_dir) / "best.pt", map_location="cpu")
    model.load_state_dict(sd)
    return model.eval(), dcfg


# ----------------------------------------------------------------------------
# Segmentation models
# ----------------------------------------------------------------------------
def _conv3(i, o):
    return nn.Conv2d(i, o, 3, padding=1, bias=False)


class RCU(nn.Module):
    """Residual conv unit (Lin et al., 2017)."""

    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = _conv3(c, c), _conv3(c, c)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class CRP(nn.Module):
    """Chained residual pooling."""

    def __init__(self, c, n=4):
        super().__init__()
        self.convs = nn.ModuleList([_conv3(c, c) for _ in range(n)])
        self.pool = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        x = F.relu(x)
        path = x
        for conv in self.convs:
            path = conv(self.pool(path))
            x = x + path
        return x


class RefineBlock(nn.Module):
    """RCUs per input -> multi-resolution fusion -> CRP -> output RCU."""

    def __init__(self, in_chs, c):
        super().__init__()
        self.adapt = nn.ModuleList([nn.Sequential(_conv3(i, c), RCU(c), RCU(c)) for i in in_chs])
        self.mrf = nn.ModuleList([_conv3(c, c) for _ in in_chs]) if len(in_chs) > 1 else None
        self.crp = CRP(c)
        self.out = RCU(c)

    def forward(self, *xs):
        ys = [a(x) for a, x in zip(self.adapt, xs)]
        if self.mrf is not None:
            size = max((y.shape[-2:] for y in ys), key=lambda s: s[0])
            ys = [F.interpolate(m(y), size=size, mode="bilinear", align_corners=False) for m, y in zip(self.mrf, ys)]
        return self.out(self.crp(sum(ys)))


class RefineNet(nn.Module):
    """4-cascade multi-path RefineNet on a pretrained ResNet encoder."""

    def __init__(self, encoder_name="resnet50", encoder_weights="imagenet", c=256):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.encoder = smp.encoders.get_encoder(encoder_name, in_channels=3, depth=5, weights=encoder_weights)
        ch = self.encoder.out_channels  # (3, 64, 256, 512, 1024, 2048) for resnet50
        self.b4 = RefineBlock([ch[5]], c)
        self.b3 = RefineBlock([ch[4], c], c)
        self.b2 = RefineBlock([ch[3], c], c)
        self.b1 = RefineBlock([ch[2], c], c)
        self.head = nn.Sequential(RCU(c), RCU(c), nn.Conv2d(c, 1, 1))

    def forward(self, x):
        f = self.encoder(x)
        r = self.b4(f[5])
        r = self.b3(f[4], r)
        r = self.b2(f[3], r)
        r = self.b1(f[2], r)
        return F.interpolate(self.head(r), size=x.shape[-2:], mode="bilinear", align_corners=False)


SEGMENTERS = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "refinenet": "RefineNet"}


def build_segmenter(name, encoder="resnet50", pretrained=True):
    import segmentation_models_pytorch as smp

    w = "imagenet" if pretrained else None
    if name == "unet":
        return smp.Unet(encoder, encoder_weights=w, classes=1)
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder, encoder_weights=w, classes=1)
    if name == "refinenet":
        return RefineNet(encoder, encoder_weights=w)
    raise ValueError(name)


class SegDataset(Dataset):
    def __init__(self, paths, mask_paths, size, train):
        self.paths, self.mask_paths = list(paths), list(mask_paths)
        self.size, self.train = size, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_rgb(self.paths[i]).resize((self.size, self.size), Image.BILINEAR)
        with Image.open(self.mask_paths[i]) as mm:
            m = mm.convert("L").resize((self.size, self.size), Image.NEAREST)
        x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy((np.asarray(m) > 127).astype(np.float32))[None]
        if self.train:
            if random.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            k = random.randint(0, 3)
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
            x = (x * (0.8 + 0.4 * random.random())).clamp(0, 1)
        mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
        std = torch.tensor(IMAGENET_STD)[:, None, None]
        return (x - mean) / std, y


def _dice_loss(logits, y):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()


def seg_scores(pred_bin, gt_bin):
    tp = np.logical_and(pred_bin, gt_bin).sum()
    fp = np.logical_and(pred_bin, ~gt_bin).sum()
    fn = np.logical_and(~pred_bin, gt_bin).sum()
    return tp, fp, fn


def train_segmenter(name, train_df, val_df, out_dir, size=512, epochs=40, batch=8, lr=1e-4,
                    num_workers=4, seed=0, encoder="resnet50", pretrained=True, verbose=True):
    """train_df/val_df need columns path, mask_path. Saves best.pt by val IoU."""
    out = Path(out_dir) / name
    if (out / "best.pt").exists() and (out / "train_log.csv").exists():
        if verbose:
            print(f"[skip] segmenter {name} already trained")
        return out / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    info = device_info()
    device = info["device"]
    amp_dtype = _amp_dtype(info)
    model = build_segmenter(name, encoder, pretrained).to(device)
    kw = dict(num_workers=num_workers, pin_memory=device == "cuda", persistent_workers=num_workers > 0)
    dl = DataLoader(SegDataset(train_df["path"], train_df["mask_path"], size, True), batch_size=batch,
                    shuffle=True, drop_last=len(train_df) > batch, **kw)
    dv = DataLoader(SegDataset(val_df["path"], val_df["mask_path"], size, False), batch_size=batch, **kw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(dl)))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    best_iou, log = -1, []
    for ep in range(epochs):
        model.train()
        tl = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                lg = model(x)
            loss = F.binary_cross_entropy_with_logits(lg.float(), y) + _dice_loss(lg.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        model.eval()
        TP = FP = FN = 0
        with torch.no_grad():
            for x, y in dv:
                with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                    pr = torch.sigmoid(model(x.to(device)).float()).cpu().numpy() > 0.5
                tp, fp, fn = seg_scores(pr, y.numpy() > 0.5)
                TP, FP, FN = TP + tp, FP + fp, FN + fn
        iou = TP / max(1, TP + FP + FN)
        log.append(dict(epoch=ep + 1, loss=tl / max(1, len(dl)), val_iou=iou))
        if verbose:
            print(f"  seg {name} ep{ep + 1:02d} loss {tl / max(1, len(dl)):.4f} val IoU {iou:.4f}")
        if iou > best_iou:
            best_iou = iou
            torch.save(model.state_dict(), out / "best.pt")
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    return out / "best.pt"


def load_segmenter(name, ckpt, encoder="resnet50"):
    m = build_segmenter(name, encoder, pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.eval()


@torch.no_grad()
def predict_prob(seg_model, img: Image.Image, size=512, tta=False, device="cpu"):
    """Building probability map at the image's own resolution.
    TTA = average of identity, horizontal flip and vertical flip (Sec 3.4)."""
    W, H = img.size
    x = torch.from_numpy(np.asarray(img.resize((size, size), Image.BILINEAR), np.float32) / 255.0).permute(2, 0, 1)
    x = ((x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None])[None].to(device)
    p = torch.sigmoid(seg_model(x))
    if tta:
        p = p + torch.sigmoid(seg_model(x.flip(-1))).flip(-1)
        p = p + torch.sigmoid(seg_model(x.flip(-2))).flip(-2)
        p = p / 3
    p = F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)
    return p[0, 0].float().cpu().numpy()


class TrainedSegmenter:
    """Adapter giving a trained segmentation network the same interface as
    rev_seg_orig.OriginalSegmenter (prepare / prob / postprocess / focus)."""
    threshold = 0.5

    def __init__(self, model, name, size=512, device="cpu"):
        self.model = model.to(device).eval()
        self.name, self.size, self.device = name, size, device

    def prepare(self, img):
        return np.asarray(img)

    def prob(self, img, tta=False):
        return predict_prob(self.model, img, self.size, tta, self.device)

    def postprocess(self, prob, watershed):
        return RD.postprocess(prob, watershed=watershed, thr=self.threshold)

    def focus(self, arr, mask):
        return RD.focus_image(arr, mask)


def as_segmenter(seg, name="segmenter", device="cpu"):
    return TrainedSegmenter(seg, name, device=device) if isinstance(seg, nn.Module) else seg


def _resize_nearest(a, size_wh):
    return np.asarray(Image.fromarray(a.astype(np.int32)).resize(size_wh, Image.NEAREST))


def evaluate_segmenter(seg, test_df, tta=False, device="cpu"):
    """Pixel IoU / Dice / precision / recall of the thresholded probability map against
    reference masks (column mask_path); if the column center_mask_path is present, also the
    IoU of the building at the tile centre after the full post-processing pipeline."""
    import rev_osm

    seg = as_segmenter(seg, device=device)
    TP = FP = FN = 0
    per_img, tgt = [], []
    has_center = "center_mask_path" in test_df.columns
    for r in test_df.itertuples():
        img = load_rgb(r.path)
        with Image.open(r.mask_path) as mm:
            gt = np.asarray(mm.convert("L")) > 127
        H, W = gt.shape
        p = seg.prob(img, tta)
        pr = _resize_nearest((p > seg.threshold).astype(np.uint8), (W, H)) > 0
        tp, fp, fn = seg_scores(pr, gt)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        per_img.append(tp / max(1, tp + fp + fn))
        cp = getattr(r, "center_mask_path", None) if has_center else None
        if isinstance(cp, str) and cp:
            with Image.open(cp) as cm:
                cgt = np.asarray(cm.convert("L")) > 127
            lab = seg.postprocess(seg.prob(img, True), True)
            tgt.append(rev_osm.target_iou(_resize_nearest(lab, (W, H)), cgt))
    out = dict(IoU=TP / max(1, TP + FP + FN), Dice=2 * TP / max(1, 2 * TP + FP + FN),
               Precision=TP / max(1, TP + FP), Recall=TP / max(1, TP + FN),
               mean_image_IoU=float(np.mean(per_img)) if per_img else float("nan"), n_images=len(per_img))
    if has_center:
        out.update(target_building_IoU=float(np.mean(tgt)) if tgt else float("nan"), n_target=len(tgt))
    return out


PIPELINE_CONFIGS = {
    # name: (use TTA, use opening+watershed)
    "seg": (False, False),
    "seg_tta": (True, False),
    "seg_tta_ws": (True, True),
}


def make_focus_images(seg, df, out_dir, seg_name, device="cpu", configs=None, verbose=True, **_):
    """Run the segmentation stage over every image and save the classifier inputs
    for each pipeline configuration. Returns {config: DataFrame(key, focus_path, fallback)}.
    `seg` is a trained nn.Module or an adapter such as rev_seg_orig.OriginalSegmenter."""
    configs = configs or list(PIPELINE_CONFIGS)
    seg = as_segmenter(seg, seg_name, device)
    out = {}
    done = all((Path(out_dir) / f"{seg_name}_{c}" / "index.csv").exists() for c in configs)
    if done:
        for c in configs:
            out[c] = pd.read_csv(Path(out_dir) / f"{seg_name}_{c}" / "index.csv")
        if verbose:
            print(f"[skip] focus images for {seg_name} already exist")
        return out
    rows = {c: [] for c in configs}
    for c in configs:
        (Path(out_dir) / f"{seg_name}_{c}").mkdir(parents=True, exist_ok=True)
    need_tta = any(PIPELINE_CONFIGS[c][0] for c in configs)
    need_plain = any(not PIPELINE_CONFIGS[c][0] for c in configs)
    t0 = time.time()
    for i, r in enumerate(df.itertuples()):
        img = load_rgb(r.path)
        arr = seg.prepare(img)
        p_plain = seg.prob(img, False) if need_plain else None
        p_tta = seg.prob(img, True) if need_tta else None
        for c in configs:
            use_tta, use_ws = PIPELINE_CONFIGS[c]
            lab = seg.postprocess(p_tta if use_tta else p_plain, use_ws)
            tgt = RD.select_target(lab)
            f, fb = seg.focus(arr, tgt)
            fp = Path(out_dir) / f"{seg_name}_{c}" / f"{r.key}.png"
            Image.fromarray(np.ascontiguousarray(f)).save(fp)
            rows[c].append(dict(key=r.key, focus_path=str(fp), fallback=fb))
        if verbose and (i + 1) % 250 == 0:
            print(f"  {seg_name}: {i + 1}/{len(df)} images ({time.time() - t0:.0f}s)")
    for c in configs:
        out[c] = pd.DataFrame(rows[c])
        out[c].to_csv(Path(out_dir) / f"{seg_name}_{c}" / "index.csv", index=False)
    return out


@torch.no_grad()
def segment_masks(seg, df, device="cpu", tta=True, watershed=True):
    """{key: bool mask at the image's resolution} after the full pipeline (used for zoom calibration)."""
    seg = as_segmenter(seg, device=device)
    out = {}
    for r in df.itertuples():
        img = load_rgb(r.path)
        lab = seg.postprocess(seg.prob(img, tta), watershed)
        out[r.key] = _resize_nearest((lab > 0).astype(np.uint8), img.size) > 0
    return out


# ----------------------------------------------------------------------------
# Grad-CAM
# ----------------------------------------------------------------------------
def resolve_module(model, path):
    if path == "auto":
        # ViTs classify from the CLS token, which patch tokens can only influence inside the last
        # block, so hook the output of the second-to-last block (= input of the last one).
        lists = [m for m in model.backbone.modules() if isinstance(m, nn.ModuleList)]
        return max(lists, key=len)[-2]
    m = model
    for part in path.split("."):
        m = m[int(part)] if re.fullmatch(r"-?\d+", part) else getattr(m, part)
    return m


def grad_cam(model, x, target, layer_path, fmt):
    """Returns a HxW map in [0,1] for class `target` (x: 1x3xHxW)."""
    layer = resolve_module(model, layer_path)
    store = {}

    def fwd_hook(_, __, output):
        a = output[0] if isinstance(output, (tuple, list)) else output
        store["a"] = a
        a.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x)
            logits[0, target].backward()
    finally:
        h.remove()
    a, g = store["a"].detach().float(), store["g"].detach().float()
    if fmt == "tokens":
        n = a.shape[1]
        side = math.isqrt(n)
        pre = n - side * side
        a = a[:, pre:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
        g = g[:, pre:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
    elif fmt == "nhwc":
        a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp_min(1e-8)).cpu().numpy()
