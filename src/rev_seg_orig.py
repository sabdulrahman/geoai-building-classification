"""
rev_seg_orig.py - the paper's ORIGINAL segmentation stage, reproduced exactly from
`Classifying_Building_prediction.ipynb`:

  * RefineNet (ResNet-34 backbone) with weights pretrained on the Inria Aerial Image
    Labeling dataset, released by the `building_footprint_segmentation` package
    (https://github.com/fuzailpalnak/building-footprint-segmentation, Apache-2.0).
    The model definition below is vendored from that package (file
    building_footprint_segmentation/seg/binary/models/refinenet.py) so that the
    package's very old pinned dependencies do not need to be installed.
  * input resized to 512x512, per-channel min-max scaling + ImageNet normalisation
  * test-time augmentation: average of identity, horizontal flip, vertical flip
  * threshold 0.4
  * morphological opening (3x3, 2 iterations) + distance-transform watershed
    (sure foreground = normalised distance > 0.1, dilated 2x; sure background = mask
    dilated 3x)
  * connected components kept if 500 <= area <= 100,000 pixels (at 512x512)
  * classifier input = bounding box of the building + 20 px padding

The original notebook used OpenCV; this re-implementation uses SciPy/scikit-image
equivalents so no extra dependency is required.

Copyright notice for the vendored model code:
  Copyright (c) Fuzail Palnak. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

WEIGHTS_URL = "https://github.com/fuzailpalnak/building-footprint-segmentation/releases/download/alpha/refine.zip"
SIZE = 512
THRESHOLD = 0.4
MIN_AREA, MAX_AREA = 500, 100_000
PAD = 20


# ----------------------------------------------------------------------------- vendored model
def convolution_3x3(in_planes, out_planes, stride=1, padding=1, bias=True):
    return nn.Conv2d(in_planes, out_planes, kernel_size=(3, 3), stride=(stride, stride), padding=padding, bias=bias)


def convolution_1x1(in_planes, out_planes, stride=1, padding=0, bias=True):
    return nn.Conv2d(in_planes, out_planes, kernel_size=(1, 1), stride=(stride, stride), padding=padding, bias=bias)


class ResidualConvolutionUnit(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.non_linearity = nn.ReLU(inplace=True)
        self.convolution_layer_1 = convolution_3x3(in_planes, out_planes)
        self.convolution_layer_2 = convolution_3x3(out_planes, out_planes)

    def forward(self, x):
        residual = x
        x = self.non_linearity(x)
        x = self.convolution_layer_1(x)
        x = self.non_linearity(x)
        x = self.convolution_layer_2(x)
        return residual + x


class MultiResolutionFusion(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.convolution_layer_lower_inputs = convolution_3x3(in_planes, out_planes)
        self.convolution_layer_higher_inputs = convolution_3x3(out_planes, out_planes)

    def forward(self, backbone_features, refine_block_features=None):
        if refine_block_features is None:
            return self.convolution_layer_higher_inputs(backbone_features)
        backbone_features = self.convolution_layer_higher_inputs(backbone_features)
        refine_block_features = self.convolution_layer_lower_inputs(refine_block_features)
        refine_block_features = F.interpolate(refine_block_features, scale_factor=2, mode="bilinear",
                                              align_corners=True)
        return refine_block_features + backbone_features


class ChainedResidualPooling(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.non_linearity = nn.ReLU(inplace=True)
        self.convolution_layer_1 = convolution_3x3(in_planes=in_planes, out_planes=out_planes)
        self.max_pooling_layer = nn.MaxPool2d((5, 5), stride=1, padding=2)

    def forward(self, x):
        x_non_linearity = self.non_linearity(x)
        first_pass = self.max_pooling_layer(x_non_linearity)
        first_pass = self.convolution_layer_1(first_pass)
        intermediate_sum = first_pass + x_non_linearity
        second_pass = self.max_pooling_layer(first_pass)
        second_pass = self.convolution_layer_1(second_pass)
        return second_pass + intermediate_sum


class RefineBlock(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.residual_convolution_unit = ResidualConvolutionUnit(out_planes, out_planes)
        self.multi_resolution_fusion = MultiResolutionFusion(in_planes, out_planes)
        self.chained_residual_pooling = ChainedResidualPooling(out_planes, out_planes)

    def forward(self, backbone_features, refine_block_features=None):
        x = self.residual_convolution_unit(backbone_features)
        x = self.residual_convolution_unit(x)
        x = self.multi_resolution_fusion(x, refine_block_features) if refine_block_features is not None \
            else self.multi_resolution_fusion(x)
        x = self.chained_residual_pooling(x)
        return self.residual_convolution_unit(x)


class ReFineNet(nn.Module):
    def __init__(self, res_net_to_use="resnet34", num_classes=1):
        super().__init__()
        from torchvision import models

        res_net = getattr(models, res_net_to_use)(weights=None)   # weights come from the checkpoint
        self.layer0 = nn.Sequential(res_net.conv1, res_net.bn1, res_net.relu, res_net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = res_net.layer1, res_net.layer2, res_net.layer3, res_net.layer4
        feats = [256, 512, 1024, 2048] if res_net_to_use == "resnet50" else [64, 128, 256, 512]
        self.convolution_layer_4_dim_reduction = convolution_3x3(feats[-1], 512)
        self.convolution_layer_3_dim_reduction = convolution_3x3(feats[-2], 256)
        self.convolution_layer_2_dim_reduction = convolution_3x3(feats[-3], 256)
        self.convolution_layer_1_dim_reduction = convolution_3x3(feats[-4], 256)
        self.refine_block_4 = RefineBlock(512, 512)
        self.refine_block_3 = RefineBlock(512, 256)
        self.refine_block_2 = RefineBlock(256, 256)
        self.refine_block_1 = RefineBlock(256, 256)
        self.residual_convolution_unit = ResidualConvolutionUnit(256, 256)
        self.final_layer = convolution_1x1(256, num_classes)

    def forward(self, x):
        l0 = self.layer0(x)
        l1 = self.layer1(l0)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        b4 = self.convolution_layer_4_dim_reduction(l4)
        b3 = self.convolution_layer_3_dim_reduction(l3)
        b2 = self.convolution_layer_2_dim_reduction(l2)
        b1 = self.convolution_layer_1_dim_reduction(l1)
        r4 = self.refine_block_4(b4)
        r3 = self.refine_block_3(b3, r4)
        r3 = self.refine_block_2(b2, r3)
        r1 = self.refine_block_1(b1, r3)
        r = self.residual_convolution_unit(r1)
        r = self.residual_convolution_unit(r)
        out = self.final_layer(r)
        return F.interpolate(out, scale_factor=4, mode="bilinear", align_corners=True)


def load_pretrained(cache_dir, device="cpu"):
    model = ReFineNet()
    sd = torch.hub.load_state_dict_from_url(WEIGHTS_URL, model_dir=str(cache_dir), map_location="cpu",
                                            progress=True)
    if "model" in sd:
        sd = sd["model"]
    sd = {(k.split(".", 1)[1] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


# ----------------------------------------------------------------------------- preprocessing
def min_max_image_net(img: np.ndarray) -> np.ndarray:
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[2]):
        c, d = img[:, :, i].min(), img[:, :, i].max()
        out[:, :, i] = (img[:, :, i] - c) / max(d - c, 1e-6)
    out -= np.array([0.485, 0.456, 0.406], np.float32)
    out /= np.array([0.229, 0.224, 0.225], np.float32)
    return out


# ----------------------------------------------------------------------------- post-processing
def _rect(n=3):
    return np.ones((n, n), bool)


def postprocess_original(prob, watershed=True, thr=THRESHOLD):
    """Instance label image at 512x512, following the original notebook."""
    from scipy import ndimage as ndi
    from skimage.measure import label as cc_label
    from skimage.segmentation import watershed as ws

    mask = prob > thr
    if watershed:
        mask = ndi.binary_opening(mask, structure=_rect(3), iterations=2)
        if mask.any():
            dist = ndi.distance_transform_edt(mask)
            dist = dist / max(dist.max(), 1e-6)
            sure_fg = ndi.binary_dilation(dist > 0.1, structure=_rect(3), iterations=2)
            sure_bg = ndi.binary_dilation(mask, structure=_rect(3), iterations=3)
            unknown = sure_bg & ~sure_fg
            markers = cc_label(sure_fg, connectivity=2) + 1
            markers[unknown] = 0
            lab = ws(-dist, markers, watershed_line=True)
            mask = lab > 1
    lab = cc_label(mask, connectivity=2)
    if lab.max():
        areas = np.bincount(lab.ravel())
        bad = np.where((areas < MIN_AREA) | (areas > MAX_AREA))[0]
        bad = bad[bad != 0]
        if len(bad):
            lab[np.isin(lab, bad)] = 0
    return lab


def crop_original(arr512, mask, pad=PAD):
    """Bounding box of the selected building + padding (no background dimming)."""
    if mask is None or not mask.any():
        return arr512, True
    ys, xs = np.where(mask)
    H, W = mask.shape
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)
    return arr512[y0:y1, x0:x1], False


# ----------------------------------------------------------------------------- pipeline adapter
class OriginalSegmenter:
    """Adapter used by rev_train.make_focus_images / evaluation."""
    name = "refinenet_inria"
    threshold = THRESHOLD

    def __init__(self, cache_dir, device="cpu"):
        self.device = device
        self.model = load_pretrained(cache_dir, device)

    def prepare(self, img: Image.Image) -> np.ndarray:
        # cv2.INTER_AREA downsampling ~ PIL BOX; upsampling (500 -> 512) ~ bilinear
        resample = Image.BOX if min(img.size) > SIZE else Image.BILINEAR
        return np.asarray(img.convert("RGB").resize((SIZE, SIZE), resample))

    @torch.no_grad()
    def prob(self, img: Image.Image, tta=False) -> np.ndarray:
        arr = self.prepare(img)
        x = torch.from_numpy(np.moveaxis(min_max_image_net(arr.astype(np.float32)), -1, 0)).float()[None].to(self.device)
        p = torch.sigmoid(self.model(x))
        if tta:
            p = (p + torch.flip(torch.sigmoid(self.model(torch.flip(x, dims=[3]))), dims=[3])
                 + torch.flip(torch.sigmoid(self.model(torch.flip(x, dims=[2]))), dims=[2])) / 3
        return p[0, 0].cpu().numpy()

    def postprocess(self, prob, watershed):
        return postprocess_original(prob, watershed=watershed)

    def focus(self, arr, mask):
        return crop_original(arr, mask)

    def binary(self, img, tta=True, watershed=True):
        """Final building mask (all kept segments) at 512x512."""
        return self.postprocess(self.prob(img, tta), watershed) > 0
