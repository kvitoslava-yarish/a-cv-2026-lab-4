import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from torch.utils.data import Dataset

S3 = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON16"
TARGET_MPP = 0.5
PATCH_PX = 256


def check_name(name):
    if not name.startswith(("normal_", "tumor_")):
        raise ValueError(f"{name}: only original training slides (normal_*, tumor_*) are allowed")


def slide_center(name):
    kind, num = name.split("_")
    return int(int(num) > (100 if kind == "normal" else 70))


def download(name, slide_dir):
    check_name(name)
    slide_dir = Path(slide_dir)
    slide_dir.mkdir(parents=True, exist_ok=True)
    keys = [f"images/{name}.tif"] + ([f"annotations/{name}.xml"] if name.startswith("tumor") else [])
    for key in keys:
        path = slide_dir / Path(key).name
        if path.exists():
            continue
        tmp = path.with_suffix(".part")
        with requests.get(f"{S3}/{key}", stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                shutil.copyfileobj(r.raw, f, length=16 * 2**20)
        tmp.rename(path)
    xml = slide_dir / f"{name}.xml"
    return slide_dir / f"{name}.tif", xml if xml.exists() else None


def slide_mpp(slide):
    return float(slide.properties.get("openslide.mpp-x", 0.243))


def thumbnail(slide, downsample):
    w, h = slide.dimensions
    img = np.array(slide.get_thumbnail((w // downsample, h // downsample)).convert("RGB"))
    return img, w / img.shape[1]


def tissue_mask(rgb, min_area=200):
    sat = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1], 7)
    thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((sat > max(thr, 15)) & (rgb.mean(-1) > 30)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.r_[False, stats[1:, cv2.CC_STAT_AREA] >= min_area]
    return keep[comp].astype(np.uint8)


def read_annotations(xml_path):
    polys = {"tumour": [], "exclusion": []}
    if xml_path is None:
        return polys
    for ann in ET.parse(xml_path).getroot().iter("Annotation"):
        pts = sorted(ann.iter("Coordinate"), key=lambda c: int(c.get("Order")))
        xy = np.array([[float(c.get("X")), float(c.get("Y"))] for c in pts])
        key = "exclusion" if ann.get("PartOfGroup") in ("_2", "Exclusion") else "tumour"
        polys[key].append(xy)
    return polys


def tumour_mask(polys, shape, scale):
    mask = np.zeros(shape, np.uint8)
    for key, value in (("tumour", 1), ("exclusion", 0)):
        for xy in polys[key]:
            cv2.fillPoly(mask, [np.round(xy / scale).astype(np.int32)], value)
    return mask


def tile_grid(slide, tissue, tumour, scale, min_tissue):
    patch0 = int(round(PATCH_PX * TARGET_MPP / slide_mpp(slide)))
    w0, h0 = slide.dimensions
    coords, tumour_frac = [], []
    for y in range(0, h0 - patch0 + 1, patch0):
        for x in range(0, w0 - patch0 + 1, patch0):
            ys, xs = slice(int(y / scale), int((y + patch0) / scale) + 1), slice(int(x / scale), int((x + patch0) / scale) + 1)
            if tissue[ys, xs].mean() >= min_tissue:
                coords.append((x, y))
                tumour_frac.append(tumour[ys, xs].mean())
    return np.array(coords, np.int32).reshape(-1, 2), np.array(tumour_frac, np.float32), patch0


def read_window(slide, center, downsample, size=512):
    level = slide.get_best_level_for_downsample(downsample)
    level_ds = slide.level_downsamples[level]
    top_left = (int(center[0] - size / 2 * downsample), int(center[1] - size / 2 * downsample))
    read = int(round(size * downsample / level_ds))
    img = slide.read_region(top_left, level, (read, read)).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.array(img), np.array(top_left)


class TileDataset(Dataset):
    def __init__(self, path, coords, patch0, out_px=224):
        self.path, self.coords, self.patch0, self.out_px = str(path), coords, patch0, out_px
        self.slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.slide is None:
            import openslide

            self.slide = openslide.OpenSlide(self.path)
            self.level = self.slide.get_best_level_for_downsample(self.patch0 / PATCH_PX)
            self.size = int(round(self.patch0 / self.slide.level_downsamples[self.level]))
        x, y = self.coords[i]
        img = self.slide.read_region((int(x), int(y)), self.level, (self.size, self.size)).convert("RGB")
        img = img.resize((self.out_px, self.out_px), Image.BILINEAR)
        return torch.from_numpy(np.array(img)).permute(2, 0, 1)
