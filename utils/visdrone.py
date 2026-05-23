"""
VisDrone2019-DET dataset loader in YOLO format.

Expected directory layout after running prepare_visdrone():
  data/visdrone/
    images/
      train/  *.jpg
      val/    *.jpg
    labels/
      train/  *.txt   (YOLO: cls cx cy w h, normalised)
      val/    *.txt

VisDrone class mapping (0-indexed, 10 classes total):
  0: pedestrian   1: people         2: bicycle       3: car
  4: van          5: truck          6: tricycle       7: awning-tricycle
  8: bus          9: motor

Usage:
  from utils.visdrone import VisDroneDataset
  ds = VisDroneDataset("data/visdrone/images/train", img_size=640, augment=True)
  loader = DataLoader(ds, batch_size=16, collate_fn=ds.collate_fn)
"""

import os
import cv2
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset


# --------------------------------------------------------------------------- #
# Augmentation helpers
# --------------------------------------------------------------------------- #
def _letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bot = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bot, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def _random_hsv(img, h=0.015, s=0.7, v=0.4):
    r = np.random.uniform(-1, 1, 3) * [h, s, v] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(np.uint8)
    lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
    img_hsv = cv2.merge((cv2.LUT(hue, lut_hue),
                         cv2.LUT(sat, lut_sat),
                         cv2.LUT(val, lut_val)))
    cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR, dst=img)


def _random_flip(img, labels):
    if np.random.random() < 0.5:
        img = np.fliplr(img)
        if labels.size:
            labels[:, 1] = 1 - labels[:, 1]
    return img, labels


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class VisDroneDataset(Dataset):
    NC = 10

    def __init__(self, img_dir: str, img_size: int = 640, augment: bool = False):
        self.img_dir = Path(img_dir)
        self.img_size = img_size
        self.augment = augment

        self.img_files = sorted([
            p for p in self.img_dir.iterdir()
            if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')
        ])
        self.label_files = [
            Path(str(p).replace('/images/', '/labels/').replace(p.suffix, '.txt'))
            for p in self.img_files
        ]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        label_path = self.label_files[idx]

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        labels = []
        if label_path.exists():
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        labels.append([float(v) for v in parts])
        labels = np.array(labels, dtype=np.float32).reshape(-1, 5)

        # Letterbox resize
        img, ratio, pad = _letterbox(img, self.img_size)

        if self.augment:
            _random_hsv(img)
            img, labels = _random_flip(img, labels)

        # HWC BGR → CHW RGB float32 [0,1]
        img = img[:, :, ::-1].copy()
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        # Labels stay as normalised cx,cy,w,h
        if labels.size == 0:
            labels_t = torch.zeros((0, 5))
        else:
            labels_t = torch.from_numpy(labels)

        return img, labels_t, str(img_path)

    @staticmethod
    def collate_fn(batch):
        imgs, labels_list, paths = zip(*batch)
        imgs = torch.stack(imgs, 0)
        # Prepend batch index to each label row → (batch_idx, cls, cx, cy, w, h)
        targets = []
        for i, lbl in enumerate(labels_list):
            if lbl.shape[0]:
                idx = torch.full((lbl.shape[0], 1), i, dtype=torch.float32)
                targets.append(torch.cat([idx, lbl], dim=1))
        targets = torch.cat(targets, 0) if targets else torch.zeros((0, 6))
        return imgs, targets, paths


# --------------------------------------------------------------------------- #
# VisDrone → YOLO label converter
# --------------------------------------------------------------------------- #
def prepare_visdrone(src_root: str, dst_root: str, splits=('train', 'val')):
    """
    Convert VisDrone2019-DET annotation format to YOLO format.

    VisDrone annotation columns:
      bbox_left, bbox_top, bbox_width, bbox_height, score, category_id, truncation, occlusion
    category_id: 1=pedestrian … 10=motor, 0=ignored region
    Maps to YOLO 0-indexed classes 0..9 (skip ignored=0 and other=11).
    """
    import shutil

    VISDRONE_TO_YOLO = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4,
                        6: 5, 7: 6, 8: 7, 9: 8, 10: 9}

    src = Path(src_root)
    dst = Path(dst_root)

    split_map = {'train': 'VisDrone2019-DET-train',
                 'val':   'VisDrone2019-DET-val',
                 'test':  'VisDrone2019-DET-test-dev'}

    for split in splits:
        folder = split_map.get(split, split)
        img_src = src / folder / 'images'
        ann_src = src / folder / 'annotations'

        img_dst = dst / 'images' / split
        lbl_dst = dst / 'labels' / split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        img_files = sorted(img_src.glob('*.jpg'))
        from tqdm import tqdm
        from PIL import Image as _PIL
        for img_file in tqdm(img_files, desc=f'  {split}', unit='img'):
            # Copy image
            shutil.copy(img_file, img_dst / img_file.name)

            # Get dimensions from header only (no pixel decode)
            ann_file = ann_src / img_file.with_suffix('.txt').name
            try:
                with _PIL.open(img_file) as _im:
                    W, H = _im.size
            except Exception:
                continue

            lines = []
            if ann_file.exists():
                with open(ann_file) as f:
                    for row in f:
                        cols = row.strip().split(',')
                        if len(cols) < 6:
                            continue
                        x, y, bw, bh = (int(cols[i]) for i in range(4))
                        cat = int(cols[5])
                        if cat not in VISDRONE_TO_YOLO:
                            continue
                        cls = VISDRONE_TO_YOLO[cat]
                        cx = (x + bw / 2) / W
                        cy = (y + bh / 2) / H
                        nw = bw / W
                        nh = bh / H
                        lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

            with open(lbl_dst / img_file.with_suffix('.txt').name, 'w') as f:
                f.writelines(lines)

        print(f"[VisDrone] Converted {split}: {len(list(img_dst.glob('*.jpg')))} images")
