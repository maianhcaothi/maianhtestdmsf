"""
Smoke test: 2 epochs, random data, CPU.
Tests: forward, loss, backward, forward_edge/cloud, evaluate stub.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import random
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from models.dmsf import DMSF
from utils.loss import ComputeLoss

# ── Config ────────────────────────────────────────────────────────────────────
EPOCHS  = 2
BATCH   = 2
IMGSZ   = 128   # tiny image for speed
NC      = 10
DEVICE  = torch.device('cpu')
SPLIT_POINTS = [3, 5, 7, 10]

print(f'Device: {DEVICE}  |  Image: {IMGSZ}x{IMGSZ}  |  Batch: {BATCH}')

# ── Model ─────────────────────────────────────────────────────────────────────
print('\n[1] Building model...')
model = DMSF(nc=NC).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f'    Parameters: {n_params:.2f}M')

# ── Synthetic dataset ─────────────────────────────────────────────────────────
print('\n[2] Creating synthetic data...')
N = 6  # 6 images total
imgs = torch.rand(N, 3, IMGSZ, IMGSZ)

# targets: (batch_idx, cls, cx, cy, w, h) — 3 boxes per image
target_rows = []
for i in range(N):
    for _ in range(3):
        cls = random.randint(0, NC - 1)
        cx, cy, w, h = random.uniform(0.2, 0.8), random.uniform(0.2, 0.8), \
                       random.uniform(0.05, 0.3), random.uniform(0.05, 0.3)
        target_rows.append([i, cls, cx, cy, w, h])
targets_all = torch.tensor(target_rows, dtype=torch.float32)

# Simple dataloader that yields the same batch each time
def make_loader():
    for start in range(0, N - BATCH + 1, BATCH):
        imgs_b = imgs[start:start+BATCH].to(DEVICE)
        mask = (targets_all[:, 0] >= start) & (targets_all[:, 0] < start + BATCH)
        tgt_b = targets_all[mask].clone()
        tgt_b[:, 0] -= start  # re-index batch_idx to 0-based
        yield imgs_b, tgt_b.to(DEVICE)

# ── Optimizer + Loss ──────────────────────────────────────────────────────────
optimizer    = optim.SGD(model.parameters(), lr=0.01, momentum=0.937)
compute_loss = ComputeLoss(model, nc=NC)

# ── Training loop ─────────────────────────────────────────────────────────────
print('\n[3] Training...')
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for imgs_b, tgt_b in make_loader():
        sp = random.choice(SPLIT_POINTS)
        optimizer.zero_grad()
        preds = model(imgs_b, split_point=sp)
        loss, (lb, lo, lc) = compute_loss(preds, tgt_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
        print(f'  epoch {epoch+1}  sp={sp}  '
              f'loss={loss.item():.4f} (box={lb:.4f} obj={lo:.4f} cls={lc:.4f})')

    print(f'  → epoch {epoch+1} avg_loss={total_loss/n_batches:.4f}')

# ── Edge / Cloud split pipeline ───────────────────────────────────────────────
print('\n[4] Testing edge→cloud pipeline...')
model.eval()
dummy = torch.rand(1, 3, IMGSZ, IMGSZ).to(DEVICE)

for sp in SPLIT_POINTS:
    payload  = model.forward_edge(dummy, split_point=sp)
    out      = model.forward_cloud(payload, device=str(DEVICE))
    feat_kb  = payload['x_bit'].numel() / 8 / 1024  # 1-bit packed → bytes → KB
    pred_shape = out[0].shape if isinstance(out, tuple) else out.shape
    print(f'  split={sp:2d}  feat={feat_kb:.1f}KB  '
          f'cloud_out={pred_shape}')

# ── Eval mode forward ─────────────────────────────────────────────────────────
print('\n[5] Testing eval forward (all split points)...')
with torch.no_grad():
    for sp in SPLIT_POINTS:
        out = model(dummy, split_point=sp)
        shape = out[0].shape if isinstance(out, tuple) else out.shape
        print(f'  split={sp:2d}  output={shape}')

print('\n✓ All tests passed')
