"""
DMSF Edge-side inference.

Reads input (video/images), runs backbone up to the selected split point,
compresses + 1-bit quantises the feature, and sends the payload to the cloud
via a TCP socket.

Usage:
  python edge_inference.py --weights runs/train/best.pt \
                            --source video.mp4 \
                            --split-point auto \
                            --bandwidth 10 \
                            --cloud-host 192.168.1.100 --cloud-port 9000

  split-point: int (3,5,7,10) or 'auto' (profile + pick by bandwidth)
  bandwidth  : Mbps (used only when split-point=auto)
"""

import argparse
import io
import pickle
import socket
import struct
import time
import cv2
import torch
import numpy as np
from pathlib import Path

from models.dmsf import DMSF
from utils.split_selector import SplitSelector, LayerProfiler, SPLIT_CHANNELS


# --------------------------------------------------------------------------- #
# Socket helpers
# --------------------------------------------------------------------------- #
def send_payload(sock: socket.socket, payload: dict):
    """Pickle payload, prefix with 4-byte length, send."""
    data = pickle.dumps(payload)
    sock.sendall(struct.pack('>I', len(data)) + data)


def recv_result(sock: socket.socket) -> dict:
    """Receive length-prefixed pickle from cloud."""
    raw_len = _recv_exactly(sock, 4)
    length = struct.unpack('>I', raw_len)[0]
    data = _recv_exactly(sock, length)
    return pickle.loads(data)


def _recv_exactly(sock, n):
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionResetError("Cloud disconnected")
        buf += chunk
    return buf


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights',     required=True)
    p.add_argument('--source',      required=True,    help='video file or image dir')
    p.add_argument('--split-point', default='auto',   help='3|5|7|10|auto')
    p.add_argument('--bandwidth',   type=float, default=10.0, help='Mbps for auto selection')
    p.add_argument('--batch',       type=int, default=1)
    p.add_argument('--imgsz',       type=int, default=640)
    p.add_argument('--cloud-host',  default='127.0.0.1')
    p.add_argument('--cloud-port',  type=int, default=9000)
    p.add_argument('--device',      default='cpu')
    p.add_argument('--nc',          type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # ── Load model ──────────────────────────────────────────────────────────
    model = DMSF(nc=args.nc).to(device)
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state if isinstance(state, dict) else state.state_dict(),
                          strict=False)
    model.eval()
    print(f"[Edge] Model loaded from {args.weights}")

    # ── Select split point ───────────────────────────────────────────────────
    if args.split_point == 'auto':
        print("[Edge] Profiling layers for split point selection …")
        profiler = LayerProfiler(model, device)
        edge_times, cloud_times = profiler.profile(img_size=args.imgsz,
                                                   batch_size=args.batch)
        selector = SplitSelector(edge_times, cloud_times, batch_size=args.batch)
        bw_bps = args.bandwidth * 1e6
        split_point = selector.select(bw_bps)
        selector.report(bw_bps)
        print(f"[Edge] Selected split point: {split_point}")
    else:
        split_point = int(args.split_point)
        assert split_point in SPLIT_CHANNELS, f"Invalid split point {split_point}"

    # ── Connect to cloud ─────────────────────────────────────────────────────
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.cloud_host, args.cloud_port))
    print(f"[Edge] Connected to cloud {args.cloud_host}:{args.cloud_port}")

    # Send handshake: split point + nc
    send_payload(sock, {'type': 'HANDSHAKE', 'split_point': split_point, 'nc': args.nc})

    # ── Source: video or image list ──────────────────────────────────────────
    source = Path(args.source)
    if source.is_file() and source.suffix.lower() in ('.mp4', '.avi', '.mov', '.mkv'):
        cap = cv2.VideoCapture(str(source))
        frames_iter = _video_frames(cap, args.imgsz)
    else:
        exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        paths = sorted([p for p in source.iterdir() if p.suffix.lower() in exts]) \
                if source.is_dir() else [source]
        frames_iter = _image_frames(paths, args.imgsz)

    # ── Inference loop ───────────────────────────────────────────────────────
    batch = []
    total_frames = 0
    t_start = time.perf_counter()

    for frame_tensor in frames_iter:
        batch.append(frame_tensor)
        if len(batch) < args.batch:
            continue

        imgs = torch.stack(batch, 0).to(device)
        batch = []

        t0 = time.perf_counter()
        payload = model.forward_edge(imgs, split_point)
        t_edge = (time.perf_counter() - t0) * 1000

        send_payload(sock, {'type': 'FEATURES', **payload})

        result = recv_result(sock)
        t_total = (time.perf_counter() - t0) * 1000

        total_frames += args.batch
        print(f"[Edge] Batch {total_frames // args.batch:4d}  "
              f"edge={t_edge:.1f}ms  total={t_total:.1f}ms  "
              f"detections={result.get('n_det', '?')}")

    # Flush remaining frames
    if batch:
        imgs = torch.stack(batch, 0).to(device)
        payload = model.forward_edge(imgs, split_point)
        send_payload(sock, {'type': 'FEATURES', **payload})
        recv_result(sock)

    # Signal end
    send_payload(sock, {'type': 'END'})
    sock.close()

    elapsed = time.perf_counter() - t_start
    print(f"\n[Edge] Done. {total_frames} frames in {elapsed:.2f}s "
          f"({total_frames / elapsed:.2f} fps)")


def _video_frames(cap, img_size):
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (img_size, img_size))
        tensor = torch.from_numpy(frame[:, :, ::-1].copy()).float() / 255.0
        yield tensor.permute(2, 0, 1)
    cap.release()


def _image_frames(paths, img_size):
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = cv2.resize(img, (img_size, img_size))
        tensor = torch.from_numpy(img[:, :, ::-1].copy()).float() / 255.0
        yield tensor.permute(2, 0, 1)


if __name__ == '__main__':
    main()
