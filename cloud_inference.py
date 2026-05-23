"""
DMSF Cloud-side inference server.

Listens for edge payloads, runs feature recovery + backbone tail + GSC +
FPN + Detect head, returns detection count (and optionally bounding boxes)
to the edge.

Usage:
  python cloud_inference.py --weights runs/train/best.pt \
                             --port 9000 --device cuda:0
"""

import argparse
import pickle
import socket
import struct
import time
import torch
from pathlib import Path

from models.dmsf import DMSF
from utils.metrics import non_max_suppression


# --------------------------------------------------------------------------- #
# Socket helpers (same protocol as edge_inference.py)
# --------------------------------------------------------------------------- #
def recv_payload(sock: socket.socket) -> dict:
    raw_len = _recv_exactly(sock, 4)
    length = struct.unpack('>I', raw_len)[0]
    data = _recv_exactly(sock, length)
    return pickle.loads(data)


def send_result(sock: socket.socket, result: dict):
    data = pickle.dumps(result)
    sock.sendall(struct.pack('>I', len(data)) + data)


def _recv_exactly(sock, n):
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionResetError("Edge disconnected")
        buf += chunk
    return buf


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights',  required=True)
    p.add_argument('--port',     type=int, default=9000)
    p.add_argument('--device',   default='cpu')
    p.add_argument('--nc',       type=int, default=10)
    p.add_argument('--conf',     type=float, default=0.25)
    p.add_argument('--iou',      type=float, default=0.45)
    p.add_argument('--send-boxes', action='store_true',
                   help='send full bounding box results back to edge')
    return p.parse_args()


def handle_client(conn: socket.socket, model: DMSF, device, args):
    """Handle one edge client connection."""
    # Handshake
    hs = recv_payload(conn)
    assert hs['type'] == 'HANDSHAKE'
    split_point = hs['split_point']
    print(f"[Cloud] Handshake: split_point={split_point}, nc={hs.get('nc', args.nc)}")

    batch_idx = 0
    while True:
        try:
            msg = recv_payload(conn)
        except ConnectionResetError:
            print("[Cloud] Edge disconnected.")
            break

        if msg['type'] == 'END':
            print("[Cloud] Received END signal. Session complete.")
            break

        assert msg['type'] == 'FEATURES'
        t0 = time.perf_counter()

        payload = {
            'x_bit':  msg['x_bit'],
            'mu':     msg['mu'],
            'sigma':  msg['sigma'],
            'split':  msg['split'],
        }

        out = model.forward_cloud(payload, device=str(device))

        # Non-max suppression
        if isinstance(out, tuple):
            pred_concat = out[0]   # (bs, N, 5+nc) from eval-mode Detect
        else:
            pred_concat = out      # training mode — shouldn't happen here

        dets = non_max_suppression(pred_concat,
                                   conf_thres=args.conf,
                                   iou_thres=args.iou)
        t_ms = (time.perf_counter() - t0) * 1000
        n_det = sum(len(d) for d in dets)

        result = {'n_det': n_det, 'cloud_ms': round(t_ms, 2)}
        if args.send_boxes:
            result['boxes'] = [d.cpu().tolist() for d in dets]

        send_result(conn, result)
        batch_idx += 1
        print(f"[Cloud] Batch {batch_idx:4d}  cloud={t_ms:.1f}ms  det={n_det}")

    conn.close()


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
    print(f"[Cloud] Model loaded. Listening on port {args.port} …")

    # ── Server ───────────────────────────────────────────────────────────────
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('0.0.0.0', args.port))
    srv.listen(5)

    while True:
        conn, addr = srv.accept()
        print(f"[Cloud] Connection from {addr}")
        try:
            handle_client(conn, model, device, args)
        except Exception as e:
            print(f"[Cloud] Error handling client: {e}")
            conn.close()


if __name__ == '__main__':
    main()
