"""
Run the tracker on the LaSOT test set (the 280 sequences that are not in the
training split) and report success AUC, normalised precision and precision.

    python test_lasot.py --name TempoTrack_lasot --gpu 0     # run several of these, any GPUs:
                                                             # they share one work list
    python test_lasot.py --name TempoTrack_lasot --report    # scores of the finished sequences

    --oracle           also load the global redetector (needed when the settings use it)
    --cfg '<json>'     tracker settings on top of the plain ones (DEFAULT_CFG in smart_tracker.py)
    --set heldout      the 70 training sequences kept out of the LaSOT training (last one of
                       every class) instead of the test set: for choosing settings

Weights: V6_WEIGHTS=/path/to/weights_without_.pth (default: the GOT-10k model).
Results: results_lasot/<name>/<sequence>.txt   N x 4: xmin,ymin,width,height

Metrics as in the pytracking / OSTrack evaluation: frames where the target is
fully occluded or out of view count as failures.
"""
import os
import json
import time
import argparse
import numpy as np
import torch
from PIL import Image

from smart_tracker import SmartTracker, PLAIN_CFG
from global_redetector import make_template, detect_local
from track_smart import load_main, load_redetector

lasot_root = "data/LaSOT"
train_split = "data_specs/lasot_train_split.txt"
result_root = "results_lasot"
main_kind = "full_v6"


which_set = "test"


def test_sequences():
    with open(train_split) as f:
        train = {l.strip() for l in f if l.strip()}
    if which_set == "heldout":
        last = {}
        for n in train:
            c, k = n.rsplit('-', 1)
            last[c] = max(last.get(c, 0), int(k))
        return [f"{c}-{k}" for c, k in sorted(last.items())]
    seqs = []
    for c in sorted(os.listdir(lasot_root)):
        if os.path.isdir(os.path.join(lasot_root, c)):
            seqs += [s for s in sorted(os.listdir(os.path.join(lasot_root, c))) if s not in train]
    return seqs


def load_sequence(seq):
    folder = os.path.join(lasot_root, seq.split('-')[0], seq)
    gt = np.loadtxt(os.path.join(folder, 'groundtruth.txt'), delimiter=',').reshape(-1, 4)
    frames = sorted(f for f in os.listdir(os.path.join(folder, 'img')) if f.lower().endswith('.jpg'))
    flags = []
    for name in ('full_occlusion.txt', 'out_of_view.txt'):
        with open(os.path.join(folder, name)) as f:
            flags.append(np.array([int(x) for x in f.read().replace('\n', ',').split(',') if x.strip() != '']))
    n = min(len(frames), len(gt))
    visible = (flags[0][:n] == 0) & (flags[1][:n] == 0)
    return [os.path.join(folder, 'img', f) for f in frames[:n]], gt[:n], visible


# =========================================================
# TRACK
# =========================================================
def run(args):
    device = f"cuda:{args.gpu}"
    main_model = load_main(main_kind, device)
    redetector = load_redetector(device) if args.oracle else None
    cfg = dict(PLAIN_CFG[main_kind], **json.loads(args.cfg))
    out_dir = os.path.join(result_root, args.name)
    os.makedirs(out_dir, exist_ok=True)

    for seq in test_sequences():
        out_path = os.path.join(out_dir, seq + ".txt")
        if os.path.exists(out_path):
            continue
        # a sequence is claimed by creating its lock file
        try:
            os.close(os.open(out_path + ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue

        paths, gt, _ = load_sequence(seq)
        boxes = np.zeros((len(paths), 4))
        t0 = time.time()
        for i, p in enumerate(paths):
            frame = np.array(Image.open(p).convert("RGB"))
            if i == 0:
                oracle = oracle_local = None
                if redetector is not None:
                    # the redetector always uses the first-frame template
                    z = make_template(frame, gt[0].tolist(), redetector.template_size)
                    oracle = lambda fr, t, z=z: redetector.detect_candidates(fr, z)
                    oracle_local = lambda fr, bbox, factor, z=z: detect_local(redetector, fr, z, bbox, factor)
                tracker = SmartTracker(main_model, oracle=oracle, oracle_local=oracle_local, cfg=cfg)
                tracker.init(frame, gt[0].tolist())
                boxes[i] = gt[0]
            else:
                boxes[i] = tracker.track(frame)

        np.savetxt(out_path + ".tmp", boxes, fmt='%.3f', delimiter=',')
        os.replace(out_path + ".tmp", out_path)
        os.remove(out_path + ".lock")
        print(f"{seq}: {len(paths)} frames, {len(paths) / (time.time() - t0):.1f} fps", flush=True)


# =========================================================
# SCORES
# =========================================================
def sequence_curves(pred, gt, visible):
    n = min(len(pred), len(gt))
    pred, gt, visible = pred[:n], gt[:n], visible[:n]

    x1 = np.maximum(pred[:, 0], gt[:, 0]); y1 = np.maximum(pred[:, 1], gt[:, 1])
    x2 = np.minimum(pred[:, 0] + pred[:, 2], gt[:, 0] + gt[:, 2])
    y2 = np.minimum(pred[:, 1] + pred[:, 3], gt[:, 1] + gt[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    overlap = inter / (pred[:, 2] * pred[:, 3] + gt[:, 2] * gt[:, 3] - inter + 1e-12)

    d = (pred[:, :2] + pred[:, 2:] / 2) - (gt[:, :2] + gt[:, 2:] / 2)
    center = np.sqrt((d ** 2).sum(1))
    center_norm = np.sqrt(((d / np.maximum(gt[:, 2:], 1e-6)) ** 2).sum(1))

    valid = (gt[:, 2] > 0) & (gt[:, 3] > 0) & visible
    overlap[~valid] = -1.0
    center[~valid] = np.inf
    center_norm[~valid] = np.inf

    success = (overlap[:, None] > np.arange(0, 1.05, 0.05)[None]).mean(0)
    prec = (center[:, None] <= np.arange(0, 51)[None]).mean(0)
    prec_norm = (center_norm[:, None] <= (np.arange(0, 51) / 100.0)[None]).mean(0)
    return success, prec, prec_norm


def report(args):
    out_dir = os.path.join(result_root, args.name)
    seqs = test_sequences()
    rows = []
    for seq in seqs:
        p = os.path.join(out_dir, seq + ".txt")
        if not os.path.exists(p):
            continue
        _, gt, visible = load_sequence(seq)
        rows.append((seq,) + sequence_curves(np.loadtxt(p, delimiter=',').reshape(-1, 4), gt, visible))

    if not rows:
        print("no finished sequences")
        return
    success = np.mean([r[1] for r in rows], axis=0)
    prec = np.mean([r[2] for r in rows], axis=0)
    prec_norm = np.mean([r[3] for r in rows], axis=0)
    print(f"{args.name}: {len(rows)} of {len(seqs)} sequences | AUC {100 * success.mean():.1f} | "
          f"P_norm {100 * prec_norm[20]:.1f} | P {100 * prec[20]:.1f} | "
          f"SR50 {100 * success[10]:.1f} | SR75 {100 * success[15]:.1f}")
    if args.worst:
        for seq, s, _, _ in sorted(rows, key=lambda r: r[1].mean())[:args.worst]:
            print(f"  {seq:22s} AUC {100 * s.mean():.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="TempoTrack")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--worst", type=int, default=0, help="with --report: list the N worst sequences")
    ap.add_argument("--oracle", action="store_true", help="load the global redetector")
    ap.add_argument("--cfg", default="{}", help="extra tracker settings as JSON")
    ap.add_argument("--set", default="test", choices=["test", "heldout"])
    args = ap.parse_args()
    which_set = args.set
    if which_set != "test":
        result_root = f"{result_root}_{which_set}"
    report(args) if args.report else run(args)
