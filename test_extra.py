"""
Run the tracker on NfS (30 fps), UAV123 or TNL2K (test set) and report success AUC,
normalised precision and precision, as test_lasot.py does for LaSOT.

    python test_extra.py --dataset nfs --name TempoTrack_L --gpu 0       # several of these, any GPUs:
                                                                       # they share one work list
    python test_extra.py --dataset nfs --name TempoTrack_L --report      # scores of finished sequences
    python test_extra.py --dataset tnl2k --root /path/to/TNL2K_test --name ... --gpu 0

    --oracle           also load the global redetector (needed when the settings use it)
    --cfg '<json>'     tracker settings on top of the plain ones (e.g. data_specs/fusion_chosen_D.json)
    --seqs a,b,c       only these sequences (quick checks)

Weights: V6_WEIGHTS=/path/to/weights_without_.pth, REDET_WEIGHTS=/path/to/redetector.pth
Results: results_<dataset>/<name>/<sequence>.txt   N x 4: xmin,ymin,width,height

Datasets
  nfs     <root>/<seq>/30/<seq>/*.jpg; <root>/<seq>/30/<seq>.txt holds the 240 fps boxes
          (id x1 y1 x2 y2 ...): every 8th row is used (as the GOT-10k toolkit / pytracking);
          100 sequences; dog_2 as pytracking (see NFS_FROM_240)
  uav123  <root>/data_seq/UAV123/<folder>/%06d.jpg, <root>/anno/UAV123/<seq>.txt (NaN when the
          target is out of view); frame ranges from data_specs_extra/uav123.json (GOT-10k toolkit)
  tnl2k   <seq>/imgs/*.jpg|png, <seq>/groundtruth.txt in <root> and <root>/TNL2K_test_subset_p2..p7 (700)
  dtb70   <root>/<seq>/img/*.jpg, <root>/<seq>/groundtruth_rect.txt (validation for UAV123 settings)
Metrics as in the pytracking / OSTrack evaluation: frames without a valid ground-truth box
(NaN, zero width or height) count as failures; thresholds 0:0.05:1, precision at 20 px,
normalised precision at 0.2.
"""
import os
import re
import json
import time
import argparse
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = {
    'nfs': "data/NfS",
    'uav123': "data/UAV123",
    'tnl2k': os.environ.get("TNL2K_ROOT", "data/TNL2K"),
    'dtb70': "data/DTB70",   # drone videos: validation set for the UAV123 setting
    'gotval': "data/got10k/val",           # GOT-10k val (180, not trained on): GOT-10k test-time choices
}
main_kind = "full_v6"
# dog_2: its 30 fps clip (1030 frames) is not 8x the 240 fps one (4745) and has no own annotation.
# pytracking's NfS30 uses every 8th 240 fps frame with every 8th 240 fps box (594 frames); checked
# 2026-11-24 against the Hugging Face NfS archive (dog_2_pytracking.txt, its re-made 30/dog_2 frames
# are pixel-identical). The other 99 annotations equal pytracking's *_pytracking.txt exactly.
NFS_FROM_240 = {'dog_2'}


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def read_boxes(path):
    """comma / space / tab separated x,y,w,h rows; NaN allowed"""
    rows = []
    with open(path) as f:
        for line in f:
            v = [x for x in re.split(r'[,\s]+', line.strip()) if x]
            if v:
                rows.append([float(x) for x in v[:4]])
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


class Dataset:
    def __init__(self, name, root):
        self.name, self.root = name, root
        if not root or not os.path.isdir(root):
            raise SystemExit(f"no {name} folder: {root!r} (give --root)")
        if name == 'nfs':
            self.seqs = sorted(s for s in os.listdir(root)
                               if os.path.isfile(os.path.join(root, s, '30', s + '.txt')))
        elif name == 'uav123':
            with open(os.path.join(HERE, 'data_specs_extra', 'uav123.json')) as f:
                self.meta = json.load(f)['UAV123']
            self.seqs = sorted(self.meta)
        elif name == 'dtb70':
            self.seqs = sorted(s for s in os.listdir(root)
                               if os.path.isfile(os.path.join(root, s, 'groundtruth_rect.txt')))
        elif name == 'tnl2k':            # sequences in <root> and in <root>/TNL2K_test_subset_p2 ... p7
            self.dirs = {}
            parts = [root] + sorted(os.path.join(root, s) for s in os.listdir(root)
                                    if s.startswith('TNL2K_test_subset_p'))
            for part in parts:
                for s in os.listdir(part):
                    if os.path.isfile(os.path.join(part, s, 'groundtruth.txt')):
                        if s in self.dirs:
                            raise SystemExit(f"tnl2k: sequence {s} is in two folders")
                        self.dirs[s] = os.path.join(part, s)
            self.seqs = sorted(self.dirs)
        else:
            self.seqs = sorted(s for s in os.listdir(root)
                               if os.path.isfile(os.path.join(root, s, 'groundtruth.txt')))

    def load(self, seq):
        """frame paths, N x 4 ground truth (x, y, w, h; NaN rows allowed)"""
        r = self.root
        if self.name == 'nfs':
            d = os.path.join(r, seq, '240' if seq in NFS_FROM_240 else '30', seq)
            frames = sorted((os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.jpg')),
                            key=natural_key)
            a = np.loadtxt(os.path.join(r, seq, '30', seq + '.txt'), dtype=str)
            gt = a[:, 1:5].astype(np.float64)
            gt[:, 2:] -= gt[:, :2]
            if seq in NFS_FROM_240:          # every 8th 240 fps frame and box (pytracking)
                frames, gt = frames[0::8], gt[0::8]
            elif len(gt) != len(frames) and abs(len(gt) / len(frames) - 8) < 1:
                gt = gt[0::8]
        elif self.name == 'uav123':
            m = self.meta[seq]
            d = os.path.join(r, 'data_seq', 'UAV123', m['folder_name'])
            frames = [os.path.join(d, '%06d.jpg' % k) for k in range(m['start_frame'], m['end_frame'] + 1)]
            gt = read_boxes(os.path.join(r, 'anno', 'UAV123', seq + '.txt'))
        elif self.name == 'gotval':
            d = os.path.join(r, seq)
            frames = sorted((os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.jpg')),
                            key=natural_key)
            gt = read_boxes(os.path.join(r, seq, 'groundtruth.txt'))
        elif self.name == 'dtb70':
            d = os.path.join(r, seq, 'img')
            frames = sorted((os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.jpg')),
                            key=natural_key)
            gt = read_boxes(os.path.join(r, seq, 'groundtruth_rect.txt'))
        else:
            d = os.path.join(self.dirs[seq], 'imgs')
            frames = sorted((os.path.join(d, f) for f in os.listdir(d) if not f.startswith('.')
                             and f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))), key=natural_key)
            gt = read_boxes(os.path.join(self.dirs[seq], 'groundtruth.txt'))
        n = min(len(frames), len(gt))
        if abs(len(frames) - len(gt)) > 1:
            print(f"warning {seq}: {len(frames)} frames, {len(gt)} boxes - using {n}", flush=True)
        return frames[:n], gt[:n]


# =========================================================
# TRACK
# =========================================================
def run(args, ds, out_dir):
    import torch     # noqa: F401  (CUDA set-up before the models)
    from smart_tracker import SmartTracker, PLAIN_CFG
    from global_redetector import make_template, detect_local
    from track_smart import load_main, load_redetector

    device = f"cuda:{args.gpu}"
    main_model = load_main(main_kind, device)
    redetector = load_redetector(device) if args.oracle else None
    cfg = dict(PLAIN_CFG[main_kind], **json.loads(args.cfg))
    os.makedirs(out_dir, exist_ok=True)

    for seq in args.seq_list:
        out_path = os.path.join(out_dir, seq + ".txt")
        if os.path.exists(out_path):
            continue
        try:                                  # a sequence is claimed by creating its lock file
            os.close(os.open(out_path + ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue

        paths, gt = ds.load(seq)
        boxes = np.zeros((len(paths), 4))
        t0 = time.time()
        for i, p in enumerate(paths):
            frame = np.array(Image.open(p).convert("RGB"))
            if i == 0:
                oracle = oracle_local = None
                if redetector is not None:    # the redetector always uses the first-frame template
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
def sequence_curves(pred, gt):
    n = min(len(pred), len(gt))
    pred, gt = pred[:n], gt[:n]
    valid = np.isfinite(gt).all(1) & (gt[:, 2] > 0) & (gt[:, 3] > 0)
    g = np.where(valid[:, None], gt, 1.0)

    x1 = np.maximum(pred[:, 0], g[:, 0]); y1 = np.maximum(pred[:, 1], g[:, 1])
    x2 = np.minimum(pred[:, 0] + pred[:, 2], g[:, 0] + g[:, 2])
    y2 = np.minimum(pred[:, 1] + pred[:, 3], g[:, 1] + g[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    overlap = inter / (pred[:, 2] * pred[:, 3] + g[:, 2] * g[:, 3] - inter + 1e-12)

    d = (pred[:, :2] + pred[:, 2:] / 2) - (g[:, :2] + g[:, 2:] / 2)
    center = np.sqrt((d ** 2).sum(1))
    center_norm = np.sqrt(((d / np.maximum(g[:, 2:], 1e-6)) ** 2).sum(1))

    overlap[~valid] = -1.0
    center[~valid] = np.inf
    center_norm[~valid] = np.inf

    success = (overlap[:, None] > np.arange(0, 1.05, 0.05)[None]).mean(0)
    prec = (center[:, None] <= np.arange(0, 51)[None]).mean(0)
    prec_norm = (center_norm[:, None] <= (np.arange(0, 51) / 100.0)[None]).mean(0)
    return success, prec, prec_norm


def report(args, ds, out_dir):
    rows = []
    for seq in args.seq_list:
        p = os.path.join(out_dir, seq + ".txt")
        if os.path.exists(p):
            _, gt = ds.load(seq)
            rows.append((seq,) + sequence_curves(read_boxes(p), gt))
    if not rows:
        print("no finished sequences")
        return
    success = np.mean([r[1] for r in rows], axis=0)
    prec = np.mean([r[2] for r in rows], axis=0)
    prec_norm = np.mean([r[3] for r in rows], axis=0)
    print(f"{args.name}: {len(rows)} of {len(args.seq_list)} sequences | AUC {100 * success.mean():.1f} | "
          f"P_norm {100 * prec_norm[20]:.1f} | P {100 * prec[20]:.1f} | "
          f"SR50 {100 * success[10]:.1f} | SR75 {100 * success[15]:.1f}")
    if args.dataset == 'gotval':     # GOT-10k measures: mean IoU of frames 2.. per sequence, then mean
        ao, s50, s75 = [], [], []
        for seq in [r[0] for r in rows]:
            _, gt = ds.load(seq)
            pr = read_boxes(os.path.join(out_dir, seq + ".txt"))[1:len(gt)]
            g = gt[1:len(pr) + 1]
            x1 = np.maximum(pr[:, 0], g[:, 0]); y1 = np.maximum(pr[:, 1], g[:, 1])
            x2 = np.minimum(pr[:, 0] + pr[:, 2], g[:, 0] + g[:, 2]); y2 = np.minimum(pr[:, 1] + pr[:, 3], g[:, 1] + g[:, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            iou = inter / np.maximum(pr[:, 2] * pr[:, 3] + g[:, 2] * g[:, 3] - inter, 1e-9)
            iou = np.nan_to_num(iou)
            ao.append(iou.mean()); s50.append((iou > 0.5).mean()); s75.append((iou > 0.75).mean())
        print(f"{args.name}: GOT-10k val AO {100 * np.mean(ao):.2f} | SR50 {100 * np.mean(s50):.2f} | "
              f"SR75 {100 * np.mean(s75):.2f}")
    if args.worst:
        for seq, s, _, _ in sorted(rows, key=lambda r: r[1].mean())[:args.worst]:
            print(f"  {seq:28s} AUC {100 * s.mean():.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(ROOTS))
    ap.add_argument("--root", default=None, help="dataset folder (default: the known location)")
    ap.add_argument("--name", default="TempoTrack")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--worst", type=int, default=0, help="with --report: list the N worst sequences")
    ap.add_argument("--oracle", action="store_true", help="load the global redetector")
    ap.add_argument("--cfg", default="{}", help="extra tracker settings as JSON")
    ap.add_argument("--seqs", default=None, help="comma-separated sequence names (default: all)")
    ap.add_argument("--check", action="store_true", help="only load every sequence and print counts")
    args = ap.parse_args()

    ds = Dataset(args.dataset, args.root or ROOTS[args.dataset])
    args.seq_list = args.seqs.split(',') if args.seqs else ds.seqs
    out_dir = os.path.join(HERE, f"results_{args.dataset}", args.name)
    if args.check:
        tot, bad = 0, 0
        for s in args.seq_list:
            fr, gt = ds.load(s)
            miss = sum(not os.path.exists(p) for p in fr)
            inv = int((~(np.isfinite(gt).all(1) & (gt[:, 2] > 0) & (gt[:, 3] > 0))).sum())
            first_ok = bool(np.isfinite(gt[0]).all() and gt[0, 2] > 0 and gt[0, 3] > 0)
            tot += len(fr)
            if miss or not first_ok:
                bad += 1
                print(f"  {s}: {len(fr)} frames, {miss} missing files, first box ok {first_ok}")
            elif inv:
                pass
        print(f"{args.dataset}: {len(args.seq_list)} sequences, {tot} frames, {bad} with problems")
    elif args.report:
        report(args, ds, out_dir)
    else:
        run(args, ds, out_dir)
