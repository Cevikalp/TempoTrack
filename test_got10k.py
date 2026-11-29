"""
Run the tracker on the GOT-10k test set and write the files the evaluation
server expects (http://got-10k.aitestunion.com/submit_instructions):

    results/<tracker_name>/GOT-10k_Test_000001/GOT-10k_Test_000001_001.txt   N x 4: xmin,ymin,width,height
                                               GOT-10k_Test_000001_time.txt  N x R: seconds per frame
    ...
    results/<tracker_name>.zip      <- upload this file

Usage:
    python test_got10k.py                 # one GPU, resumes where it stopped
    python test_got10k.py --gpu 1 --shard 1/4   # run 4 of these, one per GPU
    python test_got10k.py --zip           # only build the zip from finished results
    python test_got10k.py --oracle --name TrackerV6_oracle   # same, with the global redetector
"""
import os
import time
import shutil
import argparse
import json
import numpy as np
import torch
from PIL import Image

from smart_tracker import SmartTracker, BEST_CFG, PLAIN_CFG, ORACLE_ONLY_CFG
from global_redetector import make_template, detect_local
from track_smart import load_main, load_redetector, load_frames


# -------------------------
# SETTINGS
# -------------------------
test_root = "data/got10k/test"   # 180 folders, groundtruth.txt = first-frame box
result_root = "results"
main_kind = "full_v6"     # 'full_v6', 'full_v5', 'full', 'id', or None = oracle only
use_oracle = False        # True: main tracker + oracle, False: main tracker alone
tracker_name = "TrackerV6"
# Hann-window penalty on the main tracker's score map (0 = off, 1 = as in OSTrack)
hann = 0.0
# extra tracker settings on top of the chosen configuration (see DEFAULT_CFG in smart_tracker.py)
extra_cfg = {}
# The tracker has no randomness, so one run per sequence is enough (the official
# toolkit also stops after the first run for a deterministic tracker).
# Set to 3 to really run every sequence three times.
repetitions = 1


def read_init_bbox(folder):
    ann_path = os.path.join(folder, 'groundtruth.txt')
    try:
        ann = np.loadtxt(ann_path, delimiter=',')
    except:
        ann = np.loadtxt(ann_path)
    return ann.reshape(-1, 4)[0].tolist()


# =========================================================
# TRACK ONE SEQUENCE
# =========================================================
def run_sequence(folder, main_model, redetector):
    """Returns boxes (N,4) [x,y,w,h] and times (N,) in seconds."""
    frame_paths = load_frames(folder)
    init_bbox = read_init_bbox(folder)

    boxes = np.zeros((len(frame_paths), 4))
    times = np.zeros(len(frame_paths))

    for i, frame_path in enumerate(frame_paths):
        frame = np.array(Image.open(frame_path).convert("RGB"))

        start = time.time()
        if i == 0:
            # the oracle always uses the first-frame template
            redet_template = make_template(frame, init_bbox, redetector.template_size)
            tracker = SmartTracker(
                main_model,
                oracle=lambda fr, t: redetector.detect_candidates(fr, redet_template),
                oracle_local=lambda fr, bbox, factor: detect_local(redetector, fr, redet_template, bbox, factor),
                cfg=ORACLE_ONLY_CFG if main_kind is None else dict((BEST_CFG if use_oracle else PLAIN_CFG)[main_kind], hann=hann, **extra_cfg)
            )
            tracker.init(frame, init_bbox)
            bbox = init_bbox
        else:
            bbox = tracker.track(frame)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times[i] = time.time() - start

        boxes[i] = bbox

    return boxes, times


# =========================================================
# ZIP FOR THE EVALUATION SERVER
# =========================================================
def make_zip(sequences):
    result_dir = os.path.join(result_root, tracker_name)

    missing = []
    for seq in sequences:
        for r in range(1, repetitions + 1):
            if not os.path.exists(os.path.join(result_dir, seq, f"{seq}_{r:03d}.txt")):
                missing.append(f"{seq}_{r:03d}.txt")
        if not os.path.exists(os.path.join(result_dir, seq, f"{seq}_time.txt")):
            missing.append(f"{seq}_time.txt")

    if missing:
        print(f"Not zipping: {len(missing)} result files are still missing, e.g. {missing[:3]}")
        return

    # same layout as the official toolkit: sequence folders at the top of the zip
    zip_path = shutil.make_archive(result_dir, 'zip', result_dir)
    print(f"All {len(sequences)} sequences done. Submit this file: {os.path.abspath(zip_path)}")


# =========================================================
# MAIN FUNCTION
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th sequence, starting at i")
    ap.add_argument("--zip", action="store_true", help="only build the zip file")
    ap.add_argument("--oracle", action="store_true", help="main tracker + global redetector")
    ap.add_argument("--name", default=None, help="tracker name (folder and zip under results/)")
    ap.add_argument("--cfg", default="{}", help='extra tracker settings as JSON, e.g. \'{"motion_center": 0.5}\'')
    args = ap.parse_args()

    global use_oracle, tracker_name
    extra_cfg.update(json.loads(args.cfg))
    use_oracle = use_oracle or args.oracle
    tracker_name = args.name or tracker_name

    sequences = sorted(s for s in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, s)))

    if args.zip:
        make_zip(sequences)
        return

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    main_model = load_main(main_kind, device) if main_kind is not None else None
    redetector = load_redetector(device)

    k, n = map(int, args.shard.split('/'))

    for s, seq in enumerate(sequences[k::n]):
        seq_dir = os.path.join(result_root, tracker_name, seq)
        time_file = os.path.join(seq_dir, f"{seq}_time.txt")

        # finished sequences are skipped, so the script can be restarted
        if os.path.exists(time_file):
            continue
        os.makedirs(seq_dir, exist_ok=True)

        all_times = []
        for r in range(1, repetitions + 1):
            boxes, times = run_sequence(os.path.join(test_root, seq), main_model, redetector)
            np.savetxt(os.path.join(seq_dir, f"{seq}_{r:03d}.txt"), boxes, fmt='%.3f', delimiter=',')
            all_times.append(times)

        # N x R matrix, written last: it marks the sequence as finished
        np.savetxt(time_file, np.stack(all_times, axis=1), fmt='%.8f', delimiter=',')

        print(f"[{s+1}/{len(sequences[k::n])}] {seq}: {len(boxes)} frames, "
              f"{1.0 / np.mean(all_times[-1][1:]):.1f} fps", flush=True)

    make_zip(sequences)


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
