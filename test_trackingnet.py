"""
Run the tracker on the TrackingNet test set (511 sequences, only the first box
is given) and write the zip the evaluation server expects
(http://eval.tracking-net.org):

    results_trackingnet/<name>/<sequence>.txt   N x 4: xmin,ymin,width,height
    results_trackingnet/<name>.zip              <- upload this file (txt files at the top)

    python test_trackingnet.py --name TempoTrack --gpu 0     # run several of these, any GPUs:
                                                             # they share one work list
    python test_trackingnet.py --name TempoTrack --zip       # only build the zip

    --oracle           also load the global redetector (needed when the settings use it)
    --cfg '<json>'     tracker settings on top of the plain ones (DEFAULT_CFG in smart_tracker.py)

Weights: V6_WEIGHTS=/path/to/weights_without_.pth (default: the GOT-10k model).
"""
import os
import json
import time
import shutil
import argparse
import numpy as np
from PIL import Image

from smart_tracker import SmartTracker, PLAIN_CFG
from global_redetector import make_template, detect_local
from track_smart import load_main, load_redetector

test_root = "data/TrackingNet/TEST"
result_root = "results_trackingnet"
main_kind = "full_v6"


def test_sequences():
    frames = os.path.join(test_root, 'frames')
    return sorted(s for s in os.listdir(frames) if os.path.isdir(os.path.join(frames, s)))


def load_sequence(seq):
    folder = os.path.join(test_root, 'frames', seq)
    frames = sorted((f for f in os.listdir(folder) if f.endswith('.jpg')), key=lambda f: int(f[:-4]))
    init = np.loadtxt(os.path.join(test_root, 'anno', seq + '.txt'), delimiter=',').reshape(-1, 4)[0]
    return [os.path.join(folder, f) for f in frames], init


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

        paths, init = load_sequence(seq)
        boxes = np.zeros((len(paths), 4))
        t0 = time.time()
        for i, p in enumerate(paths):
            frame = np.array(Image.open(p).convert("RGB"))
            if i == 0:
                oracle = oracle_local = None
                if redetector is not None:
                    # the redetector always uses the first-frame template
                    z = make_template(frame, init.tolist(), redetector.template_size)
                    oracle = lambda fr, t, z=z: redetector.detect_candidates(fr, z)
                    oracle_local = lambda fr, bbox, factor, z=z: detect_local(redetector, fr, z, bbox, factor)
                tracker = SmartTracker(main_model, oracle=oracle, oracle_local=oracle_local, cfg=cfg)
                tracker.init(frame, init.tolist())
                boxes[i] = init
            else:
                boxes[i] = tracker.track(frame)

        np.savetxt(out_path + ".tmp", boxes, fmt='%.2f', delimiter=',')
        os.replace(out_path + ".tmp", out_path)
        os.remove(out_path + ".lock")
        print(f"{seq}: {len(paths)} frames, {len(paths) / (time.time() - t0):.1f} fps", flush=True)

    make_zip(args.name)


# =========================================================
# ZIP FOR THE EVALUATION SERVER
# =========================================================
def make_zip(name):
    out_dir = os.path.join(result_root, name)
    seqs = test_sequences()
    missing = [s for s in seqs if not os.path.exists(os.path.join(out_dir, s + ".txt"))]
    if missing:
        print(f"Not zipping: {len(missing)} of {len(seqs)} sequences are still missing, e.g. {missing[:3]}")
        return
    # only the result files, at the top of the zip
    staging = os.path.join(result_root, f".zip_{name}")
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    for s in seqs:
        shutil.copy(os.path.join(out_dir, s + ".txt"), staging)
    zip_path = shutil.make_archive(out_dir, 'zip', staging)
    shutil.rmtree(staging)
    print(f"All {len(seqs)} sequences done. Submit this file: {os.path.abspath(zip_path)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="TempoTrack")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--zip", action="store_true", help="only build the zip file")
    ap.add_argument("--oracle", action="store_true", help="load the global redetector")
    ap.add_argument("--cfg", default="{}", help="extra tracker settings as JSON")
    args = ap.parse_args()
    make_zip(args.name) if args.zip else run(args)
