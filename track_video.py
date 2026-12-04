"""
Track one target in a video: a folder of frames (e.g. extracted with ffmpeg) or a video file.

How to use: edit the three settings below and press "Run" in your editor
(or run:  python track_video.py).

    VIDEO_DIR   either
                  - a folder with the frames (.jpg, .png, .bmp, .tif, .webp), in the order of the numbers
                    in their names (frame_1.png, frame_2.png, ..., frame_10.png also works); the frames
                    may also be in a subfolder of it (e.g. img/ or imgs/), or
                  - a video file (.mp4, .avi, .mov, .mkv, ...); its frames are read directly.
                Relative paths are relative to this repository.
                The target box in the first frame, x,y,w,h in pixels (x, y = top-left corner, w, h =
                width and height), is read from "first_frame_box.txt" in the folder (for a video file:
                next to it, or <video name>.txt). Only its first line is used.
    MODEL       one of the names in MODELS below; its .pth file must be in models/
    SHOW        True: show the tracking in a window (press q to stop)

Results are written to results_<MODEL>/ in the frame folder (for a video file: <video name>_results_<MODEL>/
next to it):
    boxes.txt   one line per frame:  x,y,w,h
    video.mp4   the frames with the tracked box (red)

A CUDA GPU is needed.
"""
# ============================== settings ==============================
VIDEO_DIR = "test_sample"
MODEL = "dino3L_all"
SHOW = True
# ======================================================================

# All released TempoTrack models.
#   tracker  : weights in models/ (file name without .pth)
#   redetect : True = also use the global re-detector (models/redetector_d.pth) and template update;
#              best for long videos in which the target can disappear and come back
MODELS = {
    # TempoTrack-L (DINOv3), trained on GOT-10k, LaSOT, TrackingNet and COCO: best for general and long videos
    "dino3L_all":           dict(tracker="tempotrack_dino3L_all", redetect=True),
    # the same model without the re-detector (about 2.5x faster)
    "dino3L_all_fast":      dict(tracker="tempotrack_dino3L_all", redetect=False),
    # TempoTrack-L (DINOv3), trained on GOT-10k only (our GOT-10k / TrackingNet model): short videos
    "dino3L_got":           dict(tracker="tempotrack_dino3L_got", redetect=False),
    # TempoTrack-L (DINOv2), trained on GOT-10k, LaSOT, TrackingNet and COCO, with the re-detector
    "dino2L_all":           dict(tracker="tempotrack_dino2L_all", redetect=True),
    # the same model without the re-detector
    "dino2L_all_fast":      dict(tracker="tempotrack_dino2L_all", redetect=False),
    # TempoTrack-L (DINOv2), trained on GOT-10k only: short videos
    "dino2L_got":           dict(tracker="tempotrack_dino2L_got", redetect=False),
}

import os
import re
import sys
import json
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                      # model and settings paths are relative to the repository
sys.path.insert(0, HERE)


IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
VIDEO_TYPES = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv", ".m4v")


def natural_key(name):
    """frame_2.png before frame_10.png"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def image_files(folder):
    return sorted((f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES) and not f.startswith(".")),
                  key=natural_key)


def open_video(path):
    """Returns (number of frames, generator of RGB frames as numpy arrays, folder for the box file and results)"""
    path = os.path.abspath(path)
    if os.path.isfile(path) and path.lower().endswith(VIDEO_TYPES):
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"cannot read the video {path}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        def frames():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cap.release()
        return n, frames(), os.path.dirname(path)
    if not os.path.isdir(path):
        sys.exit(f"{path} is neither a folder of frames nor a video file")
    folder, names = path, image_files(path)
    if not names:                       # frames in a subfolder (e.g. img/, imgs/)?
        subs = [d for d in sorted(os.listdir(path)) if os.path.isdir(os.path.join(path, d))
                and image_files(os.path.join(path, d))]
        if len(subs) == 1:
            folder, names = os.path.join(path, subs[0]), image_files(os.path.join(path, subs[0]))
    if not names:
        sys.exit(f"no frames ({', '.join(IMAGE_TYPES)}) found in {path}")
    print(f"frames: {os.path.join(folder, names[0])} ... {names[-1]}")

    def frames():
        for name in names:
            yield np.array(Image.open(os.path.join(folder, name)).convert("RGB"))   # also grayscale / RGBA
    return len(names), frames(), path


def read_first_box(video_path, box_dir):
    candidates = [os.path.join(box_dir, "first_frame_box.txt")]
    if os.path.isfile(video_path):
        candidates.insert(0, os.path.splitext(os.path.abspath(video_path))[0] + ".txt")
    for c in candidates:
        if os.path.exists(c):
            with open(c) as f:
                line = next((l for l in f if l.strip()), "")
            values = [float(v) for v in re.split(r"[,\s]+", line.strip()) if v]
            if len(values) < 4 or values[2] <= 0 or values[3] <= 0:
                sys.exit(f"{c}: the first line must be x,y,w,h of the target in the first frame")
            return values[:4]
    sys.exit("no first-frame box found: create " + " or ".join(candidates) + " with  x,y,w,h")


def main():
    import torch
    import cv2
    if MODEL not in MODELS:
        sys.exit(f"unknown MODEL '{MODEL}'; choose one of: {', '.join(MODELS)}")
    if not torch.cuda.is_available():
        sys.exit("a CUDA GPU is needed")
    choice = MODELS[MODEL]
    weights = os.path.join("models", choice["tracker"])
    for f in [weights + ".pth", weights + ".json"] + (["models/redetector_d.pth"] if choice["redetect"] else []):
        if not os.path.exists(f):
            sys.exit(f"missing {f}: download the model files into models/ (see README)")

    os.environ["V6_WEIGHTS"] = weights
    os.environ["REDET_WEIGHTS"] = "models/redetector_d.pth"
    from smart_tracker import SmartTracker, PLAIN_CFG
    from global_redetector import make_template, detect_local
    from track_smart import load_main, load_redetector

    device = "cuda:0"
    print(f"loading {MODEL} ...", flush=True)
    tracker_model = load_main("full_v6", device)
    redetector = load_redetector(device) if choice["redetect"] else None
    cfg = dict(PLAIN_CFG["full_v6"])
    if choice["redetect"]:          # settings used for LaSOT, NfS, UAV123 and TNL2K in the paper
        with open("data_specs/fusion_chosen_D.json") as f:
            cfg.update(json.load(f))

    show = SHOW and (os.name == "nt" or sys.platform == "darwin" or bool(os.environ.get("DISPLAY")))
    if SHOW and not show:
        print("no display found: the window is not shown (the video is still saved)")
    n_frames, frames, box_dir = open_video(VIDEO_DIR)
    box = read_first_box(VIDEO_DIR, box_dir)
    stem = os.path.splitext(os.path.basename(VIDEO_DIR))[0] + "_" if os.path.isfile(VIDEO_DIR) else ""
    out_dir = os.path.join(box_dir, f"{stem}results_{MODEL}")
    os.makedirs(out_dir, exist_ok=True)
    boxes, writer, t0 = [], None, time.time()
    print(f"tracking {n_frames} frames of {VIDEO_DIR}", flush=True)

    for i, frame in enumerate(frames):
        if i == 0:
            oracle = oracle_local = None
            if redetector is not None:  # the re-detector always uses the first-frame template
                z = make_template(frame, box, redetector.template_size)
                oracle = lambda fr, t: redetector.detect_candidates(fr, z)
                oracle_local = lambda fr, b, k: detect_local(redetector, fr, z, b, k)
            tracker = SmartTracker(tracker_model, oracle=oracle, oracle_local=oracle_local, cfg=cfg)
            tracker.init(frame, box)
        else:
            box = [float(v) for v in tracker.track(frame)]
        boxes.append(box)

        # draw the box and the frame number
        image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        x, y, w, h = [int(round(v)) for v in box]
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(image, f"#{i + 1}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(out_dir, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     30, (image.shape[1], image.shape[0]))
        writer.write(image)
        if show:
            try:
                cv2.imshow("TempoTrack (press q to stop)", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:           # OpenCV without window support: keep tracking without the window
                print("the window cannot be shown (the video is still saved)")
                show = False

    writer.release()
    if show:
        cv2.destroyAllWindows()
    np.savetxt(os.path.join(out_dir, "boxes.txt"), np.array(boxes), fmt="%.2f", delimiter=",")
    print(f"done: {len(boxes)} frames, {len(boxes) / (time.time() - t0):.1f} fps")
    print(f"results: {out_dir}/boxes.txt and {out_dir}/video.mp4")


if __name__ == "__main__":
    main()
