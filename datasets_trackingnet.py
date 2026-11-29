import os
import pickle
import numpy as np
import torchvision.transforms as T

from datasets_lasot import LaSOTV6Dataset


# =========================================================
# TrackingNet VIDEO INDEX (scanned once, then cached)
# =========================================================
class NumberedFrames:
    """Frame names 0.jpg, 1.jpg, ... made on demand (TrackingNet has 14 million
    frames; a list of all names would cost every loader process a lot of memory)."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return f"{i}.jpg"


def scan_trackingnet(root, chunks, cache_file=None):
    """
    Same video records as datasets_v5.scan_videos.
    root/TRAIN_<k>/anno/<video>.txt   one line x,y,w,h per frame
    root/TRAIN_<k>/frames/<video>/0.jpg, 1.jpg, ...
    Only the annotation files are read: the number of images of every video was
    checked to be equal to its number of annotation lines.
    """
    if cache_file is not None and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    videos = []
    for chunk in chunks:
        anno_dir = os.path.join(root, chunk, 'anno')
        for name in sorted(f[:-4] for f in os.listdir(anno_dir) if f.endswith('.txt')):
            folder = os.path.join(root, chunk, 'frames', name)
            if not os.path.isdir(folder):
                continue

            ann = np.loadtxt(os.path.join(anno_dir, name + '.txt'), delimiter=',').reshape(-1, 4).astype(np.float32)
            n = len(ann)
            if n < 4:
                continue

            # TrackingNet has no absence / occlusion labels
            valid = (ann[:, 2] > 2) & (ann[:, 3] > 2)
            if valid.sum() < 4:
                continue

            videos.append({
                'name': name,
                'folder': folder,
                'frames': NumberedFrames(n),
                'ann': ann,
                'valid': valid,
                'clear': valid
            })

    if cache_file is not None:
        with open(cache_file, 'wb') as f:
            pickle.dump(videos, f)

    return videos


# =========================================================
# DATASET FOR TrackerV6 ON TrackingNet (training only)
# =========================================================
class TrackingNetV6Dataset(LaSOTV6Dataset):
    """
    Samples as LaSOTV6Dataset (30 fps video: more frame skipping than GOT-10k),
    from the TrackingNet training chunks.
    """

    def __init__(self, root, chunks=tuple(f"TRAIN_{k}" for k in range(12)), imgsz_template=192,
                 imgsz_search=384, num_prev=1, cache_file=None):

        self.training = True
        self.imgsz_template, self.imgsz_search = imgsz_template, imgsz_search
        self.num_prev = num_prev

        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)

        if not os.path.exists(root):
            raise FileNotFoundError(f"Root directory {root} not found.")

        self.videos = scan_trackingnet(root, chunks, cache_file)
