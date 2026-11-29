import os
import pickle
import random
import numpy as np
import torchvision.transforms as T
from torch.utils.data import Dataset

from datasets_v6 import GOT10kV6Dataset


# =========================================================
# LaSOT VIDEO INDEX (scanned once, then cached)
# =========================================================
def read_flags(path, n):
    """full_occlusion.txt / out_of_view.txt: one line of 0/1 separated by commas"""
    if not os.path.exists(path):
        return np.zeros(n)
    with open(path) as f:
        flags = np.array([int(x) for x in f.read().replace('\n', ',').split(',') if x.strip() != ''])
    if len(flags) < n:
        return np.zeros(n)
    return flags[:n]


def scan_lasot(root, split_file, cache_file=None):
    """
    Same video records as datasets_v5.scan_videos, for the LaSOT sequences
    listed in split_file (one name per line, e.g. airplane-10).
    root/<class>/<class>-<k>/{groundtruth.txt, full_occlusion.txt, out_of_view.txt, img/00000001.jpg ...}
    """
    if cache_file is not None and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    with open(split_file) as f:
        names = [l.strip() for l in f if l.strip()]

    videos = []
    for seq in names:
        folder = os.path.join(root, seq.split('-')[0], seq)
        ann_path = os.path.join(folder, 'groundtruth.txt')
        if not os.path.exists(ann_path):
            print(f"LaSOT: {seq} not found, skipped")
            continue

        ann = np.loadtxt(ann_path, delimiter=',').reshape(-1, 4)

        # only image files (a few folders also hold a Thumbs.db)
        frames = sorted(f for f in os.listdir(os.path.join(folder, 'img')) if f.lower().endswith('.jpg'))

        n = min(len(frames), len(ann))
        if n < 4:
            continue
        frames = [os.path.join('img', f) for f in frames[:n]]
        ann = ann[:n].astype(np.float32)

        occluded = read_flags(os.path.join(folder, 'full_occlusion.txt'), n)
        outside = read_flags(os.path.join(folder, 'out_of_view.txt'), n)

        # frames where the target is present with a usable box
        valid = (ann[:, 2] > 2) & (ann[:, 3] > 2) & (occluded == 0) & (outside == 0)
        if valid.sum() < 4:
            continue

        videos.append({
            'name': seq,
            'folder': folder,
            'frames': frames,
            'ann': ann,
            'valid': valid,
            'clear': valid          # LaSOT has no partial-occlusion label
        })

    if cache_file is not None:
        with open(cache_file, 'wb') as f:
            pickle.dump(videos, f)

    return videos


# =========================================================
# DATASET FOR TrackerV6 ON LaSOT
# =========================================================
class LaSOTV6Dataset(GOT10kV6Dataset):
    """
    Samples exactly as GOT10kV6Dataset (see datasets_v6.py), from the LaSOT
    training split.

    split='train': all sequences except the held-out ones
    split='val'  : the held-out sequences (holdout_names), fixed clean samples

    LaSOT is 30 fps (GOT-10k: 10 fps), so the target hardly moves between two
    neighbouring frames. Training therefore skips more frames than on GOT-10k,
    and validation predicts frame t from frame t - val_step.
    """

    def __init__(self, root, split_file, split='train', imgsz_template=192, imgsz_search=384,
                 num_prev=1, cache_file=None, holdout_names=(), val_samples_per_video=10, val_step=5):

        self.training = (split == 'train')
        self.imgsz_template, self.imgsz_search = imgsz_template, imgsz_search
        self.num_prev = num_prev
        self.val_samples_per_video = val_samples_per_video
        self.val_step = val_step

        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)

        if not os.path.exists(root):
            raise FileNotFoundError(f"Root directory {root} not found.")

        videos = scan_lasot(root, split_file, cache_file)
        held = set(holdout_names)

        if self.training:
            self.videos = [v for v in videos if v['name'] not in held]
        else:
            self.videos = [v for v in videos if v['name'] in held]

    def _pick_frames(self, v, rng):
        """previous frame ids (oldest first) + current frame id"""
        n = len(v['frames'])
        valid = v['valid']

        for _ in range(20):
            t = rng.randrange(1, n)
            mode = rng.random()
            if mode < 0.4:
                step = 1                                  # as at test time
            elif mode < 0.7:
                step = rng.choice([2, 3])
            else:
                step = rng.randrange(4, 11)               # fast motion
            ids = [max(0, t - step * k) for k in range(self.num_prev, 0, -1)] + [t]
            if valid[t] and valid[ids[-2]]:
                return ids
        return None

    def __getitem__(self, idx):
        if self.training or self.val_mark in ('absent', 'out', 'masked'):
            return super().__getitem__(idx)

        # fixed samples: first-frame template, recent template 30 frames back,
        # clean window around the box val_step frames earlier
        v = self.videos[idx // self.val_samples_per_video]
        rng = random.Random(idx)
        valid, step = v['valid'], self.val_step
        first = int(np.where(valid)[0][0])
        good = [i for i in range(step, len(v['frames'])) if valid[i] and valid[i - step]]
        for _ in range(50):
            t = rng.choice(good)
            ids = [max(0, t - step * k) for k in range(self.num_prev, 0, -1)] + [t]
            back = [i for i in range(max(first, t - 30), t - step + 1) if valid[i]]
            out = self._make(v, ids, first, back[0] if back else first, rng, augment=False,
                                 mark="wrong" if self.val_mark == "wrong" else None)
            if out is not None:
                return out
        raise RuntimeError(f"no usable validation sample in {v['name']}")


# =========================================================
# SEVERAL DATASETS MIXED WITH FIXED PROBABILITIES
# =========================================================
class MixedDataset(Dataset):
    """Each sample comes from datasets[k] with probability probs[k], from a random video of it."""

    def __init__(self, datasets, probs):
        self.datasets = datasets
        self.cum = np.cumsum(np.array(probs, dtype=np.float64) / sum(probs))

    def __len__(self):
        return sum(len(d) for d in self.datasets)

    def __getitem__(self, idx):
        k = int(np.searchsorted(self.cum, random.random(), side='right'))
        d = self.datasets[min(k, len(self.datasets) - 1)]
        return d[random.randrange(len(d))]
