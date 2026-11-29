import os
import json
import math
import pickle
import random
import numpy as np
import torch
import torchvision.transforms as T

from PIL import Image

from datasets_v5 import crop_and_resize
from datasets_v6 import GOT10kV6Dataset


# =========================================================
# COCO OBJECT INDEX (scanned once, then cached)
# =========================================================
def scan_coco(root, split='train2014', min_size=10, cache_file=None):
    """
    Every non-crowd object of at least min_size x min_size pixels.
    Returns {'files': [image file names], 'image': (N,) image index, 'box': (N,4) x,y,w,h}
    (arrays instead of one record per object: 600k dicts would cost every loader
    process a lot of memory).
    """
    if cache_file is not None and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    with open(os.path.join(root, 'annotations', f'instances_{split}.json')) as f:
        coco = json.load(f)
    files, index = [], {}
    for im in coco['images']:
        index[im['id']] = len(files)
        files.append(im['file_name'])
    image, box = [], []
    for a in coco['annotations']:
        x, y, w, h = a['bbox']
        if a.get('iscrowd', 0) or w < min_size or h < min_size:
            continue
        image.append(index[a['image_id']])
        box.append([x, y, w, h])
    out = {'files': files, 'image': np.array(image, dtype=np.int32), 'box': np.array(box, dtype=np.float32)}

    if cache_file is not None:
        with open(cache_file, 'wb') as f:
            pickle.dump(out, f)
    return out


# =========================================================
# DATASET FOR TrackerV6 ON COCO (training only)
# =========================================================
class COCOV6Dataset(GOT10kV6Dataset):
    """
    Still images as tracking samples (as OSTrack and most trackers use COCO): both
    templates and both search frames come from the same image. The PREVIOUS frame is
    the same image cut with a second window, moved by up to 0.3 object sizes and
    scaled by up to e^0.1 against the current one, so that the object appears to have
    moved between the two frames as under camera motion; its mark is where the object
    lies in that crop.

    Marks as in GOT10kV6Dataset (p_no_mark, p_bad_mark; a 'wrong' mark is put 1-1.8
    object sizes away from the object, which stays in the window). Full occlusion
    (p_masked, sample without the target) and partial occlusion (p_partial) by a
    background patch as for the videos; 'absent' / 'out' samples need videos and come
    from the other datasets.
    """

    def __init__(self, root, split='train2014', imgsz_template=192, imgsz_search=384, num_prev=1,
                 cache_file=None):
        assert num_prev == 1, "COCO samples have one previous frame"
        self.training = True
        self.imgsz_template, self.imgsz_search = imgsz_template, imgsz_search
        self.num_prev = num_prev
        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)

        if not os.path.exists(root):
            raise FileNotFoundError(f"Root directory {root} not found.")
        self.image_dir = os.path.join(root, split)
        idx = scan_coco(root, split, cache_file=cache_file)
        self.files, self.image, self.box = idx['files'], idx['image'], idx['box']
        # MixedDataset and the training script only need len(); a short name list
        # keeps the "Train videos" line of the log meaningful
        self.videos = range(len(self.box))

    def __len__(self):
        return len(self.box)

    @staticmethod
    def _crop(img, cx, cy, size, out):
        crop, x1, y1, side = crop_and_resize(img, cx, cy, size, out)
        return crop, (x1, y1, side)

    def _sample(self, i, rng):
        S = self.imgsz_search
        # COCO images are small (640 px): decoded once, all four crops cut from it
        img = np.array(Image.open(os.path.join(self.image_dir, self.files[self.image[i]])).convert('RGB'))
        x, y, w, h = [float(v) for v in self.box[i]]
        cx, cy, size = x + w / 2, y + h / 2, math.sqrt(w * h)

        # ---- current frame: window of 4 object sizes, jittered as for the videos
        hard = rng.random() < 0.3
        jc, js = (1.0, 0.35) if hard else (0.3, 0.10)
        for _ in range(10):
            wx = cx + (rng.random() - 0.5) * 2 * size * jc
            wy = cy + (rng.random() - 0.5) * 2 * size * jc
            ws = 4.0 * size * math.exp((rng.random() - 0.5) * 2 * js)
            u, v = (cx - (wx - ws / 2)) / ws, (cy - (wy - ws / 2)) / ws
            if 0.05 < u < 0.95 and 0.05 < v < 0.95:
                break
        else:
            wx, wy, ws = cx, cy, 4.0 * size

        # ---- previous frame: the same image, window moved and scaled (camera motion)
        px = wx + (rng.random() - 0.5) * 2 * 0.3 * size
        py = wy + (rng.random() - 0.5) * 2 * 0.3 * size
        ps = ws * math.exp((rng.random() - 0.5) * 0.2)

        cur, (sx1, sy1, side) = self._crop(img, wx, wy, ws, S)
        prev, (qx1, qy1, qside) = self._crop(img, px, py, ps, S)
        box = [(cx - sx1) / side, (cy - sy1) / side, w / side, h / side]
        prev_box = [(cx - qx1) / qside, (cy - qy1) / qside, w / qside, h / qside]

        # ---- mark
        r = rng.random()
        edges = np.cumsum([self.p_no_mark, self.p_wrong_mark, self.p_bad_mark])
        if r < edges[0]:
            prev_box = [0.0, 0.0, 0.0, 0.0]
        elif r < edges[1]:
            # mark on an empty place 1-1.8 object sizes away, inside the window
            for _ in range(10):
                a, d = rng.random() * 2 * math.pi, (1.0 + 0.8 * rng.random()) * size / qside
                mx, my = prev_box[0] + d * math.cos(a), prev_box[1] + d * math.sin(a)
                if 0.05 < mx < 0.95 and 0.05 < my < 0.95:
                    prev_box[0], prev_box[1] = mx, my
                    break
        else:
            nc, ns = (0.5, 0.3) if r < edges[2] else (0.1, 0.1)
            prev_box[0] += (rng.random() - 0.5) * 2 * nc * prev_box[2]
            prev_box[1] += (rng.random() - 0.5) * 2 * nc * prev_box[3]
            prev_box[2] *= math.exp((rng.random() - 0.5) * 2 * ns)
            prev_box[3] *= math.exp((rng.random() - 0.5) * 2 * ns)

        # ---- occlusion by a background patch (same rules as GOT10kV6Dataset._make)
        present = 1.0
        r = rng.random()
        occlude = 'full' if r < self.p_masked else 'partial' if rng.random() < self.p_partial else None
        if occlude is not None:
            bcx, bcy, bw, bh = [c * S for c in box]
            g = 0.6 if occlude == 'full' else 0.5
            tx1, ty1 = int(max(0, bcx - g * bw)), int(max(0, bcy - g * bh))
            tx2, ty2 = int(min(S, bcx + g * bw + 1)), int(min(S, bcy + g * bh + 1))
            if tx2 - tx1 >= 8 and ty2 - ty1 >= 8:
                cur = cur.copy()
                if occlude == 'full':
                    if self._cover(cur, tx1, ty1, tx2, ty2, (tx1, ty1, tx2, ty2), rng):
                        present = 0.0
                else:
                    ow = max(4, int((tx2 - tx1) * rng.uniform(*self.partial_ratio)))
                    oh = max(4, int((ty2 - ty1) * rng.uniform(*self.partial_ratio)))
                    ox = rng.randint(tx1, max(tx1, tx2 - ow))
                    oy = rng.randint(ty1, max(ty1, ty2 - oh))
                    if self._cover(cur, ox, oy, ox + ow, oy + oh, (tx1, ty1, tx2, ty2), rng):
                        present = max(0.3, 1.0 - ow * oh / ((tx2 - tx1) * (ty2 - ty1)))

        def template(jitter):
            tcx = cx + (rng.random() - 0.5) * 2 * jitter * w
            tcy = cy + (rng.random() - 0.5) * 2 * jitter * h
            z = size * 2.0 * math.exp((rng.random() - 0.5) * 2 * jitter)
            crop, _ = self._crop(img, tcx, tcy, z, self.imgsz_template)
            return torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0

        search = torch.from_numpy(np.stack([prev, cur])).permute(0, 3, 1, 2).float() / 255.0
        return self._finish(template(0.03), template(0.10), search, prev_box,
                            box if present > 0 else [0.0, 0.0, 0.0, 0.0], rng, augment=True, present=present)

    def __getitem__(self, idx):
        return self._sample(idx, random)
