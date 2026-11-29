import os
import math
import pickle
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# =========================================================
# IMAGE HELPERS
# =========================================================
def read_image(path, crop_size, out_size):
    """
    Reads a frame. When the region we will cut is much larger than the output
    size, the JPEG is decoded at reduced resolution (several times faster).
    Returns (numpy image, ratio = decoded width / original width, original size)
    """
    img = Image.open(path)
    W0, H0 = img.size
    f = min(1.0, out_size / max(crop_size, 1.0))
    if f < 1.0:
        img.draft('RGB', (int(math.ceil(W0 * f)), int(math.ceil(H0 * f))))
    ratio = img.size[0] / W0
    return np.array(img.convert('RGB')), ratio, (W0, H0)


def crop_and_resize(img, cx, cy, crop_size, out_size):
    """Square crop centred on (cx, cy), zero padded outside the image."""

    H, W = img.shape[:2]

    x1 = int(cx - crop_size / 2)
    y1 = int(cy - crop_size / 2)
    x2 = max(int(cx + crop_size / 2), x1 + 1)
    y2 = max(int(cy + crop_size / 2), y1 + 1)

    x1_valid = min(max(0, x1), W)
    y1_valid = min(max(0, y1), H)
    x2_valid = min(max(0, x2), W)
    y2_valid = min(max(0, y2), H)

    crop = np.zeros((y2 - y1, x2 - x1, img.shape[2]), dtype=img.dtype)

    if x2_valid > x1_valid and y2_valid > y1_valid:
        crop[y1_valid - y1:y2_valid - y1, x1_valid - x1:x2_valid - x1] = \
            img[y1_valid:y2_valid, x1_valid:x2_valid]

    crop_resized = np.array(Image.fromarray(crop).resize((out_size, out_size)))

    return crop_resized, x1, y1, x2 - x1


def crop_frame(path, cx, cy, crop_size, out_size):
    """
    Crop given in ORIGINAL frame coordinates.
    Returns crop, original frame size, and the window that was really cut
    (x1, y1, side) in original coordinates, after rounding to pixels.
    """
    img, r, size0 = read_image(path, crop_size, out_size)
    crop, x1, y1, side = crop_and_resize(img, cx * r, cy * r, crop_size * r, out_size)
    return crop, size0, (x1 / r, y1 / r, side / r)


# =========================================================
# VIDEO INDEX (scanned once, then cached)
# =========================================================
def scan_videos(root, cache_file=None):
    if cache_file is not None and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    videos = []
    sequences = sorted([s for s in os.listdir(root) if os.path.isdir(os.path.join(root, s))])

    for seq in sequences:
        folder = os.path.join(root, seq)
        ann_path = os.path.join(folder, 'groundtruth.txt')
        if not os.path.exists(ann_path):
            continue
        try:
            ann = np.loadtxt(ann_path, delimiter=',')
        except:
            ann = np.loadtxt(ann_path)

        if ann.ndim == 1: ann = ann.reshape(-1, 4)

        frames = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))],
                        key=lambda f: int(''.join(filter(str.isdigit, f))))

        n = min(len(frames), len(ann))
        if n < 4:
            continue
        frames, ann = frames[:n], ann[:n].astype(np.float32)

        # visibility labels (missing for some sequences -> assume visible)
        cover = np.full(n, 8)
        absence = np.zeros(n)
        cpath, apath = os.path.join(folder, 'cover.label'), os.path.join(folder, 'absence.label')
        if os.path.exists(cpath) and os.path.exists(apath):
            c = np.loadtxt(cpath).reshape(-1)
            a = np.loadtxt(apath).reshape(-1)
            if len(c) >= n and len(a) >= n:
                cover, absence = c[:n], a[:n]

        # frames where the target is present with a usable box
        valid = (ann[:, 2] > 2) & (ann[:, 3] > 2) & (absence == 0)
        if valid.sum() < 4:
            continue

        videos.append({
            'name': seq,
            'folder': folder,
            'frames': frames,
            'ann': ann,
            'valid': valid,
            'clear': valid & (cover >= 6)      # good frames to take a template from
        })

    if cache_file is not None:
        with open(cache_file, 'wb') as f:
            pickle.dump(videos, f)

    return videos


# =========================================================
# DATASET
# =========================================================
class GOT10kSeqDataset(Dataset):
    """
    One sample = template (1,3,192,192), 4 search frames (4,3,384,384) cut with
    ONE window centred on the box of frame t-1, and the box of frame t.

    Differences to GOT10kDatasetNew:
      * template comes from the FIRST frame, from anywhere in the video, or from
        nearby frames (the old dataset only used +-30 frames, but at test time
        the template is always the first frame)
      * stronger window jitter for a part of the samples (fast motion / drift)
      * horizontal flip, colour jitter identical for the 4 search frames
      * samples that copy the start of tracking (first frame repeated)
      * frame skipping (2x, 3x speed) for a part of the samples
      * test / validation videos can be kept out of training
    """

    def __init__(self, root, split='train', imgsz_template=192, imgsz_search=384,
                 seq_len=4, cache_file=None, exclude_prefixes=('GOT-10k_Test', 'GOT-10k_Val'),
                 val_prefix='GOT-10k_Val', val_samples_per_video=8):

        self.training = (split == 'train')
        self.imgsz_template, self.imgsz_search = imgsz_template, imgsz_search
        self.seq_len = seq_len
        self.val_samples_per_video = val_samples_per_video

        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)

        if not os.path.exists(root):
            raise FileNotFoundError(f"Root directory {root} not found.")

        videos = scan_videos(root, cache_file)

        if self.training:
            self.videos = [v for v in videos if not v['name'].startswith(tuple(exclude_prefixes))]
        else:
            self.videos = [v for v in videos if v['name'].startswith(val_prefix)]

    def __len__(self):
        return len(self.videos) if self.training else len(self.videos) * self.val_samples_per_video

    # -------------------------------------------------
    # WHICH FRAMES
    # -------------------------------------------------
    def _pick_frames(self, v, rng):
        n = len(v['frames'])
        valid = v['valid']

        for _ in range(20):
            i = rng.randrange(1, n)

            mode = rng.random()
            if mode < 0.05:
                ids = [i - 1, i - 1, i - 1, i]          # start of tracking: first frame repeated
            else:
                step = 1 if mode < 0.80 else (2 if mode < 0.95 else 3)
                ids = [max(0, i - step * k) for k in range(self.seq_len - 1, -1, -1)]

            if valid[ids[-1]] and valid[ids[-2]]:
                return ids
        return None

    def _pick_template(self, v, i, rng):
        clear = np.where(v['clear'])[0]
        if len(clear) == 0:
            clear = np.where(v['valid'])[0]

        mode = rng.random()
        if mode < 0.3:
            return int(clear[0])                         # first frame, as at test time
        if mode < 0.7:
            return int(rng.choice(list(clear)))          # anywhere in the video
        near = clear[np.abs(clear - i) <= 30]            # nearby frame
        return int(rng.choice(list(near))) if len(near) else int(rng.choice(list(clear)))

    # -------------------------------------------------
    # ONE SAMPLE
    # -------------------------------------------------
    def _make(self, v, ids, t_idx, rng, augment):
        S = self.imgsz_search
        ann = v['ann']

        x_prev, y_prev, w_prev, h_prev = ann[ids[-2]]
        x_gt, y_gt, w_gt, h_gt = ann[ids[-1]]
        size_prev = np.sqrt(w_prev * h_prev + 1e-6)

        cx_search, cy_search = x_prev + w_prev / 2, y_prev + h_prev / 2
        x_size = size_prev * 4.0

        if augment:
            # window jitter (tracker prediction error); a quarter of the
            # samples get a much larger error
            hard = rng.random() < 0.25
            jc = 0.8 if hard else 0.3
            js = 0.30 if hard else 0.075
            for _ in range(5):
                cx_j = cx_search + (rng.random() - 0.5) * 2 * size_prev * jc
                cy_j = cy_search + (rng.random() - 0.5) * 2 * size_prev * jc
                xs_j = x_size * math.exp((rng.random() - 0.5) * 2 * js)
                # target centre must stay inside the window
                u = (x_gt + w_gt / 2 - (cx_j - xs_j / 2)) / xs_j
                w_ = (y_gt + h_gt / 2 - (cy_j - xs_j / 2)) / xs_j
                if 0.05 < u < 0.95 and 0.05 < w_ < 0.95:
                    cx_search, cy_search, x_size = cx_j, cy_j, xs_j
                    break

        # target centre outside even the clean window (very fast motion): unusable
        u = (x_gt + w_gt / 2 - (cx_search - x_size / 2)) / x_size
        w_ = (y_gt + h_gt / 2 - (cy_search - x_size / 2)) / x_size
        if not (0.0 < u < 1.0 and 0.0 < w_ < 1.0):
            return None

        # ---- search frames, one shared window
        search_list, size_ref = [], None
        for k in ids:
            crop, size0, window = crop_frame(os.path.join(v['folder'], v['frames'][k]),
                                             cx_search, cy_search, x_size, S)
            if size_ref is None:
                size_ref = size0
            elif size0 != size_ref:
                return None                               # frames of different size in one video
            search_list.append(crop)

        # ---- template
        tx, ty, tw, th = ann[t_idx]
        tcx, tcy = tx + tw / 2, ty + th / 2
        z_size = np.sqrt(tw * th + 1e-6) * 2.0
        if augment:
            tcx += (rng.random() - 0.5) * 0.1 * tw
            tcy += (rng.random() - 0.5) * 0.1 * th
            z_size *= 1.0 + (rng.random() - 0.5) * 0.1
        t_crop, _, _ = crop_frame(os.path.join(v['folder'], v['frames'][t_idx]),
                                  tcx, tcy, z_size, self.imgsz_template)

        # ---- label: box of the last frame, in the window that was really cut
        sx1, sy1, side = window
        scale = S / side
        nx, ny = (x_gt - sx1) * scale, (y_gt - sy1) * scale
        nw, nh = w_gt * scale, h_gt * scale

        template = torch.from_numpy(t_crop).permute(2, 0, 1).float() / 255.0
        search = torch.from_numpy(np.stack(search_list)).permute(0, 3, 1, 2).float() / 255.0

        if augment:
            # colour: the SAME change for all 4 search frames (no flicker)
            if rng.random() < 0.5:
                params = T.ColorJitter.get_params(
                    self.color_jitter.brightness, self.color_jitter.contrast,
                    self.color_jitter.saturation, self.color_jitter.hue)
                search = self._apply_color(search, params)
                if rng.random() < 0.5:
                    template = self._apply_color(template, params)
            if rng.random() < 0.05:
                search = TF.rgb_to_grayscale(search, 3)
                template = TF.rgb_to_grayscale(template, 3)

            # horizontal flip of everything
            if rng.random() < 0.5:
                search = search.flip(-1)
                template = template.flip(-1)
                nx = S - nx - nw

        bbox = torch.tensor([nx, ny, nw, nh], dtype=torch.float32)

        # CXCYWH Normalized label [0, 1]
        normalized_bbox = torch.tensor([
            (nx + nw / 2) / S, (ny + nh / 2) / S, nw / S, nh / S
        ], dtype=torch.float32).clamp(0.0, 1.0)

        return template.unsqueeze(0), search, bbox, normalized_bbox

    @staticmethod
    def _apply_color(x, params):
        order, b, c, s, h = params
        for fn_id in order:
            if fn_id == 0: x = TF.adjust_brightness(x, b)
            elif fn_id == 1: x = TF.adjust_contrast(x, c)
            elif fn_id == 2: x = TF.adjust_saturation(x, s)
            elif fn_id == 3: x = TF.adjust_hue(x, h)
        return x

    def __getitem__(self, idx):

        if not self.training:
            # fixed samples: first-frame template, clean window (test conditions)
            v = self.videos[idx // self.val_samples_per_video]
            rng = random.Random(idx)
            good = [i for i in range(1, len(v['frames'])) if v['valid'][i] and v['valid'][i - 1]]
            for _ in range(50):
                i = rng.choice(good)
                ids = [max(0, i - k) for k in range(self.seq_len - 1, -1, -1)]
                t_idx = int(np.where(v['valid'])[0][0])
                out = self._make(v, ids, t_idx, rng, augment=False)
                if out is not None:
                    return out
            raise RuntimeError(f"no usable validation sample in {v['name']}")

        rng = random
        while True:
            v = self.videos[idx]
            ids = self._pick_frames(v, rng)
            if ids is not None:
                out = self._make(v, ids, self._pick_template(v, ids[-1], rng), rng, augment=True)
                if out is not None:
                    return out
            idx = rng.randrange(len(self.videos))
