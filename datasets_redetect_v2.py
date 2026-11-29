"""
Training data for the global redetector v2 (main_train_redetector_v2.py):
GOT-10k + LaSOT + TrackingNet, with the "target absent" cases the tracker
really meets.

One sample = (template crop, search canvas, box, present flag, kind)

  present (score map must peak on the target)
    'pos'        whole frame of the same video, random zoom (as detect_candidates)
    'pos_local'  crop of 3-8 object sizes around the target (as detect_local)

  absent (score map must stay low everywhere)
    'absent'     a frame of the SAME video in which the target is labelled
                 absent (GOT-10k absence.label, LaSOT full_occlusion /
                 out_of_view): same scene, same distractors. Half of them as a
                 local crop around the last box the target had (the question the
                 tracker asks: "is it still here?")
    'cutout'     a frame of the same video, zoomed in on a part that does not
                 contain the target
    'same_class' a frame of another video of the same object class
    'other'      a frame of any other video

The old dataset (datasets_redetect.py) used only 'pos', 'same_class' and
'other'; its validation AUC (0.998) therefore said nothing about occlusion
and out-of-view frames.

Held out (validation): GOT-10k Val (180 videos), LaSOT held-out sequences (the
last training sequence of every class, 70 videos). Never read: GOT-10k Test,
the LaSOT test sequences, TrackingNet TEST.
"""
import os
import sys
import random
import pickle
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from global_redetector import crop_and_resize, place_on_canvas

# video indexes of the main tracker (appended: its global_redetector.py is an older copy)
MAIN_DIR = "."
sys.path.append(MAIN_DIR)
from datasets_v5 import scan_videos                     # noqa: E402
from datasets_lasot import scan_lasot, read_flags       # noqa: E402
from datasets_trackingnet import scan_trackingnet       # noqa: E402

GOT_ROOT = "data/got10k/train"
LASOT_ROOT = "data/LaSOT"
LASOT_SPLIT = os.path.join(MAIN_DIR, "data_specs/lasot_train_split.txt")
TN_ROOT = "data/TrackingNet"
TN_CHUNKS = [f"TRAIN_{k}" for k in range(12)]

KINDS = ['pos', 'pos_local', 'absent', 'cutout', 'same_class', 'other']
NEG_KINDS = KINDS[2:]


def lasot_holdout():
    with open(LASOT_SPLIT) as f:
        names = [l.strip() for l in f if l.strip()]
    last = {}
    for n in names:
        c, k = n.rsplit('-', 1)
        last[c] = max(last.get(c, 0), int(k))
    return {f"{c}-{k}" for c, k in last.items()}


def _got_labels(folder, n):
    cover, absence = np.full(n, 8), np.zeros(n)
    cpath, apath = os.path.join(folder, 'cover.label'), os.path.join(folder, 'absence.label')
    if os.path.exists(cpath) and os.path.exists(apath):
        c, a = np.loadtxt(cpath).reshape(-1), np.loadtxt(apath).reshape(-1)
        if len(c) >= n and len(a) >= n:
            cover, absence = c[:n], a[:n]
    cls = ''
    meta = os.path.join(folder, 'meta_info.ini')
    if os.path.exists(meta):
        with open(meta) as f:
            for line in f:
                if line.startswith('object_class:'):
                    cls = line.split(':', 1)[1].strip()
    return cover, absence, cls


def build_index(cache_file):
    """
    One record per video:
        source, name, folder, frames, ann, cls, split ('train' | 'val')
        pos     frame ids with the target clearly present (search frames)
        tmpl    frame ids for the template (well visible)
        absent  frame ids with the target labelled absent
    """
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    records = []

    for v in scan_videos(GOT_ROOT, os.path.join(MAIN_DIR, "models/got10k_index_v5.pkl")):
        if v['name'].startswith('GOT-10k_Test'):
            continue
        n = len(v['frames'])
        cover, absence, cls = _got_labels(v['folder'], n)
        records.append(dict(
            source='got10k', name=v['name'], folder=v['folder'], frames=v['frames'], ann=v['ann'],
            cls='got:' + cls if cls else '',
            split='val' if v['name'].startswith('GOT-10k_Val') else 'train',
            pos=np.where(v['valid'] & (cover >= 3))[0].astype(np.int32),
            tmpl=np.where(v['clear'])[0].astype(np.int32),
            absent=np.where(absence > 0)[0].astype(np.int32)))

    holdout = lasot_holdout()
    for v in scan_lasot(LASOT_ROOT, LASOT_SPLIT, os.path.join(MAIN_DIR, "models/lasot_index_train.pkl")):
        n = len(v['frames'])
        absent = (read_flags(os.path.join(v['folder'], 'full_occlusion.txt'), n) > 0) | \
                 (read_flags(os.path.join(v['folder'], 'out_of_view.txt'), n) > 0)
        records.append(dict(
            source='lasot', name=v['name'], folder=v['folder'], frames=v['frames'], ann=v['ann'],
            cls='lasot:' + v['name'].rsplit('-', 1)[0],
            split='val' if v['name'] in holdout else 'train',
            pos=np.where(v['valid'])[0].astype(np.int32),
            tmpl=np.where(v['valid'])[0].astype(np.int32),
            absent=np.where(absent)[0].astype(np.int32)))

    for v in scan_trackingnet(TN_ROOT, TN_CHUNKS, os.path.join(MAIN_DIR, "models/trackingnet_index_train.pkl")):
        # no visibility labels, no object classes
        records.append(dict(
            source='trackingnet', name=v['name'], folder=v['folder'], frames=v['frames'], ann=v['ann'],
            cls='', split='train',
            pos=np.where(v['valid'])[0].astype(np.int32),
            tmpl=np.where(v['valid'])[0].astype(np.int32),
            absent=np.zeros(0, dtype=np.int32)))

    records = [r for r in records if len(r['pos']) >= 2]
    with open(cache_file, 'wb') as f:
        pickle.dump(records, f)
    return records


# =========================================================
# DATASET
# =========================================================
class RedetectDatasetV2(Dataset):

    def __init__(self, split='train', cache_file="models/redetect_v2_index.pkl",
                 source_ratio=None, imgsz_template=112, imgsz_search=448,
                 pos_prob=0.5, pos_local_prob=0.25, neg_ratio=None, val_per_kind=2):

        self.training = (split == 'train')
        self.imgsz_template, self.imgsz_search = imgsz_template, imgsz_search
        self.pos_prob, self.pos_local_prob = pos_prob, pos_local_prob
        # share of each kind of negative (unavailable kinds fall back, see _negative)
        self.neg_ratio = neg_ratio or {'absent': 0.35, 'cutout': 0.25, 'same_class': 0.25, 'other': 0.15}
        self.val_per_kind = val_per_kind
        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)

        self.videos = [r for r in build_index(cache_file) if r['split'] == split]

        self.with_absent = [i for i, v in enumerate(self.videos) if len(v['absent'])]
        self.by_source = {}
        self.by_class = {}
        for i, v in enumerate(self.videos):
            self.by_source.setdefault(v['source'], []).append(i)
            if v['cls']:
                self.by_class.setdefault(v['cls'], []).append(i)
        ratio = source_ratio or {s: 1.0 for s in self.by_source}
        self.sources = [s for s in self.by_source if ratio.get(s, 0) > 0]
        self.source_w = [ratio[s] for s in self.sources]

        if not self.training:
            # fixed validation list: every video x every kind x val_per_kind
            # ('absent' only for videos that have labelled absent frames, 5x as
            # many samples: they are the case that matters and they are few)
            self.items = [(vi, k, r) for vi, v in enumerate(self.videos)
                          for k in KINDS if k != 'absent' or len(v['absent'])
                          for r in range(val_per_kind * (5 if k == 'absent' else 1))]

    def __len__(self):
        return len(self.videos) if self.training else len(self.items)

    # -------------------------------------------------
    # IMAGE HELPERS
    # -------------------------------------------------
    def _open(self, v, i):
        return Image.open(os.path.join(v['folder'], v['frames'][int(i)]))

    def _canvas(self, img, scale, tx, ty):
        """frame -> canvas with u = x * scale + tx (JPEG decoded at reduced size when possible)"""
        W, H = img.size
        img.draft('RGB', (int(W * scale) + 1, int(H * scale) + 1))
        ratio = img.size[0] / W
        return place_on_canvas(img.convert('RGB'), scale / ratio, tx, ty, self.imgsz_search)

    def _box_on_canvas(self, box, scale, tx, ty):
        S = self.imgsz_search
        bx1 = np.clip(box[0] * scale + tx, 0, S); by1 = np.clip(box[1] * scale + ty, 0, S)
        bx2 = np.clip((box[0] + box[2]) * scale + tx, 0, S); by2 = np.clip((box[1] + box[3]) * scale + ty, 0, S)
        return np.array([(bx1 + bx2) / 2 / S, (by1 + by2) / 2 / S,
                         max(bx2 - bx1, 1) / S, max(by2 - by1, 1) / S], dtype=np.float32)

    def _whole(self, img, box, rng, zoom=(0.6, 1.6)):
        """Whole frame with random zoom / shift; a given box is kept mostly inside."""
        S = self.imgsz_search
        W, H = img.size
        base = S / max(W, H)
        scale, tx, ty = base, 0.0, 0.0
        for _ in range(10):
            sc = base * rng.uniform(*zoom)
            sw, sh = W * sc, H * sc
            x_ = rng.uniform(min(0, S - sw), max(0, S - sw))
            y_ = rng.uniform(min(0, S - sh), max(0, S - sh))
            if box is None:
                scale, tx, ty = sc, x_, y_
                break
            bx1, by1 = box[0] * sc + x_, box[1] * sc + y_
            bx2, by2 = bx1 + box[2] * sc, by1 + box[3] * sc
            iw, ih = min(bx2, S) - max(bx1, 0), min(by2, S) - max(by1, 0)
            if iw > 0 and ih > 0 and iw * ih >= 0.6 * (bx2 - bx1) * (by2 - by1) and min(iw, ih) >= 6:
                scale, tx, ty = sc, x_, y_
                break
        canvas = self._canvas(img, scale, tx, ty)
        return canvas, (None if box is None else self._box_on_canvas(box, scale, tx, ty))

    def _local(self, img, box, rng, factor=(3.0, 8.0), shift=0.25, keep=None):
        """
        Square crop of factor x object size around box (as detect_local), with
        the crop centre shifted by up to shift x crop size. keep: box that must
        stay mostly inside (the target), None for absent frames.
        """
        S = self.imgsz_search
        x, y, w, h = box
        size = max(np.sqrt(max(w * h, 1.0)) * rng.uniform(*factor), 16.0)
        cx, cy = x + w / 2, y + h / 2
        for _ in range(10):
            ccx = cx + rng.uniform(-shift, shift) * size
            ccy = cy + rng.uniform(-shift, shift) * size
            scale = S / size
            tx, ty = -(ccx - size / 2) * scale, -(ccy - size / 2) * scale
            if keep is None:
                break
            nb = self._box_on_canvas(keep, scale, tx, ty)
            if nb[2] * nb[3] * S * S >= 0.6 * keep[2] * keep[3] * scale * scale:
                break
        canvas = self._canvas(img, scale, tx, ty)
        return canvas, (None if keep is None else self._box_on_canvas(keep, scale, tx, ty))

    def _cutout(self, img, box, rng):
        """Zoomed-in part of the frame that does not contain the target (None if impossible)."""
        S = self.imgsz_search
        W, H = img.size
        base = S / max(W, H)
        x, y, w, h = box
        mx, my = 0.25 * w, 0.25 * h          # margin around the target
        for _ in range(20):
            sc = base * rng.uniform(1.0, 3.0)
            sw, sh = W * sc, H * sc
            x_ = rng.uniform(min(0, S - sw), max(0, S - sw))
            y_ = rng.uniform(min(0, S - sh), max(0, S - sh))
            # canvas window in frame coordinates
            fx1, fy1 = -x_ / sc, -y_ / sc
            fx2, fy2 = fx1 + S / sc, fy1 + S / sc
            outside = (x + w + mx < fx1) or (x - mx > fx2) or (y + h + my < fy1) or (y - my > fy2)
            # at least half of the canvas must show the image
            shown = (min(fx2, W) - max(fx1, 0)) * (min(fy2, H) - max(fy1, 0)) * sc * sc
            if outside and shown >= 0.5 * S * S:
                return self._canvas(img, sc, x_, y_)
        return None

    # -------------------------------------------------
    # SAMPLES
    # -------------------------------------------------
    def _other_video(self, vi, rng, same_class):
        v = self.videos[vi]
        if same_class and v['cls']:
            cands = [j for j in self.by_class.get(v['cls'], []) if j != vi]
            if cands:
                return rng.choice(cands)
        if not same_class:
            src = self.by_source[v['source']] if rng.random() < 0.5 else range(len(self.videos))
        else:
            src = range(len(self.videos))
        while True:
            j = rng.choice(src)
            if j != vi:
                return j

    def _negative(self, vi, kind, rng):
        v = self.videos[vi]
        if kind == 'absent' and len(v['absent']):
            i = int(rng.choice(v['absent']))
            img = self._open(v, i)
            # last box before the target disappeared
            before = v['pos'][v['pos'] < i]
            if len(before) and rng.random() < 0.5:
                return self._local(img, v['ann'][int(before[-1])], rng, shift=0.15)[0]
            return self._whole(img, None, rng)[0]
        if kind in ('absent', 'cutout'):
            for _ in range(3):
                i = int(rng.choice(v['pos']))
                canvas = self._cutout(self._open(v, i), v['ann'][i], rng)
                if canvas is not None:
                    return canvas
        nv = self.videos[self._other_video(vi, rng, same_class=(kind != 'other'))]
        img = self._open(nv, rng.randrange(len(nv['frames'])))
        if rng.random() < 0.3:
            # local crop of another video at a plausible place (its own target)
            j = int(rng.choice(nv['pos']))
            return self._local(self._open(nv, j), nv['ann'][j], rng, shift=0.5)[0]
        return self._whole(img, None, rng)[0]

    def _sample(self, vi, kind, rng):
        v = self.videos[vi]
        S = self.imgsz_search

        # template: a well visible frame, cut as make_template() does
        t_idx = int(rng.choice(v['tmpl'] if len(v['tmpl']) else v['pos']))
        x, y, w, h = v['ann'][t_idx]
        cx, cy, z = x + w / 2, y + h / 2, np.sqrt(max(w * h, 1.0)) * 2.0
        if self.training:
            cx += (rng.random() - 0.5) * 0.2 * w
            cy += (rng.random() - 0.5) * 0.2 * h
            z *= 1.0 + (rng.random() - 0.5) * 0.3
        t_img = np.array(self._open(v, t_idx).convert('RGB'))
        template = crop_and_resize(t_img, cx, cy, z, self.imgsz_template)

        if kind in ('pos', 'pos_local'):
            i = int(rng.choice(v['pos']))
            img, box = self._open(v, i), v['ann'][i]
            if kind == 'pos':
                canvas, nbox = self._whole(img, box, rng)
            else:
                canvas, nbox = self._local(img, box, rng, keep=box)
            present = 1.0
        else:
            canvas, nbox, present = self._negative(vi, kind, rng), np.zeros(4, np.float32), 0.0

        template = torch.from_numpy(template).permute(2, 0, 1).float() / 255.0
        search = torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0
        assert search.shape[-1] == S

        if self.training:
            if rng.random() < 0.5:
                template = self.color_jitter(template)
            if rng.random() < 0.5:
                search = self.color_jitter(search)
            if rng.random() < 0.05:
                template = TF.rgb_to_grayscale(template, 3)
                search = TF.rgb_to_grayscale(search, 3)

        return template, search, torch.from_numpy(nbox), torch.tensor(present), KINDS.index(kind)

    def __getitem__(self, idx):
        if not self.training:
            vi, kind, r = self.items[idx]
            return self._sample(vi, kind, random.Random(idx))

        rng = random
        src = rng.choices(self.sources, weights=self.source_w)[0]
        vi = rng.choice(self.by_source[src])
        if rng.random() < self.pos_prob:
            kind = 'pos_local' if rng.random() < self.pos_local_prob else 'pos'
        else:
            kind = rng.choices(list(self.neg_ratio), weights=list(self.neg_ratio.values()))[0]
            # labelled absent frames exist in about half of the LaSOT videos and few
            # GOT-10k ones: take such a video whatever source was drawn
            if kind == 'absent' and self.with_absent:
                vi = rng.choice(self.with_absent)
        return self._sample(vi, kind, rng)
