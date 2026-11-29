import os
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from datasets_v5 import crop_frame, scan_videos


# =========================================================
# DATASET FOR TrackerV6
# =========================================================
class GOT10kV6Dataset(Dataset):
    """
    One sample:
        template   (3,192,192)  first-frame style template (any clear frame of the video)
        template2  (3,192,192)  recent template (a clear frame shortly before the
                                current one, cut around a slightly wrong box, as a
                                tracker would produce it)
        search     (1+num_prev,3,384,384)  previous frame(s) and the current frame,
                                cut with ONE window centred on the previous box
        prev_box   (4)  box of the target in the latest previous frame, normalised
                        cx,cy,w,h in the window (slightly noisy, as at test time)
        box        (4)  box of the target in the current frame, same format
    """

    # Previous box shown to the model (shares of the training samples). The
    # defaults are the original V6 training. 'wrong': the window AND the mark are
    # centred 1-1.8 object sizes away from the target, as after the tracker has
    # drifted onto a distractor; the target is still in the window and must be
    # found from the templates. Set on the instance to change.
    p_no_mark = 0.10            # no previous box ("position unknown")
    p_wrong_mark = 0.0          # previous box (and window) on the wrong place
    p_bad_mark = 0.25           # previous box shifted by up to half an object size
    val_mark = 'clean'          # validation samples: 'clean', 'wrong', 'absent' or 'out'

    # Samples WITHOUT the target in the current frame (shares of the training
    # samples; 0 = original V6 training). The score map must then stay low
    # everywhere, so that the tracker's score tells whether the target is there.
    #   'absent': a frame in which the target is labelled absent (LaSOT full
    #             occlusion / out of view, GOT-10k absence), with the window and
    #             the mark on the last box the target had before it disappeared
    #   'out':    any frame, with the window placed so that the target is outside
    #             it (as after a drift onto a distractor)
    #   'masked': the target in the current frame is covered by a background
    #             patch taken next to it in the same frame (full occlusion)
    p_absent = 0.0
    p_out = 0.0
    p_masked = 0.0
    # target partly covered by a background patch: box label kept, presence label
    # = visible part of the box (1 - covered area, at least 0.3)
    p_partial = 0.0
    partial_ratio = (0.2, 0.7)  # covered part of the box width / height
    absent_frames = None        # {video name: frame ids with the target absent}
    return_present = False      # samples end with a present flag (1 / 0)

    def __init__(self, root, split='train', imgsz_template=192, imgsz_search=384, num_prev=1,
                 cache_file=None, exclude_prefixes=('GOT-10k_Test', 'GOT-10k_Val'),
                 val_prefix='GOT-10k_Val', val_samples_per_video=4):

        self.training = (split == 'train')
        self.imgsz_template, self.imgsz_search = imgsz_template, imgsz_search
        self.num_prev = num_prev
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
        """previous frame ids (oldest first) + current frame id"""
        n = len(v['frames'])
        valid = v['valid']

        for _ in range(20):
            t = rng.randrange(1, n)
            mode = rng.random()
            step = 1 if mode < 0.80 else (2 if mode < 0.95 else 3)    # frame skipping
            ids = [max(0, t - step * k) for k in range(self.num_prev, 0, -1)] + [t]
            if valid[t] and valid[ids[-2]]:
                return ids
        return None

    def _pick_templates(self, v, t, rng):
        clear = np.where(v['clear'])[0]
        if len(clear) == 0:
            clear = np.where(v['valid'])[0]

        # template 1: the first frame (as at test time) or any clear frame
        t1 = int(clear[0]) if rng.random() < 0.3 else int(rng.choice(list(clear)))

        # template 2: a clear frame shortly before the current one; sometimes
        # the same frame as template 1 (start of tracking)
        if rng.random() < 0.15:
            t2 = t1
        else:
            recent = clear[(clear < t) & (clear >= t - 40)]
            t2 = int(rng.choice(list(recent))) if len(recent) else int(rng.choice(list(clear)))
        return t1, t2

    def _template(self, v, idx, rng, jitter):
        x, y, w, h = v['ann'][idx]
        cx, cy = x + w / 2, y + h / 2
        z_size = np.sqrt(w * h + 1e-6) * 2.0
        if jitter > 0:
            cx += (rng.random() - 0.5) * 2 * jitter * w
            cy += (rng.random() - 0.5) * 2 * jitter * h
            z_size *= math.exp((rng.random() - 0.5) * 2 * jitter)
        crop, _, _ = crop_frame(os.path.join(v['folder'], v['frames'][idx]),
                                cx, cy, z_size, self.imgsz_template)
        return torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0

    # -------------------------------------------------
    # ONE SAMPLE
    # -------------------------------------------------
    @staticmethod
    def _cover(img, x1, y1, x2, y2, avoid, rng, tries=20):
        """
        Copies a background patch of the same size over img[y1:y2, x1:x2] (in place).
        The patch is taken at most 1.5 target-box sizes away, inside the crop, not on the
        zero padding and not overlapping the box `avoid` (x1, y1, x2, y2).
        Returns False if no such patch was found.
        """
        H, W = img.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        aw, ah = avoid[2] - avoid[0], avoid[3] - avoid[1]     # distances in target-box sizes
        for _ in range(tries):
            px = x1 + int(round((rng.random() - 0.5) * 3.0 * max(bw, aw)))
            py = y1 + int(round((rng.random() - 0.5) * 3.0 * max(bh, ah)))
            if px < 0 or py < 0 or px + bw > W or py + bh > H:
                continue
            ox = min(px + bw, avoid[2]) - max(px, avoid[0])
            oy = min(py + bh, avoid[3]) - max(py, avoid[1])
            if ox > 0 and oy > 0:
                continue
            patch = img[py:py + bh, px:px + bw]
            if (patch.reshape(-1, 3).max(1) == 0).mean() > 0.05:
                continue
            img[y1:y2, x1:x2] = patch.copy()
            return True
        return False

    def _make(self, v, ids, t1, t2, rng, augment, mark=None, occlude=None):
        """
        mark: None (clean, or drawn when augmenting), 'none', 'wrong', 'bad', 'small'
        occlude: None; 'full' (the target in the current frame is covered by a
                 background patch: sample without target); 'partial' (part of it)
        """
        S = self.imgsz_search
        ann = v['ann']

        x_prev, y_prev, w_prev, h_prev = ann[ids[-2]]
        x_gt, y_gt, w_gt, h_gt = ann[ids[-1]]
        size_prev = np.sqrt(w_prev * h_prev + 1e-6)

        cx_search, cy_search = x_prev + w_prev / 2, y_prev + h_prev / 2
        x_size = size_prev * 4.0

        if augment and mark is None:
            r = rng.random()
            edges = np.cumsum([self.p_no_mark, self.p_wrong_mark, self.p_bad_mark])
            mark = 'none' if r < edges[0] else 'wrong' if r < edges[1] else 'bad' if r < edges[2] else 'small'

        wrong_box = None
        if mark == 'wrong':
            for _ in range(10):
                a = rng.random() * 2 * math.pi
                d = (1.0 + 0.8 * rng.random()) * size_prev
                cx_w, cy_w = cx_search + d * math.cos(a), cy_search + d * math.sin(a)
                xs_w = x_size * (math.exp((rng.random() - 0.5) * 0.2) if augment else 1.0)
                u = (x_gt + w_gt / 2 - (cx_w - xs_w / 2)) / xs_w
                w_ = (y_gt + h_gt / 2 - (cy_w - xs_w / 2)) / xs_w
                if 0.05 < u < 0.95 and 0.05 < w_ < 0.95:
                    cx_search, cy_search, x_size = cx_w, cy_w, xs_w
                    wrong_box = [cx_w - w_prev / 2, cy_w - h_prev / 2, w_prev, h_prev]
                    break
            if wrong_box is None:
                mark = 'small' if augment else None

        if augment and wrong_box is None:
            # the window is centred on the tracker's previous box, which is
            # never exact; 30% of the samples get a large error
            hard = rng.random() < 0.3
            jc = 1.0 if hard else 0.3
            js = 0.35 if hard else 0.10
            for _ in range(5):
                cx_j = cx_search + (rng.random() - 0.5) * 2 * size_prev * jc
                cy_j = cy_search + (rng.random() - 0.5) * 2 * size_prev * jc
                xs_j = x_size * math.exp((rng.random() - 0.5) * 2 * js)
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

        # ---- previous frame(s) and current frame, one shared window
        search_list, size_ref = [], None
        for k in ids:
            crop, size0, window = crop_frame(os.path.join(v['folder'], v['frames'][k]),
                                             cx_search, cy_search, x_size, S)
            if size_ref is None:
                size_ref = size0
            elif size0 != size_ref:
                return None                               # frames of different size in one video
            search_list.append(crop)

        sx1, sy1, side = window

        def to_window(box):
            bx, by, bw, bh = box
            return [(bx + bw / 2 - sx1) / side, (by + bh / 2 - sy1) / side, bw / side, bh / side]

        box = to_window(ann[ids[-1]])
        prev_box = to_window(ann[ids[-2]])

        if occlude is not None:
            # target box in the current crop (pixels); a full occlusion covers 10 %
            # more on every side, so that no part of the target stays visible
            cx_, cy_, bw_, bh_ = [c * S for c in box]
            g = 0.6 if occlude == 'full' else 0.5
            tx1, ty1 = int(max(0, cx_ - g * bw_)), int(max(0, cy_ - g * bh_))
            tx2, ty2 = int(min(S, cx_ + g * bw_ + 1)), int(min(S, cy_ + g * bh_ + 1))
            if tx2 - tx1 < 8 or ty2 - ty1 < 8:
                return None
            cur = search_list[-1].copy()
            if occlude == 'full':
                if not self._cover(cur, tx1, ty1, tx2, ty2, (tx1, ty1, tx2, ty2), rng):
                    return None
            else:
                ow = max(4, int((tx2 - tx1) * rng.uniform(*self.partial_ratio)))
                oh = max(4, int((ty2 - ty1) * rng.uniform(*self.partial_ratio)))
                ox = rng.randint(tx1, max(tx1, tx2 - ow))
                oy = rng.randint(ty1, max(ty1, ty2 - oh))
                if self._cover(cur, ox, oy, ox + ow, oy + oh, (tx1, ty1, tx2, ty2), rng):
                    visibility = max(0.3, 1.0 - ow * oh / ((tx2 - tx1) * (ty2 - ty1)))
                else:
                    occlude = None                         # keep the sample unoccluded
            search_list[-1] = cur

        if wrong_box is not None:
            prev_box = to_window(wrong_box)
        elif mark is not None:
            # The previous box given to the model is a prediction, not ground
            # truth: some samples get a badly wrong one, some none at all, so
            # the model has to check it against the templates instead of just
            # following it (otherwise errors pile up in tracking).
            if mark == 'none':
                prev_box = [0.0, 0.0, 0.0, 0.0]
            else:
                nc, ns = (0.5, 0.3) if mark == 'bad' else (0.1, 0.1)
                prev_box[0] += (rng.random() - 0.5) * 2 * nc * prev_box[2]
                prev_box[1] += (rng.random() - 0.5) * 2 * nc * prev_box[3]
                prev_box[2] *= math.exp((rng.random() - 0.5) * 2 * ns)
                prev_box[3] *= math.exp((rng.random() - 0.5) * 2 * ns)

        search = torch.from_numpy(np.stack(search_list)).permute(0, 3, 1, 2).float() / 255.0
        template = self._template(v, t1, rng, 0.03 if augment else 0.0)
        template2 = self._template(v, t2, rng, 0.10 if augment else 0.0)
        if occlude == 'full':
            return self._finish(template, template2, search, prev_box, [0.0, 0.0, 0.0, 0.0], rng, augment,
                                present=0.0)
        return self._finish(template, template2, search, prev_box, box, rng, augment,
                            present=visibility if occlude == 'partial' else 1.0)

    def _finish(self, template, template2, search, prev_box, box, rng, augment, present):
        """photometric augmentation, horizontal flip, tensors; present: visible part of the target (0..1)"""
        if augment:
            # colour: the SAME change for all search frames (no flicker)
            if rng.random() < 0.5:
                params = T.ColorJitter.get_params(
                    self.color_jitter.brightness, self.color_jitter.contrast,
                    self.color_jitter.saturation, self.color_jitter.hue)
                search = self._apply_color(search, params)
                if rng.random() < 0.5:
                    template = self._apply_color(template, params)
                if rng.random() < 0.5:
                    template2 = self._apply_color(template2, params)
            if rng.random() < 0.05:
                search = TF.rgb_to_grayscale(search, 3)
                template = TF.rgb_to_grayscale(template, 3)
                template2 = TF.rgb_to_grayscale(template2, 3)

            # horizontal flip of everything
            if rng.random() < 0.5:
                search, template, template2 = search.flip(-1), template.flip(-1), template2.flip(-1)
                if present > 0:
                    box[0] = 1.0 - box[0]
                if prev_box[2] > 0:
                    prev_box[0] = 1.0 - prev_box[0]

        box = torch.tensor(box, dtype=torch.float32).clamp(0.0, 1.0)
        prev_box = torch.tensor(prev_box, dtype=torch.float32).clamp(0.0, 1.0)

        if self.return_present:
            return template, template2, search, prev_box, box, torch.tensor(float(present))
        return template, template2, search, prev_box, box

    # -------------------------------------------------
    # SAMPLE WITHOUT THE TARGET IN THE CURRENT FRAME
    # -------------------------------------------------
    def _absent_ids(self, v):
        if not self.absent_frames:
            return None
        ids = self.absent_frames.get(v['name'])
        return ids if ids is not None and len(ids) else None

    def _make_absent(self, v, rng, augment, kind, mark=None):
        """
        kind 'absent': current frame with the target labelled absent; window and
                       mark on the last box before it disappeared
        kind 'out':    any frame; window 2.7-4.5 object sizes away, so that the
                       target is completely outside it
        mark: None (drawn when augmenting: no mark 20 %), 'clean', 'none'
        Returns a sample with box = 0 and present = 0, or None.
        """
        S = self.imgsz_search
        ann, valid, n = v['ann'], v['valid'], len(v['frames'])

        if kind == 'absent':
            absent = self._absent_ids(v)
            if absent is None:
                return None
            t = int(rng.choice(list(absent)))
            before = np.where(valid[:t])[0]
            if len(before) == 0:
                return None
            ref = ann[int(before[-1])]                 # last box the target had
            step = 1 if rng.random() < 0.6 else rng.randrange(2, 6)
            ids = [max(0, t - step * k) for k in range(self.num_prev, 0, -1)] + [t]
            size = np.sqrt(ref[2] * ref[3] + 1e-6)
            cx, cy, x_size = ref[0] + ref[2] / 2, ref[1] + ref[3] / 2, size * 4.0
            if augment:
                cx += (rng.random() - 0.5) * 2 * 0.3 * size
                cy += (rng.random() - 0.5) * 2 * 0.3 * size
                x_size *= math.exp((rng.random() - 0.5) * 0.2)
            mark_box = [ref[0] + cx - (ref[0] + ref[2] / 2), ref[1] + cy - (ref[1] + ref[3] / 2), ref[2], ref[3]]
        else:
            ids = self._pick_frames(v, rng)
            if ids is None:
                return None
            t = ids[-1]
            gx, gy, gw, gh = ann[t]
            size = np.sqrt(ann[ids[-2]][2] * ann[ids[-2]][3] + 1e-6)
            x_size = size * 4.0 * (math.exp((rng.random() - 0.5) * 0.2) if augment else 1.0)
            for _ in range(10):
                a = rng.random() * 2 * math.pi
                d = (2.7 + 1.8 * rng.random()) * size
                cx, cy = gx + gw / 2 + d * math.cos(a), gy + gh / 2 + d * math.sin(a)
                half = x_size / 2
                # the whole target box (plus a margin) outside the window
                outside = (gx + gw < cx - half - 0.1 * x_size or gx > cx + half + 0.1 * x_size or
                           gy + gh < cy - half - 0.1 * x_size or gy > cy + half + 0.1 * x_size)
                if outside:
                    break
            else:
                return None
            pw, ph = ann[ids[-2]][2], ann[ids[-2]][3]
            mark_box = [cx - pw / 2, cy - ph / 2, pw, ph]       # the tracker's (wrong) box

        search_list, size_ref = [], None
        for k in ids:
            crop, size0, window = crop_frame(os.path.join(v['folder'], v['frames'][k]), cx, cy, x_size, S)
            if size_ref is None:
                size_ref = size0
            elif size0 != size_ref:
                return None
            search_list.append(crop)
        sx1, sy1, side = window

        # half of the window must show the image (not the zero padding)
        if (search_list[-1].reshape(-1, 3).max(1) == 0).mean() > 0.5:
            return None

        if mark is None:
            mark = 'none' if (augment and rng.random() < 0.2) else 'clean'
        if mark == 'none':
            prev_box = [0.0, 0.0, 0.0, 0.0]
        else:
            bx, by, bw, bh = mark_box
            prev_box = [(bx + bw / 2 - sx1) / side, (by + bh / 2 - sy1) / side, bw / side, bh / side]
            if augment:
                prev_box[0] += (rng.random() - 0.5) * 0.2 * prev_box[2]
                prev_box[1] += (rng.random() - 0.5) * 0.2 * prev_box[3]

        t1, t2 = self._pick_templates(v, t, rng)
        search = torch.from_numpy(np.stack(search_list)).permute(0, 3, 1, 2).float() / 255.0
        template = self._template(v, t1, rng, 0.03 if augment else 0.0)
        template2 = self._template(v, t2, rng, 0.10 if augment else 0.0)
        return self._finish(template, template2, search, prev_box, [0.0, 0.0, 0.0, 0.0], rng, augment,
                            present=0.0)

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
            # fixed samples under test conditions: first-frame template, recent
            # template 10 frames back, clean window
            v = self.videos[idx // self.val_samples_per_video]
            rng = random.Random(idx)
            if self.val_mark in ('absent', 'out', 'masked'):
                # videos in which this kind of sample is impossible (e.g. a target
                # too large for an 'out' window) are replaced by the next ones
                for k in range(len(self.videos)):
                    v = self.videos[(idx // self.val_samples_per_video + k) % len(self.videos)]
                    for _ in range(20):
                        if self.val_mark == 'masked':
                            ids = self._pick_frames(v, rng)
                            out = None if ids is None else self._make(v, ids, *self._pick_templates(v, ids[-1], rng),
                                                                      rng, augment=False, occlude='full')
                        else:
                            out = self._make_absent(v, rng, augment=False, kind=self.val_mark, mark='clean')
                        if out is not None:
                            return out
                raise RuntimeError(f"no usable '{self.val_mark}' validation sample")
            good = [i for i in range(1, len(v['frames'])) if v['valid'][i] and v['valid'][i - 1]]
            first = int(np.where(v['valid'])[0][0])
            for _ in range(50):
                t = rng.choice(good)
                ids = [max(0, t - k) for k in range(self.num_prev, 0, -1)] + [t]
                back = [i for i in range(max(first, t - 10), t) if v['valid'][i]]
                out = self._make(v, ids, first, back[0] if back else first, rng, augment=False,
                                 mark="wrong" if self.val_mark == "wrong" else None)
                if out is not None:
                    return out
            raise RuntimeError(f"no usable validation sample in {v['name']}")

        rng = random
        r = rng.random()
        if self.p_masked > 0 and self.p_absent + self.p_out <= r < self.p_absent + self.p_out + self.p_masked:
            for _ in range(10):
                v = self.videos[idx]
                ids = self._pick_frames(v, rng)
                if ids is not None:
                    out = self._make(v, ids, *self._pick_templates(v, ids[-1], rng), rng, augment=True,
                                     occlude='full')
                    if out is not None:
                        return out
                idx = rng.randrange(len(self.videos))
        if r < self.p_absent + self.p_out:
            kind = 'absent' if r < self.p_absent else 'out'
            for _ in range(10):
                vi = idx
                if kind == 'absent':
                    if not hasattr(self, '_with_absent'):
                        self._with_absent = [i for i, x in enumerate(self.videos) if self._absent_ids(x) is not None]
                    if not self._with_absent:
                        kind = 'out'          # no absence labels (TrackingNet)
                    else:
                        vi = rng.choice(self._with_absent)
                out = self._make_absent(self.videos[vi], rng, augment=True, kind=kind)
                if out is not None:
                    return out
                idx = rng.randrange(len(self.videos))

        while True:
            v = self.videos[idx]
            ids = self._pick_frames(v, rng)
            if ids is not None:
                t1, t2 = self._pick_templates(v, ids[-1], rng)
                out = self._make(v, ids, t1, t2, rng, augment=True,
                                 occlude='partial' if rng.random() < self.p_partial else None)
                if out is not None:
                    return out
            idx = rng.randrange(len(self.videos))
