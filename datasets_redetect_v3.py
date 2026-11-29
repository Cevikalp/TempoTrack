"""
RedetectDatasetV2 with a rectangular search canvas (width x height, e.g. 672 x 504)
for the DINOv2 re-detector (global_redetector_d.GlobalRedetectorD). Same samples
(target visible on the whole frame / local crop, or absent: same video occluded /
out of view, cut-out without the target, same class, any other video); only the
canvas geometry changes. Boxes are normalised by the canvas width and height.
"""
import numpy as np

from datasets_redetect_v2 import RedetectDatasetV2, KINDS, NEG_KINDS   # noqa: F401
from global_redetector_d import place_on_canvas_rect


class RedetectDatasetV3(RedetectDatasetV2):

    def __init__(self, *args, imgsz_search=(672, 504), **kw):
        SW, SH = imgsz_search
        super().__init__(*args, imgsz_search=SW, **kw)
        self.SW, self.SH = SW, SH          # imgsz_search stays = width (checked in _sample)

    def _canvas(self, img, scale, tx, ty):
        W, H = img.size
        img.draft('RGB', (int(W * scale) + 1, int(H * scale) + 1))
        ratio = img.size[0] / W
        return place_on_canvas_rect(img.convert('RGB'), scale / ratio, tx, ty, self.SW, self.SH)

    def _box_on_canvas(self, box, scale, tx, ty):
        SW, SH = self.SW, self.SH
        bx1 = np.clip(box[0] * scale + tx, 0, SW); by1 = np.clip(box[1] * scale + ty, 0, SH)
        bx2 = np.clip((box[0] + box[2]) * scale + tx, 0, SW); by2 = np.clip((box[1] + box[3]) * scale + ty, 0, SH)
        return np.array([(bx1 + bx2) / 2 / SW, (by1 + by2) / 2 / SH,
                         max(bx2 - bx1, 1) / SW, max(by2 - by1, 1) / SH], dtype=np.float32)

    def _whole(self, img, box, rng, zoom=(0.6, 1.6)):
        """whole frame with random zoom / shift; a given box is kept mostly inside"""
        SW, SH = self.SW, self.SH
        W, H = img.size
        base = min(SW / W, SH / H)
        scale, tx, ty = base, 0.0, 0.0
        for _ in range(10):
            sc = base * rng.uniform(*zoom)
            sw, sh = W * sc, H * sc
            x_ = rng.uniform(min(0, SW - sw), max(0, SW - sw))
            y_ = rng.uniform(min(0, SH - sh), max(0, SH - sh))
            if box is None:
                scale, tx, ty = sc, x_, y_
                break
            bx1, by1 = box[0] * sc + x_, box[1] * sc + y_
            bx2, by2 = bx1 + box[2] * sc, by1 + box[3] * sc
            iw, ih = min(bx2, SW) - max(bx1, 0), min(by2, SH) - max(by1, 0)
            if iw > 0 and ih > 0 and iw * ih >= 0.6 * (bx2 - bx1) * (by2 - by1) and min(iw, ih) >= 6:
                scale, tx, ty = sc, x_, y_
                break
        canvas = self._canvas(img, scale, tx, ty)
        return canvas, (None if box is None else self._box_on_canvas(box, scale, tx, ty))

    def _local(self, img, box, rng, factor=(3.0, 8.0), shift=0.25, keep=None):
        """crop of factor x object size (height; width by the canvas aspect) around box"""
        SW, SH = self.SW, self.SH
        x, y, w, h = box
        size = max(np.sqrt(max(w * h, 1.0)) * rng.uniform(*factor), 16.0)    # crop height in frame pixels
        size_w = size * SW / SH
        cx, cy = x + w / 2, y + h / 2
        for _ in range(10):
            ccx = cx + rng.uniform(-shift, shift) * size_w
            ccy = cy + rng.uniform(-shift, shift) * size
            scale = SH / size
            tx, ty = -(ccx - size_w / 2) * scale, -(ccy - size / 2) * scale
            if keep is None:
                break
            nb = self._box_on_canvas(keep, scale, tx, ty)
            if nb[2] * nb[3] * SW * SH >= 0.6 * keep[2] * keep[3] * scale * scale:
                break
        canvas = self._canvas(img, scale, tx, ty)
        return canvas, (None if keep is None else self._box_on_canvas(keep, scale, tx, ty))

    def _cutout(self, img, box, rng):
        """zoomed-in part of the frame without the target (None if impossible)"""
        SW, SH = self.SW, self.SH
        W, H = img.size
        base = min(SW / W, SH / H)
        x, y, w, h = box
        mx, my = 0.25 * w, 0.25 * h
        for _ in range(20):
            sc = base * rng.uniform(1.0, 3.0)
            sw, sh = W * sc, H * sc
            x_ = rng.uniform(min(0, SW - sw), max(0, SW - sw))
            y_ = rng.uniform(min(0, SH - sh), max(0, SH - sh))
            fx1, fy1 = -x_ / sc, -y_ / sc
            fx2, fy2 = fx1 + SW / sc, fy1 + SH / sc
            outside = (x + w + mx < fx1) or (x - mx > fx2) or (y + h + my < fy1) or (y - my > fy2)
            shown = (min(fx2, W) - max(fx1, 0)) * (min(fy2, H) - max(fy1, 0)) * sc * sc
            if outside and shown >= 0.5 * SW * SH:
                return self._canvas(img, sc, x_, y_)
        return None
