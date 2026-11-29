import numpy as np
import torch
from PIL import Image

from global_redetector import heat_at_box


# =========================================================
# DEFAULT STRATEGY (every value can be overridden through cfg)
# =========================================================
DEFAULT_CFG = dict(
    # 'main':   the main tracker leads, the oracle corrects it (restart / box fusion)
    # 'oracle': the oracle leads (global pass + zoomed local pass), the main
    #           tracker refines the box when it agrees
    mode='main',
    global_margin=0.1,      # 'oracle' mode: the global pass must beat the local pass
                            # by this score to jump somewhere else
    use_main=True,          # 'oracle' mode: False = oracle only (fast, no main tracker)
    vote=False,             # 'oracle' mode: when the local and global pass disagree,
                            # take the one the main tracker agrees with
    main_trust=1.01,        # 'oracle' mode: a main score above this is never overruled
                            # by the oracle (1.01 = the oracle can always overrule)

    # ---- main tracker
    score_low=0.3,          # main score below this: box not trusted (target lost)
    lost_mode='kalman',     # what to output while lost: 'kalman' | 'hold'
    size_lr=1.0,            # 1 = take the new box size, <1 = smooth the size
    lost_expand=1.0,        # while the target is lost (score < score_low) the search
                            # window grows by this factor per frame ...
    lost_expand_max=1.5,    # ... up to this factor
    mark_score=0.0,         # TrackerV6: the previous box is shown to the model only if
                            # the last score was at least this (else "position unknown")
    # fast / small targets (window = 4 object sizes, so a target that moves
    # more than 2 sizes in one frame leaves it)
    motion_center=0.0,      # window centred on previous box + this * last motion
                            # (0 = on the previous box, 1 = constant velocity)
    speed_expand=0.0,       # window grows with the recent speed: factor
                            # 1 + speed_expand * (speed in object sizes per frame - speed_free)
    speed_free=0.5,         # ... speeds below this do not change the window
    speed_expand_max=2.0,   # ... largest factor
    retry_score=0.0,        # main score below this: look again in a larger window
    retry_factor=2.0,       # ... this many times larger
    retry_margin=0.0,       # ... its result is taken if its score is higher by this
    # sudden jump (a ball that is hit): the target leaves the window within one
    # frame and the box stays on the empty background. Noticed when the score
    # falls AND the colours inside the box stop looking like the target. Then
    # much larger windows are searched, and each place found is checked with a
    # normal window and the first-frame template.
    jump_rel=0.0,           # score below this fraction of its recent level (median of
                            # the last 10 frames); 0 = off
    jump_abs=0.0,           # ... or below this value
    jump_color_drop=0.5,    # ... and colour similarity to the first-frame target below
                            # this fraction of its recent level
    jump_empty=0.0,         # ... and the box looks like what is around it (colour
                            # similarity of the box and a ring around it above this):
                            # it sits on empty background
    jump_scales=(2.0, 4.0, 8.0),   # window sizes tried, relative to the normal window
    jump_peaks=3,           # places looked at per window size (peaks of the score map)
    jump_score=0.5,         # the place found needs this model score ...
    jump_color_keep=0.7,    # ... and this fraction of the recent colour similarity
    search_factor=4.0,      # search window side = this x object size (training: 4)
    flip_tta=False,         # TrackerV6: also run the mirrored inputs and average the maps
    hann=0.0,               # Hann-window penalty on the score map of the main tracker
                            # (score-map models only): 0 = off, 1 = full window as in
                            # OSTrack; positions far from the window centre are penalised

    # ---- template update (main tracker)
    tmpl_update=False,
    tmpl_interval=10,       # frames between updates
    tmpl_score=0.6,         # main score needed to take a new template
    tmpl_guard=0.0,         # oracle score needed at the box (0 = do not ask the oracle)
    dual_template=False,    # also run the first-frame template, keep the better score
    tmpl_bank=0,            # TrackerV6: bank of the first-frame template + up to this many verified
                            # templates (taken as by tmpl_update); every frame runs the model once
                            # per bank entry as the recent template and keeps the highest score
                            # (0 = off). Oldest added template is dropped when the bank is full.

    # ---- oracle (whole-image re-detector)
    use_oracle=False,
    redet_interval=5,       # look every N frames while everything is fine
    cand_topk=1,            # oracle candidates considered (1 = only the best peak)
    cand_sigma=2.0,         # candidates near the current track are preferred: width of
                            # that preference in object sizes (used when cand_topk > 1)
    cand_floor=0.3,         # weight of a candidate far away from the track (0..1)
    fuse_alpha=0.0,         # oracle and main agree: box = (1-a)*main + a*oracle
    fuse_score=0.5,         # ... only if the oracle score is above this
    local_oracle=False,     # third opinion: oracle on a zoomed crop around the main box
    local_factor=5.0,       # crop size of that pass in object sizes
    local_weight=0.5,       # its weight in the combined box (main + oracle weights sum to 1)
    local_score=0.3,        # ... used only if its score is above this
    cand_score=0.3,         # oracle score a candidate needs
    support_ratio=0.0,      # candidate must beat the oracle score at the main box by this factor
    agree_iou=0.1,          # main box and oracle box agree above this IoU
    verify=True,            # let the main tracker check the oracle candidate
    verify_score=0.5,       # main score needed at the candidate
    verify_margin=0.0,      # ... and it must beat the current main score by this
    patience_lost=1,        # consecutive accepted candidates before restart (main lost)
    patience_conf=3,        # ... (main confident but somewhere else)
)


# =========================================================
# STRATEGIES CHOSEN ON GOT-10k (see eval_strategy.py)
# =========================================================
# For the IdentityAwareTrackerOriginal main model ('id'): its score does not
# predict failure and its boxes are less precise than the oracle's, so the
# oracle leads (global pass + zoomed local pass); the main tracker refines the
# box when it agrees and breaks ties between the two oracle passes.
BEST_CFG_ID = dict(
    mode='oracle',
    use_oracle=True,
    score_low=0.0,          # the main score does not predict failure: not used
    fuse_alpha=0.7,         # combined box = 0.3 * main + 0.7 * oracle
    local_weight=1.0,       # oracle box = mean of its local and global pass
    local_factor=5.0,
    global_margin=0.1,
    vote=True,
    cand_topk=5,
    cand_sigma=1.0,
    cand_floor=0.1,
    cand_score=0.5,         # oracle score needed to overrule the main tracker
    patience_conf=1,
)

# For the FullTracker main model ('full'): its boxes are the better ones and
# its score does predict failure, so it leads the box (0.7 main + 0.3 oracle)
# and the oracle may move it elsewhere only when the main score is below 0.7.
BEST_CFG_FULL = dict(BEST_CFG_ID, fuse_alpha=0.3, main_trust=0.7)


# For TrackerV6 ('full_v6'), main tracker alone. Chosen on 60 held-out GOT-10k
# validation videos with the epoch-2 weights (see tune_v6.sh); re-run the
# tuning when training has finished.
#   * recent-template update OFF: every update schedule tried was worse than
#     keeping the first-frame template in both slots (0.799 vs 0.774-0.788)
#   * no Hann window, no size smoothing, no low-score rule: each was neutral
#     or slightly worse
PLAIN_CFG_V6 = dict(mode='main', score_low=0.0, tmpl_update=False)

# TrackerV6 with the fast-motion options (window follows the last motion, second
# look in a 2x window when the score is below 0.5). Final weights, GOT-10k val:
#   every 3rd frame only (fast motion)  AO 0.853 -> 0.865
#   all frames                          AO 0.867 -> 0.868
#   63 annotated test sequences         AO 0.764 -> 0.765 (4 better, 4 worse)
# Not the default: no gain at normal speed.
MOTION_CFG_V6 = dict(PLAIN_CFG_V6, motion_center=0.5, retry_score=0.5)

# TrackerV6 with the re-search after a sudden jump (billiard ball that is hit).
# Follows the ball in GOT-10k test 124; with jump_empty=0.6 also in 125, but then
# other videos jump to a wrong object (val AO 0.867 -> 0.851). With 0.85: val and
# the 63 annotated test sequences unchanged, test 124 fixed, test 61 broken.
# Not the default: no net gain.
JUMP_CFG_V6 = dict(PLAIN_CFG_V6, jump_rel=0.9, jump_abs=0.4, jump_empty=0.85)

# TrackerV6 + oracle. NOT tuned: the FullTracker settings (oracle may overrule
# only when the main score is below 0.7), without template update.
BEST_CFG_V6 = dict(BEST_CFG_FULL, tmpl_update=False)

# main tracker alone, for the older models
PLAIN_CFG = {'id': dict(mode='main', score_low=0.0), 'full': dict(mode='main', score_low=0.0),
             'full_v5': dict(mode='main', score_low=0.0), 'full_v6': PLAIN_CFG_V6}

BEST_CFG = {'id': BEST_CFG_ID, 'full': BEST_CFG_FULL, 'full_v5': BEST_CFG_FULL, 'full_v6': BEST_CFG_V6}

# Without any main tracker: about 10x faster.
ORACLE_ONLY_CFG = dict(BEST_CFG_ID, use_main=False, vote=False)


def iou_xywh(a, b):
    ix = max(0., min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2]*a[3] + b[2]*b[3] - inter + 1e-9)


# =========================================================
# CROP FUNCTION (same as training)
# =========================================================
def crop_and_resize(img, cx, cy, crop_size, out_size):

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

    return crop_resized, x1, y1, crop_size


# =========================================================
# KALMAN FILTER (constant velocity centre, constant size)
# =========================================================
def color_hist(frame, bbox, bins=6):
    """Colour histogram of the inner part of a box (normalised to sum 1)."""
    x, y, w, h = bbox
    H, W = frame.shape[:2]
    x1, y1 = int(max(0, x + 0.15 * w)), int(max(0, y + 0.15 * h))
    x2, y2 = int(min(W, x + 0.85 * w)) + 1, int(min(H, y + 0.85 * h)) + 1
    px = frame[y1:y2, x1:x2].reshape(-1, 3).astype(np.int32) * bins // 256
    if len(px) == 0:
        return np.zeros(bins ** 3)
    hist = np.bincount(px[:, 0] * bins * bins + px[:, 1] * bins + px[:, 2], minlength=bins ** 3)
    return hist / hist.sum()


class KalmanBoxFilter:

    def __init__(self, bbox, std_pos=1/20, std_vel=1/160, vel_decay=0.9):
        x, y, w, h = bbox
        self.std_pos, self.std_vel, self.vel_decay = std_pos, std_vel, vel_decay

        self.x = np.array([x + w/2, y + h/2, w, h, 0., 0.], dtype=np.float64)
        self.F = np.eye(6)
        self.F[0, 4] = 1.
        self.F[1, 5] = 1.
        self.H = np.eye(4, 6)

        s = np.sqrt(w*h)
        self.P = np.diag([2*std_pos*s]*4 + [10*std_vel*s]*2) ** 2

    def _size(self):
        return np.sqrt(max(self.x[2]*self.x[3], 1.))

    def predict(self):
        s = self._size()
        Q = np.diag([self.std_pos*s]*4 + [self.std_vel*s]*2) ** 2
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q

    def update(self, bbox):
        x, y, w, h = bbox
        z = np.array([x + w/2, y + h/2, w, h], dtype=np.float64)
        R = np.diag([self.std_pos*self._size()]*4) ** 2
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P

    def coast(self):
        self.x[4:] *= self.vel_decay

    def bbox(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w/2, cy - h/2, w, h]


# =========================================================
# MAIN MODEL WRAPPER (same call for both tracker models)
# =========================================================
class MainModel:
    """
    kind: 'id'   -> IdentityAwareTrackerOriginal (detr_id_model)
          'full' -> FullTracker (sota_models_v4)
    """

    def __init__(self, model, kind, device, amp=True):
        self.model = model.to(device).eval()
        self.kind = kind
        self.device = device
        self.amp = amp and str(device).startswith('cuda')

    @torch.no_grad()
    def predict(self, templates, searches, hann=0.0, templates2=None, prev_boxes=None):
        """
        templates: (B,192,192,3) uint8, searches: (B,4,384,384,3) uint8
        hann: strength of the Hann-window penalty used to PICK the peak
        Returns boxes (B,4) cx,cy,w,h normalised by the search crop, scores (B,)
        (the score is the model's own value at the picked position)
        """
        if self.kind == 'full_v6':
            return self.predict_v6(templates, templates2, searches, prev_boxes, hann)

        z = torch.from_numpy(templates).to(self.device).permute(0, 3, 1, 2).float().div(255.).unsqueeze(1)
        x = torch.from_numpy(searches).to(self.device).permute(0, 1, 4, 2, 3).float().div(255.)

        with torch.autocast('cuda', enabled=self.amp):
            out = self.model(z, x)

        if self.kind == 'id':
            boxes = out['pred_boxes'][:, 0].float()
            scores = out['pred_scores'][:, 0, 0].float()
        else:
            score_map, bbox_map = out
            B, _, H, W = score_map.shape
            flat = score_map.float().view(B, -1)

            if hann > 0:
                # the search window is centred on the previous box, so a peak
                # far from the centre means a large jump: penalise it
                wy = torch.hann_window(H + 2, periodic=False, device=flat.device)[1:-1]
                wx = torch.hann_window(W + 2, periodic=False, device=flat.device)[1:-1]
                window = (wy[:, None] * wx[None, :]).view(1, -1)
                idx = (flat * ((1 - hann) + hann * window)).argmax(dim=1)
                scores = flat.gather(1, idx[:, None]).squeeze(1)
            else:
                scores, idx = flat.max(dim=1)
            ys = torch.div(idx, W, rounding_mode='trunc')
            xs = idx % W
            boxes = bbox_map.float()[torch.arange(B, device=idx.device), :, ys, xs].clamp(0, 1)

        return boxes.cpu().numpy(), scores.cpu().numpy()


    @torch.no_grad()
    def predict_v6(self, templates, templates2, searches, prev_boxes, hann, topk=1):
        """
        TrackerV6 (sota_models_v6): first-frame template, recent template, the
        last 1+num_prev frames of the search stack and the previous box
        (normalised cx,cy,w,h in the window).
        """
        to_t = lambda a: torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).float().div(255.)
        T = 1 + self.model.num_prev

        z1 = to_t(templates)
        z2 = to_t(templates2 if templates2 is not None else templates)
        x = torch.from_numpy(searches[:, -T:]).to(self.device).permute(0, 1, 4, 2, 3).float().div(255.)
        pb = torch.as_tensor(np.asarray(prev_boxes), dtype=torch.float32, device=self.device)

        with torch.autocast('cuda', enabled=self.amp):
            if getattr(self, 'flip_tta', False):
                # mirrored copy in the same batch; its maps are flipped back and averaged
                B = z1.shape[0]
                pbf = pb.clone()
                pbf[:, 0] = torch.where(pb[:, 2] > 0, 1.0 - pb[:, 0], pb[:, 0])
                o = self.model(torch.cat([z1, z1.flip(-1)]), torch.cat([z2, z2.flip(-1)]),
                               torch.cat([x, x.flip(-1)]), torch.cat([pb, pbf]))
                off_f = o['offset_map'][B:].float().flip(-1)
                off_f = torch.stack([1.0 - off_f[:, 0], off_f[:, 1]], dim=1)
                out = {'score_logits': (o['score_logits'][:B].float() + o['score_logits'][B:].float().flip(-1)) / 2,
                       'size_map': (o['size_map'][:B].float() + o['size_map'][B:].float().flip(-1)) / 2,
                       'offset_map': (o['offset_map'][:B].float() + off_f) / 2}
            else:
                out = self.model(z1, z2, x, pb)

        if topk > 1:
            # the topk separate peaks of the score map of the first sample
            sm = out['score_logits'].float().sigmoid()[:1]
            peak = (sm == torch.nn.functional.max_pool2d(sm, 3, 1, 1)).float() * sm
            Hm, Wm = sm.shape[-2:]
            scores, idx = peak.view(-1).topk(topk)
            ys, xs = torch.div(idx, Wm, rounding_mode='trunc'), idx % Wm
            off = out['offset_map'].float()[0, :, ys, xs]
            size = out['size_map'].float()[0, :, ys, xs]
            boxes = torch.stack([(xs + off[0]) / Wm, (ys + off[1]) / Hm, size[0], size[1]], dim=1)
            return boxes.cpu().numpy(), scores.cpu().numpy()

        boxes, scores = self.model.decode(out, hann=hann)
        return boxes.cpu().numpy(), scores.cpu().numpy()


# =========================================================
# TRACKER: MAIN MODEL + ORACLE + TEMPLATE UPDATE
# =========================================================
class SmartTracker:
    """
    main:   MainModel
    oracle: function (frame, frame_idx) -> output of
            GlobalRedetector.detect_candidates, or None when there is no oracle
    cfg:    dict overriding DEFAULT_CFG
    """

    def __init__(self, main, oracle=None, cfg=None, min_size=4, oracle_local=None):
        self.main = main
        self.oracle = oracle
        # function (frame, bbox, factor) -> (bbox, score): oracle on a zoomed crop
        self.oracle_local = oracle_local
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            unknown = set(cfg) - set(DEFAULT_CFG)
            assert not unknown, f"unknown cfg keys {unknown}"
            self.cfg.update(cfg)
        if main is not None:
            main.flip_tta = self.cfg['flip_tta']
        # input sizes of the main model (192 / 384 px; DINOv2 models 196 / 378 px)
        model = getattr(main, 'model', None)
        self.template_px = getattr(model, 'template_size', 192)
        self.search_px = getattr(model, 'search_size', 384)
        self.min_size = min_size

    def clamp_bbox(self, bbox, W, H):
        x, y, w, h = bbox
        w = float(np.clip(w, self.min_size, W))
        h = float(np.clip(h, self.min_size, H))
        cx = float(np.clip(x + bbox[2]/2, 0, W - 1))
        cy = float(np.clip(y + bbox[3]/2, 0, H - 1))
        return [cx - w/2, cy - h/2, w, h]

    def make_template(self, frame, bbox):
        x, y, w, h = bbox
        return crop_and_resize(frame, x + w/2, y + h/2, np.sqrt(w*h) * 2, self.template_px)[0]

    # -------------------------------------------------
    # INIT WITH FIRST FRAME
    # -------------------------------------------------
    def init(self, frame, bbox):
        bbox = [float(v) for v in bbox]
        self.first_template = self.make_template(frame, bbox)
        self.first_hist = color_hist(frame, bbox)
        self.template = self.first_template
        self.bank = []                  # verified templates (tmpl_bank)
        self.frame_buffer = [frame] * 3
        self.prev_bbox = bbox
        self.kf = KalmanBoxFilter(bbox)

        self.t = 0
        self.last_score = 1.0
        self.velocity = np.zeros(2)     # last motion of the box centre (pixels per frame)
        self.speeds = []                # last speeds in object sizes per frame
        self.score_hist = []            # scores of the last frames (their usual level)
        self.color_hist_sims = []       # colour similarity to the first frame, last frames
        self.lost_count = 0
        self.pending = 0
        self.cand = None
        self.last_tmpl_t = 0
        self.num_restarts = 0
        self.num_tmpl_updates = 0
        self.info = {}

    # -------------------------------------------------
    # CHOOSE ONE OF THE ORACLE'S CANDIDATES
    # -------------------------------------------------
    def pick_candidate(self, det, ref_box):
        c = self.cfg
        K = min(c['cand_topk'], len(det['scores']))
        if K <= 1:
            return 0

        rx, ry = ref_box[0] + ref_box[2]/2, ref_box[1] + ref_box[3]/2
        size = np.sqrt(ref_box[2] * ref_box[3])

        best, best_val = 0, -1.
        for k in range(K):
            b = det['boxes'][k]
            d = np.hypot(b[0] + b[2]/2 - rx, b[1] + b[3]/2 - ry) / (c['cand_sigma'] * size + 1e-6)
            val = det['scores'][k] * (c['cand_floor'] + (1 - c['cand_floor']) * np.exp(-0.5 * d * d))
            if val > best_val:
                best, best_val = k, val
        return best

    # -------------------------------------------------
    # RUN THE MAIN MODEL ON WINDOWS CENTRED AT GIVEN BOXES
    # -------------------------------------------------
    def run_main(self, requests, scale=1.0, follow_motion=False, mark=True, topk=1):
        """
        requests: list of (bbox, template) -> list of (bbox in frame, score)
        scale: the search window is made this many times larger
        follow_motion: use the motion settings (tracking step; not for checking
                       a candidate somewhere else)
        """
        c = self.cfg
        templates, searches, geo, prev_boxes = [], [], [], []
        is_v6 = self.main.kind == 'full_v6'

        # TrackerV6 only looks at the previous frame(s) and the current one
        frames = self.frame_buffer[-(1 + self.main.model.num_prev):] if is_v6 else self.frame_buffer

        # search wider while the target is lost
        expand = min(c['lost_expand'] ** self.lost_count, c['lost_expand_max']) * scale
        shift = np.zeros(2)
        if follow_motion:
            # fast target: larger window, moved to where the target is heading
            if c['speed_expand'] > 0 and self.speeds:
                expand *= float(np.clip(1 + c['speed_expand'] * (max(self.speeds) - c['speed_free']),
                                        1.0, c['speed_expand_max']))
            shift = c['motion_center'] * self.velocity

        for bbox, template in requests:
            x, y, w, h = bbox
            x_size = np.sqrt(w*h) * c['search_factor'] * expand
            # the window may not move further than the previous box stays well inside it
            dx, dy = np.clip(shift, -0.3 * x_size, 0.3 * x_size)
            cx, cy = x + w/2 + dx, y + h/2 + dy

            # the window is centred on the previous box: where the target was,
            # in window coordinates (TrackerV6 only). Not shown after an
            # unreliable frame, so the model falls back on the templates.
            if mark and self.last_score >= c['mark_score']:
                prev_boxes.append([0.5 - dx / x_size, 0.5 - dy / x_size, w / x_size, h / x_size])
            else:
                prev_boxes.append([0.0, 0.0, 0.0, 0.0])

            # one shared window for all frames (same as training)
            crops = []
            for f in frames:
                crop, sx1, sy1, crop_size = crop_and_resize(f, cx, cy, x_size, self.search_px)
                crops.append(crop)

            templates.append(template)
            searches.append(np.stack(crops))
            geo.append((sx1, sy1, crop_size))

        if is_v6 and topk > 1:
            # one request: the topk peaks of its score map
            boxes, scores = self.main.predict_v6(templates[0][None], templates[0][None], np.stack(searches),
                                                 prev_boxes, 0.0, topk=topk)
            geo = geo * len(boxes)
        elif is_v6:
            # first-frame template + the recent (updated) template
            boxes, scores = self.main.predict(np.stack([self.first_template] * len(requests)),
                                              np.stack(searches), hann=self.cfg['hann'],
                                              templates2=np.stack(templates), prev_boxes=prev_boxes)
        else:
            boxes, scores = self.main.predict(np.stack(templates), np.stack(searches),
                                              hann=self.cfg['hann'])

        H, W = self.frame_buffer[-1].shape[:2]
        out = []
        for (cx, cy, w, h), s, (sx1, sy1, crop_size) in zip(boxes, scores, geo):
            cx, cy = cx * crop_size + sx1, cy * crop_size + sy1
            w, h = w * crop_size, h * crop_size
            out.append((self.clamp_bbox([cx - w/2, cy - h/2, w, h], W, H), float(s)))
        return out

    def search_wider(self, min_sim):
        """
        Coarse to fine: the first-frame template is searched in windows several
        times larger than normal (the previous box is not shown to the model);
        every place found is then looked at again with a normal window, with
        the size the target had. Returns (bbox, score) of the best place that
        has the target's colours (similarity at least min_sim), or None.
        """
        c = self.cfg
        H, W = self.frame_buffer[-1].shape[:2]
        w0, h0 = self.prev_bbox[2], self.prev_bbox[3]
        side = np.sqrt(w0 * h0) * c['search_factor']
        cands = []
        for scale in c['jump_scales']:
            if scale > 2.0 and side * scale > 2.0 * max(W, H):
                break                                    # window already covers the frame
            for box_c, _ in self.run_main([(self.prev_bbox, self.first_template)], scale=scale,
                                          mark=False, topk=c['jump_peaks']):
                cx, cy = box_c[0] + box_c[2]/2, box_c[1] + box_c[3]/2
                cand = self.clamp_bbox([cx - w0/2, cy - h0/2, w0, h0], W, H)
                # the same place found twice is checked once
                if all(abs(cx - k[0] - w0/2) > w0/2 or abs(cy - k[1] - h0/2) > h0/2 for k in cands):
                    cands.append(cand)
        if not cands:
            return None
        results = self.run_main([(k, self.first_template) for k in cands], mark=False)
        good = [(r, self.color_sim(r[0])) for r in results if r[1] >= c['jump_score']]
        good = [(r, sim) for r, sim in good if sim >= min_sim]
        if not good:
            return None
        return max(good, key=lambda g: g[0][1] * g[1])[0]

    def background_sim(self, bbox):
        """how much the colours in the box look like the ring around it (0..1)"""
        frame = self.frame_buffer[-1]
        x, y, w, h = bbox
        H, W = frame.shape[:2]
        inner = color_hist(frame, bbox)
        n_in = max(1.0, (0.7 * w + 1) * (0.7 * h + 1))
        x1, y1 = int(max(0, x - 0.55 * w)), int(max(0, y - 0.55 * h))
        x2, y2 = int(min(W, x + 1.55 * w)) + 1, int(min(H, y + 1.55 * h)) + 1
        px = frame[y1:y2, x1:x2].reshape(-1, 3).astype(np.int32) * 6 // 256
        big = np.bincount(px[:, 0] * 36 + px[:, 1] * 6 + px[:, 2], minlength=216).astype(np.float64)
        ring = np.clip(big - inner * n_in, 0, None)       # pixels around the box only
        if ring.sum() <= 0:
            return 0.0
        return float(np.minimum(inner, ring / ring.sum()).sum())

    def color_sim(self, bbox):
        """how much the colours in the box look like the first-frame target (0..1)"""
        return float(np.minimum(color_hist(self.frame_buffer[-1], bbox), self.first_hist).sum())

    @staticmethod
    def average_boxes(parts):
        """parts: list of (bbox, weight) -> weighted mean of centre and size"""
        wsum = sum(p[1] for p in parts)
        cx = sum((b[0] + b[2]/2) * w_ for b, w_ in parts) / wsum
        cy = sum((b[1] + b[3]/2) * w_ for b, w_ in parts) / wsum
        w = sum(b[2] * w_ for b, w_ in parts) / wsum
        h = sum(b[3] * w_ for b, w_ in parts) / wsum
        return [cx - w/2, cy - h/2, w, h]

    # -------------------------------------------------
    # TRACK NEXT FRAME, ORACLE LEADS
    # -------------------------------------------------
    def track_oracle_mode(self, frame):
        c = self.cfg
        H, W = frame.shape[:2]

        # ---- 1. three opinions
        if c['use_main']:
            if c['tmpl_bank'] > 0:
                box_m, s_m = max(self.run_main([(self.prev_bbox, z) for z in [self.first_template] + self.bank]),
                                 key=lambda r: r[1])
            else:
                box_m, s_m = self.run_main([(self.prev_bbox, self.template)])[0]
        else:
            box_m, s_m = self.prev_bbox, np.nan

        det = self.oracle(frame, self.t)
        k = self.pick_candidate(det, self.prev_bbox)
        g_box, g_s = [float(v) for v in det['boxes'][k]], float(det['scores'][k])

        l_box, l_s = self.oracle_local(frame, self.prev_bbox, c['local_factor'])

        info = {'s_main': s_m, 'main_ok': True, 'o_top': g_s, 'o_support': np.nan,
                's_verify': np.nan, 'o_local': l_s, 'restart': False, 'tmpl': False,
                'b_main': list(box_m), 'b_glob': g_box, 'b_loc': list(l_box)}

        # ---- 2. the oracle's own answer: local and global pass
        if iou_xywh(l_box, g_box) >= 0.3:
            o_box = self.average_boxes([(l_box, c['local_weight']), (g_box, 1.0)])
            o_s = max(l_s, g_s)
        elif c['use_main'] and c['vote'] and iou_xywh(box_m, l_box) >= 0.3:
            o_box, o_s = l_box, l_s          # main tracker sides with the local pass
        elif c['use_main'] and c['vote'] and iou_xywh(box_m, g_box) >= 0.3:
            o_box, o_s = g_box, g_s          # main tracker sides with the global pass
        elif g_s > l_s + c['global_margin']:
            o_box, o_s = g_box, g_s          # target is somewhere else in the image
        else:
            o_box, o_s = l_box, l_s

        # ---- 3. combine with the main tracker
        if not c['use_main']:
            box = o_box
        elif iou_xywh(box_m, o_box) >= c['agree_iou']:
            a = c['fuse_alpha']
            box = self.average_boxes([(box_m, 1 - a), (o_box, a)])
            self.pending = 0
        elif o_s >= c['cand_score'] and s_m < c['main_trust']:
            self.pending += 1
            if self.pending >= c['patience_conf']:
                box = o_box
                self.pending = 0
                self.num_restarts += 1
                info['restart'] = True
            else:
                box = box_m
        elif c['use_main'] and s_m < c['score_low']:
            box = self.prev_bbox             # nobody is sure: target lost, keep the box
            self.pending = 0
        else:
            box = box_m                      # oracle unsure: follow the main tracker
            self.pending = 0

        if c['use_main']:
            self.last_score = s_m
            self.lost_count = self.lost_count + 1 if (s_m < c['score_low'] and not info['restart']) else 0

        self.prev_bbox = self.clamp_bbox(box, W, H)

        # recent template: refreshed from confident frames on which the main
        # tracker and the oracle agree; dropped after a restart
        if c['tmpl_update'] and c['use_main']:
            if info['restart']:
                self.template = self.first_template
                self.bank = []
                self.last_tmpl_t = self.t
            elif s_m >= c['tmpl_score'] and self.t - self.last_tmpl_t >= c['tmpl_interval'] \
                    and iou_xywh(box_m, o_box) >= 0.5:
                self.template = self.make_template(frame, self.prev_bbox)
                if c['tmpl_bank'] > 0:
                    self.bank = (self.bank + [self.template])[-c['tmpl_bank']:]
                self.last_tmpl_t = self.t
                self.num_tmpl_updates += 1
                info['tmpl'] = True

        self.info = info
        return self.prev_bbox

    # -------------------------------------------------
    # TRACK NEXT FRAME
    # -------------------------------------------------
    def track(self, frame):
        c = self.cfg
        H, W = frame.shape[:2]
        self.t += 1

        self.frame_buffer.append(frame)
        self.frame_buffer = self.frame_buffer[-4:]

        if c['mode'] == 'oracle':
            return self.track_oracle_mode(frame)

        # ---- 1. main tracker around the previous box
        requests = [(self.prev_bbox, self.template)]
        if c['tmpl_bank'] > 0:
            requests = [(self.prev_bbox, z) for z in [self.first_template] + self.bank]
        elif c['dual_template'] and self.template is not self.first_template:
            requests.append((self.prev_bbox, self.first_template))
        results = self.run_main(requests, follow_motion=True)
        box_m, s_m = max(results, key=lambda r: r[1])

        # unsure: the target may have left the window, look again in a larger one
        if s_m < c['retry_score']:
            box_r, s_r = max(self.run_main(requests, scale=c['retry_factor'], follow_motion=True),
                             key=lambda r: r[1])
            if s_r > s_m + c['retry_margin']:
                box_m, s_m = box_r, s_r

        # the score fell suddenly and the box no longer shows the target's
        # colours: the target has jumped out of the window
        jumped = False
        if c['jump_rel'] > 0 or c['jump_abs'] > 0:
            level = float(np.median(self.score_hist)) if len(self.score_hist) >= 3 else 1.0
            sim = self.color_sim(box_m)
            sim_level = float(np.median(self.color_hist_sims)) if len(self.color_hist_sims) >= 3 else 1.0
            if (s_m < c['jump_abs'] or s_m < c['jump_rel'] * level) and sim < c['jump_color_drop'] * sim_level \
                    and self.background_sim(box_m) >= c['jump_empty']:
                found = self.search_wider(c['jump_color_keep'] * sim_level)
                if found is not None:
                    box_m, s_m = found
                    jumped = True
            if not jumped:
                self.score_hist = (self.score_hist + [s_m])[-10:]
                self.color_hist_sims = (self.color_hist_sims + [sim])[-10:]

        main_ok = s_m >= c['score_low']
        self.last_score = s_m

        if main_ok and c['size_lr'] < 1.0 and not jumped:
            lr = c['size_lr']
            cx, cy = box_m[0] + box_m[2]/2, box_m[1] + box_m[3]/2
            w = self.prev_bbox[2] * (1 - lr) + box_m[2] * lr
            h = self.prev_bbox[3] * (1 - lr) + box_m[3] * lr
            box_m = [cx - w/2, cy - h/2, w, h]

        self.kf.predict()
        info = {'s_main': s_m, 'main_ok': main_ok, 'o_top': np.nan, 'o_support': np.nan,
                's_verify': np.nan, 'o_local': np.nan, 'restart': False, 'tmpl': False,
                'b_main': list(box_m), 'b_glob': [np.nan] * 4, 'b_loc': [np.nan] * 4}

        # ---- 2. oracle: is the target somewhere else?
        det = None
        if c['use_oracle'] and self.oracle is not None and \
                (not main_ok or self.pending > 0 or self.t % c['redet_interval'] == 0):
            det = self.oracle(frame, self.t)

        restart_box = None
        if det is not None:
            ref_box = box_m if main_ok else self.prev_bbox
            support = heat_at_box(det, ref_box)

            # pick the oracle candidate: score, with a preference for the
            # neighbourhood of the current track
            k = self.pick_candidate(det, ref_box)
            top_box, top_score = [float(v) for v in det['boxes'][k]], float(det['scores'][k])
            info['o_top'], info['o_support'] = top_score, support
            info['b_glob'] = top_box

            # both models see the target in the same place: combine the boxes
            if main_ok and c['fuse_alpha'] > 0 and top_score >= c['fuse_score'] \
                    and iou_xywh(top_box, box_m) >= c['agree_iou']:
                a = c['fuse_alpha']
                parts = [(box_m, 1 - a), (top_box, a)]

                # third opinion from the zoomed-in oracle pass
                if c['local_oracle'] and self.oracle_local is not None:
                    loc_box, loc_score = self.oracle_local(frame, box_m, c['local_factor'])
                    info['o_local'] = loc_score
                    info['b_loc'] = loc_box
                    if loc_score >= c['local_score'] and iou_xywh(loc_box, box_m) >= 0.3:
                        parts.append((loc_box, c['local_weight']))

                wsum = sum(p[1] for p in parts)
                cx = sum((b[0] + b[2]/2) * w_ for b, w_ in parts) / wsum
                cy = sum((b[1] + b[3]/2) * w_ for b, w_ in parts) / wsum
                w = sum(b[2] * w_ for b, w_ in parts) / wsum
                h = sum(b[3] * w_ for b, w_ in parts) / wsum
                box_m = self.clamp_bbox([cx - w/2, cy - h/2, w, h], W, H)
                ref_box = box_m

            challenge = top_score >= c['cand_score'] \
                and iou_xywh(top_box, ref_box) < c['agree_iou'] \
                and top_score >= support * c['support_ratio']

            accepted = False
            if challenge:
                new_box = self.clamp_bbox(top_box, W, H)
                if c['verify']:
                    # the main tracker looks at the candidate with the FIRST template
                    new_box, s_v = self.run_main([(new_box, self.first_template)])[0]
                    info['s_verify'] = s_v
                    accepted = s_v >= c['verify_score'] and \
                        (not main_ok or s_v >= s_m + c['verify_margin'])
                else:
                    accepted = True

            if accepted:
                # candidate must stay in the same place over consecutive frames
                if self.cand is not None and iou_xywh(new_box, self.cand) < 0.3:
                    self.pending = 0
                self.cand = new_box
                self.pending += 1
                patience = c['patience_conf'] if main_ok else c['patience_lost']
                if self.pending >= patience:
                    restart_box = new_box
            else:
                self.pending = 0
                self.cand = None

        # ---- 3. decide
        if restart_box is not None:
            self.prev_bbox = restart_box
            self.kf = KalmanBoxFilter(restart_box)
            self.lost_count = 0
            self.pending = 0
            self.cand = None
            self.template = self.first_template   # recent template may be wrong
            self.bank = []
            self.last_tmpl_t = self.t
            self.num_restarts += 1
            info['restart'] = True

        elif main_ok:
            size = np.sqrt(self.prev_bbox[2] * self.prev_bbox[3]) + 1e-6
            self.velocity = np.array([box_m[0] + box_m[2]/2 - self.prev_bbox[0] - self.prev_bbox[2]/2,
                                      box_m[1] + box_m[3]/2 - self.prev_bbox[1] - self.prev_bbox[3]/2])
            self.speeds = (self.speeds + [float(np.linalg.norm(self.velocity)) / size])[-3:]
            self.prev_bbox = box_m
            self.kf.update(box_m)
            self.lost_count = 0

            # ---- 4. template update from a confident frame
            if c['tmpl_update'] and s_m >= c['tmpl_score'] and self.pending == 0 \
                    and self.t - self.last_tmpl_t >= c['tmpl_interval']:
                ok = True
                if c['tmpl_guard'] > 0 and self.oracle is not None:
                    if det is None:
                        det = self.oracle(frame, self.t)
                    ok = heat_at_box(det, box_m) >= c['tmpl_guard']
                if ok:
                    self.template = self.make_template(frame, box_m)
                    if c['tmpl_bank'] > 0:
                        self.bank = (self.bank + [self.template])[-c['tmpl_bank']:]
                    self.last_tmpl_t = self.t
                    self.num_tmpl_updates += 1
                    info['tmpl'] = True

        else:
            self.lost_count += 1
            self.kf.coast()
            if c['lost_mode'] == 'kalman':
                self.prev_bbox = self.clamp_bbox(self.kf.bbox(), W, H)

        self.info = info
        return self.prev_bbox
