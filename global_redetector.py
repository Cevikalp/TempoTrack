import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image


# =========================================================
# GEOMETRY HELPERS (shared by training and inference)
# =========================================================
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

    return np.array(Image.fromarray(crop).resize((out_size, out_size), Image.BILINEAR))


def make_template(frame, bbox, out_size=112, context=2.0):
    """
    frame: numpy (H,W,3) uint8
    bbox: (x, y, w, h)
    Same template geometry as the main tracker: sqrt(w*h) * 2 around the box centre.
    """
    x, y, w, h = bbox
    z_size = np.sqrt(max(w * h, 1.0)) * context
    return crop_and_resize(frame, x + w / 2, y + h / 2, z_size, out_size)


def place_on_canvas(img, scale, tx, ty, size):
    """
    Resize a PIL image by `scale` and put its top-left corner at (tx, ty) on a
    zero size x size canvas (parts outside the canvas are cut).
    Frame coords -> canvas coords:  u = x * scale + tx
    """
    W, H = img.size
    sw, sh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    img = img.resize((sw, sh), Image.BILINEAR)

    canvas = Image.new('RGB', (size, size))
    canvas.paste(img, (int(round(tx)), int(round(ty))))
    return np.array(canvas)


def letterbox(frame, size):
    """Whole frame -> size x size canvas, aspect kept, top-left aligned."""
    H, W = frame.shape[:2]
    scale = size / max(H, W)
    canvas = place_on_canvas(Image.fromarray(frame), scale, 0, 0, size)
    return canvas, scale


# =========================================================
# MODEL
# =========================================================
class GlobalRedetector(nn.Module):
    """
    Cheap whole-image target finder used to verify / restart the main tracker.

    One-stream ViT-S/16: template tokens and whole-image tokens go through the
    backbone together, then a centre head on the image tokens predicts
        score map  -> where the target is (peak value = presence score)
        size map   -> (w, h) normalised by the canvas
        offset map -> sub-cell centre offset
    The score is trained to be low when the target is not in the image.
    """

    def __init__(
        self,
        vit_name='vit_small_patch16_224.dino',
        search_size=448,
        template_size=112,
        head_dim=128,
        pretrained=True
    ):
        super().__init__()

        self.search_size = search_size
        self.template_size = template_size

        self.backbone = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
        self.backbone.patch_embed.strict_img_size = False

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]

        self.feat_sz = search_size // self.patch_size       # 28
        self.z_feat_sz = template_size // self.patch_size   # 7
        self.map_sz = self.feat_sz * 2                      # 56 (stride 8)

        # separate position embeddings, initialised from the pretrained grid
        self.pos_embed_x = nn.Parameter(self._resize_pos_embed(self.feat_sz))
        self.pos_embed_z = nn.Parameter(self._resize_pos_embed(self.z_feat_sz))

        self.template_type_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.search_type_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # =====================================================
        # CENTRE HEAD (stride 16 -> stride 8)
        # =====================================================
        def conv(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True)
            )

        self.stem = conv(self.embed_dim, 256)
        self.up = conv(256, head_dim)

        def branch(cout):
            return nn.Sequential(conv(head_dim, head_dim), nn.Conv2d(head_dim, cout, 1))

        self.score_head = branch(1)
        self.size_head = branch(2)
        self.offset_head = branch(2)

        # start with low scores everywhere (focal loss prior)
        nn.init.constant_(self.score_head[-1].bias, -2.19)

    def _resize_pos_embed(self, grid):
        pos = self.backbone.pos_embed[:, 1:]  # drop cls
        dim = pos.shape[-1]
        orig = int(math.sqrt(pos.shape[1]))
        pos = pos.reshape(1, orig, orig, dim).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid, grid), mode='bicubic', align_corners=False)
        return pos.permute(0, 2, 3, 1).reshape(1, grid * grid, dim).detach().clone()

    # =========================================================
    # FORWARD
    # =========================================================
    def forward(self, template, search):
        """
        template: (B,3,112,112) in [0,1]
        search:   (B,3,448,448) in [0,1]  (whole frame, letterboxed)
        """
        B = search.shape[0]

        z = self.backbone.patch_embed((template - self.mean) / self.std)
        x = self.backbone.patch_embed((search - self.mean) / self.std)

        z = z + self.pos_embed_z + self.template_type_embed
        x = x + self.pos_embed_x + self.search_type_embed

        tokens = torch.cat([z, x], dim=1)
        tokens = self.backbone.pos_drop(tokens)

        for blk in self.backbone.blocks:
            tokens = blk(tokens)

        tokens = self.backbone.norm(tokens)

        x = tokens[:, z.shape[1]:]
        feat = x.transpose(1, 2).reshape(B, self.embed_dim, self.feat_sz, self.feat_sz)

        feat = self.stem(feat)
        feat = F.interpolate(feat, scale_factor=2, mode='bilinear', align_corners=False)
        feat = self.up(feat)

        return {
            'score_logits': self.score_head(feat),         # (B,1,56,56)
            'size_map': self.size_head(feat).sigmoid(),     # (B,2,56,56) w,h / canvas
            'offset_map': self.offset_head(feat).sigmoid()  # (B,2,56,56) in cell units
        }

    # =========================================================
    # DECODE BEST BOX
    # =========================================================
    @staticmethod
    def decode(out):
        """
        Returns
            boxes:  (B,4) cx,cy,w,h normalised by the canvas
            scores: (B,)  peak of the score map
        """
        score_map = out['score_logits'].float().sigmoid()
        B, _, Hm, Wm = score_map.shape

        scores, idx = score_map.view(B, -1).max(dim=1)
        ys = torch.div(idx, Wm, rounding_mode='trunc')
        xs = idx % Wm

        b = torch.arange(B, device=idx.device)
        off = out['offset_map'].float()[b, :, ys, xs]
        size = out['size_map'].float()[b, :, ys, xs]

        cx = (xs + off[:, 0]) / Wm
        cy = (ys + off[:, 1]) / Hm

        return torch.stack([cx, cy, size[:, 0], size[:, 1]], dim=1), scores

    # =========================================================
    # INFERENCE ON ONE FRAME
    # =========================================================
    @torch.no_grad()
    def detect(self, frame, template):
        """
        frame:    numpy (H,W,3) uint8, the WHOLE image
        template: numpy (112,112,3) uint8 from make_template()
        Returns (bbox [x,y,w,h] in frame pixels, score)
        """
        device = self.pos_embed_x.device

        canvas, scale = letterbox(frame, self.search_size)

        x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)

        with torch.autocast('cuda', enabled=(device.type == 'cuda')):
            out = self.forward(z, x)

        box, score = self.decode(out)
        cx, cy, w, h = (box[0] * self.search_size / scale).tolist()

        return [cx - w / 2, cy - h / 2, w, h], score.item()


    # =========================================================
    # INFERENCE ON ONE FRAME: SEVERAL CANDIDATES + SCORE MAP
    # =========================================================
    @torch.no_grad()
    def detect_candidates(self, frame, template, topk=5):
        """
        Like detect(), but returns the top-k local peaks of the score map
        (3x3 non-maximum suppression) and the score map itself.

        Returns dict
            boxes:  (K,4) [x,y,w,h] in frame pixels, best first
            scores: (K,)
            heat:   (S,S) score map over the letterboxed frame
            scale:  frame pixels -> canvas pixels
        """
        device = self.pos_embed_x.device

        canvas, scale = letterbox(frame, self.search_size)

        x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)

        with torch.autocast('cuda', enabled=(device.type == 'cuda')):
            out = self.forward(z, x)

        heat = out['score_logits'].float().sigmoid()                 # (1,1,S,S)
        S = heat.shape[-1]

        peaks = heat * (heat == F.max_pool2d(heat, 3, stride=1, padding=1))
        scores, idx = peaks.view(-1).topk(topk)
        ys = torch.div(idx, S, rounding_mode='trunc')
        xs = idx % S

        off = out['offset_map'].float()[0, :, ys, xs]                # (2,K)
        size = out['size_map'].float()[0, :, ys, xs]

        cx = (xs + off[0]) / S * self.search_size / scale
        cy = (ys + off[1]) / S * self.search_size / scale
        w = size[0] * self.search_size / scale
        h = size[1] * self.search_size / scale

        boxes = torch.stack([cx - w / 2, cy - h / 2, w, h], dim=1)

        return {
            'boxes': boxes.cpu().numpy(),
            'scores': scores.cpu().numpy(),
            'heat': heat[0, 0].cpu().numpy(),
            'scale': scale
        }


# =========================================================
# LOCAL PASS: the same model on a zoomed crop around a box
# =========================================================
@torch.no_grad()
def detect_local(model, frame, template, bbox, factor=5.0):
    """
    Runs the re-detector on a square crop (factor x object size) centred on
    bbox instead of the whole frame: much higher resolution for small targets.
    Returns (bbox [x,y,w,h] in frame pixels, score)
    """
    if hasattr(model, 'detect_local'):      # DINOv2 re-detector: rectangular canvas
        return model.detect_local(frame, template, bbox, factor)
    device = model.pos_embed_x.device
    x, y, w, h = bbox
    size = max(np.sqrt(max(w * h, 1.0)) * factor, 16.0)
    cx, cy = x + w / 2, y + h / 2
    x1, y1 = int(cx - size / 2), int(cy - size / 2)

    crop = crop_and_resize(frame, cx, cy, size, model.search_size)

    xs = torch.from_numpy(crop).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
    z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)

    with torch.autocast('cuda', enabled=(device.type == 'cuda')):
        out = model(z, xs)

    box, score = model.decode(out)
    bcx, bcy, bw, bh = (box[0] * size).tolist()

    return [bcx + x1 - bw / 2, bcy + y1 - bh / 2, bw, bh], score.item()


def heat_at_box(det, bbox):
    """Highest oracle score inside the central half of a frame box [x,y,w,h]."""
    heat = det['heat']
    Hs, Ws = heat.shape[:2]
    k = det['scale'] / det.get('stride', 8)   # frame pixels -> score-map cells (stride 8; DINOv2 re-detector 7)
    x, y, w, h = bbox
    x1 = int(np.clip(np.floor((x + w * 0.25) * k), 0, Ws - 1))
    x2 = int(np.clip(np.ceil((x + w * 0.75) * k), x1 + 1, Ws))
    y1 = int(np.clip(np.floor((y + h * 0.25) * k), 0, Hs - 1))
    y2 = int(np.clip(np.ceil((y + h * 0.75) * k), y1 + 1, Hs))
    return float(heat[y1:y2, x1:x2].max())


# =========================================================
# LOSS
# =========================================================
def paired_giou(a, b):
    """a, b: (N,4) xyxy -> (N,) GIoU"""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)

    lt = torch.max(a[:, :2], b[:, :2])
    rb = torch.min(a[:, 2:], b[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area_a + area_b - inter + 1e-7
    iou = inter / union

    lt_c = torch.min(a[:, :2], b[:, :2])
    rb_c = torch.max(a[:, 2:], b[:, 2:])
    wh_c = (rb_c - lt_c).clamp(min=0)
    area_c = wh_c[:, 0] * wh_c[:, 1] + 1e-7

    return iou - (area_c - union) / area_c, iou


def cxcywh_to_xyxy(b):
    return torch.stack([
        b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
        b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    ], dim=1)


class RedetectorLoss(nn.Module):
    """
    Gaussian focal loss on the score map (all-zero target when the target is
    absent) + L1 / GIoU on the box predicted at the true centre cell.
    """

    def __init__(self, focal_weight=1.0, l1_weight=5.0, giou_weight=2.0):
        super().__init__()
        self.focal_weight = focal_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight

    @staticmethod
    def gaussian_target(boxes, present, map_sz):
        """
        boxes: (B,4) cx,cy,w,h normalised, present: (B,) bool
        Returns heatmap (B,1,S,S) and integer centre cells (B,2) [x,y]
        """
        B = boxes.shape[0]
        device = boxes.device

        c = boxes[:, :2] * map_sz
        cell = c.long().clamp(0, map_sz - 1)

        # spread grows with the object size (in cells)
        sigma = (boxes[:, 2:] * map_sz / 6).clamp(min=0.7)

        ar = torch.arange(map_sz, device=device, dtype=torch.float32)
        gx = torch.exp(-(ar[None] - cell[:, 0:1].float()) ** 2 / (2 * sigma[:, 0:1] ** 2))  # (B,S)
        gy = torch.exp(-(ar[None] - cell[:, 1:2].float()) ** 2 / (2 * sigma[:, 1:2] ** 2))

        heat = gy[:, :, None] * gx[:, None, :]
        heat = heat * present.view(B, 1, 1).float()

        return heat.unsqueeze(1), cell

    def forward(self, out, boxes, present):
        """
        boxes:   (B,4) cx,cy,w,h normalised by the canvas (ignored if absent)
        present: (B,) 1 = target in the image, 0 = absent
        """
        logits = out['score_logits'].float()
        B, _, S, _ = logits.shape
        present = present.bool()

        heat, cell = self.gaussian_target(boxes, present, S)

        # ---- focal loss (CenterNet)
        p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = heat.eq(1).float()
        neg = 1 - pos

        pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
        neg_loss = -torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * neg

        num_pos = pos.sum().clamp(min=1)
        loss_focal = (pos_loss.sum() + neg_loss.sum()) / num_pos

        # ---- box loss at the true centre cell
        if present.any():
            b = torch.arange(B, device=logits.device)[present]
            cx_i, cy_i = cell[present, 0], cell[present, 1]

            off = out['offset_map'].float()[b, :, cy_i, cx_i]
            size = out['size_map'].float()[b, :, cy_i, cx_i]

            pred = torch.stack([
                (cx_i + off[:, 0]) / S,
                (cy_i + off[:, 1]) / S,
                size[:, 0],
                size[:, 1]
            ], dim=1)

            gt = boxes[present]
            loss_l1 = F.l1_loss(pred, gt)
            giou, iou = paired_giou(cxcywh_to_xyxy(pred), cxcywh_to_xyxy(gt))
            loss_giou = (1 - giou).mean()
            mean_iou = iou.mean().detach()
        else:
            loss_l1 = logits.sum() * 0
            loss_giou = logits.sum() * 0
            mean_iou = torch.zeros((), device=logits.device)

        loss = (self.focal_weight * loss_focal
                + self.l1_weight * loss_l1
                + self.giou_weight * loss_giou)

        return loss, {
            'focal': loss_focal.item(),
            'l1': loss_l1.item(),
            'giou': loss_giou.item(),
            'iou': mean_iou.item()
        }
