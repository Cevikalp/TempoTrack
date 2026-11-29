import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# model definition is unchanged, so old checkpoints load directly
from sota_models_v4 import FullTracker, Track3DTokenEmbedder, predict_best_bbox


# =========================================================
# FULL TRACKER WITH EARLY CANDIDATE ELIMINATION (OSTrack)
# =========================================================
class FullTrackerCE(FullTracker):
    """
    Same weights as FullTracker (no new parameters). After the blocks listed in
    ce_layers, the search tokens that the target part of the template attends
    to least are dropped, so later blocks work on fewer tokens:

        keep_ratio 0.7 at blocks 3, 6, 9  ->  100% -> 70% -> 49% -> 34%

    Background is removed early (cleaner features) and the model gets faster.
    Each of the 3 temporal search groups keeps its own best tokens. Dropped
    positions of the last frame are filled with zeros before the heads.
    keep_ratio = 1.0 switches the elimination off (identical to FullTracker).

    In the model trained without elimination, the template only starts to
    attend to the target in the last blocks (9-11), so dropping tokens at
    blocks 3 and 6 would throw the target away. When gt_boxes is given, the
    forward pass therefore also returns an attention loss that teaches the
    template-centre tokens to attend to the target at every elimination block.
    """

    def __init__(self, embedder, dim=768, search_size=384, patch_size=8,
                 ce_layers=(3, 6, 9), keep_ratio=0.7, template_size=192):
        super().__init__(embedder, dim=dim, search_size=search_size, patch_size=patch_size)

        self.ce_layers = tuple(ce_layers)
        self.keep_ratio = keep_ratio

        # the template is cut at 2x the object size, so the target fills the
        # central half of it: these tokens ask "where is the target?"
        g = template_size // patch_size                                   # 24
        yy, xx = torch.meshgrid(torch.arange(g), torch.arange(g), indexing='ij')
        centre = (yy >= g // 4) & (yy < g - g // 4) & (xx >= g // 4) & (xx < g - g // 4)
        self.register_buffer('template_centre_idx', centre.flatten().nonzero().squeeze(1),
                             persistent=False)

    def template_to_search_attention(self, blk, tokens, len_z):
        """Attention of the template-centre tokens to every search token: (B, Ns)"""
        attn = blk.attn
        B, N, C = tokens.shape

        qkv = attn.qkv(blk.norm1(tokens)).reshape(B, N, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])                   # (B,h,N,d)

        q = q[:, :, self.template_centre_idx] * attn.scale                # (B,h,Nc,d)
        a = (q @ k.transpose(-2, -1)).float().softmax(dim=-1)             # (B,h,Nc,N)

        return a[..., len_z:].mean(dim=(1, 2))

    def box_cell_mask(self, gt_boxes):
        """(B, 2304) True for the cells of the 48x48 grid inside the box."""
        S = self.feat_sz
        ar = (torch.arange(S, device=gt_boxes.device).float() + 0.5) / S
        cx, cy, w, h = [gt_boxes[:, i, None] for i in range(4)]
        in_x = (ar[None] - cx).abs() <= torch.clamp(w / 2, min=0.5 / S)      # (B,S)
        in_y = (ar[None] - cy).abs() <= torch.clamp(h / 2, min=0.5 / S)
        return (in_y[:, :, None] & in_x[:, None, :]).flatten(1)

    def forward(self, template, search, gt_boxes=None):
        """
        gt_boxes: optional (B,4) normalised cx,cy,w,h of the last frame.
        Without it:  score_map, box_map                      (as FullTracker)
        With it:     score_map, box_map, attn_loss (B,), target_kept (B,)
        """
        z, x = self.embedder(template, search)

        B, len_z, D = z.shape
        n_groups = x.shape[1] // self.tokens_per_frame                    # 3 temporal steps
        group_len = [self.tokens_per_frame] * n_groups

        box_mask = self.box_cell_mask(gt_boxes) if gt_boxes is not None else None
        attn_losses = []

        # original position (0..2303) of every kept token of the LAST frame
        last_index = torch.arange(self.tokens_per_frame, device=x.device)[None].expand(B, -1)

        tokens = torch.cat([z, x], dim=1)

        for i, blk in enumerate(self.backbone.blocks):

            eliminate = self.keep_ratio < 1.0 and i in self.ce_layers
            if i in self.ce_layers and (eliminate or box_mask is not None):
                with torch.set_grad_enabled(box_mask is not None and self.training):
                    score = self.template_to_search_attention(blk, tokens, len_z)

                # share of the last frame's attention that falls on the target
                if box_mask is not None:
                    s_last = score[:, -group_len[-1]:]
                    on_target = (s_last * box_mask.gather(1, last_index)).sum(1) / (s_last.sum(1) + 1e-8)
                    attn_losses.append(-torch.log(on_target + 1e-6))
                score = score.detach()

            tokens = blk(tokens)

            if eliminate:
                kept, new_len, start = [tokens[:, :len_z]], [], len_z
                for g, n in enumerate(group_len):
                    n_keep = max(1, int(math.ceil(self.keep_ratio * n)))
                    idx = score[:, start - len_z:start - len_z + n].topk(n_keep, dim=1).indices
                    idx = idx.sort(dim=1).values

                    grp = tokens[:, start:start + n]
                    kept.append(grp.gather(1, idx[..., None].expand(-1, -1, D)))
                    if g == n_groups - 1:
                        last_index = last_index.gather(1, idx)

                    new_len.append(n_keep)
                    start += n
                tokens = torch.cat(kept, dim=1)
                group_len = new_len

        tokens = self.backbone.norm(tokens)

        # put the kept tokens of the latest frame back on the 48x48 grid
        last = tokens[:, -group_len[-1]:]
        target_tokens = torch.zeros(B, self.tokens_per_frame, D, dtype=last.dtype, device=last.device)
        target_tokens.scatter_(1, last_index[..., None].expand(-1, -1, D), last)

        target_feat = target_tokens.transpose(1, 2).reshape(B, D, self.feat_sz, self.feat_sz)

        score_map = torch.sigmoid(self.score_head(target_feat))
        box_map = torch.sigmoid(self.box_head(target_feat))

        if gt_boxes is None:
            return score_map, box_map

        attn_loss = torch.stack(attn_losses).mean(0) if attn_losses else score_map.new_zeros(B)
        # how much of the target survived the elimination
        target_kept = box_mask.gather(1, last_index).float().sum(1) / box_mask.float().sum(1).clamp(min=1)

        return score_map, box_map, attn_loss, target_kept


# =========================================================
# LOSS (replaces TrackerLoss of sota_models_v4)
# =========================================================
class TrackerLossV2(nn.Module):
    """
    Same targets as TrackerLoss, with three fixes:

    1. returns a TUPLE. TrackerLoss returned a python set, so
       `loss, a, b, c = criterion(...)` picked the four tensors in arbitrary
       order and the optimised "loss" was often only one of the terms.
    2. the box losses are divided by the sum of the Gaussian weights instead of
       being averaged over all 48x48 cells (which made them ~100x too small).
    3. plain L1 instead of smooth-L1: on [0,1] coordinates smooth-L1 is a squared
       error with almost no gradient once the box is roughly right.
    """

    def __init__(self, feat_sz=48, cls_weight=1.0, l1_weight=5.0, giou_weight=2.0, sigma=2.0):
        super().__init__()

        self.feat_sz = feat_sz
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        self.sigma = sigma

    # =====================================================
    # GAUSSIAN SCORE TARGET
    # =====================================================
    def build_score_target(self, gt_boxes, device):
        H = W = self.feat_sz

        gx = (gt_boxes[:, 0] * W)[:, None, None]
        gy = (gt_boxes[:, 1] * H)[:, None, None]

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        )
        xx = xx.float()[None]
        yy = yy.float()[None]

        dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
        return torch.exp(-dist2 / (2 * self.sigma * self.sigma)).unsqueeze(1)   # [B,1,H,W]

    @staticmethod
    def cxcywh_to_xyxy(box):
        cx, cy = box[..., 0], box[..., 1]
        w = box[..., 2].clamp(min=1e-6)
        h = box[..., 3].clamp(min=1e-6)
        return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)

    def giou(self, pred, target):
        pred = self.cxcywh_to_xyxy(pred)
        target = self.cxcywh_to_xyxy(target)

        px1, py1, px2, py2 = pred.unbind(-1)
        gx1, gy1, gx2, gy2 = target.unbind(-1)

        inter = (torch.minimum(px2, gx2) - torch.maximum(px1, gx1)).clamp(min=0) * \
                (torch.minimum(py2, gy2) - torch.maximum(py1, gy1)).clamp(min=0)

        area_p = (px2 - px1) * (py2 - py1)
        area_g = (gx2 - gx1) * (gy2 - gy1)
        union = area_p + area_g - inter + 1e-6
        iou = inter / union

        area_c = (torch.maximum(px2, gx2) - torch.minimum(px1, gx1)) * \
                 (torch.maximum(py2, gy2) - torch.minimum(py1, gy1)) + 1e-6

        return iou - (area_c - union) / area_c, iou

    # =====================================================
    # FORWARD PASS
    # =====================================================
    def forward(self, score_map, bbox_map, gt_boxes):
        """
        score_map: [B, 1, H, W] sigmoid scores
        bbox_map:  [B, 4, H, W] normalised cx,cy,w,h predicted at every cell
        gt_boxes:  [B, 4]       normalised cx,cy,w,h
        """
        score_map = score_map.float()
        bbox_map = bbox_map.float()
        B = score_map.shape[0]

        score_target = self.build_score_target(gt_boxes, score_map.device)   # [B,1,H,W]
        weight = score_target.detach().squeeze(1)                             # [B,H,W]
        weight_sum = weight.sum().clamp(min=1.0)

        # ---- 1. score map, normalised by the mass of the target
        score_map_safe = score_map.clamp(min=1e-4, max=1.0 - 1e-4)
        cls_loss = F.binary_cross_entropy(score_map_safe, score_target, reduction='sum') / weight_sum

        # ---- 2. boxes predicted around the true centre (Gaussian weighted)
        pred_boxes = bbox_map.permute(0, 2, 3, 1)                             # [B,H,W,4]
        gt_expand = gt_boxes[:, None, None, :].expand_as(pred_boxes)

        l1 = (pred_boxes - gt_expand).abs().sum(-1)                           # [B,H,W]
        l1_loss = (l1 * weight).sum() / weight_sum / 4.0

        giou, iou = self.giou(pred_boxes, gt_expand)
        giou_loss = ((1.0 - giou) * weight).sum() / weight_sum

        total_loss = (self.cls_weight * cls_loss
                      + self.l1_weight * l1_loss
                      + self.giou_weight * giou_loss)

        return total_loss, cls_loss, l1_loss, giou_loss


# =========================================================
# EXPONENTIAL MOVING AVERAGE OF THE WEIGHTS
# =========================================================
class ModelEMA:
    """The averaged model is the one that is saved and used for tracking."""

    def __init__(self, model, decay=0.9995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        # small decay at the start so the average follows the model quickly
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])
