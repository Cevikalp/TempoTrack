"""
Global redetector with a DINOv2 ViT-B/14 encoder and a rectangular whole-frame
canvas (GlobalRedetectorD).

Compared with GlobalRedetectorM (ViT-Medium/16, 128 px template, 512x512 canvas)
  * DINOv2 ViT-B/14 encoder (vit_base_patch14_dinov2.lvd142m, 86 M parameters),
    frozen and adapted with LoRA (rank 64, alpha 64, on qkv / proj / fc1 / fc2 of
    all blocks; LoRAT recipe as for the DINOv2-L tracker); merge_lora() folds the
    updates into the weights for tracking. Gradient checkpointing.
  * canvas 672 x 504 (48 x 36 tokens): the frame keeps its aspect ratio and a
    16:9 frame fills 672 x 378 instead of 512 x 288 (1.7x the tokens of 32 x 32)
  * template 196 px (14 x 14 tokens), as the tracker's templates
  * score / size / offset maps at stride 7 (96 x 72)
Same presence token and loss terms as GlobalRedetectorM, and the same interface
used by the tracker (detect_candidates, template_size; heat_at_box reads the
'stride' entry of the result).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import timm
import numpy as np
from PIL import Image

from global_redetector import RedetectorLoss, paired_giou, cxcywh_to_xyxy


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) B A x with W, b frozen; B starts at zero"""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.trunc_normal_(self.lora_a, std=0.02)
        self.scale = alpha / rank
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        return y + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += (self.lora_b @ self.lora_a).to(self.base.weight.dtype) * self.scale
            self.merged = True


def add_lora(vit, rank, alpha):
    """LoRA on qkv, proj, fc1, fc2 of every block; the rest of the ViT is frozen"""
    for p in vit.parameters():
        p.requires_grad = False
    for blk in vit.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank, alpha)
        blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, rank, alpha)
        blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, rank, alpha)


def place_on_canvas_rect(img, scale, tx, ty, width, height):
    """PIL image resized by scale, top-left corner at (tx, ty) on a zero width x height canvas"""
    W, H = img.size
    sw, sh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    img = img.resize((sw, sh), Image.BILINEAR)
    canvas = Image.new('RGB', (width, height))
    canvas.paste(img, (int(round(tx)), int(round(ty))))
    return np.array(canvas)


def letterbox_rect(frame, width, height):
    """whole frame -> width x height canvas, aspect kept, top-left aligned"""
    H, W = frame.shape[:2]
    scale = min(width / W, height / H)
    return place_on_canvas_rect(Image.fromarray(frame), scale, 0, 0, width, height), scale


class GlobalRedetectorD(nn.Module):
    arch = 'dinov2_b'

    def __init__(self, vit_name='vit_base_patch14_dinov2.lvd142m', search_size=(672, 504),
                 template_size=196, head_dim=128, drop_path=0.1, pretrained=True, grad_ckpt=True,
                 lora_rank=64, lora_alpha=64):
        super().__init__()
        self.search_w, self.search_h = search_size
        self.search_size = tuple(search_size)
        self.template_size = template_size
        self.grad_ckpt = grad_ckpt

        self.backbone = timm.create_model(vit_name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path)
        self.backbone.patch_embed.strict_img_size = False
        self.lora_rank, self.lora_alpha = lora_rank, lora_alpha
        if lora_rank > 0:
            add_lora(self.backbone, lora_rank, lora_alpha)
        D = self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.feat_w, self.feat_h = self.search_w // self.patch_size, self.search_h // self.patch_size   # 48, 36
        self.z_feat_sz = template_size // self.patch_size                                              # 14
        self.stride = self.patch_size / 2                                                              # 7

        self.pos_embed_x = nn.Parameter(self._resize_pos_embed(self.feat_h, self.feat_w))
        self.pos_embed_z = nn.Parameter(self._resize_pos_embed(self.z_feat_sz, self.z_feat_sz))
        self.backbone.pos_embed.requires_grad = False          # not used
        if getattr(self.backbone, 'cls_token', None) is not None:
            self.backbone.cls_token.requires_grad = False      # not used

        self.type_embed = nn.Parameter(torch.zeros(3, 1, D))
        nn.init.trunc_normal_(self.type_embed, std=0.02)
        self.presence_token = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.presence_token, std=0.02)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def conv(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True))

        def branch(cout):
            return nn.Sequential(conv(head_dim, head_dim), nn.Conv2d(head_dim, cout, 1))

        self.stem = conv(D, 256)
        self.up = conv(256, head_dim)
        self.score_head = branch(1)
        self.size_head = branch(2)
        self.offset_head = branch(2)
        nn.init.constant_(self.score_head[-1].bias, -2.19)

        self.presence_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 1))

    def _resize_pos_embed(self, gh, gw):
        pos = self.backbone.pos_embed[:, self.backbone.num_prefix_tokens:]
        dim, orig = pos.shape[-1], int(math.sqrt(pos.shape[1]))
        pos = pos.reshape(1, orig, orig, dim).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(gh, gw), mode='bicubic', align_corners=False)
        return pos.permute(0, 2, 3, 1).reshape(1, gh * gw, dim).detach().clone()

    def merge_lora(self):
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.merge()

    # =========================================================
    def forward(self, template, search):
        """template (B,3,196,196), search (B,3,504,672), values in [0,1]"""
        B = search.shape[0]
        pe = self.backbone.patch_embed
        z = pe((template - self.mean) / self.std) + self.pos_embed_z + self.type_embed[0]
        x = pe((search - self.mean) / self.std) + self.pos_embed_x + self.type_embed[1]
        p = (self.presence_token + self.type_embed[2]).expand(B, -1, -1)

        tokens = self.backbone.pos_drop(torch.cat([p, z, x], dim=1))
        for blk in self.backbone.blocks:
            if self.grad_ckpt and self.training and tokens.requires_grad:
                tokens = cp.checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
        tokens = self.backbone.norm(tokens)

        presence_logit = self.presence_head(tokens[:, 0]).squeeze(-1)
        x = tokens[:, 1 + z.shape[1]:]
        feat = x.transpose(1, 2).reshape(B, self.embed_dim, self.feat_h, self.feat_w)
        feat = self.up(F.interpolate(self.stem(feat), scale_factor=2, mode='bilinear', align_corners=False))

        return {
            'score_logits': self.score_head(feat),           # (B,1,72,96) where
            'size_map': self.size_head(feat).sigmoid(),       # (B,2,72,96) w / canvas width, h / canvas height
            'offset_map': self.offset_head(feat).sigmoid(),   # (B,2,72,96) cell units
            'presence_logit': presence_logit,                 # (B,) whether
        }

    # =========================================================
    @staticmethod
    def decode(out):
        """boxes (B,4) cx,cy,w,h normalised by the canvas width / height; scores (B,) = presence probability"""
        score_map = out['score_logits'].float().sigmoid()
        B, _, Hm, Wm = score_map.shape
        _, idx = score_map.view(B, -1).max(dim=1)
        ys, xs = torch.div(idx, Wm, rounding_mode='trunc'), idx % Wm
        b = torch.arange(B, device=idx.device)
        off = out['offset_map'].float()[b, :, ys, xs]
        size = out['size_map'].float()[b, :, ys, xs]
        boxes = torch.stack([(xs + off[:, 0]) / Wm, (ys + off[:, 1]) / Hm, size[:, 0], size[:, 1]], dim=1)
        return boxes, out['presence_logit'].float().sigmoid()

    def _run(self, frame, template):
        device = self.pos_embed_x.device
        canvas, scale = letterbox_rect(frame, self.search_w, self.search_h)
        x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        with torch.autocast('cuda', enabled=(device.type == 'cuda')):
            out = self.forward(z, x)
        return out, scale

    @torch.no_grad()
    def detect(self, frame, template):
        out, scale = self._run(frame, template)
        box, score = self.decode(out)
        cx, cy, w, h = box[0].tolist()
        cx, w = cx * self.search_w / scale, w * self.search_w / scale
        cy, h = cy * self.search_h / scale, h * self.search_h / scale
        return [cx - w / 2, cy - h / 2, w, h], score.item()

    @torch.no_grad()
    def detect_candidates(self, frame, template, topk=5):
        """top-k peaks (3x3 NMS); candidate score = presence x peak / highest peak"""
        out, scale = self._run(frame, template)
        heat = out['score_logits'].float().sigmoid()
        Hm, Wm = heat.shape[-2:]
        peaks = heat * (heat == F.max_pool2d(heat, 3, stride=1, padding=1))
        pk, idx = peaks.view(-1).topk(topk)
        ys, xs = torch.div(idx, Wm, rounding_mode='trunc'), idx % Wm
        off = out['offset_map'].float()[0, :, ys, xs]
        size = out['size_map'].float()[0, :, ys, xs]
        kx, ky = self.search_w / scale, self.search_h / scale
        cx, cy = (xs + off[0]) / Wm * kx, (ys + off[1]) / Hm * ky
        w, h = size[0] * kx, size[1] * ky
        presence = out['presence_logit'].float().sigmoid()[0]
        scores = presence * pk / pk[0].clamp(min=1e-6)
        return {'boxes': torch.stack([cx - w / 2, cy - h / 2, w, h], 1).cpu().numpy(),
                'scores': scores.cpu().numpy(), 'heat': heat[0, 0].cpu().numpy(), 'scale': scale,
                'stride': self.search_w / Wm, 'presence': float(presence)}


    @torch.no_grad()
    def detect_local(self, frame, template, bbox, factor=5.0):
        """local pass on a crop with the canvas aspect, as RedetectDatasetV3._local: height = factor x
        object size, width = height x 4/3, centred on bbox; outside the frame is black.
        Returns (bbox [x,y,w,h] in frame pixels, presence score)"""
        device = self.pos_embed_x.device
        x, y, w, h = bbox
        size = max(np.sqrt(max(w * h, 1.0)) * factor, 16.0)
        size_w = size * self.search_w / self.search_h
        cx, cy = x + w / 2, y + h / 2
        x1, y1 = int(round(cx - size_w / 2)), int(round(cy - size / 2))
        cw, ch = max(1, int(round(size_w))), max(1, int(round(size)))
        crop = Image.fromarray(frame).crop((x1, y1, x1 + cw, y1 + ch)).resize((self.search_w, self.search_h), Image.BILINEAR)
        xs = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        with torch.autocast('cuda', enabled=(device.type == 'cuda')):
            out = self.forward(z, xs)
        box, score = self.decode(out)
        bcx, bcy, bw, bh = box[0].tolist()
        bw, bh = bw * cw, bh * ch
        return [x1 + bcx * cw - bw / 2, y1 + bcy * ch - bh / 2, bw, bh], score.item()


class RedetectorLossD(RedetectorLoss):
    """RedetectorLossM for a rectangular score map (Hm x Wm)"""

    def __init__(self, presence_weight=1.0, peak_weight=0.5, **kw):
        super().__init__(**kw)
        self.presence_weight, self.peak_weight = presence_weight, peak_weight

    @staticmethod
    def gaussian_target_rect(boxes, present, Hm, Wm):
        B, device = boxes.shape[0], boxes.device
        cx = (boxes[:, 0] * Wm).long().clamp(0, Wm - 1)
        cy = (boxes[:, 1] * Hm).long().clamp(0, Hm - 1)
        sx = (boxes[:, 2] * Wm / 6).clamp(min=0.7)
        sy = (boxes[:, 3] * Hm / 6).clamp(min=0.7)
        ax = torch.arange(Wm, device=device, dtype=torch.float32)
        ay = torch.arange(Hm, device=device, dtype=torch.float32)
        gx = torch.exp(-(ax[None] - cx[:, None].float()) ** 2 / (2 * sx[:, None] ** 2))
        gy = torch.exp(-(ay[None] - cy[:, None].float()) ** 2 / (2 * sy[:, None] ** 2))
        heat = gy[:, :, None] * gx[:, None, :] * present.view(B, 1, 1).float()
        return heat.unsqueeze(1), torch.stack([cx, cy], 1)

    def forward(self, out, boxes, present):
        logits = out['score_logits'].float()
        B, _, Hm, Wm = logits.shape
        present_b = present.bool()
        heat, cell = self.gaussian_target_rect(boxes, present_b, Hm, Wm)

        p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = heat.eq(1).float()
        pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
        neg_loss = -torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * (1 - pos)
        loss_focal = (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)

        if present_b.any():
            b = torch.arange(B, device=logits.device)[present_b]
            cx_i, cy_i = cell[present_b, 0], cell[present_b, 1]
            off = out['offset_map'].float()[b, :, cy_i, cx_i]
            size = out['size_map'].float()[b, :, cy_i, cx_i]
            pred = torch.stack([(cx_i + off[:, 0]) / Wm, (cy_i + off[:, 1]) / Hm, size[:, 0], size[:, 1]], 1)
            gt = boxes[present_b]
            loss_l1 = F.l1_loss(pred, gt)
            giou, iou = paired_giou(cxcywh_to_xyxy(pred), cxcywh_to_xyxy(gt))
            loss_giou = (1 - giou).mean()
            mean_iou = iou.mean().detach()
        else:
            loss_l1 = loss_giou = logits.sum() * 0
            mean_iou = torch.zeros((), device=logits.device)

        presf = present.float()
        l_pres = F.binary_cross_entropy_with_logits(out['presence_logit'].float(), presf)
        l_peak = F.binary_cross_entropy_with_logits(logits.flatten(1).max(dim=1).values, presf)
        keep = 0.0 * (out['size_map'].float().sum() + out['offset_map'].float().sum())
        loss = (self.focal_weight * loss_focal + self.l1_weight * loss_l1 + self.giou_weight * loss_giou
                + self.presence_weight * l_pres + self.peak_weight * l_peak + keep)
        return loss, {'focal': loss_focal.item(), 'l1': loss_l1.item(), 'giou': loss_giou.item(),
                      'iou': mean_iou.item(), 'presence': l_pres.item(), 'peak': l_peak.item()}


def build_redetector_d(ck):
    """tracking model for a GlobalRedetectorD checkpoint dict (LoRA merged)"""
    m = GlobalRedetectorD(search_size=tuple(ck['search_size']), template_size=ck['template_size'], drop_path=0.0,
                          pretrained=False, grad_ckpt=False, lora_rank=ck.get('lora_rank', 0),
                          lora_alpha=ck.get('lora_alpha', 64))
    m.load_state_dict(ck['model_state_dict'])
    m.merge_lora()
    return m
