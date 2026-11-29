"""
Global redetector with a medium transformer encoder (GlobalRedetectorM).

Compared with GlobalRedetector (ViT-S/16, 112 / 448 px, presence = peak of the
score map) it has
  * a ViT-Medium/16 encoder (width 512, 12 blocks, 8 heads, 38 M parameters,
    ImageNet-21k -> 1k, pre-trained at 384 px)
  * a larger template (128 px, 8x8 tokens) and whole-image canvas (512 px,
    32x32 tokens; score map 64x64 at stride 8)
  * a learnable PRESENCE token that attends to the template and the whole image
    and decides, as one global decision, whether the target is in the image;
    the score map only says WHERE. The presence score of a candidate is the
    presence probability times its peak relative to the highest peak.

Same interface as GlobalRedetector (forward / decode / detect / detect_candidates,
make_template, detect_local, heat_at_box), so the tracker can use either.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from global_redetector import letterbox, RedetectorLoss


class GlobalRedetectorM(nn.Module):
    arch = 'vit_medium'

    def __init__(self, vit_name='vit_medium_patch16_gap_384.sw_in12k_ft_in1k', search_size=512,
                 template_size=128, head_dim=128, drop_path=0.1, pretrained=True):
        super().__init__()
        self.search_size, self.template_size = search_size, template_size

        self.backbone = timm.create_model(vit_name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path)
        self.backbone.patch_embed.strict_img_size = False
        D = self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.feat_sz = search_size // self.patch_size          # 32
        self.z_feat_sz = template_size // self.patch_size      # 8
        self.map_sz = self.feat_sz * 2                         # 64 (stride 8)

        # position embeddings initialised from the pre-trained grid (no prefix tokens)
        self.pos_embed_x = nn.Parameter(self._resize_pos_embed(self.feat_sz))
        self.pos_embed_z = nn.Parameter(self._resize_pos_embed(self.z_feat_sz))
        self.backbone.pos_embed.requires_grad = False         # not used

        # template / image / presence token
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

    def _resize_pos_embed(self, grid):
        pos = self.backbone.pos_embed[:, self.backbone.num_prefix_tokens:]
        dim, orig = pos.shape[-1], int(math.sqrt(pos.shape[1]))
        pos = pos.reshape(1, orig, orig, dim).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid, grid), mode='bicubic', align_corners=False)
        return pos.permute(0, 2, 3, 1).reshape(1, grid * grid, dim).detach().clone()

    # =========================================================
    def forward(self, template, search):
        """template (B,3,128,128), search (B,3,512,512), values in [0,1]"""
        B = search.shape[0]
        pe = self.backbone.patch_embed
        z = pe((template - self.mean) / self.std) + self.pos_embed_z + self.type_embed[0]
        x = pe((search - self.mean) / self.std) + self.pos_embed_x + self.type_embed[1]
        p = (self.presence_token + self.type_embed[2]).expand(B, -1, -1)

        tokens = self.backbone.pos_drop(torch.cat([p, z, x], dim=1))
        for blk in self.backbone.blocks:
            tokens = blk(tokens)
        tokens = self.backbone.norm(tokens)

        presence_logit = self.presence_head(tokens[:, 0]).squeeze(-1)
        x = tokens[:, 1 + z.shape[1]:]
        feat = x.transpose(1, 2).reshape(B, self.embed_dim, self.feat_sz, self.feat_sz)
        feat = self.up(F.interpolate(self.stem(feat), scale_factor=2, mode='bilinear', align_corners=False))

        return {
            'score_logits': self.score_head(feat),           # (B,1,64,64) where
            'size_map': self.size_head(feat).sigmoid(),       # (B,2,64,64) w,h / canvas
            'offset_map': self.offset_head(feat).sigmoid(),   # (B,2,64,64) cell units
            'presence_logit': presence_logit,                 # (B,) whether
        }

    # =========================================================
    @staticmethod
    def decode(out):
        """boxes (B,4) cx,cy,w,h on the canvas at the peak; scores (B,) = presence probability"""
        score_map = out['score_logits'].float().sigmoid()
        B, _, Hm, Wm = score_map.shape
        _, idx = score_map.view(B, -1).max(dim=1)
        ys, xs = torch.div(idx, Wm, rounding_mode='trunc'), idx % Wm
        b = torch.arange(B, device=idx.device)
        off = out['offset_map'].float()[b, :, ys, xs]
        size = out['size_map'].float()[b, :, ys, xs]
        boxes = torch.stack([(xs + off[:, 0]) / Wm, (ys + off[:, 1]) / Hm, size[:, 0], size[:, 1]], dim=1)
        return boxes, out['presence_logit'].float().sigmoid()

    @torch.no_grad()
    def detect(self, frame, template):
        device = self.pos_embed_x.device
        canvas, scale = letterbox(frame, self.search_size)
        x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        with torch.autocast('cuda', enabled=(device.type == 'cuda')):
            out = self.forward(z, x)
        box, score = self.decode(out)
        cx, cy, w, h = (box[0] * self.search_size / scale).tolist()
        return [cx - w / 2, cy - h / 2, w, h], score.item()

    @torch.no_grad()
    def detect_candidates(self, frame, template, topk=5):
        """top-k peaks (3x3 NMS); candidate score = presence x peak / highest peak"""
        device = self.pos_embed_x.device
        canvas, scale = letterbox(frame, self.search_size)
        x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        z = torch.from_numpy(template).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(device)
        with torch.autocast('cuda', enabled=(device.type == 'cuda')):
            out = self.forward(z, x)

        heat = out['score_logits'].float().sigmoid()
        S = heat.shape[-1]
        peaks = heat * (heat == F.max_pool2d(heat, 3, stride=1, padding=1))
        pk, idx = peaks.view(-1).topk(topk)
        ys, xs = torch.div(idx, S, rounding_mode='trunc'), idx % S
        off = out['offset_map'].float()[0, :, ys, xs]
        size = out['size_map'].float()[0, :, ys, xs]
        k = self.search_size / scale
        cx, cy = (xs + off[0]) / S * k, (ys + off[1]) / S * k
        w, h = size[0] * k, size[1] * k
        presence = out['presence_logit'].float().sigmoid()[0]
        scores = presence * pk / pk[0].clamp(min=1e-6)
        return {'boxes': torch.stack([cx - w / 2, cy - h / 2, w, h], 1).cpu().numpy(),
                'scores': scores.cpu().numpy(), 'heat': heat[0, 0].cpu().numpy(), 'scale': scale,
                'presence': float(presence)}


class RedetectorLossM(RedetectorLoss):
    """
    v1 loss (focal on the score map, all-zero target when absent; L1 / GIoU when
    present) + binary cross-entropy on the presence token (+ a smaller one on the
    peak of the score map, so that the map itself stays calibrated).
    """

    def __init__(self, presence_weight=1.0, peak_weight=0.5, **kw):
        super().__init__(**kw)
        self.presence_weight, self.peak_weight = presence_weight, peak_weight

    def forward(self, out, boxes, present):
        loss, parts = super().forward(out, boxes, present)
        present = present.float()
        l_pres = F.binary_cross_entropy_with_logits(out['presence_logit'].float(), present)
        peak = out['score_logits'].float().flatten(1).max(dim=1).values
        l_peak = F.binary_cross_entropy_with_logits(peak, present)
        parts['presence'], parts['peak'] = l_pres.item(), l_peak.item()
        # a batch without any present sample gives the size / offset heads no
        # gradient; DDP needs every parameter in the graph
        keep = 0.0 * (out['size_map'].float().sum() + out['offset_map'].float().sum())
        return loss + self.presence_weight * l_pres + self.peak_weight * l_peak + keep, parts


def build_redetector(ck):
    """model for a checkpoint dict (v1, medium or DINOv2-B; call merge_lora() after loading the weights)"""
    if ck.get('arch') == 'dinov2_b':
        from global_redetector_d import GlobalRedetectorD
        return GlobalRedetectorD(search_size=tuple(ck['search_size']), template_size=ck['template_size'],
                                 drop_path=0.0, pretrained=False, grad_ckpt=False,
                                 lora_rank=ck.get('lora_rank', 0), lora_alpha=ck.get('lora_alpha', 64))
    if ck.get('arch') == GlobalRedetectorM.arch:
        return GlobalRedetectorM(search_size=ck['search_size'], template_size=ck['template_size'], drop_path=0.0,
                                 pretrained=False)
    from global_redetector import GlobalRedetector
    return GlobalRedetector(search_size=ck['search_size'], template_size=ck['template_size'], pretrained=False)
