import os
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import timm
from timm.layers import apply_rot_embed_cat


# =========================================================
# CENTRE HEAD (OSTrack style): score map + size + offset
# =========================================================
class CenterHead(nn.Module):
    def __init__(self, dim=768, channel=256):
        super().__init__()

        def conv(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.GroupNorm(min(32, cout // 4), cout),
                nn.ReLU(inplace=True)
            )

        def branch(cout):
            return nn.Sequential(
                conv(dim, channel), conv(channel, channel // 2),
                conv(channel // 2, channel // 4), conv(channel // 4, channel // 8),
                nn.Conv2d(channel // 8, cout, 1)
            )

        self.score = branch(1)
        self.size = branch(2)
        self.offset = branch(2)

        # start with low scores everywhere (focal loss prior)
        nn.init.constant_(self.score[-1].bias, -2.19)

    def forward(self, feat):
        return self.score(feat), self.size(feat).sigmoid(), self.offset(feat).sigmoid()


# =========================================================
# VideoMAE V2 (ViT-B) PRE-TRAINED WEIGHTS -> timm ViT-B/16
# =========================================================
def sinusoid_table(n_position, dim):
    """Fixed position table of VideoMAE (1D over the flattened token index)."""
    pos = torch.arange(n_position, dtype=torch.float64)[:, None]
    i = torch.arange(dim, dtype=torch.float64)[None]
    angle = pos / torch.pow(10000, 2 * torch.div(i, 2, rounding_mode='floor') / dim)
    table = torch.zeros(n_position, dim, dtype=torch.float64)
    table[:, 0::2] = torch.sin(angle[:, 0::2])
    table[:, 1::2] = torch.cos(angle[:, 1::2])
    return table.float()


def load_videomae_v2(vit, repo='OpenGVLab/VideoMAEv2-Base'):
    """
    Copies the self-supervised VideoMAE V2 ViT-B weights (pre-trained 800 epochs
    on UnlabeledHybrid-1M, licence CC-BY-NC-4.0) into a timm ViT-B/16.

      * transformer blocks: copied as they are (q/v bias -> qkv bias)
      * patch embedding: the video model embeds 2 frames per token with a
        (2,16,16) kernel; the two temporal slices are summed, which is exactly
        what the video model computes for a still clip, so single frames can be
        embedded
      * positions: VideoMAE uses a fixed sinusoid table; the part for the first
        time step (14x14) is stored in vit.pos_embed and resized by the tracker
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    src = load_file(hf_hub_download(repo, 'model.safetensors'))
    src = {k[len('model.'):]: v for k, v in src.items()}

    dst = vit.state_dict()
    loaded = 0
    for k, v in src.items():
        if k == 'patch_embed.proj.weight':
            dst[k] = v.sum(dim=2); loaded += 1
        elif k.endswith('attn.q_bias'):
            base = k[:-len('q_bias')]
            dst[base + 'qkv.bias'] = torch.cat([v, torch.zeros_like(v), src[base + 'v_bias']]); loaded += 1
        elif k.endswith('attn.v_bias') or k.startswith('fc_norm'):
            continue
        else:
            assert k in dst and dst[k].shape == v.shape, f"unexpected VideoMAE V2 weight {k}"
            dst[k] = v; loaded += 1

    grid = int(math.sqrt(dst['pos_embed'].shape[1] - 1))                 # 14
    dst['pos_embed'][:, 1:] = sinusoid_table(8 * grid * grid, dst['pos_embed'].shape[-1])[:grid * grid]

    vit.load_state_dict(dst)
    return loaded


# =========================================================
# LoRA (as LoRAT): frozen linear layer + trained low-rank update
# =========================================================
class LoRALinear(nn.Module):
    """
    y = W x + b + (alpha / r) B A x  with W, b frozen; A (r x in) random, B (out x r)
    zero, so training starts from the pre-trained layer. merge() folds B A into W
    for tracking (same speed as the plain layer).
    """

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.trunc_normal_(self.lora_a, std=0.02)    # LoRAT recipe (was kaiming_uniform a=sqrt(5))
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
            self.base.weight += (self.lora_b @ self.lora_a) * self.scale
            self.merged = True


# linear layers of a block that get LoRA: timm ViT (qkv, proj, fc1, fc2) and
# HiViT (q/k/v projections, proj, SwiGLU w1/w2/w3); missing names are skipped
LORA_TARGETS = ('attn.qkv', 'attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.proj',
                'mlp.fc1', 'mlp.fc2', 'mlp.w1', 'mlp.w2', 'mlp.w3')


def add_lora(vit, rank, alpha):
    """LoRA on the linear layers of every block (LORA_TARGETS); the rest of the backbone is frozen."""
    for p in vit.parameters():
        p.requires_grad = False
    for blk in vit.blocks:
        for path in LORA_TARGETS:
            parent_name, name = path.split('.')
            parent = getattr(blk, parent_name)
            layer = getattr(parent, name, None)
            if isinstance(layer, nn.Linear):
                setattr(parent, name, LoRALinear(layer, rank, alpha))


# =========================================================
# TRACKER V6
# =========================================================
class TrackerV6(nn.Module):
    """
    One-stream ViT-B/16 tracker with temporal input. Pre-training of the ViT:
        backbone='videomae_v2'  VideoMAE V2 (video, self-supervised)
        backbone='mae'          image MAE, as OSTrack

        template 1   first-frame template                 (144 tokens)
        template 2   recent template, updated online      (144 tokens)
        previous     earlier frame(s), cut with the SAME window as the current
                     frame; the tokens inside the previous box are marked, so
                     the model sees where the target was   (576 tokens each)
        current      the frame to localise                 (576 tokens)

    Differences to FullTracker (sota_models_v4):
      * every frame goes through the PRE-TRAINED 2D patch embedding and position
        embedding (before: a new 3D convolution mixing two frames per token,
        trained from scratch, and new position embeddings)
      * the whole backbone is trained, with drop-path
      * extra frames are used as a second template and as marked motion
        context instead of being blended into the search tokens
      * OSTrack centre head: the box is an offset + size at the peak cell
        (before: every cell regressed the whole box in window coordinates)
      * early candidate elimination (OSTrack) on the search tokens
      * inputs are normalised with the ImageNet mean / std
    """

    def __init__(
        self,
        backbone='videomae_v2',
        search_size=None,
        template_size=None,
        num_prev=1,
        drop_path=0.1,
        ce_layers=None,
        keep_ratio=1.0,
        pretrained=True,
        grad_ckpt=False,
        lora_rank=0,
        lora_alpha=None
    ):
        super().__init__()

        # default input sizes: 384 / 192 px for patch 16 (24x24 / 12x12 tokens),
        # 378 / 196 px for the DINOv2 patch 14 (27x27 / 14x14 tokens)
        dinov2 = backbone.startswith('dinov2')
        self.search_size = search_size or (378 if dinov2 else 384)
        self.template_size = template_size or (196 if dinov2 else 192)
        search_size, template_size = self.search_size, self.template_size
        self.num_prev = num_prev
        self.keep_ratio = keep_ratio
        # recompute block activations in the backward pass (saves memory, for ViT-L)
        self.grad_ckpt = grad_ckpt

        self.backbone_name = backbone
        if backbone == 'mae':
            self.backbone = timm.create_model('vit_base_patch16_224.mae', pretrained=pretrained,
                                              num_classes=0, drop_path_rate=drop_path)
        elif backbone == 'videomae_v2':
            self.backbone = timm.create_model('vit_base_patch16_224', pretrained=False,
                                              num_classes=0, drop_path_rate=drop_path)
            if pretrained:
                load_videomae_v2(self.backbone)
        elif backbone == 'videomae_v2_large':
            # ViT-L/16: 24 blocks, width 1024, 16 heads
            self.backbone = timm.create_model('vit_large_patch16_224', pretrained=False,
                                              num_classes=0, drop_path_rate=drop_path)
            if pretrained:
                load_videomae_v2(self.backbone, repo='OpenGVLab/VideoMAEv2-Large')
        elif backbone in ('dinov2_b', 'dinov2_l'):
            # DINOv2 ViT-B/14 (as LoRAT, SPMTrack) or ViT-L/14; patch embedding,
            # blocks (with LayerScale) and final norm used unchanged
            name = {'dinov2_b': 'vit_base_patch14_dinov2.lvd142m',
                    'dinov2_l': 'vit_large_patch14_dinov2.lvd142m'}[backbone]
            self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0,
                                              drop_path_rate=drop_path)
        elif backbone == 'hivit_l':
            # HiViT-L / Fast-iTPN-L (as RELO, SUTrack): conv/MLP stem to 16 px tokens,
            # then 40 attention blocks of width 768 (hivit.py)
            from hivit import hivit_large
            weights = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   'pretrained', 'fast_itpn_large_1600e_1k.pt')
            self.backbone = hivit_large(drop_path_rate=drop_path,
                                        pretrained_path=weights if pretrained else None)
        elif backbone in ('dinov3_b', 'dinov3_l'):
            # DINOv3 ViT/16 (timm Eva): RoPE in every block instead of absolute position
            # embeddings, cls + 4 register tokens (kept, with their pre-trained values)
            name = {'dinov3_b': 'vit_base_patch16_dinov3.lvd1689m',
                    'dinov3_l': 'vit_large_patch16_dinov3.lvd1689m'}[backbone]
            self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0,
                                              drop_path_rate=drop_path)
        else:
            raise ValueError(f"unknown backbone {backbone}")
        self.backbone.patch_embed.strict_img_size = False
        # RoPE backbones (DINOv3): every image (template, frame) gets its own rotary grid
        # with coordinates normalised to [-1, 1], as in DINOv3 pre-training; the prefix
        # tokens (cls, registers) lead the sequence and get no rotation
        self.rope = getattr(self.backbone, 'rope', None)
        self.npt = self.backbone.num_prefix_tokens if self.rope is not None else 0

        # lora_rank > 0: the pre-trained ViT is frozen and only LoRA updates of its
        # linear layers are trained (with the head and the new embeddings)
        self.lora_rank = lora_rank
        if lora_rank > 0:
            add_lora(self.backbone, lora_rank, lora_alpha or lora_rank)

        # candidate elimination after 1/4, 1/2 and 3/4 of the blocks: (3, 6, 9) for
        # ViT-B, (6, 12, 18) for ViT-L
        depth = len(self.backbone.blocks)
        self.ce_layers = tuple(ce_layers) if ce_layers is not None else (depth // 4, depth // 2, 3 * depth // 4)

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.feat_sz = search_size // self.patch_size        # 24 (DINOv2: 27)
        self.z_feat_sz = template_size // self.patch_size    # 12 (DINOv2: 14)
        self.tokens_x = self.feat_sz ** 2                    # 576 (DINOv2: 729)
        self.tokens_z = self.z_feat_sz ** 2                  # 144 (DINOv2: 196)

        # position embeddings initialised from the pre-trained grid
        if self.rope is None:
            self.pos_embed_x = nn.Parameter(self._resize_pos_embed(self.feat_sz))
            self.pos_embed_z = nn.Parameter(self._resize_pos_embed(self.z_feat_sz))
        else:
            # (N, 2 * head_dim) sin / cos tables of the search and template grids
            self.register_buffer('rope_x', self.rope.get_embed(shape=(self.feat_sz, self.feat_sz)).float(),
                                 persistent=False)
            self.register_buffer('rope_z', self.rope.get_embed(shape=(self.z_feat_sz, self.z_feat_sz)).float(),
                                 persistent=False)

        # which input a token belongs to: template 1, template 2, previous
        # frames (oldest first), current frame
        self.type_embed = nn.Parameter(torch.zeros(3 + num_prev, 1, self.embed_dim))
        nn.init.trunc_normal_(self.type_embed, std=0.02)

        # added to the previous-frame tokens that lie inside the previous box
        self.target_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.target_embed, std=0.02)

        # unused parts of the pre-trained model
        for p in [self.backbone.cls_token, self.backbone.pos_embed, getattr(self.backbone, 'reg_token', None)]:
            if p is not None:
                p.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # the template is cut at 2x the object size: its central half is the target
        g = self.z_feat_sz
        yy, xx = torch.meshgrid(torch.arange(g), torch.arange(g), indexing='ij')
        centre = (yy >= g // 4) & (yy < g - g // 4) & (xx >= g // 4) & (xx < g - g // 4)
        idx = centre.flatten().nonzero().squeeze(1)
        self.register_buffer('template_centre_idx', torch.cat([idx, idx + self.tokens_z]) + self.npt,
                             persistent=False)

        self.head = CenterHead(self.embed_dim)

    def _resize_pos_embed(self, grid):
        pos = self.backbone.pos_embed[:, 1:]  # drop cls
        dim = pos.shape[-1]
        orig = int(math.sqrt(pos.shape[1]))
        pos = pos.reshape(1, orig, orig, dim).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid, grid), mode='bicubic', align_corners=False)
        return pos.permute(0, 2, 3, 1).reshape(1, grid * grid, dim).detach().clone()

    def box_cell_mask(self, boxes):
        """boxes (B,4) normalised cx,cy,w,h -> (B, 576) cells of the search grid inside the box"""
        S = self.feat_sz
        ar = (torch.arange(S, device=boxes.device).float() + 0.5) / S
        cx, cy, w, h = [boxes[:, i, None] for i in range(4)]
        in_x = (ar[None] - cx).abs() <= torch.clamp(w / 2, min=0.5 / S)
        in_y = (ar[None] - cy).abs() <= torch.clamp(h / 2, min=0.5 / S)
        mask = (in_y[:, :, None] & in_x[:, None, :]).flatten(1)
        # a box of zero size means "previous position unknown": nothing is marked
        return mask & (boxes[:, 2:3] > 0) & (boxes[:, 3:4] > 0)

    @torch.no_grad()
    def merge_lora(self):
        """Fold the LoRA updates into the ViT weights (for tracking; no more training)."""
        for m in self.backbone.modules():
            if isinstance(m, LoRALinear):
                m.merge()
        return self

    def _embed(self, img):
        """patch embedding -> (B, N, D) (timm Eva with dynamic size returns NHWC)"""
        t = self.backbone.patch_embed(img)
        return t.flatten(1, 2) if t.dim() == 4 else t

    def template_to_search_attention(self, blk, tokens, len_z, rope=None):
        """Attention of the template-centre tokens to every search token: (B, Ns)"""
        attn = blk.attn
        B, N, C = tokens.shape

        # Computed in full precision OUTSIDE autocast on purpose: under autocast
        # the half-precision copy of a weight is cached, and a copy made here
        # (no gradient) would be reused by the block itself, which then gets no
        # gradient for its qkv weights.
        with torch.autocast('cuda', enabled=False):
            if hasattr(attn, 'qk'):     # HiViT: separate q / k projections
                q, k = attn.qk(blk.norm1(tokens.float()))
            else:
                qkv = attn.qkv(blk.norm1(tokens.float())).reshape(B, N, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
                q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
            if rope is not None:        # DINOv3: rotate the patch tokens as the block does
                n, half = self.npt, getattr(attn, 'rotate_half', False)
                q = torch.cat([q[:, :, :n], apply_rot_embed_cat(q[:, :, n:], rope, half=half)], dim=2)
                k = torch.cat([k[:, :, :n], apply_rot_embed_cat(k[:, :, n:], rope, half=half)], dim=2)

            q = q[:, :, self.template_centre_idx] * attn.scale
            a = (q @ k.transpose(-2, -1)).softmax(dim=-1)

        return a[..., len_z:].mean(dim=(1, 2))

    # =========================================================
    # FORWARD
    # =========================================================
    def forward(self, template, template2, search, prev_box):
        """
        template:  (B,3,192,192) first-frame template, values in [0,1]
        template2: (B,3,192,192) recent template
        search:    (B,1+num_prev,3,384,384) previous frame(s) then the current
                   frame, all cut with the same window
        prev_box:  (B,4) box of the target in the latest previous frame,
                   normalised cx,cy,w,h in the window (all zeros = unknown)
        """
        B, T = search.shape[:2]
        D = self.embed_dim
        rope = self.rope is not None

        z = self._embed((torch.cat([template, template2], dim=0) - self.mean) / self.std)  # (2B,144,D)
        if not rope:
            z = z + self.pos_embed_z
        z1, z2 = z[:B] + self.type_embed[0], z[B:] + self.type_embed[1]

        x = self._embed((search.flatten(0, 1) - self.mean) / self.std)                  # (B*T,576,D)
        if not rope:
            x = x + self.pos_embed_x
        x = x.view(B, T, self.tokens_x, D)
        x = x + self.type_embed[2:2 + T].view(1, T, 1, D)

        # mark where the target was in the latest previous frame
        if T > 1:
            mask = self.box_cell_mask(prev_box)                                         # (B,576)
            marked = x[:, T - 2] + self.target_embed * mask.unsqueeze(-1).to(x.dtype)
            x = torch.cat([x[:, :T - 2], marked.unsqueeze(1), x[:, T - 1:]], dim=1)

        npt = self.npt
        len_z = npt + 2 * self.tokens_z         # prefix tokens + templates: never eliminated
        group_len = [self.tokens_x] * T
        last_index = torch.arange(self.tokens_x, device=x.device)[None].expand(B, -1)

        prefix = []
        if rope:
            prefix = [self.backbone.cls_token.expand(B, -1, -1).to(z1.dtype)]
            if getattr(self.backbone, 'reg_token', None) is not None:
                prefix.append(self.backbone.reg_token.expand(B, -1, -1).to(z1.dtype))
        tokens = torch.cat(prefix + [z1, z2, x.flatten(1, 2)], dim=1)
        tokens = self.backbone.pos_drop(tokens)
        if rope:
            tokens = self.backbone.norm_pre(tokens)
            # rotary tables of the patch tokens: (N, 2hd), (B, 1, N, 2hd) after elimination
            rot = torch.cat([self.rope_z, self.rope_z] + [self.rope_x] * T, dim=0)
            blk_kw = {'rope': rot}
        else:
            rot, blk_kw = None, {}

        for i, blk in enumerate(self.backbone.blocks):

            eliminate = self.keep_ratio < 1.0 and i in self.ce_layers
            if eliminate:
                score = self.template_to_search_attention(blk, tokens, len_z, rot)

            if self.grad_ckpt and self.training:
                tokens = torch.utils.checkpoint.checkpoint(blk, tokens, use_reentrant=False, **blk_kw)
            else:
                tokens = blk(tokens, **blk_kw)

            # early candidate elimination: every frame keeps its best tokens
            if eliminate:
                kept, new_len, start = [tokens[:, :len_z]], [], len_z
                if rope:
                    if rot.dim() == 2:
                        rot = rot[None, None].expand(B, 1, -1, -1)
                    rkept = [rot[:, :, :len_z - npt]]
                for g, n in enumerate(group_len):
                    n_keep = max(1, int(math.ceil(self.keep_ratio * n)))
                    idx = score[:, start - len_z:start - len_z + n].topk(n_keep, dim=1).indices
                    idx = idx.sort(dim=1).values

                    kept.append(tokens[:, start:start + n].gather(1, idx[..., None].expand(-1, -1, D)))
                    if rope:
                        r = rot[:, :, start - npt:start - npt + n]
                        rkept.append(r.gather(2, idx[:, None, :, None].expand(-1, 1, -1, r.shape[-1])))
                    if g == T - 1:
                        last_index = last_index.gather(1, idx)

                    new_len.append(n_keep)
                    start += n
                tokens = torch.cat(kept, dim=1)
                group_len = new_len
                if rope:
                    rot = torch.cat(rkept, dim=2)
                    blk_kw = {'rope': rot}

        tokens = self.backbone.norm(tokens)

        # kept tokens of the current frame back on the 24x24 grid
        last = tokens[:, -group_len[-1]:]
        cur = torch.zeros(B, self.tokens_x, D, dtype=last.dtype, device=last.device)
        cur.scatter_(1, last_index[..., None].expand(-1, -1, D), last)
        feat = cur.transpose(1, 2).reshape(B, D, self.feat_sz, self.feat_sz)

        score_logits, size_map, offset_map = self.head(feat)

        return {
            'score_logits': score_logits,   # (B,1,24,24)
            'size_map': size_map,           # (B,2,24,24) w,h / window
            'offset_map': offset_map        # (B,2,24,24) in cell units
        }

    # =========================================================
    # DECODE BEST BOX
    # =========================================================
    @staticmethod
    def decode(out, hann=0.0):
        """
        Returns boxes (B,4) cx,cy,w,h normalised by the window, scores (B,)
        hann: strength of a Hann-window penalty used to pick the peak (0 = off)
        """
        score_map = out['score_logits'].float().sigmoid()
        B, _, Hm, Wm = score_map.shape
        flat = score_map.view(B, -1)

        if hann > 0:
            wy = torch.hann_window(Hm + 2, periodic=False, device=flat.device)[1:-1]
            wx = torch.hann_window(Wm + 2, periodic=False, device=flat.device)[1:-1]
            window = (wy[:, None] * wx[None, :]).view(1, -1)
            idx = (flat * ((1 - hann) + hann * window)).argmax(dim=1)
            scores = flat.gather(1, idx[:, None]).squeeze(1)
        else:
            scores, idx = flat.max(dim=1)

        ys = torch.div(idx, Wm, rounding_mode='trunc')
        xs = idx % Wm

        b = torch.arange(B, device=idx.device)
        off = out['offset_map'].float()[b, :, ys, xs]
        size = out['size_map'].float()[b, :, ys, xs]

        cx = (xs + off[:, 0]) / Wm
        cy = (ys + off[:, 1]) / Hm

        return torch.stack([cx, cy, size[:, 0], size[:, 1]], dim=1), scores


# =========================================================
# LOSS
# =========================================================
def cxcywh_to_xyxy(b):
    return torch.stack([
        b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
        b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    ], dim=1)


def paired_giou(a, b):
    """a, b: (N,4) xyxy -> (GIoU, IoU), each (N,)"""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)

    wh = (torch.min(a[:, 2:], b[:, 2:]) - torch.max(a[:, :2], b[:, :2])).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area_a + area_b - inter + 1e-7
    iou = inter / union

    wh_c = (torch.max(a[:, 2:], b[:, 2:]) - torch.min(a[:, :2], b[:, :2])).clamp(min=0)
    area_c = wh_c[:, 0] * wh_c[:, 1] + 1e-7

    return iou - (area_c - union) / area_c, iou


class TrackerLossV6(nn.Module):
    """
    Gaussian focal loss on the score map + L1 / GIoU on the box decoded at the
    true centre cell (weights 1 / 5 / 2, as OSTrack). Returns a tuple.
    """

    def __init__(self, focal_weight=1.0, l1_weight=5.0, giou_weight=2.0, presence_weight=0.0):
        super().__init__()
        self.focal_weight = focal_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        # binary cross-entropy on the PEAK of the score map (the tracker's score)
        # with the visible part of the target as target value (0 = off, as before)
        self.presence_weight = presence_weight

    @staticmethod
    def gaussian_target(boxes, map_sz):
        c = boxes[:, :2] * map_sz
        cell = c.long().clamp(0, map_sz - 1)

        # spread grows with the object size (in cells)
        sigma = (boxes[:, 2:] * map_sz / 6).clamp(min=0.7)

        ar = torch.arange(map_sz, device=boxes.device, dtype=torch.float32)
        gx = torch.exp(-(ar[None] - cell[:, 0:1].float()) ** 2 / (2 * sigma[:, 0:1] ** 2))
        gy = torch.exp(-(ar[None] - cell[:, 1:2].float()) ** 2 / (2 * sigma[:, 1:2] ** 2))

        return (gy[:, :, None] * gx[:, None, :]).unsqueeze(1), cell

    def forward(self, out, boxes, present=None):
        """
        boxes:   (B,4) cx,cy,w,h normalised by the window
        present: (B,) visible part of the target, 0..1: 1 = fully visible, 0 = not in
                 the window (score map must stay low, no box loss), in between =
                 partly covered (box loss kept; the presence loss aims at this
                 value); None = all present (original V6 training)
        """
        logits = out['score_logits'].float()
        B, _, S, _ = logits.shape
        present = torch.ones(B, device=logits.device) if present is None else present.float()
        has = present > 0

        heat, cell = self.gaussian_target(boxes, S)
        heat = heat * has.float().view(B, 1, 1, 1)

        # ---- focal loss (CenterNet); all-zero target where the target is absent
        p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = heat.eq(1).float()

        pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
        neg_loss = -torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * (1 - pos)
        loss_focal = (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)

        # ---- box at the true centre cell (present samples only)
        b = torch.arange(B, device=logits.device)
        cx_i, cy_i = cell[:, 0], cell[:, 1]
        off = out['offset_map'].float()[b, :, cy_i, cx_i]
        size = out['size_map'].float()[b, :, cy_i, cx_i]

        pred = torch.stack([(cx_i + off[:, 0]) / S, (cy_i + off[:, 1]) / S,
                            size[:, 0], size[:, 1]], dim=1)

        if has.any():
            loss_l1 = F.l1_loss(pred[has], boxes[has])
            giou, iou = paired_giou(cxcywh_to_xyxy(pred[has]), cxcywh_to_xyxy(boxes[has]))
            loss_giou = (1 - giou).mean()
            mean_iou = iou.mean().detach()
        else:
            # keeps every head parameter in the graph (DDP needs gradients for all)
            loss_l1 = loss_giou = pred.sum() * 0.0
            mean_iou = torch.zeros((), device=logits.device)

        total_loss = (self.focal_weight * loss_focal
                      + self.l1_weight * loss_l1
                      + self.giou_weight * loss_giou)

        if self.presence_weight > 0:
            peak = logits.flatten(1).max(dim=1).values
            total_loss = total_loss + self.presence_weight * F.binary_cross_entropy_with_logits(peak, present)

        return total_loss, loss_focal, loss_l1, loss_giou, mean_iou


# =========================================================
# EXPONENTIAL MOVING AVERAGE OF THE WEIGHTS
# =========================================================
class ModelEMA:
    """The averaged model is the one that is saved and used for tracking."""

    def __init__(self, model, decay=0.9998):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])
