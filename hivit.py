"""
HiViT-L backbone (Fast-iTPN-L, Tian et al., TPAMI 2024), re-implemented for TrackerV6.

Weights: pretrained/fast_itpn_large_1600e_1k.pt (official 1600-epoch CLIP-L-distilled
pre-training on ImageNet-1K, github.com/sunsmarterjie/iTPN; the file SUTrack and RELO
start from). Same parameter names as the official modeling_finetune.py, so the
checkpoint loads directly.

    stem    conv 4x4 / 4 (192 ch) -> 2 ConvMLP blocks -> merge (384 ch, /8)
            -> 2 ConvMLP blocks -> merge (768 ch, /16)       per image, no attention
    main    40 blocks, width 768, 12 heads, separate q/k/v projections (q and v
            bias), SwiGLU MLP (hidden 2304) with sub-LN, LayerScale
    output  tokens of 16x16 px, like a ViT/16; absolute position grid 14x14

Differences to the official code (same function, needed here):
  * q/k/v projections are called as modules (q_bias / v_bias added after), so
    LoRA wrappers on them take effect (the official code uses F.linear on .weight)
  * scaled_dot_product_attention instead of an explicit fp32 attention matrix
  * interface of a timm ViT for TrackerV6: patch_embed(img) -> (B, N, D),
    pos_embed with a leading (unused) cls row, cls_token, pos_drop, blocks, norm
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

Norm = partial(nn.LayerNorm, eps=1e-6)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


# ---------------------------------------------------------------- stem (stages 1, 2)
class ConvMlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.act = nn.GELU()
        self.ffn_ln = Norm(hidden)
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.ffn_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.fc2(x)


class ConvMlpBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=3.0, drop_path=0.0):
        super().__init__()
        self.norm2 = Norm(dim)
        self.mlp = ConvMlp(dim, int(dim * mlp_ratio))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return x + self.drop_path(self.mlp(self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)))


class ConvPatchMerge(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = Norm(dim)
        self.reduction = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2)

    def forward(self, x):
        return self.reduction(self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))


class ConvPatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4)

    def forward(self, x):
        return self.proj(x)


class Stem(nn.Module):
    """image (B,3,H,W) -> tokens (B, H/16 * W/16, 768); plays the role of a ViT patch embedding"""

    def __init__(self, stem_blocks, embed):
        super().__init__()
        self.embed = embed
        self.stem_blocks = stem_blocks
        self.patch_size = (16, 16)
        self.strict_img_size = False

    def forward(self, x):
        x = self.embed(x)
        for blk in self.stem_blocks:
            x = blk(x)
        return x.flatten(2).transpose(1, 2)


# ---------------------------------------------------------------- main blocks (stage 3)
class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def _heads(self, t):
        B, N, _ = t.shape
        return t.reshape(B, N, self.num_heads, -1).transpose(1, 2)     # (B, H, N, hd)

    def qk(self, x):
        """queries and keys (B, H, N, hd), unscaled (for candidate elimination)"""
        return self._heads(self.q_proj(x) + self.q_bias), self._heads(self.k_proj(x))

    def forward(self, x):
        B, N, C = x.shape
        q, k = self.qk(x)
        v = self._heads(self.v_proj(x) + self.v_bias)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(dim, hidden)
        self.act = nn.SiLU()
        self.ffn_ln = Norm(hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.w3(self.ffn_ln(self.act(self.w1(x)) * self.w2(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=3.0, drop_path=0.0, init_values=0.1):
        super().__init__()
        self.norm1 = Norm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = Norm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        return x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))


# ---------------------------------------------------------------- backbone
class HiViT(nn.Module):
    def __init__(self, embed_dim=768, depth=40, num_heads=12, stem_depths=(2, 2),
                 mlp_ratio=3.0, bridge_mlp_ratio=3.0, drop_path_rate=0.0, pos_grid=14):
        super().__init__()
        self.embed_dim = self.num_features = embed_dim
        d4, d8 = embed_dim // 4, embed_dim // 2
        n_total = stem_depths[0] + stem_depths[1] + depth
        dpr = iter(torch.linspace(0, drop_path_rate, n_total).tolist())

        stem = [ConvMlpBlock(d4, bridge_mlp_ratio, next(dpr)) for _ in range(stem_depths[0])]
        stem.append(ConvPatchMerge(d4))
        stem += [ConvMlpBlock(d8, bridge_mlp_ratio, next(dpr)) for _ in range(stem_depths[1])]
        stem.append(ConvPatchMerge(d8))
        self.num_stem = len(stem)
        main = [Block(embed_dim, num_heads, mlp_ratio, next(dpr)) for _ in range(depth)]

        # checkpoint layout: blocks.0-5 = stem (here patch_embed.stem_blocks), blocks.6-45 = main
        self.patch_embed = Stem(nn.ModuleList(stem), ConvPatchEmbed(d4))
        self.blocks = nn.ModuleList(main)

        # (1, 1 + grid^2, D): row 0 stands for a cls token (HiViT has none; TrackerV6 drops it)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + pos_grid ** 2, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Identity()
        self.norm = Norm(embed_dim)

    def load_fast_itpn(self, path):
        """load the official Fast-iTPN checkpoint (backbone part; decoder / FPN ignored)"""
        torch.serialization.add_safe_globals([set])     # the file stores one python set
        ck = torch.load(path, map_location='cpu', weights_only=True)
        sd = ck.get('module', ck.get('model', ck))
        own = {}
        for k, v in sd.items():
            if k.startswith('blocks.'):
                i, rest = k.split('.', 2)[1:]
                i = int(i)
                if i < self.num_stem:
                    own[f'patch_embed.stem_blocks.{i}.{rest}'] = v
                else:
                    own[f'blocks.{i - self.num_stem}.{rest}'] = v
            elif k.startswith('patch_embed.'):
                own['patch_embed.embed.' + k[len('patch_embed.'):]] = v
            elif k.startswith('norm.'):
                own[k] = v
            elif k == 'pos_embed':
                own[k] = torch.cat([torch.zeros_like(v[:, :1]), v], dim=1)
        missing, unexpected = self.load_state_dict({k: v.float() for k, v in own.items()}, strict=False)
        missing = [k for k in missing if k != 'cls_token']
        assert not missing and not unexpected, (missing, unexpected)
        return self


def hivit_large(drop_path_rate=0.0, pretrained_path=None):
    m = HiViT(embed_dim=768, depth=40, num_heads=12, stem_depths=(2, 2),
              mlp_ratio=3.0, bridge_mlp_ratio=3.0, drop_path_rate=drop_path_rate)
    if pretrained_path:
        m.load_fast_itpn(pretrained_path)
    return m
