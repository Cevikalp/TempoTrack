"""
TempoTrack with a DINOv2 backbone on GOT-10k + LaSOT + TrackingNet + COCO:
    TT_DINO=b  DINOv2 ViT-B/14 (timm vit_base_patch14_dinov2.lvd142m, backbone of LoRAT
               and SPMTrack; 12 blocks, width 768)
    TT_DINO=l  DINOv2 ViT-L/14 (timm vit_large_patch14_dinov2.lvd142m; 24 blocks, width 1024)
The patch embedding, blocks (with LayerScale) and final norm are used unchanged; ViT-B is
fine-tuned, ViT-L is frozen and adapted with LoRA (rank 64 on qkv, proj, fc1, fc2 of every
block, as LoRAT; merged into the weights for tracking). Patch 14: templates 196 px (14x14 tokens), search frames 378 px (27x27 tokens),
1850 tokens in all. Same recipe as the ViT-L run (main_train_temp_track_all_datasets_L.py)
from epoch 0: drift-robust marks, samples without the target, partial occlusion, presence
loss; 300 epochs, keep ratio 1 -> 0.7 between epochs 30 and 75. As OSTrack, COCO 2014
train images are added as a fourth source with an equal share (datasets_coco.py: the
previous frame is the same image cut with a moved window).

    TT_DINO=b python main_train_temp_track_all_datasets_dinov2.py >> models/train_all_dinoB.log 2>&1
    TT_DINO=l python main_train_temp_track_all_datasets_dinov2.py >> models/train_all_dinoL.log 2>&1

Stopping and running it again resumes from the last finished epoch.

Writes (the other models are left untouched; <V> = B or L)
    models/model_epoch_all_dino<V>.pth / .json   averaged (EMA) weights of the last epoch
    models/model_best_all_dino<V>.pth / .json    best clean validation IoU
    models/checkpoint_all_dino<V>.pth            everything needed to resume

To track with the result:  V6_WEIGHTS=<...>/models/model_epoch_all_dino<V>  (main_kind 'full_v6';
the input sizes are read from the .json)

DINOv3 variant (2026-11-17): same recipe and data as the DINOv2 ViT-L LoRA model, only the
backbone changes to DINOv3 ViT-L/16 (timm vit_large_patch16_dinov3.lvd1689m; RoPE in every
block, each template / frame with its own rotary grid; cls + 4 register tokens kept frozen).
Templates 192 px, frames 384 px. LoRA rank 64 / alpha 64 on qkv, proj, fc1, fc2 (25.2M).
    python main_train_temp_track_all_datasets_dinov3.py >> models/train_all_dino3L.log 2>&1
"""
import os
import json
import math
import time
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, RandomSampler
from pathlib import Path

from datasets_v6 import GOT10kV6Dataset
from datasets_lasot import LaSOTV6Dataset, MixedDataset, scan_lasot
from datasets_trackingnet import TrackingNetV6Dataset
from datasets_coco import COCOV6Dataset
from sota_models_v6 import TrackerV6, TrackerLossV6, ModelEMA, paired_giou, cxcywh_to_xyxy


# -------------------------
# SETTINGS
# -------------------------
gpus = [0, 1, 2, 3]
BS = 16                         # per GPU (4 x 16 = 64 per step)
epochs = 250                    # ViT-B run: 400; ViT-L LoRA: 250 (was 300)
samples_per_epoch = 60000
num_workers = 10                # per GPU

# share of the samples taken from each dataset (as OSTrack: equal shares)
dataset_ratio = {'got10k': 1.0, 'lasot': 1.0, 'trackingnet': 1.0, 'coco': 1.0}

got10k_root = "data/got10k/train"
# GOT-10k validation (180 videos) and LaSOT held-out sequences (the last
# training sequence of every class, 70 videos) are kept out of training and give
# the VAL numbers printed every epoch. True: they are trained on too.
train_on_val = False
# The GOT-10k test videos in train_all are never trained on (their annotations
# do not follow the official targets); the 280 LaSOT test sequences and the
# TrackingNet TEST chunk are never read.

lasot_root = "data/LaSOT"
lasot_split = "data_specs/lasot_train_split.txt"    # the 1120 official training sequences

trackingnet_root = "data/TrackingNet"
trackingnet_chunks = [f"TRAIN_{k}" for k in range(12)]

coco_root = "data/coco"               # train2014 images + instances_train2014.json

# Previous box shown to the model (see GOT10kV6Dataset). ViT-L: from epoch 0.
# (ViT-B run: from epoch 140 on.) A fifth of the samples get the window AND the mark 1-1.8 object sizes
# away from the target (as after drifting onto a distractor) and a fifth get no
# mark. Epochs 0-139 used no 0.10 / wrong 0 / bad 0.25: the tracker learnt to
# follow the mark and lost the target for good on long LaSOT videos.
mark_shares = {'p_no_mark': 0.20, 'p_wrong_mark': 0.20, 'p_bad_mark': 0.15}

# Samples WITHOUT the target in the current frame (see GOT10kV6Dataset), added
# ViT-L: from epoch 0 (ViT-B run: from epoch 189 on). The score map must then stay low, so that the tracker's score
# says whether the target is there (template update, re-detection, lost state).
#   p_absent: frames labelled absent (LaSOT full occlusion / out of view, GOT-10k
#             absence), window and mark on the last box before the target vanished
#   p_out:    window placed so that the target is outside it (any dataset)
#   p_masked: the target in the current frame covered by a background patch taken
#             next to it (full occlusion inside its own scene; any dataset)
#   p_partial: part of the target covered by a background patch (target still
#             present, label kept: robustness to partial occlusion)
absent_shares = {'p_absent': 0.06, 'p_out': 0.05, 'p_masked': 0.06, 'p_partial': 0.10}
presence_weight = 1.0           # BCE on the peak of the score map: 1 present / 0 absent

variant = 'L'                   # DINOv3 ViT-L/16, frozen + LoRA (LoRAT recipe below)
backbone = 'dinov3_l'           # timm vit_large_patch16_dinov3.lvd1689m: RoPE, cls + 4 registers
tag = 'dino3L'                  # file names: model_epoch_*_dino3L
template_size, search_size = 192, 384   # 12x12 and 24x24 tokens of 16 px
grad_ckpt = True                # recompute activations in backward: 16 samples per GPU fit
num_prev = 1                    # previous frames given next to the current one
drop_path = 0.1
lora_rank = 64 if variant == 'L' else 0     # ViT-L: frozen + LoRA; ViT-B: full fine-tuning
lora_alpha = 64

lr_new = 4e-4                   # head and new embeddings
lr_backbone = 4e-5              # pre-trained ViT (as OSTrack: 10x smaller)
lr_lora = 4e-4                  # LoRA updates (start from zero: the rate of the new parts)
weight_decay = 1e-4
warmup_iters = 1000
grad_clip = 0.5
lr_min_factor = 0.02            # cosine ends at lr_min_factor * lr
ema_decay = 0.9998
warmup_epochs = 0               # >0: warm-up length in epochs (replaces warmup_iters)
wd_split = False                # True: weight decay only on LoRA and weight matrices (LoRAT)
snapshot_every = 0              # >0: keep a copy of the weights every N epochs
diverge_drop = 0.0              # >0: stop when clean val IoU falls this far below its best

if lora_rank > 0:
    # LoRAT recipe (2026-11-09; the first ViT-L LoRA run at 4e-4 diverged to NaN
    # at epoch 60): one rate for LoRA and new parts, decay 0.1 on LoRA and weight
    # matrices (0 on embeddings, biases, norms), warm-up 2 epochs, cosine to 1e-7,
    # clipping at 1.0. fp16 (V100 has no bf16) with safeguards.
    lr_new = lr_lora = 1e-4
    weight_decay = 0.1
    wd_split = True
    warmup_epochs = 2
    lr_min_factor = 1e-7 / 1e-4
    grad_clip = 1.0
    snapshot_every = 10
    diverge_drop = 0.15

# early candidate elimination (OSTrack): search tokens kept after blocks 3, 6, 9
ce_keep_ratio = 0.7
ce_start_epoch = 30             # nothing is dropped before this epoch
ce_full_epoch = 75              # keep ratio goes linearly 1.0 -> ce_keep_ratio until here

# the drift / absence validation sets (4 of the 7) run every val_extra_every epochs
val_extra_every = 5

# Fine-tuning from the GOT-10k-only DINOv3 model (user 2026-11-19) instead of starting
# from the pre-trained backbone: TT_INIT_FROM=models/model_epoch_got_dino3L.pth (EMA weights:
# LoRA, embeddings, head). Fresh optimiser, 1 warm-up epoch, cosine over TT_INIT_EPOCHS
# (default 120) epochs, keep ratio 0.7 from the start (where the GOT model ended).
# Writes model_epoch_all_dino3Lft* / checkpoint_all_dino3Lft.pth.
#   TT_INIT_FROM=models/model_epoch_got_dino3L.pth python main_train_temp_track_all_datasets_dinov3.py >> models/train_all_dino3Lft.log 2>&1
init_from = os.environ.get("TT_INIT_FROM")
if init_from:
    tag = tag + 'ft'
    epochs = int(os.environ.get("TT_INIT_EPOCHS", 120))
    warmup_epochs = 1
    ce_start_epoch = ce_full_epoch = 0

resume = True
output_dir = Path("models/")
checkpoint_path = output_dir / f"checkpoint_all_{tag}.pth"
got10k_cache = output_dir / "got10k_index_v5.pkl"
lasot_cache = output_dir / "lasot_index_train.pkl"
trackingnet_cache = output_dir / "trackingnet_index_train.pkl"
coco_cache = output_dir / "coco_index_train2014.pkl"
absent_cache = output_dir / "absent_frames.pkl"     # {video: frame ids with the target absent}

# quick test of the whole script: ALL_SMOKE=1 python main_train_temp_track_all_datasets.py
if os.environ.get("ALL_SMOKE"):
    epochs = int(os.environ.get("ALL_SMOKE_EPOCHS", 2))
    samples_per_epoch = int(os.environ.get("ALL_SMOKE_SAMPLES", 640))
    BS = int(os.environ.get("ALL_SMOKE_BS", BS))
    warmup_iters, warmup_epochs = 10, 0
    ce_start_epoch, ce_full_epoch = epochs - 1, epochs - 1
    output_dir = Path(f"models_smoke_all_{tag}/")
    checkpoint_path = output_dir / f"checkpoint_all_{tag}.pth"


def load_absent_frames():
    """{video name: frame ids with the target labelled absent}, GOT-10k + LaSOT"""
    import pickle
    import numpy as np
    from datasets_lasot import read_flags
    if absent_cache.exists():
        with open(absent_cache, 'rb') as f:
            return pickle.load(f)
    absent = {}
    for v in scan_lasot(lasot_root, lasot_split, lasot_cache):
        n = len(v['frames'])
        a = (read_flags(os.path.join(v['folder'], 'full_occlusion.txt'), n) > 0) | \
            (read_flags(os.path.join(v['folder'], 'out_of_view.txt'), n) > 0)
        if a.any():
            absent[v['name']] = np.where(a)[0].astype(np.int32)
    from datasets_v5 import scan_videos
    for v in scan_videos(got10k_root, got10k_cache):
        path = os.path.join(v['folder'], 'absence.label')
        if not v['name'].startswith('GOT-10k_Test') and os.path.exists(path):
            a = np.loadtxt(path).reshape(-1)[:len(v['frames'])] > 0
            if a.any():
                absent[v['name']] = np.where(a)[0].astype(np.int32)
    with open(absent_cache, 'wb') as f:
        pickle.dump(absent, f)
    return absent


def lasot_holdout():
    with open(lasot_split) as f:
        names = [l.strip() for l in f if l.strip()]
    last = {}
    for n in names:
        c, k = n.rsplit('-', 1)
        last[c] = max(last.get(c, 0), int(k))
    return [f"{c}-{k}" for c, k in sorted(last.items())]


def make_train_dataset():
    parts = {
        'got10k': GOT10kV6Dataset(got10k_root, split='train', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=got10k_cache,
                                  exclude_prefixes=('GOT-10k_Test',) if train_on_val
                                  else ('GOT-10k_Test', 'GOT-10k_Val')),
        'lasot': LaSOTV6Dataset(lasot_root, lasot_split, split='train', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=lasot_cache,
                                holdout_names=() if train_on_val else lasot_holdout()),
        'trackingnet': TrackingNetV6Dataset(trackingnet_root, trackingnet_chunks, num_prev=num_prev,
                                            imgsz_template=template_size, imgsz_search=search_size,
                                            cache_file=trackingnet_cache),
        'coco': COCOV6Dataset(coco_root, imgsz_template=template_size, imgsz_search=search_size,
                              num_prev=num_prev, cache_file=coco_cache),
    }
    absent = load_absent_frames()
    for d in parts.values():
        for k, val in {**mark_shares, **absent_shares}.items():
            setattr(d, k, val)
        d.absent_frames, d.return_present = absent, True
    names = [k for k in parts if dataset_ratio.get(k, 0) > 0]
    return MixedDataset([parts[k] for k in names], [dataset_ratio[k] for k in names]), {k: parts[k] for k in names}


def keep_ratio_at(epoch):
    if epoch < ce_start_epoch:
        return 1.0
    t = min(1.0, (epoch - ce_start_epoch + 1) / max(1, ce_full_epoch - ce_start_epoch + 1))
    return 1.0 - (1.0 - ce_keep_ratio) * t


def param_groups(model):
    backbone = [p for n, p in model.named_parameters() if n.startswith('backbone.') and p.requires_grad]
    new = [p for n, p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad]
    # with LoRA the only trained backbone parameters are the LoRA updates
    groups = [{'params': backbone, 'lr': lr_lora if lora_rank > 0 else lr_backbone},
              {'params': new, 'lr': lr_new}]
    if wd_split:
        decay = [p for n, p in model.named_parameters() if p.requires_grad and
                 ('lora_' in n or (p.ndim >= 2 and not n.startswith('backbone.') and 'embed' not in n))]
        ids = {id(p) for p in decay}
        rest = [p for n, p in model.named_parameters() if p.requires_grad and id(p) not in ids]
        groups = [{'params': decay, 'lr': lr_new, 'weight_decay': weight_decay},
                  {'params': rest, 'lr': lr_new, 'weight_decay': 0.0}]
    for g in groups:
        g['base_lr'] = g['lr']
    return groups


def lr_factor(it, total_iters, warm):
    if it < warm:
        return (it + 1) / warm
    progress = (it - warm) / max(1, total_iters - warm)
    return lr_min_factor + (1 - lr_min_factor) * 0.5 * (1 + math.cos(math.pi * progress))


# =========================================================
# VALIDATION: one tracking step per sample under test conditions
# =========================================================
@torch.no_grad()
def validate(model, loader, device):
    """Returns (statistics, scores of the samples with the target, scores of those without)"""
    model.eval()
    ious, scores, copy_ious, present = [], [], [], []

    for batch in loader:
        template, template2, search, prev_box, box = batch[:5]
        with torch.autocast('cuda'):
            out = model(template.to(device), template2.to(device), search.to(device), prev_box.to(device))

        pred, conf = model.decode(out)
        _, iou = paired_giou(cxcywh_to_xyxy(pred.float().cpu()), cxcywh_to_xyxy(box))
        ious.append(iou); scores.append(conf.float().cpu())
        # what simply repeating the previous box would give
        copy_ious.append(paired_giou(cxcywh_to_xyxy(prev_box), cxcywh_to_xyxy(box))[1])
        present.append(batch[5] > 0.5 if len(batch) > 5 else torch.ones(len(box), dtype=torch.bool))

    ious, scores, copy_ious, present = torch.cat(ious), torch.cat(scores), torch.cat(copy_ious), torch.cat(present)
    nan = float('nan')
    i = ious[present]
    stats = {'iou': i.mean().item() if len(i) else nan, 'sr50': (i > 0.5).float().mean().item() if len(i) else nan,
             'sr75': (i > 0.75).float().mean().item() if len(i) else nan,
             'score': scores[present].mean().item() if present.any() else nan,
             'score_absent': scores[~present].mean().item() if (~present).any() else nan,
             'copy_prev_iou': copy_ious[present].mean().item() if len(i) else nan, 'keep_ratio': model.keep_ratio}
    return stats, scores[present], scores[~present]


def presence_auc(pos, neg):
    """chance that a sample with the target scores higher than one without"""
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


# =========================================================
# ONE PROCESS PER GPU
# =========================================================
def main_worker(rank, world_size):
    # Long timeout: the other ranks wait while rank 0 validates; with the default
    # 10 min the watchdog killed the whole run when validation was slow (epoch 200).
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=2))
    device = f"cuda:{gpus[rank]}"
    torch.cuda.set_device(device)
    is_main = (rank == 0)

    # -------------------------
    # DATA
    # -------------------------
    dataset, parts = make_train_dataset()
    sampler = RandomSampler(dataset, replacement=True, num_samples=samples_per_epoch // world_size)
    loader = DataLoader(dataset, batch_size=BS, sampler=sampler, num_workers=num_workers,
                        drop_last=True, pin_memory=True, persistent_workers=True)
    iters_per_epoch = len(loader)
    total_iters = iters_per_epoch * epochs
    warm = warmup_epochs * iters_per_epoch if warmup_epochs > 0 else warmup_iters

    if is_main:
        val_sets = {
            'got10k': GOT10kV6Dataset(got10k_root, split='val', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=got10k_cache),
            'lasot': LaSOTV6Dataset(lasot_root, lasot_split, split='val', num_prev=num_prev, imgsz_template=template_size,
                                    imgsz_search=search_size, cache_file=lasot_cache, holdout_names=lasot_holdout()),
        }
        # the same samples with the window and the mark on the wrong place: can
        # the model still find the target after a drift? (not used for "best")
        for k in list(val_sets):
            d = GOT10kV6Dataset(got10k_root, split='val', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=got10k_cache) \
                if k == 'got10k' else LaSOTV6Dataset(lasot_root, lasot_split, split='val', num_prev=num_prev, imgsz_template=template_size,
                                                     imgsz_search=search_size, cache_file=lasot_cache, holdout_names=lasot_holdout())
            d.val_mark = 'wrong'
            val_sets[k + '_drift'] = d
        # without the target: LaSOT frames labelled absent (held-out videos that
        # have such frames) and GOT-10k windows that do not contain the target
        absent = load_absent_frames()
        d = LaSOTV6Dataset(lasot_root, lasot_split, split='val', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=lasot_cache,
                           holdout_names=lasot_holdout())
        d.videos = [v for v in d.videos if v['name'] in absent]
        d.val_mark = 'absent'
        val_sets['lasot_absent'] = d
        d = GOT10kV6Dataset(got10k_root, split='val', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=got10k_cache)
        d.val_mark = 'out'
        val_sets['got10k_out'] = d
        d = GOT10kV6Dataset(got10k_root, split='val', num_prev=num_prev, imgsz_template=template_size, imgsz_search=search_size,
                                  cache_file=got10k_cache)
        d.val_mark = 'masked'
        val_sets['got10k_masked'] = d
        for d in val_sets.values():
            d.absent_frames, d.return_present = absent, True
        val_loaders = {k: DataLoader(d, batch_size=32, shuffle=False, num_workers=num_workers)
                       for k, d in val_sets.items()}
        total_ratio = sum(dataset_ratio[k] for k in parts)
        print(f"Backbone: {backbone}" + (f", frozen + LoRA rank {lora_rank}" if lora_rank else ""), flush=True)
        print("Train videos: " + ", ".join(f"{k} {len(d.videos)} ({dataset_ratio[k] / total_ratio:.0%} of the samples)"
                                           for k, d in parts.items()), flush=True)
        print("Val videos: " + ", ".join(f"{k} {len(d.videos)}" for k, d in val_sets.items())
              + f" ({'also trained on' if train_on_val else 'held out'}), GPUs: {world_size}, "
              f"iterations per epoch: {iters_per_epoch}", flush=True)

    # -------------------------
    # MODEL
    # -------------------------
    model = TrackerV6(backbone=backbone, num_prev=num_prev, drop_path=drop_path, keep_ratio=1.0,
                      search_size=search_size, template_size=template_size, grad_ckpt=grad_ckpt,
                      lora_rank=lora_rank, lora_alpha=lora_alpha).to(device)
    if is_main:
        print(f"Trained parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M "
              f"of {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)

    optimizer = torch.optim.AdamW(param_groups(model), weight_decay=weight_decay)
    scaler = torch.amp.GradScaler('cuda')
    criterion = TrackerLossV6(presence_weight=presence_weight)
    ema = ModelEMA(model, decay=ema_decay) if is_main else None

    start_epoch, best_iou, peak_iou = 0, 0.0, 0.0
    if resume and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        # learning rates come from the settings above, not from the checkpoint
        for g, fresh in zip(optimizer.param_groups, param_groups(model)):
            g['base_lr'] = fresh['base_lr']
        scaler.load_state_dict(ck['scaler_state_dict'])
        start_epoch, best_iou = ck['epoch'] + 1, ck['best_iou']
        if is_main:
            ema.ema.load_state_dict(ck['ema_state_dict'])
            ema.updates = ck['ema_updates']
            print(f"Resumed from epoch {ck['epoch']}", flush=True)
    elif init_from:
        sd = torch.load(init_from, map_location='cpu', weights_only=True)
        model.load_state_dict(sd)               # strict: same architecture as the GOT model
        if is_main:
            ema.ema.load_state_dict(sd)
            print(f"Initialised from {init_from} ({epochs} epochs, fresh optimiser)", flush=True)

    ddp_model = DDP(model, device_ids=[gpus[rank]])

    # -------------------------
    # TRAIN
    # -------------------------
    for epoch in range(start_epoch, epochs):
        ddp_model.train()
        torch.manual_seed(1000 * epoch + rank)

        model.keep_ratio = keep_ratio_at(epoch)
        if is_main:
            ema.ema.keep_ratio = model.keep_ratio

        total_loss, total_iou, t0 = 0.0, 0.0, time.time()
        n_skipped = 0

        for idx, (template, template2, search, prev_box, box, present) in enumerate(loader):

            it = epoch * iters_per_epoch + idx
            f = lr_factor(it, total_iters, warm)
            for g in optimizer.param_groups:
                g['lr'] = g['base_lr'] * f

            template = template.to(device, non_blocking=True)
            template2 = template2.to(device, non_blocking=True)
            search = search.to(device, non_blocking=True)
            prev_box = prev_box.to(device, non_blocking=True)
            box = box.to(device, non_blocking=True)
            present = present.to(device, non_blocking=True)

            with torch.autocast('cuda'):
                out = ddp_model(template, template2, search, prev_box)

            loss, loss_focal, loss_l1, loss_giou, iou = criterion(out, box, present)

            optimizer.zero_grad(set_to_none=True)
            # skip the step on every GPU when the loss is not finite on any of them
            bad = torch.tensor([0.0 if torch.isfinite(loss).item() else 1.0], device=device)
            dist.all_reduce(bad)
            if bad.item() > 0:
                n_skipped += 1
                if is_main:
                    print(f"Epoch {epoch}, Batch: {idx}: non-finite loss, step skipped ({n_skipped} so far)", flush=True)
                if n_skipped > 200:
                    break
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if is_main:
                ema.update(model)
                total_loss += loss.item()
                total_iou += iou.item()
                if idx % 100 == 0:
                    print(f"Epoch {epoch}, Batch: {idx}, Batch_Length: {iters_per_epoch}, "
                          f"Loss = {loss.item():.4f}, Focal = {loss_focal.item():.4f}, "
                          f"L1 = {loss_l1.item():.4f}, GIoU = {loss_giou.item():.4f}, "
                          f"IoU = {iou.item():.3f}, keep = {model.keep_ratio:.3f}, "
                          f"lr = {optimizer.param_groups[-1]['lr']:.2e}", flush=True)

        # -------------------------
        # END OF EPOCH (first process only)
        # -------------------------
        if is_main:
            val, pos_scores, neg_scores = {}, {}, {}
            extra = (epoch + 1) % val_extra_every == 0 or epoch == epochs - 1
            for k, l in val_loaders.items():
                if k in ('got10k', 'lasot') or extra:
                    val[k], pos_scores[k], neg_scores[k] = validate(ema.ema, l, device)
            # does the score separate "target in the window" from "target not there"?
            for k, ref in (('lasot_absent', 'lasot'), ('got10k_out', 'got10k'), ('got10k_masked', 'got10k')):
                if k in val:
                    val[k]['auc_presence'] = presence_auc(pos_scores[ref], neg_scores[k])
            val_iou = (val['got10k']['iou'] + val['lasot']['iou']) / 2  # clean samples, as before epoch 140
            if math.isnan(val_iou):
                val_iou = 0.0
            peak_iou = max(peak_iou, val_iou)

            output_dir.mkdir(exist_ok=True)
            info = {'epoch': epoch, 'backbone': backbone, 'keep_ratio': model.keep_ratio, 'num_prev': num_prev,
                    'search_size': search_size, 'template_size': template_size,
                    'lora_rank': lora_rank, 'lora_alpha': lora_alpha,
                    'datasets': list(parts), 'train_on_val': train_on_val, 'val': val}

            torch.save(ema.ema.state_dict(), output_dir / f"model_epoch_all_{tag}.pth")
            with open(output_dir / f"model_epoch_all_{tag}.json", "w") as fjson:
                json.dump(info, fjson)

            if snapshot_every > 0 and (epoch + 1) % snapshot_every == 0:
                torch.save(ema.ema.state_dict(), output_dir / f"model_epoch_all_{tag}_ep{epoch}.pth")
                with open(output_dir / f"model_epoch_all_{tag}_ep{epoch}.json", "w") as fjson:
                    json.dump(info, fjson)

            # "best" only among epochs trained with the final keep ratio
            if model.keep_ratio <= ce_keep_ratio + 1e-6 and val_iou > best_iou:
                best_iou = val_iou
                torch.save(ema.ema.state_dict(), output_dir / f"model_best_all_{tag}.pth")
                with open(output_dir / f"model_best_all_{tag}.json", "w") as fjson:
                    json.dump(info, fjson)

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'ema_state_dict': ema.ema.state_dict(),
                'ema_updates': ema.updates,
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_iou': best_iou,
                'val': val
            }, str(checkpoint_path) + ".tmp")
            os.replace(str(checkpoint_path) + ".tmp", checkpoint_path)

            print(f"Epoch {epoch}: Loss = {total_loss/iters_per_epoch:.4f}, "
                  f"train IoU = {total_iou/iters_per_epoch:.4f}, "
                  f"time = {(time.time()-t0)/60:.1f} min, keep ratio = {model.keep_ratio:.3f} | "
                  + " | ".join(f"VAL {k}: IoU = {v['iou']:.4f}, SR50 = {v['sr50']:.4f}, SR75 = {v['sr75']:.4f}, "
                               f"score = {v['score']:.3f} (previous box: {v['copy_prev_iou']:.4f})"
                               if 'auc_presence' not in v else
                               f"VAL {k}: score without target = {v['score_absent']:.3f}, "
                               f"presence AUC = {v['auc_presence']:.4f}"
                               for k, v in val.items())
                  + f" | mean VAL IoU = {val_iou:.4f} (best {best_iou:.4f})", flush=True)

        # stop on divergence: too many skipped steps, or val IoU far below its peak
        stop = torch.tensor([0.0], device=device)
        if n_skipped > 200:
            stop[0] = 1.0
        if is_main and diverge_drop > 0 and val_iou < peak_iou - diverge_drop:
            stop[0] = 1.0
        dist.all_reduce(stop)
        if stop.item() > 0:
            if is_main:
                print(f"STOPPED at epoch {epoch}: training diverged (skipped steps {n_skipped}, "
                      f"val IoU {val_iou:.4f}, peak {peak_iou:.4f}). Use the last snapshot "
                      f"model_epoch_all_{tag}_ep*.pth.", flush=True)
            break

    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29584")
    output_dir.mkdir(exist_ok=True)

    # build the video indexes and download the pre-trained weights once,
    # before the processes start
    make_train_dataset()
    TrackerV6(backbone=backbone, num_prev=num_prev, search_size=search_size, template_size=template_size)

    mp.spawn(main_worker, args=(len(gpus),), nprocs=len(gpus), join=True)
