"""
Trains the DINOv2 global redetector (global_redetector_d.GlobalRedetectorD,
DINOv2 ViT-B/14 + LoRA, 784 x 588 canvas, 196 px template) on GOT-10k + LaSOT +
TrackingNet with the samples of datasets_redetect_v3.py (those of v2 on a
rectangular canvas): the target visible (whole frame / local crop) or absent
(same video with the target occluded or out of view, a part of the frame without
it, another video of the same class, any other video).

    python main_train_redetector_d.py > models/redetector_d_train.log 2>&1
    REDET_GPUS=0,1,2,3 python main_train_redetector_d.py ...      # GPUs (default 0,1,2,3)

Stopping and running it again resumes from the last finished epoch.
Writes models/redetector_d.pth (last epoch, also used to resume),
models/redetector_d_ep<N>.pth every 10 epochs and models/redetector_d_best.pth (best AUC of present vs. same-scene absent + cut-out
+ same-class samples). Load with global_redetector_m.build_redetector(checkpoint).
"""
import os
import time
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, RandomSampler
from pathlib import Path

from datasets_redetect_v3 import RedetectDatasetV3 as RedetectDatasetV2, KINDS, NEG_KINDS
from global_redetector import paired_giou, cxcywh_to_xyxy
from global_redetector_d import GlobalRedetectorD, RedetectorLossD


# -------------------------
# SETTINGS
# -------------------------
gpus = [int(g) for g in os.environ.get('REDET_GPUS', '0,1,2,3').split(',')]
search_size, template_size = (784, 588), 196     # canvas width x height (56 x 42 tokens), template 14 x 14
BS = int(os.environ.get('REDET_BS', 12))         # per GPU
epochs = 100
samples_per_epoch = 64000
num_workers = 10                # per GPU
# LoRA (LoRAT recipe, as the DINOv2-L tracker): frozen ViT, rank 64 / alpha 64, one learning rate for
# LoRA and new parts, decay 0.1 on LoRA and weight matrices (0 on embeddings, biases, norms),
# warm-up 2 epochs, cosine to 1e-7, clipping 1.0; fp16 (V100) with a skip of non-finite steps
lora_rank, lora_alpha = 64, 64
lr = 1e-4
weight_decay = 0.1
warmup_epochs = 2
lr_min_factor = 1e-7 / 1e-4
grad_clip = 1.0
snapshot_every = 10
warmup_iters = 0
source_ratio = {'got10k': 1.0, 'lasot': 1.0, 'trackingnet': 1.0}
resume = True

output_dir = Path("models/")
checkpoint_path = output_dir / "redetector_d.pth"
best_path = output_dir / "redetector_d_best.pth"
cache_file = output_dir / "redetect_v2_index.pkl"

# quick test: REDET_SMOKE=1 python main_train_redetector_m.py
if os.environ.get("REDET_SMOKE"):
    epochs, samples_per_epoch, num_workers = 2, int(os.environ.get('REDET_SMOKE_SAMPLES', 96)), 4
    output_dir = Path(os.environ.get("REDET_SMOKE_DIR", "models_smoke_redet_d/"))
    checkpoint_path, best_path = output_dir / "redetector_d.pth", output_dir / "redetector_d_best.pth"


def roc_auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


@torch.no_grad()
def validate(model, loader, device):
    """presence AUC per kind of absent sample, for the presence token and for the score-map peak"""
    model.eval()
    pres, peak, kinds, ious = [], [], [], []
    for template, search, box, present, kind in loader:
        with torch.autocast('cuda'):
            out = model(template.to(device), search.to(device))
        pred, p = model.decode(out)
        _, iou = paired_giou(cxcywh_to_xyxy(pred.float().cpu()), cxcywh_to_xyxy(box))
        pres.append(p.float().cpu()); ious.append(iou); kinds.append(kind)
        peak.append(out['score_logits'].float().flatten(1).max(1).values.sigmoid().cpu())
    pres, peak, kinds, ious = torch.cat(pres), torch.cat(peak), torch.cat(kinds), torch.cat(ious)

    k = {name: kinds == i for i, name in enumerate(KINDS)}
    present = k['pos'] | k['pos_local']
    hard = k['absent'] | k['cutout'] | k['same_class']
    res = {'iou': ious[k['pos']].mean().item(), 'sr50': (ious[k['pos']] > 0.5).float().mean().item(),
           'iou_local': ious[k['pos_local']].mean().item(),
           'auc_hard': roc_auc(pres[present], pres[hard]), 'auc_hard_peak': roc_auc(peak[present], peak[hard])}
    for name in NEG_KINDS:
        res[f'auc_{name}'] = roc_auc(pres[present], pres[k[name]])
    for name in KINDS:
        res[f'score_{name}'] = pres[k[name]].mean().item() if k[name].any() else float('nan')
    return res


def fmt(v):
    return (f"IoU {v['iou']:.3f} (local {v['iou_local']:.3f}), SR50 {v['sr50']:.3f} | presence AUC hard "
            f"{v['auc_hard']:.4f} (peak only {v['auc_hard_peak']:.4f}; "
            + ", ".join(f"{n} {v['auc_' + n]:.4f}" for n in NEG_KINDS) + ") | presence "
            + ", ".join(f"{n} {v['score_' + n]:.2f}" for n in KINDS))


def lr_factor(it, total, warm):
    if it < warm:
        return (it + 1) / warm
    return lr_min_factor + (1 - lr_min_factor) * 0.5 * (1 + np.cos(np.pi * (it - warm) / max(1, total - warm)))


def main_worker(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=2))
    device = f"cuda:{gpus[rank]}"
    torch.cuda.set_device(device)
    is_main = rank == 0

    dataset = RedetectDatasetV2('train', cache_file=str(cache_file), source_ratio=source_ratio,
                                imgsz_template=template_size, imgsz_search=search_size)
    loader = DataLoader(dataset, batch_size=BS, num_workers=num_workers, drop_last=True, pin_memory=True,
                        persistent_workers=True,
                        sampler=RandomSampler(dataset, replacement=True, num_samples=samples_per_epoch // world_size))
    iters, total = len(loader), len(loader) * epochs
    warm = warmup_epochs * iters
    if is_main:
        val_dataset = RedetectDatasetV2('val', cache_file=str(cache_file), imgsz_template=template_size,
                                        imgsz_search=search_size)
        if os.environ.get("REDET_SMOKE"):
            val_dataset.items = val_dataset.items[::40]
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=num_workers)
        print(f"Train videos: " + ", ".join(f"{s} {len(ix)}" for s, ix in dataset.by_source.items())
              + f" | {len(val_dataset)} val samples | GPUs {gpus} | iterations per epoch {iters}", flush=True)

    model = GlobalRedetectorD(search_size=search_size, template_size=template_size,
                              lora_rank=lora_rank, lora_alpha=lora_alpha).to(device)
    criterion = RedetectorLossD()
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    decay = [p for n, p in trained if 'lora_' in n or (p.ndim >= 2 and not n.startswith('backbone.')
                                                        and 'embed' not in n and 'token' not in n)]
    ids = {id(p) for p in decay}
    groups = [{'params': decay, 'lr': lr, 'weight_decay': weight_decay},
              {'params': [p for n, p in trained if id(p) not in ids], 'lr': lr, 'weight_decay': 0.0}]
    if is_main:
        print(f"Trained parameters: {sum(p.numel() for _, p in trained) / 1e6:.1f} M of "
              f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M (LoRA rank {lora_rank})", flush=True)
    for g in groups:
        g['base_lr'] = g['lr']
    optimizer = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler('cuda')

    start_epoch, best_auc = 0, 0.0
    if resume and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scaler.load_state_dict(ck['scaler_state_dict'])
        start_epoch, best_auc = ck['epoch'] + 1, ck.get('best_auc', 0.0)
        if is_main:
            print(f"Resumed from epoch {ck['epoch']}", flush=True)
    ddp = DDP(model, device_ids=[gpus[rank]])
    n_skipped = 0

    for epoch in range(start_epoch, epochs):
        ddp.train()
        torch.manual_seed(1000 * epoch + rank)
        total_loss, t0 = 0.0, time.time()
        for it, (template, search, box, present, _) in enumerate(loader):
            f = lr_factor(epoch * iters + it, total, warm)
            for g in optimizer.param_groups:
                g['lr'] = g['base_lr'] * f
            template, search = template.to(device, non_blocking=True), search.to(device, non_blocking=True)
            box, present = box.to(device), present.to(device)
            with torch.autocast('cuda'):
                out = ddp(template, search)
            loss, parts = criterion(out, box, present)
            optimizer.zero_grad(set_to_none=True)
            bad = torch.tensor([0.0 if torch.isfinite(loss).item() else 1.0], device=device)
            dist.all_reduce(bad)
            if bad.item() > 0:
                n_skipped += 1
                if is_main:
                    print(f"Epoch {epoch}, Batch: {it}: non-finite loss, step skipped ({n_skipped} so far)", flush=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if is_main:
                total_loss += loss.item()
                if it % 200 == 0:
                    print(f"Epoch {epoch}, Batch: {it}, Batch_length: {iters}, Loss: {loss.item():.4f}, "
                          f"Focal: {parts['focal']:.4f}, Presence: {parts['presence']:.4f}, Peak: {parts['peak']:.4f}, "
                          f"L1: {parts['l1']:.4f}, GIoU: {parts['giou']:.4f}, IoU: {parts['iou']:.3f}, "
                          f"lr {optimizer.param_groups[-1]['lr']:.2e}", flush=True)

        if is_main:
            val = validate(model, val_loader, device)
            output_dir.mkdir(exist_ok=True)
            ck = {'epoch': epoch, 'arch': GlobalRedetectorD.arch, 'model_state_dict': model.state_dict(),
                  'search_size': list(search_size), 'template_size': template_size,
                  'lora_rank': lora_rank, 'lora_alpha': lora_alpha, 'val': val}
            if (epoch + 1) % snapshot_every == 0:
                torch.save(ck, output_dir / f"redetector_d_ep{epoch}.pth")
            if val['auc_hard'] > best_auc:
                best_auc = val['auc_hard']
                torch.save(ck, best_path)
            ck.update(optimizer_state_dict=optimizer.state_dict(), scaler_state_dict=scaler.state_dict(),
                      best_auc=best_auc)
            torch.save(ck, str(checkpoint_path) + ".tmp")
            os.replace(str(checkpoint_path) + ".tmp", checkpoint_path)
            print(f"Epoch {epoch}: Loss = {total_loss / iters:.4f}, time = {(time.time() - t0) / 60:.1f} min | "
                  f"VAL {fmt(val)} | best hard AUC {best_auc:.4f}", flush=True)
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29583")
    output_dir.mkdir(exist_ok=True)
    RedetectDatasetV2('train', cache_file=str(cache_file))     # index once, before the processes start
    GlobalRedetectorD(pretrained=True)                         # download the weights once
    mp.spawn(main_worker, args=(len(gpus),), nprocs=len(gpus), join=True)
