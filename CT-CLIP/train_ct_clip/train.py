import argparse
import contextlib
import csv
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_ct_clip.dataset import build_split_dataset, collate_fn
from train_ct_clip.dataset_fmap import build_fmap_dataset, collate_fn as fmap_collate_fn
from train_ct_clip.dataset_cls import build_cls_dataset, collate_fn as cls_collate_fn
from train_ct_clip.models import (MLPModel, ACAModel, FVLMModel,
                                   SpatialTransformerModel, VISDBoostModel)



def cosine_lr_lambda(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps == 0:
        return 1.0
    if step < warmup_steps:
        return max(step / max(warmup_steps, 1), 1e-8)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model(cfg: dict, device: torch.device) -> nn.Module:
    model_type        = cfg['model_type']
    use_normal_normal = cfg.get('use_normal_normal', True)
    if model_type == 'mlp':
        return MLPModel(
            vis_in_dim        = cfg.get('vis_in_dim',      2048),
            text_in_dim       = cfg.get('text_dim',         512),
            proj_hidden_dim   = cfg.get('proj_hidden_dim',  512),
            proj_out_dim      = cfg.get('proj_out_dim',     256),
            temp_init         = cfg.get('temp_init',        0.07),
            use_normal_normal = use_normal_normal,
        ).to(device)
    elif model_type in ('aca_wo_scan', 'aca'):
        return ACAModel(
            vis_in_dim              = cfg.get('vis_in_dim',          2048),
            text_in_dim             = cfg.get('text_dim',             512),
            inter_hidden_dim        = cfg.get('inter_hidden_dim',    1024),
            inter_out_dim           = cfg.get('inter_out_dim',       1024),
            inter_num_layers        = cfg.get('inter_num_layers',       2),
            inter_num_heads         = cfg.get('inter_num_heads',        4),
            inter_dropout           = cfg.get('inter_dropout',        0.1),
            inter_use_slot_embed    = cfg.get('inter_use_slot_embed', True),
            proj_hidden_dim         = cfg.get('proj_hidden_dim',      512),
            proj_out_dim            = cfg.get('proj_out_dim',         256),
            temp_init               = cfg.get('temp_init',           0.07),
            use_report_mean_loss    = cfg.get('use_report_mean_loss',    False),
            report_mean_shared_text = cfg.get('report_mean_shared_text', False),
            use_normal_normal       = use_normal_normal,
        ).to(device)
    elif model_type == 'aca_wo_anatomy':
        return ACAModel(
            vis_in_dim              = cfg.get('vis_in_dim',          2048),
            text_in_dim             = cfg.get('text_dim',             512),
            inter_hidden_dim        = cfg.get('inter_hidden_dim',    1024),
            inter_out_dim           = cfg.get('inter_out_dim',       1024),
            inter_num_layers        = cfg.get('inter_num_layers',       2),
            inter_num_heads         = cfg.get('inter_num_heads',        4),
            inter_dropout           = cfg.get('inter_dropout',        0.1),
            inter_use_slot_embed    = cfg.get('inter_use_slot_embed', True),
            proj_hidden_dim         = cfg.get('proj_hidden_dim',      512),
            proj_out_dim            = cfg.get('proj_out_dim',         256),
            temp_init               = cfg.get('temp_init',           0.07),
            use_report_mean_loss    = True,
            report_mean_shared_text = True,
            skip_organ_loss         = True,
            use_normal_normal       = use_normal_normal,
        ).to(device)
    elif model_type == 'fvlm':
        return FVLMModel(
            ms_input_dim      = cfg.get('ms_input_dim',   3840),
            vision_width      = cfg.get('vision_width',   1024),
            embed_dim         = cfg.get('proj_out_dim',    256),
            text_dim          = cfg.get('text_dim',        512),
            num_heads         = cfg.get('fvlm_num_heads',    4),
            attn_dropout      = cfg.get('fvlm_attn_dropout', 0.1),
            temp_init         = cfg.get('temp_init',        0.07),
            use_normal_normal = use_normal_normal,
        ).to(device)
    elif model_type == 'spatial_transformer':
        return SpatialTransformerModel(
            num_tokens      = cfg.get('num_tokens',        49),
            token_in_dim    = cfg.get('token_in_dim',    2048),
            text_dim        = cfg.get('text_dim',         512),
            hidden_dim      = cfg.get('hidden_dim',      1024),
            num_layers      = cfg.get('num_layers',          4),
            num_heads       = cfg.get('num_heads',           8),
            dropout         = cfg.get('dropout',          0.1),
            proj_hidden_dim = cfg.get('proj_hidden_dim',  512),
            proj_out_dim    = cfg.get('proj_out_dim',     256),
            temp_init       = cfg.get('temp_init',       0.07),
            use_mean_pool   = cfg.get('use_mean_pool',   False),
        ).to(device)
    elif model_type == 'visd_boost':
        return VISDBoostModel(
            ms_input_dim      = cfg.get('ms_input_dim',   1024),
            vision_width      = cfg.get('vision_width',    256),
            embed_dim         = cfg.get('proj_out_dim',    256),
            text_dim          = cfg.get('text_dim',        512),
            num_heads         = cfg.get('num_heads',         4),
            attn_dropout      = cfg.get('attn_dropout',    0.1),
            vq_num_codes      = cfg.get('vq_num_codes',    512),
            vq_embed_dim      = cfg.get('vq_embed_dim',    768),
            vq_vae_depth      = cfg.get('vq_vae_depth',      2),
            vq_vae_heads      = cfg.get('vq_vae_heads',     16),
            vq_commitment     = cfg.get('vq_commitment',  0.25),
            temp_init         = cfg.get('temp_init',       0.07),
            use_normal_normal = use_normal_normal,
        ).to(device)
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            "Use 'mlp', 'aca_wo_scan', 'aca', 'aca_wo_anatomy', 'fvlm', "
            "'spatial_transformer', or 'visd_boost'."
        )



def run_epoch(model, loader, device, optimizer=None, scaler=None, scheduler=None,
              grad_clip=1.0, train=True, desc=''):
    model.train(train)
    total_loss   = 0.0
    total_active = 0
    n_batches    = 0

    autocast_ctx = (torch.amp.autocast('cuda')
                    if device.type == 'cuda' else contextlib.nullcontext())

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        if train:
            optimizer.zero_grad()

        no_grad_ctx = torch.no_grad() if not train else contextlib.nullcontext()
        with no_grad_ctx, autocast_ctx:
            loss, organ_losses, _, _ = model(batch, device)

        if loss is None:
            continue

        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

        total_loss   += loss.item()
        total_active += len(organ_losses)
        n_batches    += 1
        pbar.set_postfix(loss=f'{loss.item():.4f}', active=len(organ_losses))

    avg_loss   = total_loss   / max(n_batches, 1)
    avg_active = total_active / max(n_batches, 1)
    return avg_loss, avg_active



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--gpu',    type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get('seed', 100)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    output_dir = Path(cfg['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    ckpt_dir = output_dir / 'checkpoints'
    ckpt_dir.mkdir(exist_ok=True)

    # ── Dataset ──────────────────────────────────────────────────────────────
    splits_dir = Path(cfg['splits_dir'])
    print('Building dataset...')
    if cfg.get('model_type') == 'spatial_transformer':
        fmap_filename = cfg.get('fmap_filename', 'layer4_fmap.npy')
        pool_to_cfg   = cfg.get('pool_to', None)
        pool_to       = tuple(pool_to_cfg) if pool_to_cfg is not None else None
        train_dataset = build_fmap_dataset(
            cfg['fmap_dir'], cfg['report_text_dir'], splits_dir / 'train.txt',
            fmap_filename, pool_to=pool_to)
        val_dataset   = build_fmap_dataset(
            cfg['fmap_dir'], cfg['report_text_dir'], splits_dir / 'val.txt',
            fmap_filename, pool_to=pool_to)
        batch_collate_fn     = fmap_collate_fn
        val_batch_collate_fn = fmap_collate_fn
    elif cfg.get('dataset_type') == 'cls':
        restrict_slots = cfg.get('restrict_organ_slots', None)
        train_dataset = build_cls_dataset(
            cfg['packed_dir'], cfg['report_text_dir'], splits_dir / 'train.txt',
            restrict_slots=restrict_slots)
        val_dataset   = build_cls_dataset(
            cfg['packed_dir'], cfg['report_text_dir'], splits_dir / 'val.txt',
            restrict_slots=restrict_slots)
        batch_collate_fn     = cls_collate_fn
        val_batch_collate_fn = cls_collate_fn
    else:
        restrict_slots = cfg.get('restrict_organ_slots', None)
        train_dataset = build_split_dataset(cfg['packed_dir'], splits_dir / 'train.txt',
                                            restrict_slots=restrict_slots)
        val_dataset   = build_split_dataset(cfg['packed_dir'], splits_dir / 'val.txt',
                                            restrict_slots=restrict_slots)
        batch_collate_fn     = collate_fn
        val_batch_collate_fn = collate_fn
    print(f'  Train: {len(train_dataset)} | Val: {len(val_dataset)}')

    train_loader = DataLoader(
        train_dataset,
        batch_size  = cfg.get('batch_size', 64),
        shuffle     = True,
        num_workers = cfg.get('num_workers', 8),
        pin_memory  = True,
        collate_fn  = batch_collate_fn,
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = cfg.get('batch_size', 64),
        shuffle     = False,
        num_workers = cfg.get('num_workers', 8),
        pin_memory  = True,
        collate_fn  = val_batch_collate_fn,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, device)

    # Phase-aware setup for visd_boost: load checkpoint, set phase, freeze params
    if cfg.get('model_type') == 'visd_boost':
        phase = cfg.get('phase', 'contrastive')
        model.configure_phase(phase)

        pretrained = cfg.get('pretrained')
        if pretrained:
            ckpt = torch.load(pretrained, map_location=device)
            missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
            print(f'Loaded pretrained checkpoint: {pretrained}')
            if missing:
                print(f'  Missing keys ({len(missing)}): expected for newly added phase params')
            if unexpected:
                print(f'  Unexpected keys ({len(unexpected)})')

        if phase == 'vqvae':
            for p in model._alignment_params():
                p.requires_grad_(False)
            for p in model._vqvae_params():
                p.requires_grad_(True)
            print('Phase vqvae: alignment head frozen, VQ-VAE trainable')
        elif phase == 'finetune':
            for p in model._vqvae_params():
                p.requires_grad_(False)
            for p in model.token_proj_main.parameters():
                p.requires_grad_(False)
            for p in model.token_proj_ctx.parameters():
                p.requires_grad_(False)
            print('Phase finetune: VQ-VAE + token_proj frozen, fusion head trainable')

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model: {cfg["model_type"]}  |  Trainable params: {n_params:,}')

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr           = cfg.get('lr', 1e-4),
        weight_decay = cfg.get('weight_decay', 0.05),
    )

    epochs       = cfg.get('epochs', 50)
    total_steps  = epochs * len(train_loader)
    warmup_steps = int(cfg.get('warmup_frac', 0.05) * total_steps)
    # Dummy step so optimizer._step_count >= 1 before LambdaLR.__init__ calls scheduler.step()
    optimizer.step()
    optimizer.zero_grad()
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr_lambda(step, total_steps, warmup_steps),
    )

    scaler   = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    grad_clip = cfg.get('grad_clip', 1.0)
    patience  = cfg.get('patience', 5)

    # ── Log file ──────────────────────────────────────────────────────────────
    log_path = log_dir / 'train_log.csv'
    log_file = open(log_path, 'w', newline='')
    writer   = csv.writer(log_file)
    writer.writerow(['epoch', 'train_loss', 'train_active', 'val_loss', 'val_active', 'lr'])

    best_val_loss    = float('inf')
    patience_counter = 0

    print(f'\nStarting training: {epochs} epochs, {len(train_loader)} batches/epoch')

    for epoch in range(1, epochs + 1):
        train_loss, train_active = run_epoch(
            model, train_loader, device,
            optimizer=optimizer, scaler=scaler, scheduler=scheduler,
            grad_clip=grad_clip, train=True,
            desc=f'Epoch {epoch}/{epochs} train',
        )

        val_loss, val_active = run_epoch(
            model, val_loader, device, train=False,
            desc=f'Epoch {epoch}/{epochs} val',
        )

        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch {epoch:3d}/{epochs} | '
              f'train {train_loss:.4f} ({train_active:.1f} organs) | '
              f'val {val_loss:.4f} ({val_active:.1f} organs) | '
              f'lr {current_lr:.2e}')

        writer.writerow([epoch, f'{train_loss:.6f}', f'{train_active:.2f}',
                         f'{val_loss:.6f}', f'{val_active:.2f}', f'{current_lr:.6e}'])
        log_file.flush()

        if epoch % cfg.get('save_every', 10) == 0:
            torch.save({'epoch': epoch, 'model': model.state_dict()},
                       ckpt_dir / f'epoch_{epoch:03d}.pt')

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save({'epoch': epoch, 'model': model.state_dict(),
                        'val_loss': val_loss},
                       ckpt_dir / 'best.pt')
            print(f'  ✓ New best val loss: {val_loss:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch} (patience={patience})')
                break

    log_file.close()
    print(f'\nDone. Best val loss: {best_val_loss:.4f}')
    print(f'Checkpoints: {ckpt_dir}')


if __name__ == '__main__':
    main()
