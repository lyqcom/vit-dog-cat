#!/usr/bin/env python3
"""两阶段微调 timm ViT 进行猫狗二分类。

阶段一（线性探测）：冻结骨干，仅训练分类头，快速稳定地校准头部。
阶段二（全量微调）：解冻全部参数，使用小学习率 + 余弦退火 + MixUp/CutMix + EMA。
按验证集 ROC-AUC 保存最佳权重，并自动计算最优决策阈值。
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms import InterpolationMode

NUM_CLASSES = 2


def get_data_cfg(model):
    """兼容新旧 timm：新版本用 resolve_model_data_config，旧版本用 resolve_data_config。"""
    try:
        from timm.data import resolve_model_data_config
        return resolve_model_data_config(model)
    except ImportError:
        from timm.data import resolve_data_config
        return resolve_data_config({}, model=model)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size, mean, std, randaug_mag, erasing_p):
    resample = InterpolationMode.BICUBIC
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), interpolation=resample),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=randaug_mag, interpolation=resample),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=erasing_p, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(round(img_size / 0.875)), interpolation=resample),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def build_model(args, device):
    model = timm.create_model(
        args.model,
        pretrained=args.pretrained and not bool(args.init_from),
        num_classes=NUM_CLASSES,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
    )
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu")
        sd = ckpt.get("model", ckpt)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        msg = model.load_state_dict(sd, strict=False)
        print(f"[init] 加载 {args.init_from} -> {msg}")
    return model.to(device)


def set_trainable(model, unfreeze: bool):
    for name, param in model.named_parameters():
        param.requires_grad = unfreeze or name.startswith("head")


def make_optimizer(model, lr, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
    )


def make_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio):
    def fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, progress)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, mixup_fn,
                    grad_accum, clip_grad, amp_dtype, use_amp, ema):
    model.train()
    total_loss, seen = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for step, (images, target) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        # timm 的 Mixup 要求 batch 内样本数为偶数；兜底处理奇数 batch
        if mixup_fn is not None and images.size(0) % 2 != 0:
            if images.size(0) == 1:
                continue
            images, target = images[:-1], target[:-1]
        if mixup_fn is not None:
            images, target = mixup_fn(images, target)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, target)

        scaler.scale(loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        total_loss += loss.item() * images.size(0)
        seen += images.size(0)
    return total_loss / max(1, seen)


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, use_amp, tta=False):
    model.eval()
    probs_list, labels_list = [], []
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            if tta:
                logits = 0.5 * (logits + model(torch.flip(images, dims=[3])))
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        probs_list.append(probs)
        labels_list.append(target.numpy())

    y_prob = np.concatenate(probs_list)
    y_true = np.concatenate(labels_list)
    pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    best_thr = float(thr[np.argmax(tpr - fpr)])
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "acc": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "cm": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "threshold": best_thr,
    }


def save_checkpoint(path: Path, model, meta: dict):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": state, **meta}, path)


def run_stage(cfg, stage_name, model, train_loader, val_loader, device, amp_dtype, use_amp,
              best_state, log_rows, data_cfg):
    unfreeze = stage_name == "full"
    set_trainable(model, unfreeze)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== 阶段 {stage_name}：可训练参数 {n_trainable:,} ===")

    lr = cfg.lr if unfreeze else cfg.head_lr
    epochs = cfg.epochs if unfreeze else cfg.head_epochs
    warmup_epochs = cfg.warmup_epochs if unfreeze else 0
    weight_decay = cfg.weight_decay if unfreeze else 0.01

    optimizer = make_optimizer(model, lr, weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = make_scheduler(optimizer, warmup_epochs * steps_per_epoch, total_steps, cfg.min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    mixup_fn = None
    if unfreeze and not cfg.no_mixup:
        mixup_fn = Mixup(
            mixup_alpha=cfg.mixup_alpha,
            cutmix_alpha=cfg.cutmix_alpha,
            prob=0.5,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=cfg.label_smoothing,
            num_classes=NUM_CLASSES,
        )
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    # EMA 只在全量微调阶段启用（分类头阶段步数太少，EMA 会明显滞后）
    ema = ModelEmaV2(model, decay=cfg.ema_decay) if (unfreeze and cfg.ema_decay > 0) else None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device,
                               mixup_fn, cfg.grad_accum, cfg.clip_grad, amp_dtype, use_amp, ema)
        scheduler.step()

        metrics = evaluate(model, val_loader, device, amp_dtype, use_amp, tta=cfg.tta)
        eval_model = model
        if ema is not None:
            ema_metrics = evaluate(ema.module, val_loader, device, amp_dtype, use_amp, tta=cfg.tta)
            if ema_metrics["auc"] > metrics["auc"]:
                metrics, eval_model = ema_metrics, ema.module
                metrics["source"] = "ema"
            else:
                metrics["source"] = "raw"
        metrics.setdefault("source", "raw")

        row = {"stage": stage_name, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": loss, **metrics, "seconds": time.time() - t0}
        log_rows.append(row)
        print(f"[{stage_name}] ep {epoch:02d}/{epochs:02d} | loss {loss:.4f} | "
              f"auc {metrics['auc']:.5f} | acc {metrics['acc']:.4f} | "
              f"f1 {metrics['f1']:.4f} | thr {metrics['threshold']:.3f} | "
              f"{metrics.get('source', 'raw')} | {row['seconds']:.1f}s", flush=True)

        if metrics["auc"] > best_state["auc"]:
            best_state["auc"] = metrics["auc"]
            meta = {
                "arch": cfg.model,
                "img_size": cfg.img_size,
                "mean": data_cfg["mean"],
                "std": data_cfg["std"],
                "class_to_idx": {"cat": 0, "dog": 1},
                "auc": metrics["auc"],
                "acc": metrics["acc"],
                "f1": metrics["f1"],
                "threshold": metrics["threshold"],
                "confusion_matrix": metrics["cm"],
                "epoch": epoch,
                "stage": stage_name,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()},
            }
            save_checkpoint(cfg.out_dir / "best.pt", eval_model, meta)
            (cfg.out_dir / "best_metrics.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"  -> 新最佳 AUC={metrics['auc']:.5f}，已保存 {cfg.out_dir / 'best.pt'}")

    save_checkpoint(cfg.out_dir / "last.pt", model, {"arch": cfg.model, "stage": stage_name})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data/split", help="prepare_data.py 的输出目录")
    ap.add_argument("--out-dir", default="./runs/vit_catdog", help="输出目录")
    ap.add_argument("--model", default="vit_base_patch16_224.augreg_in21k_ft_in1k")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=True)
    ap.add_argument("--init-from", default="", help="从已有 best.pt 加载权重后重新训练")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)

    # 阶段一：分类头
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    # 阶段二：全量微调
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--drop-rate", type=float, default=0.0)
    ap.add_argument("--drop-path-rate", type=float, default=0.1)
    ap.add_argument("--randaug-mag", type=int, default=7)
    ap.add_argument("--erasing-p", type=float, default=0.1)
    ap.add_argument("--mixup-alpha", type=float, default=0.2)
    ap.add_argument("--cutmix-alpha", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--no-mixup", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="<=0 关闭 EMA")
    ap.add_argument("--tta", action="store_true", help="验证时额外做水平翻转 TTA")
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    cfg = ap.parse_args()

    set_seed(cfg.seed)
    cfg.out_dir = Path(cfg.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp)
    use_amp = device.type == "cuda" and amp_dtype is not None
    if device.type == "cuda" and cfg.amp == "bf16" and not torch.cuda.is_bf16_supported():
        amp_dtype, use_amp = torch.float16, True
        print("[warn] 当前 GPU 不支持 bf16，自动切换为 fp16")
    print(f"device={device} | amp={cfg.amp if use_amp else 'off'} | model={cfg.model}")

    model = build_model(cfg, device)
    data_cfg = get_data_cfg(model)
    mean, std = data_cfg["mean"], data_cfg["std"]
    print(f"归一化参数（来自预训练配置）：mean={mean}, std={std}, img_size={cfg.img_size}")

    train_tf, eval_tf = build_transforms(cfg.img_size, mean, std, cfg.randaug_mag, cfg.erasing_p)
    train_ds = ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = ImageFolder(data_dir / "val", transform=eval_tf)
    print(f"类别映射：{train_ds.class_to_idx} | train={len(train_ds)}, val={len(val_ds)}")
    if train_ds.class_to_idx != {"cat": 0, "dog": 1}:
        raise SystemExit("类别映射不是 cat=0, dog=1，请检查数据目录命名")

    loader_kw = dict(num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    # 丢弃最后不足一个 batch 的余数，避免尾部 batch 为奇数触发 Mixup 的偶数断言
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              drop_last=(cfg.batch_size > 1), **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, **loader_kw)

    best_state = {"auc": -1.0}
    log_rows = []
    run_stage(cfg, "head", model, train_loader, val_loader, device, amp_dtype, use_amp,
              best_state, log_rows, data_cfg)
    run_stage(cfg, "full", model, train_loader, val_loader, device, amp_dtype, use_amp,
              best_state, log_rows, data_cfg)

    fieldnames = list(dict.fromkeys(k for row in log_rows for k in row.keys()))
    with open(cfg.out_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(log_rows)

    print("\n训练完成！")
    print(f"最佳验证 AUC = {best_state['auc']:.5f}")
    print(f"最佳权重：{(cfg.out_dir / 'best.pt').resolve()}")
    print(f"训练日志：{(cfg.out_dir / 'train_log.csv').resolve()}")


if __name__ == "__main__":
    main()
