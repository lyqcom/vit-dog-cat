#!/usr/bin/env python3
"""单张 / 批量图片推理（PyTorch，支持水平翻转 TTA）。

示例：
  python infer.py --ckpt ./runs/vit_catdog/best.pt --image ./cat.jpg
  python infer.py --ckpt ./runs/vit_catdog/best.pt --image-dir ./data/split/test/dog --output-csv pred.csv
"""
import argparse
import csv
import json
from pathlib import Path

import timm
import torch
from PIL import Image, ImageFile
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_model(ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    class_to_idx = ckpt.get("class_to_idx", {"cat": 0, "dog": 1})
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(class_to_idx))
    sd = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    img_size = ckpt.get("img_size", 224)
    mean = ckpt.get("mean", [0.5, 0.5, 0.5])
    std = ckpt.get("std", [0.5, 0.5, 0.5])
    tf = transforms.Compose([
        transforms.Resize(int(round(img_size / 0.875)), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return model, tf, idx_to_class, ckpt.get("threshold", 0.5), class_to_idx.get("dog", 1)


@torch.no_grad()
def predict(model, tf, path: Path, device, tta: bool, amp_dtype):
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda" and amp_dtype is not None):
        logits = model(x)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(x, dims=[3])))
    probs = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./runs/vit_catdog/best.pt")
    ap.add_argument("--image", help="单张图片路径")
    ap.add_argument("--image-dir", help="批量图片目录（递归）")
    ap.add_argument("--threshold", type=float, default=None, help="默认使用 checkpoint 中的最优阈值")
    ap.add_argument("--tta", action="store_true", help="水平翻转 TTA")
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--output-csv", default="")
    args = ap.parse_args()

    if not args.image and not args.image_dir:
        raise SystemExit("请指定 --image 或 --image-dir")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)
    if amp_dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16
    model, tf, idx_to_class, ckpt_thr, dog_id = load_model(Path(args.ckpt), device)
    threshold = args.threshold if args.threshold is not None else ckpt_thr
    print(f"device={device} | threshold={threshold:.4f} | TTA={args.tta} | dog_id={dog_id}")

    paths = []
    if args.image:
        paths.append(Path(args.image))
    if args.image_dir:
        paths.extend(sorted(p for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS))

    rows = []
    for p in paths:
        probs = predict(model, tf, p, device, args.tta, amp_dtype)
        pred_idx = dog_id if probs[dog_id] >= threshold else 1 - dog_id
        row = {
            "path": str(p),
            "label": idx_to_class[pred_idx],
            "class_id": pred_idx,
            "prob_cat": round(probs[0], 6),
            "prob_dog": round(probs[1], 6),
        }
        rows.append(row)
        print(f"{p.name:24s} -> {row['label']:3s} (dog={row['prob_dog']:.5f}, cat={row['prob_cat']:.5f})")

    if args.output_csv and rows:
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"结果已写入 {args.output_csv}")

    if args.image and len(rows) == 1:
        print(json.dumps(rows[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
