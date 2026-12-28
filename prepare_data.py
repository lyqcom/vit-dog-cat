#!/usr/bin/env python3
"""整理猫狗数据集：校验图片、MD5 去重、分层划分 train/val/test。

支持两种原始目录布局：
  1) cat/ 与 dog/ 两个子目录（例如 Microsoft Cats and Dogs）
  2) 平铺的 cat.0.jpg / dog.0.jpg（例如 Kaggle Dogs vs. Cats 的 train.zip 解压结果）

用法示例：
  python prepare_data.py --raw-dir ./data/raw/train --out-dir ./data/split
"""
import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True  # 容忍部分截断的 JPEG

LABELS = ("cat", "dog")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_images(raw_dir: Path):
    """返回 ([(label, Path)], layout_name)。"""
    subdirs = {p.name.lower(): p for p in raw_dir.iterdir() if p.is_dir()}
    if all(x in subdirs for x in LABELS):
        items = []
        for label in LABELS:
            for p in sorted(subdirs[label].rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    items.append((label, p))
        return items, "subdir"

    items = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        stem = p.stem.lower()
        if stem.startswith(("cat.", "cat_")) or stem == "cat":
            items.append(("cat", p))
        elif stem.startswith(("dog.", "dog_")) or stem == "dog":
            items.append(("dog", p))
    if not items:
        raise SystemExit(
            f"未在 {raw_dir} 中识别到图片。请确认目录内是 cat/dog 子目录，"
            "或是 cat.0.jpg / dog.0.jpg 这类文件名。"
        )
    return items, "prefix"


def check_image_and_digest(path: Path):
    """校验图片能否正常解码，返回内容 MD5；损坏或过小返回 None。"""
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            if im.width < 32 or im.height < 32:
                return None
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError):
        return None
    return h.hexdigest()


def stratified_split(items, val_ratio: float, test_ratio: float, seed: int):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for label, path in items:
        by_label[label].append(path)

    splits = {s: [] for s in ("train", "val", "test")}
    for label in LABELS:
        paths = by_label[label][:]
        rng.shuffle(paths)
        n = len(paths)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        splits["test"].extend((label, p) for p in paths[:n_test])
        splits["val"].extend((label, p) for p in paths[n_test : n_test + n_val])
        splits["train"].extend((label, p) for p in paths[n_test + n_val :])
    for s in splits:
        rng.shuffle(splits[s])
    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="原始图片目录")
    ap.add_argument("--out-dir", default="./data/split", help="划分后的输出目录")
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--test-ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true", default=True, help="复制文件（默认）")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    if not raw_dir.is_dir():
        raise SystemExit(f"原始目录不存在：{raw_dir}")

    items, layout = collect_images(raw_dir)
    print(f"[1/3] 扫描到 {len(items)} 张候选图片，目录布局：{layout}")

    seen = {}
    clean = []
    bad = dup = 0
    for label, path in items:
        digest = check_image_and_digest(path)
        if digest is None:
            bad += 1
            continue
        if digest in seen:
            dup += 1
            continue
        seen[digest] = path
        clean.append((label, path))
    print(f"[2/3] 校验完成：可用 {len(clean)} 张，损坏/过小 {bad} 张，重复 {dup} 张")

    counts = defaultdict(int)
    for label, _ in clean:
        counts[label] += 1
    min_n = min(counts.values())
    if min_n < 50:
        raise SystemExit(f"样本过少：{dict(counts)}，每类至少需要 50 张图片")

    splits = stratified_split(clean, args.val_ratio, args.test_ratio, args.seed)
    report = {"seed": args.seed, "layout": layout, "raw": len(items), "corrupt": bad, "duplicate": dup, "splits": {}}

    for split_name, pairs in splits.items():
        counters = {"cat": 0, "dog": 0}
        for label, src in pairs:
            dst_dir = out_dir / split_name / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            counters[label] += 1
            dst = dst_dir / f"{label}_{counters[label]:06d}{src.suffix.lower()}"
            if args.copy:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src.resolve())
        report["splits"][split_name] = counters
        print(f"      {split_name:5s}: cat={counters['cat']}, dog={counters['dog']}, 合计={sum(counters.values())}")

    (out_dir / "class_indices.json").write_text(json.dumps({"cat": 0, "dog": 1}, indent=2), encoding="utf-8")
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] 完成！输出目录：{out_dir.resolve()}")
    print("      标签映射：cat=0, dog=1（与 ImageFolder 字母序一致）")


if __name__ == "__main__":
    main()
