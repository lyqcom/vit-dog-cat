#!/usr/bin/env python3
"""在独立测试集上评估 PyTorch 或 ONNX 模型，并导出错分样本清单。

示例：
  python eval_test.py --ckpt ./runs/vit_catdog/best.pt --tta
  python eval_test.py --onnx ./deploy/model.onnx
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default="./data/split/test")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--hard-dir", default="", help="若指定，将错分图片复制到此目录便于人工核查")
    ap.add_argument("--out-csv", default="./runs/vit_catdog/test_predictions.csv")
    args = ap.parse_args()

    if args.onnx:
        import onnxruntime as ort
        cfg = json.loads((Path(args.onnx).parent / "deploy_config.json").read_text(encoding="utf-8"))
        session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    else:
        import timm
        ckpt = torch.load(args.ckpt, map_location="cpu")
        cfg = {
            "arch": ckpt["arch"],
            "img_size": ckpt.get("img_size", 224),
            "mean": ckpt.get("mean", [0.485, 0.456, 0.406]),
            "std": ckpt.get("std", [0.229, 0.224, 0.225]),
            "class_to_idx": ckpt.get("class_to_idx", {"cat": 0, "dog": 1}),
            "threshold": ckpt.get("threshold", 0.5),
        }
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = timm.create_model(cfg["arch"], pretrained=False, num_classes=len(cfg["class_to_idx"]))
        sd = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()

    img_size = cfg["img_size"]
    tf = transforms.Compose([
        transforms.Resize(int(round(img_size / 0.875)), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])
    dog_id = cfg["class_to_idx"].get("dog", 1)
    threshold = args.threshold if args.threshold is not None else float(cfg["threshold"])

    paths, y_true = [], []
    for label, idx in cfg["class_to_idx"].items():
        d = Path(args.test_dir) / label
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in IMAGE_EXTS:
                paths.append(p)
                y_true.append(idx)
    order = np.argsort([str(p) for p in paths])
    paths = [paths[i] for i in order]
    y_true = np.array([y_true[i] for i in order])
    if len(paths) == 0:
        raise SystemExit(f"测试集为空：{args.test_dir}")

    y_prob = []
    for p in paths:
        x = tf(Image.open(p).convert("RGB")).unsqueeze(0)
        if args.onnx:
            arr = x.numpy().astype(np.float32)
            prob = session.run(None, {"images": arr})[0][0]
            if args.tta:
                prob = 0.5 * (prob + session.run(None, {"images": np.flip(arr, axis=3).copy()})[0][0])
        else:
            x = x.to(device)
            with torch.no_grad(), torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()
            ):
                logits = model(x)
                if args.tta:
                    logits = 0.5 * (logits + model(torch.flip(x, dims=[3])))
            prob = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        y_prob.append(prob[dog_id])
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    fpr, tpr, thr = roc_curve(y_true, y_prob)
    metrics = {
        "num_samples": len(paths),
        "threshold": threshold,
        "optimal_threshold_on_test": float(thr[np.argmax(tpr - fpr)]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "confusion_matrix_TN_FP_FN_TP": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true_id", "pred_id", "prob_dog"])
        for p, t, q, s in zip(paths, y_true, y_pred, y_prob):
            w.writerow([str(p), int(t), int(q), round(float(s), 6)])

    wrong = [p for p, t, q in zip(paths, y_true, y_pred) if t != q]
    print(f"错分 {len(wrong)} 张，预测明细：{out_csv.resolve()}")
    if args.hard_dir and wrong:
        hard = Path(args.hard_dir)
        hard.mkdir(parents=True, exist_ok=True)
        for p in wrong:
            shutil.copy2(p, hard / f"{p.parent.name}_{p.name}")
        print(f"错分图片已复制到：{hard.resolve()}（请人工核查是否错标）")


if __name__ == "__main__":
    main()
