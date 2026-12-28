#!/usr/bin/env python3
"""导出 ONNX（输出为 [batch, 2] 概率）并用 onnxruntime 校验数值一致性。

示例：
  python export_onnx.py --ckpt ./runs/vit_catdog/best.pt --out ./deploy/model.onnx
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import torch.nn as nn


class SoftmaxWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./runs/vit_catdog/best.pt")
    ap.add_argument("--out", default="./deploy/model.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--legacy", action="store_true", help="用旧版 TorchScript 导出器（无需 onnxscript）")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(ckpt["class_to_idx"]))
    sd = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    wrapped = SoftmaxWrapper(model).eval()

    img_size = ckpt.get("img_size", 224)
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        ref = wrapped(dummy).numpy()

    if not args.legacy:
        try:
            import onnxscript  # noqa: F401  PyTorch 2.6+ 新版导出器依赖
        except ImportError:
            raise SystemExit(
                "[error] 缺少 onnxscript：请执行 pip install onnxscript，"
                "或改用 python export_onnx.py --legacy 走旧版导出器"
            )

    export_kwargs = dict(
        input_names=["images"],
        output_names=["probabilities"],
        dynamic_axes={"images": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    if args.legacy:
        try:
            torch.onnx.export(wrapped, dummy, str(out_path), dynamo=False, **export_kwargs)
        except TypeError:  # 旧版 PyTorch 不认 dynamo 参数
            torch.onnx.export(wrapped, dummy, str(out_path), **export_kwargs)
    else:
        torch.onnx.export(wrapped, dummy, str(out_path), **export_kwargs)
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    print(f"[ok] ONNX 导出并校验通过：{out_path.resolve()} ({out_path.stat().st_size / 1e6:.1f} MB)")

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"images": dummy.numpy()})[0]
    diff = np.abs(ref - ort_out)
    print(f"[verify] PyTorch vs ONNX 最大误差={diff.max():.6f}, 平均误差={diff.mean():.6f}")
    if diff.max() > 1e-3:
        raise SystemExit("[error] 数值偏差过大，请检查 opset 版本或模型算子")

    deploy_cfg = {
        "arch": ckpt["arch"],
        "img_size": img_size,
        "mean": ckpt.get("mean", [0.485, 0.456, 0.406]),
        "std": ckpt.get("std", [0.229, 0.224, 0.225]),
        "class_to_idx": ckpt["class_to_idx"],
        "threshold": ckpt.get("threshold", 0.5),
        "val_auc": ckpt.get("auc"),
        "opset": args.opset,
    }
    cfg_path = out_path.parent / "deploy_config.json"
    cfg_path.write_text(json.dumps(deploy_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] 部署配置已写入：{cfg_path.resolve()}")


if __name__ == "__main__":
    main()
