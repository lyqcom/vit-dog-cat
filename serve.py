#!/usr/bin/env python3
"""猫狗分类推理服务：FastAPI + ONNX Runtime（默认）或 PyTorch，可选 Gradio 界面。

启动示例：
  python serve.py --onnx ./deploy/model.onnx --port 8000
  python serve.py --ckpt ./runs/vit_catdog/best.pt --port 8000 --tta

接口：
  GET  /health         健康检查
  POST /predict        单张图片（表单字段 file）
  POST /predict/batch  多张图片（表单字段 files）
  GET  /ui             Gradio 可视化界面（需安装 gradio）
"""
import argparse
import io
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageFile
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = True

app = FastAPI(title="ViT Cat vs Dog", version="1.0")
predictor = None


class Predictor:
    def __init__(self, onnx_path: str, ckpt_path: str, tta: bool = False):
        self.tta = tta
        if onnx_path:
            import onnxruntime as ort
            cfg_path = Path(onnx_path).parent / "deploy_config.json"
            self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            avail = ort.get_available_providers()
            self.providers = [p for p in providers if p in avail]
            self.session = ort.InferenceSession(onnx_path, providers=self.providers)
            self.backend = f"onnxruntime({self.providers[0]})"
            self.device = None
        else:
            import timm
            ckpt = torch.load(ckpt_path, map_location="cpu")
            self.cfg = {
                "arch": ckpt["arch"],
                "img_size": ckpt.get("img_size", 224),
                "mean": ckpt.get("mean", [0.485, 0.456, 0.406]),
                "std": ckpt.get("std", [0.229, 0.224, 0.225]),
                "class_to_idx": ckpt.get("class_to_idx", {"cat": 0, "dog": 1}),
                "threshold": ckpt.get("threshold", 0.5),
            }
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = timm.create_model(
                self.cfg["arch"], pretrained=False, num_classes=len(self.cfg["class_to_idx"])
            )
            sd = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
            self.model.load_state_dict(sd, strict=True)
            self.model.to(self.device).eval()
            self.backend = f"pytorch({self.device})"

        img_size = self.cfg["img_size"]
        self.tf = transforms.Compose([
            transforms.Resize(int(round(img_size / 0.875)), interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(self.cfg["mean"], self.cfg["std"]),
        ])
        self.idx_to_class = {v: k for k, v in self.cfg["class_to_idx"].items()}
        self.dog_id = self.cfg["class_to_idx"].get("dog", 1)
        self.threshold = float(self.cfg["threshold"])

    def _forward(self, arr):
        """arr: [B,3,H,W] float32 -> [B,2] probs"""
        if hasattr(self, "session"):
            return self.session.run(None, {"images": arr})[0]
        x = torch.from_numpy(arr).to(self.device)
        with torch.no_grad(), torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        ):
            logits = self.model(x)
        return torch.softmax(logits.float(), dim=1).cpu().numpy()

    def predict_pil(self, img: Image.Image) -> dict:
        if img is None:
            raise ValueError("未接收到图片，请上传有效图片后重试")
        x = self.tf(img.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
        probs = self._forward(x)
        if self.tta:
            probs = 0.5 * (probs + self._forward(np.flip(x, axis=3).copy()))
        p = probs[0]
        pred_id = self.dog_id if p[self.dog_id] >= self.threshold else 1 - self.dog_id
        return {
            "label": self.idx_to_class[pred_id],
            "class_id": int(pred_id),
            "probabilities": {self.idx_to_class[i]: round(float(p[i]), 6) for i in range(len(p))},
            "threshold": self.threshold,
            "backend": self.backend,
        }


def _parse_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"无效图片：{exc}")


@app.get("/health")
def health():
    return {"status": "ok", "backend": predictor.backend, "arch": predictor.cfg["arch"],
            "threshold": predictor.threshold, "tta": predictor.tta}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = _parse_image(await file.read())
    return {"filename": file.filename, **predictor.predict_pil(img)}


@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    results = []
    for f in files:
        try:
            img = _parse_image(await f.read())
            results.append({"filename": f.filename, **predictor.predict_pil(img)})
        except HTTPException as exc:
            results.append({"filename": f.filename, "error": exc.detail})
    return {"results": results}


def main():
    global predictor
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="", help="ONNX 模型路径（优先）")
    ap.add_argument("--ckpt", default="", help="PyTorch best.pt 路径")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threshold", type=float, default=None, help="覆盖配置中的判狗阈值（如 0.5）")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ui", action="store_true", help="同时挂载 Gradio 界面到 /ui")
    args = ap.parse_args()

    if not args.onnx and not args.ckpt:
        raise SystemExit("请指定 --onnx 或 --ckpt")

    predictor = Predictor(args.onnx, args.ckpt, tta=args.tta)
    if args.threshold is not None:
        predictor.threshold = args.threshold
    print(f"[ready] backend={predictor.backend} | arch={predictor.cfg['arch']} | threshold={predictor.threshold}")

    if args.ui:
        try:
            import gradio as gr

            def gradio_fn(img):
                if img is None:
                    return None, "请先上传一张图片，等待上传完成后再点击提交"
                res = predictor.predict_pil(img)
                return res["probabilities"], res["label"]

            demo = gr.Interface(
                fn=gradio_fn,
                inputs=gr.Image(type="pil", label="猫或狗的图片"),
                outputs=[gr.Label(num_top_classes=2, label="类别概率"), gr.Textbox(label="判定结果")],
                title="ViT 猫狗分类",
                description="上传猫或狗的图片，等待上传进度条完成后点击提交",
            )
            gr.mount_gradio_app(app, demo, path="/ui")
            print("[ready] Gradio UI: http://127.0.0.1:{port}/ui".format(port=args.port))
        except ImportError:
            print("[warn] 未安装 gradio，跳过 /ui（pip install gradio）")

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()
