# 基于 ViT 的猫狗分类：从训练到部署的完整实操指南

> 适用对象：希望**照着命令一步步执行**就能得到高精度猫狗分类模型，并把它部署成可调用服务的人。
> 本指南配套 7 个可直接运行的脚本，均放在本目录（以下简称 `$PROJECT`）下，命令与脚本一一对应。

---

## 0. 先看结论：推荐方案与预期效果

| 项目 | 推荐值 | 说明 |
|---|---|---|
| 模型 | `vit_base_patch16_224.augreg_in21k_ft_in1k` | ImageNet-21k 预训练 + ImageNet-1k 微调，迁移到猫狗任务收敛快、精度高 |
| 训练策略 | 两阶段微调：冻结分类头 3 轮 → 全量微调 12 轮 | 小学习率保护预训练特征，是 ViT 微调效果最稳定的做法 |
| 数据划分 | 80% 训练 / 10% 验证 / 10% 测试（分层、固定种子 42） | 测试集只在最终评估时使用，绝不参与调参 |
| 关键正则 | RandAugment M7 + MixUp 0.2 / CutMix 1.0 + Label Smoothing 0.05 + EMA | 抑制 ViT 过拟合 |
| 硬件 | 1 张 RTX 3060 12GB 及以上 | 约 40–60 分钟完成；RTX 4090 约 15–25 分钟 |
| 预期指标 | 测试集 **Accuracy 99.3%–99.7%，ROC-AUC ≥ 0.999** | Kaggle 猫狗数据集存在少量错标图片，99.7% 已接近噪声上限 |

**全流程 6 步：**

```
① 环境安装 → ② 整理并划分数据 → ③ 两阶段微调训练 → ④ 测试集评估与误差分析
                                                        ↓
                              ⑥ FastAPI / Docker 上线 ← ⑤ ONNX 导出与校验
```

> 如果你只有 CPU：**不要从零训练，也不建议全量微调 ViT-B**（一轮可能要数小时）。可以用 `vit_small_patch16_224.augreg_in1k` + `--batch-size 8 --head-epochs 2 --epochs 4` 跑通流程，正式训练仍建议租一张 3060/4090（按小时计费很便宜）。

---

## 1. 环境准备

### 1.1 Python 与虚拟环境

推荐 **Python 3.10 或 3.11**（兼容性最好）。如果机器上已经是 Python 3.13，需要 `torch>=2.6` 才能正常安装。

```bash
# Windows（PowerShell 或 Git Bash 均可）
python -m venv .venv
source .venv/Scripts/activate        # Git Bash
# 若用 PowerShell： .venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 1.2 安装 PyTorch（先装这个，版本要与 CUDA 匹配）

打开 <https://pytorch.org/get-started/locally/> 按你的 CUDA 版本选择命令。常见两种：

```bash
# CUDA 12.1（NVIDIA 显卡，驱动 >= 535）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 仅 CPU（无 NVIDIA 显卡）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

验证 CUDA 是否可用（必须输出 `True` 才算成功）：

```bash
python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
```

### 1.3 安装其余依赖

```bash
cd "$PROJECT"      # 进入本指南所在目录
pip install -r requirements.txt
```

### 1.4 验证模型名可用 & 国内下载权重加速

timm 的预训练权重从 HuggingFace 下载（约 330 MB）。如果下载慢或超时，设置镜像后**再运行训练命令**：

```bash
# Windows Git Bash / Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com
# Windows PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
```

确认模型名在当前 timm 版本中存在：

```bash
python -c "import timm; print(timm.list_models('vit_base_patch16_224*augreg*'))"
```

应能看到 `vit_base_patch16_224.augreg_in21k_ft_in1k`。若看不到，把 `timm` 升到 `>=1.0.9`：
`pip install -U timm`。

---

## 2. 准备数据集

### 2.1 获取猫狗数据（任选其一）

**方案 A：Kaggle Dogs vs. Cats（推荐，25,000 张有标注）**

先在网页 <https://www.kaggle.com/c/dogs-vs-cats/data> 点击 "Accept Rules"（不接受规则会报 403），然后配置 Kaggle API 令牌：

1. 登录 Kaggle → 右上角头像 → **Account** → 页面下方 **API** → 点击 **Create New API Token**，浏览器会下载一个 `kaggle.json`（内容是 `{"username":"...","key":"..."}`）。
2. 在 `C:\Users\<你的Windows用户名>\` 下新建 `.kaggle` 文件夹，把 `kaggle.json` 放进去，即 `C:\Users\<你的Windows用户名>\.kaggle\kaggle.json`。
   - 注意 Windows 默认隐藏扩展名，确认文件**不是** `kaggle.json.txt`；在资源管理器「查看」里勾选「文件扩展名」可核对。
   - 如果用户名含中文导致路径问题，改用下面的**环境变量方式**（无需放文件）：
     ```bash
     # PowerShell（引号内换成你自己的 username 和 key）
     $env:KAGGLE_USERNAME="你的Kaggle用户名"
     $env:KAGGLE_KEY="你的API密钥"
     # Git Bash
     export KAGGLE_USERNAME="你的Kaggle用户名" KAGGLE_KEY="你的API密钥"
     ```
3. 验证认证成功：`kaggle competitions list`（能列出比赛即通过），然后下载并解压：

```bash
pip install kaggle
kaggle competitions download -c dogs-vs-cats -p ./data/raw
cd ./data/raw
unzip train.zip -d train     # Git Bash；解压出 cat.0.jpg ~ dog.12499.jpg 共 25000 张，无 test 标签
# 若用 PowerShell 且没有 unzip：Expand-Archive .\train.zip -DestinationPath .\train
```

**方案 B：Microsoft 官方直链（免登录、无需 Kaggle 令牌，推荐给下载受阻时）**

与 Kaggle 同源的 25,000 张猫狗图，文件名 `kagglecatsanddogs_5340.zip`（786.7 MB），解压后为 `PetImages/Cat` 与 `PetImages/Dog` 子目录：

- 下载页：<https://www.microsoft.com/en-us/download/details.aspx?id=54765>
- 直链：<https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip>

下载后解压到 `./data/raw/`，然后运行 `python prepare_data.py --raw-dir ./data/raw/PetImages --out-dir ./data/split`（自动忽略大小写并剔除损坏图片，微软版有约 1700 张损坏图，脚本会过滤掉）。

**方案 C：HuggingFace 镜像（已剔除损坏图，23,410 张）**

<https://huggingface.co/datasets/nateraw/cats_vs_dogs>，国内可配合 `HF_ENDPOINT=https://hf-mirror.com` 用 `datasets` 库下载并导出为 `cat/` `dog/` 目录。

**方案 D：自己的数据**——只要整理成下面任意一种布局即可：

```
data/raw/
├── cat/  *.jpg     或     data/raw/cat.0.jpg, cat.1.jpg, dog.0.jpg ...
└── dog/  *.jpg
```

### 2.2 重新划分数据集（关键步骤，不要跳过）

Kaggle 原始 `train.zip` 没有划分验证/测试集。必须自己做**分层随机划分**，好处是：类别比例一致、固定种子可复现、后续所有实验在完全相同的验证集上比较。

```bash
python prepare_data.py --raw-dir ./data/raw/train --out-dir ./data/split
```

（若用方案 B，把 `--raw-dir` 改成 `./data/raw/PetImages` 即可。）

脚本会自动完成：解码校验 → 剔除损坏/过小图片 → MD5 去重 → 按 80/10/10 分层划分 → 统一命名复制。

输出结构：

```
data/split/
├── train/cat/  (约 10000 张)   train/dog/  (约 10000 张)
├── val/cat/    (约 1250 张)    val/dog/    (约 1250 张)
├── test/cat/   (约 1250 张)    test/dog/   (约 1250 张)
├── class_indices.json     # {"cat": 0, "dog": 1}
└── split_report.json      # 划分统计报告
```

> **标签映射必须是 `cat=0, dog=1`**（与 `ImageFolder` 的字母序一致），训练脚本会强制校验，避免类别颠倒这种最隐蔽的低级错误。

### 2.3 数据质量抽检（花 3 分钟，收益很大）

1. 查看 `split_report.json`，确认 `corrupt` 与 `duplicate` 数量合理、train/val/test 两类基本均衡。
2. 随机打开 `data/split/train/cat/` 和 `dog/` 各 20 张肉眼扫一遍，确认没有整体错标（例如猫放在狗目录）。
3. 若发现个别明显错标图片，直接删除即可；Kaggle 猫狗集公认有几十张错标，这也是准确率很难到 100% 的原因之一。

---

## 3. 训练：两阶段微调（核心）

### 3.1 为什么用「两阶段 + 小学习率」

ViT 把图像切成 16×16 的 patch 后靠 Self-Attention 建模，缺少 CNN 的局部先验，所以**极度依赖大规模预训练**。直接用一个较大的学习率（如 1e-3）全量微调，很容易把预训练特征「训坏」，验证 AUC 上不去甚至掉到 0.5 附近。

正确姿势：

1. **阶段一（线性探测，3 轮）**：冻结整个骨干，只训练随机初始化的分类头（LR=1e-3）。让分类头先对齐预训练特征，避免一开始的大梯度反传破坏骨干。
2. **阶段二（全量微调，12 轮）**：解冻所有参数，用**小学习率 3e-5** + 1 轮 warmup + 余弦退火到 1%，配合 MixUp/CutMix、标签平滑、EMA 稳定收敛。

### 3.2 一键启动训练

```bash
export HF_ENDPOINT=https://hf-mirror.com    # 国内建议设置，Windows PowerShell 用 $env:HF_ENDPOINT=...

python train.py \
  --data-dir ./data/split \
  --out-dir ./runs/vit_catdog \
  --model vit_base_patch16_224.augreg_in21k_ft_in1k \
  --img-size 224 \
  --batch-size 32 \
  --head-epochs 3 --head-lr 1e-3 \
  --epochs 12 --lr 3e-5 \
  --weight-decay 0.05 --warmup-epochs 1 \
  --ema-decay 0.999 --seed 42
```

Windows PowerShell 若不喜欢 `\` 续行，写成一行即可：

```powershell
python train.py --data-dir ./data/split --out-dir ./runs/vit_catdog --model vit_base_patch16_224.augreg_in21k_ft_in1k --batch-size 32 --epochs 12 --lr 3e-5
```

> 上面这些值基本就是脚本的默认值，所以最简命令 `python train.py` 也能跑出同样效果；显式写出来是为了方便你改参数。

训练过程会打印：

```
=== 阶段 head：可训练参数 1,538 ===
[head] ep 01/03 | loss 0.3120 | auc 0.99871 | acc 0.9840 | f1 0.9840 | thr 0.412 | raw | 68.2s
  -> 新最佳 AUC=0.99871，已保存 runs/vit_catdog/best.pt
=== 阶段 full：可训练参数 86,589,186 ===
[full] ep 01/12 | loss 0.0982 | auc 0.99932 | acc 0.9920 | f1 0.9920 | thr 0.478 | ema | 121.4s
...
```

输出文件：

| 文件 | 内容 |
|---|---|
| `runs/vit_catdog/best.pt` | **按验证集 AUC 选出的最佳权重**（含 img_size / mean / std / threshold / class_to_idx），后续所有环节都用它 |
| `runs/vit_catdog/best_metrics.json` | 最佳模型的指标与完整训练配置 |
| `runs/vit_catdog/last.pt` | 最后一个 epoch 的权重 |
| `runs/vit_catdog/train_log.csv` | 每轮 loss / AUC / acc / F1 / 耗时 |

### 3.3 核心参数速查表

| 参数 | 默认值 | 调整建议 |
|---|---|---|
| `--model` | `vit_base_patch16_224.augreg_in21k_ft_in1k` | 轻量：`vit_small_patch16_224.augreg_in1k`；自监督：`vit_base_patch16_224.dino`；高分辨率：`vit_base_patch16_384.augreg_in21k_ft_in1k`（需同时 `--img-size 384`） |
| `--lr` | `3e-5` | **最敏感的参数**。ViT-B 全量微调推荐 `1e-5 ~ 5e-5`；如果验证 AUC 卡住或震荡，优先降到 `1e-5`；ViT-Small 可用 `1e-4` |
| `--head-lr` | `1e-3` | 分类头随机初始化，可用 `1e-3 ~ 1e-2` |
| `--epochs` | `12` | 8–20 轮即可；早停看 AUC 连续 3 轮不涨再停 |
| `--batch-size` | `32` | 显存允许可到 64；显存不足改 16 或 `--batch-size 8 --grad-accum 4`（等效 batch=32） |
| `--weight-decay` | `0.05` | ViT 常用 0.02–0.1，AdamW 只对权重矩阵衰减，不对 bias/LayerNorm 衰减 |
| `--randaug-mag` | `7` | 数据少可降到 5–6，避免过强增强破坏猫狗细节 |
| `--erasing-p` | `0.1` | 可选 0.1–0.25；猫狗面部被随机擦除过多会掉点 |
| `--mixup-alpha` / `--cutmix-alpha` | `0.2` / `1.0` | 二分类很有效；若欠拟合可加 `--no-mixup` 对比 |
| `--label-smoothing` | `0.05` | 缓解 Kaggle 少量错标带来的过拟合，0.05–0.1 |
| `--ema-decay` | `0.999` | 权重滑动平均，通常带来 +0.1%~0.3% 稳定性；设 `0` 关闭 |
| `--amp` | `bf16` | RTX 30/40 系支持 bf16 最稳；老卡自动回退 fp16；fp16 出 NaN 时用 `--amp none` |
| `--tta` | 关闭 | 打开后验证时多做一次水平翻转，仅影响评估/选模，推理时另加 `--tta` 才生效 |

### 3.4 不同硬件的配置建议

| 硬件 | 显存 | 建议命令追加参数 | 预计耗时 |
|---|---|---|---|
| RTX 4090 / A100 | 24GB+ | `--batch-size 64 --epochs 15` | 15–25 分钟 |
| RTX 3060 / 4060 | 12GB | 默认（`--batch-size 32`） | 40–60 分钟 |
| RTX 2060 / 3050 | 6–8GB | `--batch-size 16 --grad-accum 2 --num-workers 2` | 1.5–2.5 小时 |
| 仅 CPU | — | `--model vit_small_patch16_224.augreg_in1k --batch-size 8 --num-workers 0 --amp none --head-epochs 2 --epochs 4` | 数小时，仅建议跑通流程 |

> 显存占用参考：ViT-B/16 @224, bs=32, bf16 + AdamW ≈ 5–7 GB；@384, bs=16 ≈ 8–10 GB。

### 3.5 如何判断训练是否健康

- **正常**：阶段一 AUC 迅速到 0.995+；阶段二前 3–5 轮 AUC 继续上升到 0.999+，train_loss 缓降，val AUC 趋平。
- **LR 太大**：loss 出现 `nan`、AUC 在 0.5 附近抖动 → 把 `--lr` 降到 `1e-5`，或 `--amp none`。
- **过拟合**：train_loss 很低但 val AUC 连续 3 轮下降 → 增大 `--weight-decay` 到 0.1、提高 `--randaug-mag` 到 9、增加 `--erasing-p` 到 0.2，或减少 `--epochs`。
- **欠拟合**：val AUC < 0.99 且仍在上升 → 增加 `--epochs` 到 20、适当把 `--lr` 提高到 `5e-5`，或换更强的预训练权重（`augreg2_in21k_ft_in1k`）。

### 3.6 进阶：换权重 / 续训

```bash
# 换 augreg2 权重（通常略强）
python train.py --model vit_base_patch16_224.augreg2_in21k_ft_in1k --out-dir ./runs/vit_augreg2

# 从已有最佳权重继续微调（例如再跑一个低学习率阶段，不重新下载预训练权重）
python train.py --init-from ./runs/vit_catdog/best.pt --head-epochs 0 --epochs 6 --lr 1e-5 --out-dir ./runs/vit_stage3

# 384 高分辨率版本（直接用 384 预训练权重从头走两阶段，比 224→384 强行加载更稳妥）
python train.py --model vit_base_patch16_384.augreg_in21k_ft_in1k --img-size 384 \
  --batch-size 16 --grad-accum 2 --head-epochs 3 --epochs 12 --lr 3e-5 \
  --out-dir ./runs/vit_384
```

> 注意：224 与 384 模型的 position embedding 长度不同（197 vs 577），**不要**用 `--init-from` 把 224 权重直接塞进 384 模型；要换分辨率就用对应分辨率的预训练权重重新走两阶段。`--init-from` 适合同分辨率、同架构的续训/加轮次。

---

## 4. 评估与误差分析

**测试集只在模型选定后运行一次**，不要用它反复调参。

```bash
python eval_test.py \
  --ckpt ./runs/vit_catdog/best.pt \
  --tta \
  --hard-dir ./runs/vit_catdog/hard_cases \
  --out-csv ./runs/vit_catdog/test_predictions.csv
```

输出示例：

```json
{
  "num_samples": 2500,
  "threshold": 0.478,
  "accuracy": 0.9956,
  "auc": 0.99968,
  "f1": 0.9956,
  "confusion_matrix_TN_FP_FN_TP": [[1243, 7], [4, 1246]]
}
```

- `confusion_matrix` 顺序为 `[[TN, FP], [FN, TP]]`，行=真实（cat, dog），列=预测（cat, dog）。
- `threshold` 来自验证集 Youden's J 最优阈值（训练时自动写入 `best.pt`），不一定等于 0.5；用它能多捞回几个边界样本。
- `--hard-dir` 会把所有错分图片复制出来。**务必肉眼看一下**：如果大半是「看起来就是狗却标成猫」的图片，说明已到数据集噪声上限，模型本身没问题。

单张图片快速验证：

```bash
python infer.py --ckpt ./runs/vit_catdog/best.pt --image ./data/split/test/cat/cat_001234.jpg --tta
```

批量预测并导出 CSV：

```bash
python infer.py --ckpt ./runs/vit_catdog/best.pt --image-dir ./my_images --tta --output-csv ./my_preds.csv
```

### 追求更高精度的 5 个手段（按性价比排序）

1. **打开 TTA**：`infer.py` / `eval_test.py` / `serve.py` 都支持 `--tta`，水平翻转平均，通常 +0.1% 左右，推理成本翻倍。
2. **多模型集成**：用不同 seed 或不同架构（如 ViT-B + ConvNeXt-B）各训一份，对概率取平均。2–3 个模型集成通常能再降 20%–40% 的错误。
3. **清洗错标**：把 `hard_cases/` 中确认标错的图片从 `train/` 删除后重训，往往比调参更有效。
4. **更高分辨率**：224 → 384 精调（见 3.6）。
5. **更多训练数据**：若用 Kaggle `test1.zip`（无标签）做伪标签自训练，可再小幅提升；一般项目不需要。

---

## 5. 部署

### 5.1 方案 A：直接 PyTorch 推理（最简单，适合脚本/离线任务）

见 4 节 `infer.py`。优点是与训练完全同源、无转换误差；缺点是依赖 PyTorch（安装包大、CPU 启动慢）。

### 5.2 方案 B：导出 ONNX（推荐，跨平台、易加速）

```bash
python export_onnx.py --ckpt ./runs/vit_catdog/best.pt --out ./deploy/model.onnx
```

脚本会自动做两件事：

1. 导出动态 batch 的 ONNX（输出直接是 `[batch, 2]` 的 softmax 概率）并用 `onnx.checker` 校验；
2. 用 onnxruntime 对比 PyTorch 与 ONNX 的输出，打印最大误差，正常应 `< 1e-4`（若 `> 1e-3` 会直接报错）。

生成 `deploy/model.onnx`（约 330 MB）与 `deploy/deploy_config.json`（**必须和 onnx 放在同一目录**，服务启动时要读 img_size / mean / std / threshold）。

用 ONNX Runtime 直接评估测试集，确认转换没掉点：

```bash
python eval_test.py --onnx ./deploy/model.onnx --tta
```

**可选加速**：GPU 上用 TensorRT 或 FP16；CPU 上可试动态量化，但 ViT 以 MatMul 为主，动态量化收益有限，优先用 `OMP_NUM_THREADS` 设成物理核数。

```bash
# CPU 推理线程数调优（一般设为物理核心数）
export OMP_NUM_THREADS=8
```

**ONNX 模型规格（接入自有程序时必须一致）**：
- 输入：`images`，`float32`，`[B, 3, 224, 224]`，NCHW，像素已归一化到 `[0,1]` 并用 `mean=[0.485,0.456,0.406]`、`std=[0.229,0.224,0.225]` 标准化；预处理为 `Resize(256, BICUBIC) → CenterCrop(224) → ToTensor → Normalize`；
- 输出：`probabilities`，`float32`，`[B, 2]`，即 `[cat_prob, dog_prob]`（`class_to_idx = {"cat": 0, "dog": 1}`）；
- `deploy_config.json` 必须与 `model.onnx` 同目录，保存了 `img_size / mean / std / threshold`。

**嵌入自有 Python 程序的最小示例**（只需 `onnxruntime`、`Pillow`、`numpy`）：

```python
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

deploy_dir = Path("./deploy")
cfg = json.loads((deploy_dir / "deploy_config.json").read_text(encoding="utf-8"))
sess = ort.InferenceSession(str(deploy_dir / "model.onnx"),
                            providers=["CPUExecutionProvider"])  # GPU 可换 CUDAExecutionProvider
s = cfg["img_size"]

def preprocess(path: str) -> np.ndarray:   # 与训练时验证集预处理完全一致
    im = Image.open(path).convert("RGB")
    im = im.resize((int(round(s / 0.875)), int(round(s / 0.875))), Image.Resampling.BICUBIC)
    w, h = im.size
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s))
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    x = (x - np.array(cfg["mean"], np.float32)[:, None, None]) / np.array(cfg["std"], np.float32)[:, None, None]
    return x[None, ...]

x = preprocess("test.jpg")
prob = sess.run(None, {"images": x})[0][0]      # [cat, dog]
label = "dog" if prob[1] >= cfg["threshold"] else "cat"
print(label, prob)
```

### 5.3 方案 C：FastAPI 在线服务（推荐生产形态）

启动服务（优先加载 ONNX）：

```bash
python serve.py --onnx ./deploy/model.onnx --host 127.0.0.1 --port 8000 --tta
```

或直接用 PyTorch 权重启动（无需先导出 ONNX）：

```bash
python serve.py --ckpt ./runs/vit_catdog/best.pt --port 8000 --tta
```

需要网页拖拽上传界面时加 `--ui`，然后浏览器打开 `http://127.0.0.1:8000/ui`。

**健康检查：**

```bash
curl http://127.0.0.1:8000/health
```

**单图预测：**

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -F "file=@./data/split/test/dog/dog_000001.jpg"
```

返回：

```json
{
  "filename": "dog_000001.jpg",
  "label": "dog",
  "class_id": 1,
  "probabilities": {"cat": 0.000312, "dog": 0.999688},
  "threshold": 0.478,
  "backend": "onnxruntime(CPUExecutionProvider)"
}
```

**Python 客户端调用：**

```python
import requests
with open("./cat.jpg", "rb") as f:
    r = requests.post("http://127.0.0.1:8000/predict", files={"file": f}, timeout=10)
print(r.status_code, r.json())
```

**批量接口：** `POST /predict/batch`，表单字段名 `files`（可传多个文件）。

多并发生产启动（每个 worker 会各自加载一份模型，注意显存/内存）：

```bash
python serve.py --onnx ./deploy/model.onnx --host 0.0.0.0 --port 8000 --workers 2
```

### 5.4 方案 D：Docker 容器化

本目录已提供 `Dockerfile`（CPU 版，如需 GPU 请改用 `nvcr.io/nvidia/pytorch:24.05-py3` 作为基础镜像并安装与宿主机匹配的 CUDA wheel）。

```bash
# 确保 deploy/model.onnx 与 runs/vit_catdog/best.pt 已生成
docker build -t vit-catdog:latest .
docker run --rm -p 8000:8000 vit-catdog:latest
```

> **国内拉不到 `python:3.11-slim`（`auth.docker.io` 超时）怎么办**：Docker Desktop → Settings → Docker Engine，在 JSON 中加入镜像加速源后 Apply & Restart：
> ```json
> {
>   "registry-mirrors": ["https://docker.1ms.run", "https://docker.m.daocloud.io", "https://docker.xuanyuan.me"]
> }
> ```
> 或临时用带前缀的方式拉取基础镜像再打标签：`docker pull docker.1ms.run/library/python:3.11-slim && docker tag docker.1ms.run/library/python:3.11-slim python:3.11-slim`，然后再 `docker build`。公共镜像源会变动，若某个失效可换另一个或用云厂商专属加速器。
>
> 注意：Docker 只是可选上线方式，本机已能用 `serve.py` 直接跑服务，不必为了容器化卡住。

然后访问 `http://127.0.0.1:8000/health` 验证。若 8000 已被占用（报 `bind: address already in use`），只需改宿主机端口：`docker run --rm -p 8001:8000 vit-catdog:latest`，然后访问 `http://127.0.0.1:8001/health`。

#### 镜像构建完成后的常用操作

```bash
# 查看镜像
docker images vit-catdog

# 后台常驻启动（推荐，命名容器方便管理）
docker run -d --name vit-catdog-api -p 8001:8000 vit-catdog:latest

# 查看启动日志 / 停止 / 重启 / 删除
docker logs -f vit-catdog-api
docker stop vit-catdog-api
docker restart vit-catdog-api
docker rm -f vit-catdog-api

# 覆盖 CMD 参数开启 TTA 并固定阈值 0.5（需 serve.py 含 --threshold）
docker run -d --name vit-catdog-tta -p 8002:8000 vit-catdog:latest \
  python serve.py --onnx ./deploy/model.onnx --host 0.0.0.0 --port 8000 --tta --threshold 0.5
```

验证与调用（`-p 8001:8000` 中 8001 是宿主机端口，容器内固定 8000）：

```bash
curl http://127.0.0.1:8001/health
curl -X POST "http://127.0.0.1:8001/predict" -F "file=@./data/split/test/dog/dog_000001.jpg"
curl -X POST "http://127.0.0.1:8001/predict/batch" -F "files=@./a.jpg" -F "files=@./b.jpg"
```

浏览器打开 `http://127.0.0.1:8001/docs` 可直接用 FastAPI 自带 Swagger 页面上传图片测试，无需命令行；Windows PowerShell 中 `curl` 是 `Invoke-WebRequest` 别名，需写 `curl.exe` 或改用 Python `requests`。

### 5.5 生产环境注意事项

- **模型与数据分离**：`*.pt`、`*.onnx`、原始图片不要提交到 Git（用 LFS 或对象存储），代码与配置入库。
- **锁定依赖**：上线前把 `requirements.txt` 中的 `>=` 固定为实测通过的版本号。
- **预热**：服务启动后先用一张假图请求一次 `/predict`，避免首个请求包含模型初始化延迟。
- **输入校验**：生产网关层限制上传文件大小（如 ≤ 10 MB）和并发数，防止恶意大图打满内存。
- **可观测性**：记录 `probabilities` 分布与低置信度样本（如 `max(p) < 0.9`），定期回捞人工标注，形成数据飞轮。
- **线程/显存**：CPU 部署设 `OMP_NUM_THREADS`；GPU 部署注意 multiple workers 会复制模型，按需设置 `--workers`。

---

## 6. 排错速查表

| 症状 | 最可能原因 | 解决办法 |
|---|---|---|
| `cuda: True` 但训练报错 `CUDA out of memory` | batch 太大 | `--batch-size 16 --grad-accum 2`，仍不够降到 8 + accum 4；关闭其他占用显存的进程 |
| 验证 AUC 一直在 0.50 左右 | 学习率过大破坏预训练 / 标签映射反了 / 归一化参数不匹配 | `--lr 1e-5`；检查 `class_to_idx == {'cat':0,'dog':1}`；确认用 `resolve_data_config` 得到的 mean/std（脚本已自动处理） |
| `loss=nan` | fp16 溢出 | 改 `--amp bf16`（Ampere+ GPU）或 `--amp none`；降低 `--lr` |
| `AssertionError: Batch size should be even when using this` | timm Mixup 要求偶数 batch，末尾余数 batch 为奇数 | `train.py` 已设 `drop_last=True` 并自动裁掉奇数样本；若使用旧副本，把 `train_loader` 的 `drop_last=False` 改为 `True` 即可 |
| 训练结束后报 `ValueError: dict contains fields not in fieldnames: 'source'` | 写 `train_log.csv` 时首行阶段一无 `source` 列、后续阶段二有 | 仅影响日志 CSV，不影响 `best.pt`；`train.py` 已改为按所有行字段并集写表头，修复后重跑即可 |
| 下载预训练权重卡住/超时 | HuggingFace 访问受限 | `export HF_ENDPOINT=https://hf-mirror.com` 后重跑；或提前手动下载到 HF 缓存目录 |
| `OSError: Could not find kaggle.json` | 未配置 Kaggle API 令牌 | 按 2.1 节把 `kaggle.json` 放到 `C:\Users\<用户名>\.kaggle\`，或设置 `KAGGLE_USERNAME`/`KAGGLE_KEY` 环境变量 |
| Kaggle 下载报 `403 Forbidden` | 未在网页点击 Accept Rules / 令牌失效 | 到比赛 Data 页接受规则；在 Account → API 重新 Create New API Token |
| Windows 上 `DataLoader` 报 spawn / 多进程错误 | Windows 多进程限制 | 追加 `--num-workers 0`（脚本已加 `__main__` 保护，一般无需改） |
| `onnx.checker` 失败或 ONNX 与 PyTorch 误差 > 1e-3 | opset 版本过低或算子不兼容 | 升级 `onnx` / `onnxruntime`，试 `--opset 18`；确认导出和推理使用同一份 `best.pt` |
| ONNX 推理精度明显低于 PyTorch | 预处理不一致（尺寸/插值/归一化） | `eval_test.py --onnx` 对比 `--ckpt` 的结果；`deploy_config.json` 必须与 `model.onnx` 同目录且未被改动 |
| `ModuleNotFoundError: No module named 'onnxscript'` | PyTorch 2.6+ 新版 ONNX 导出器需要该依赖 | `pip install onnxscript` 后重跑，或 `python export_onnx.py --legacy` 用旧版导出器 |
| `[WinError 10048] 通常每个套接字地址只允许使用一次` | 端口已被其他进程占用 | 换端口如 `--port 8001`；或先 `netstat -ano \| findstr :8000` 查 PID，再 `taskkill /PID <PID> /F` 释放 |
| `docker build` 报 `auth.docker.io ... timed out` | Docker Hub 国内访问受限 | 按 5.4 节配置 `registry-mirrors` 或带前缀 `docker pull` 基础镜像；本地演示可直接用 `serve.py` 跳过 Docker |
| `docker build` 中 pip 报 `files.pythonhosted.org: Read timed out` | 容器内 PyTorch 官方 index 的依赖回源到 PyPI 超时 | `Dockerfile` 已加 `--extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple` 并用 `torch==2.5.1+cpu` 锁定 CPU wheel，重新 `docker build` 即可 |
| `docker run` 报 `bind: address already in use` | 宿主机 8000 端口已被占用（本地 `serve.py` 或其他容器） | 改宿主机映射端口 `docker run --rm -p 8001:8000 vit-catdog:latest`（容器内仍是 8000）；或 `docker ps -a` / `netstat -ano \| findstr :8000` 查占用后停止 |
| `/ui` 报 `AttributeError: 'NoneType' object has no attribute 'convert'` | Gradio 图片尚未上传完成或为空时就提交了预测 | 等上传进度完成后再点提交；`serve.py` 已加 `img is None` 保护与友好提示，覆盖后重启服务 |
| 服务启动报 `No module named ...` | 依赖没装全 | 回到 `$PROJECT` 激活同一个虚拟环境后 `pip install -r requirements.txt` |
| 准确率只有 96%–98% | 训练轮数不足 / 用了随机初始化 / 数据划分泄露不清 / 增强过强 | 确认 `--pretrained`（默认开启）、`--epochs 12`、`--randaug-mag 7`；检查 `hard_cases`；跑满 12 轮后再评估 |

---

## 7. 一键复现命令清单（速查）

按顺序复制执行即可（假设已把 Kaggle `train.zip` 解压到 `./data/raw/train`）：

```bash
# 1) 环境与镜像
python -m venv .venv && source .venv/Scripts/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com

# 2) 整理数据
python prepare_data.py --raw-dir ./data/raw/train --out-dir ./data/split

# 3) 训练
python train.py --data-dir ./data/split --out-dir ./runs/vit_catdog \
  --model vit_base_patch16_224.augreg_in21k_ft_in1k --batch-size 32 \
  --head-epochs 3 --head-lr 1e-3 --epochs 12 --lr 3e-5

# 4) 测试评估 + 错分样本导出
python eval_test.py --ckpt ./runs/vit_catdog/best.pt --tta --hard-dir ./runs/vit_catdog/hard_cases

# 5) 导出 ONNX
python export_onnx.py --ckpt ./runs/vit_catdog/best.pt --out ./deploy/model.onnx

# 6) 启动部署服务
python serve.py --onnx ./deploy/model.onnx --host 127.0.0.1 --port 8000 --tta
```

---

## 8. 配套文件清单

| 文件 | 作用 |
|---|---|
| `prepare_data.py` | 图片校验、MD5 去重、分层划分 train/val/test |
| `train.py` | 两阶段 ViT 微调（AMP、MixUp/CutMix、EMA、余弦 LR、按 AUC 保存最佳权重与阈值） |
| `eval_test.py` | 测试集指标计算、预测明细 CSV、错分样本导出（支持 ckpt / ONNX） |
| `infer.py` | 单图或目录批量推理，支持 TTA |
| `export_onnx.py` | ONNX 导出 + onnxruntime 数值一致性校验 + 生成 `deploy_config.json` |
| `serve.py` | FastAPI 服务（`/health`、`/predict`、`/predict/batch`、可选 `/ui` Gradio） |
| `Dockerfile` | CPU 版容器化部署模板 |
| `requirements.txt` | 依赖清单 |

## 9. 参考

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT, ICLR 2021)
- Steiner et al., *How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers* (AugReg, ECCV 2022)
- [timm 模型库](https://github.com/huggingface/pytorch-image-models) · [Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
