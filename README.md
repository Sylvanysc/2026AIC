# 2026 AIC 无人机航拍语义分割

精简的单模型 SegFormer-B4 方案，覆盖数据校验、确定性多标签切分、训练、推理、提交校验和 ZIP 打包。模型训练由 MMSegmentation 1.2.2 / MMEngine 0.10.7 执行，比赛特定逻辑集中在 `aic_uav` 小包中。

## 证据状态

- 已在本地 CPU 合成数据上验证：标签映射、坏数据拒绝、切分确定性、预测 PNG、提交 ZIP、训练启动调用和完整 CLI 流程。
- 已通过服务器只读盘点确认：目标 OpenMMLab 版本、RTX 4090、6996 对训练样本、500 张初赛测试图及 1024×1024 尺寸。
- 尚未验证：真实 B4 GPU 构图、训练吞吐、验证集 mIoU、初赛平台分数。完成相应实测前，不把这些项目标记为结果。

## 数据约定

默认服务器根目录为 `/root/autodl-tmp/aic_data`：

```text
aic_data/
├── train/
│   ├── images/*.png
│   └── masks/*.png
├── test/images/*.png
└── splits/{train,val}.txt
```

训练图为 RGB，掩码为 L，尺寸均为 1024×1024。原始标签 0 是忽略值；1–8 在模型内部映射为 0–7，提交时恢复为 1–8。

## 安装与测试

本地质量检查只需轻量依赖：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check src tests configs
```

服务器已有目标框架环境时，激活该环境并安装本项目本身，避免重复替换 CUDA/PyTorch：

```bash
source /root/autodl-tmp/aic_env/bin/activate
python -m pip install -e . --no-deps
```

## 已测试工作流

以下每个 `aic-uav` 子命令都由端到端测试解析和覆盖。

校验全部训练与测试 PNG：

```bash
aic-uav validate-data /root/autodl-tmp/aic_data/train /root/autodl-tmp/aic_data/test/images
```

用种子 2026 生成 85%/15% 的确定性多标签切分：

```bash
aic-uav make-split /root/autodl-tmp/aic_data/train /root/autodl-tmp/aic_data/splits --val-ratio 0.15 --seed 2026
```

启动单卡训练；配置默认使用 AMP、梯度累积 4 步、AdamW、加权交叉熵 + 0.5 Lovász-Softmax、120000 次迭代：

```bash
aic-uav train configs/segformer_b4_aic.py --work-dir /root/autodl-tmp/aic_work_dirs/segformer_b4
```

使用最佳权重批量预测并恢复提交 ID：

```bash
aic-uav predict configs/segformer_b4_aic.py /root/autodl-tmp/aic_work_dirs/segformer_b4/best_mIoU_iter_120000.pth /root/autodl-tmp/aic_data/test/images /root/autodl-tmp/aic_predictions
```

逐文件检查预测文件名、模式、尺寸和 ID：

```bash
aic-uav validate-submission /root/autodl-tmp/aic_data/test/images /root/autodl-tmp/aic_predictions
```

校验通过后生成根目录无嵌套的提交包：

```bash
aic-uav package /root/autodl-tmp/aic_data/test/images /root/autodl-tmp/aic_predictions /root/autodl-tmp/aic_submit.zip
```

训练生成的最佳权重文件名由 MMEngine 依据实际最佳迭代决定；上面的 `best_mIoU_iter_120000.pth` 是路径示例，推理前应替换为真实文件。

## 设计边界

- 数据、权重、预测、ZIP、日志、报名材料、比赛附件和服务器凭据均被排除在 Git 之外。
- 配置默认执行整图推理，不启用未经本地契约测试的 TTA 或集成策略。
- 参考依据及核验来源见 [docs/references.md](docs/references.md)。

