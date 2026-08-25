# 2026 AIC 无人机航拍语义分割

精简的单模型 SegFormer-B4 方案，覆盖数据校验、共享 Train/Val 划分校验、训练、推理、提交校验和 ZIP 打包。模型训练由 MMSegmentation 1.2.2 / MMEngine 0.10.7 执行，比赛特定逻辑集中在 `aic_uav` 小包中。

## 证据状态

- 已在本地通过 52 项测试：标签映射、坏数据拒绝、划分校验、预测 PNG、提交 ZIP、训练启动调用和完整 CLI 流程。
- 已通过服务器只读盘点确认：目标 OpenMMLab 版本、RTX 4090、6996 对训练样本、500 张初赛测试图及 1024×1024 尺寸。
- 已完成真实 SegFormer-B4 GPU 冒烟测试：10 次训练迭代、70 张临时验证图、验证指标计算和最佳权重保存均成功。该临时划分不代表正式验证集，尚未得到正式 mIoU 或初赛平台分数。

## 服务器目录约定

数据和团队工作区分离；不得复制正式数据：

```text
/root/autodl-tmp/
├── aic_data/
│   ├── train/{images,masks}/*.png
│   └── images/*.png
└── aic_workspace/
    ├── algorithms/<编号>_<记号>_segformer_b4/
    ├── splits/{train,val}.txt
    ├── checkpoints/
    ├── logs/
    ├── predictions/
    └── submissions/
```

训练图为 RGB，掩码为 L，尺寸均为 1024×1024。原始标签 0 是忽略值；1–8 在模型内部映射为 0–7，提交时恢复为 1–8。

正式 split 由团队统一提供。训练前只校验该 split，不在服务器上按 patch 随机重划，以免同一高分辨率场景的相邻 patch 跨 Train/Val 造成空间泄漏。项目仍保留显式确认后的无分组划分工具，仅用于本地合成数据测试，不得作为正式实验划分。

## 本地安装与测试

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check src tests configs
```

## 服务器接入

上传目标目录中的 `<编号>_<记号>` 必须在实际上传前确认，不得自行猜测。代码到位后使用团队入口激活环境：

```bash
source /root/autodl-tmp/aic_workspace/activate.sh
cd /root/autodl-tmp/aic_workspace/algorithms/<编号>_<记号>_segformer_b4
python -m pip install -e . --no-deps
```

不得将服务器地址、密码、访问 Token、正式数据、权重或比赛附件写入 README、脚本或 Git。

## 已测试工作流

校验全部训练与测试 PNG：

```bash
aic-uav validate-data /root/autodl-tmp/aic_data/train /root/autodl-tmp/aic_data/images
```

校验团队共享 split 的完整性和互斥性；如团队同时提供 source-group 映射，可追加 `--groups-file PATH` 检查场景泄漏：

```bash
aic-uav validate-split /root/autodl-tmp/aic_data/train /root/autodl-tmp/aic_workspace/splits
```

先在独立目录运行 5–20 次短训练。该步骤实际经过 DataLoader、forward、backward 和参数更新；示例采用 10 次：

```bash
aic-uav train configs/segformer_b4_aic.py --work-dir /root/autodl-tmp/aic_workspace/checkpoints/<编号>_<记号>_segformer_b4_smoke --smoke-iters 10
```

确认显存、Loss、标签映射和验证指标正常后，在群内说明模型名、预计时间和 GPU 占用，再启动正式训练：

```bash
aic-uav train configs/segformer_b4_aic.py --work-dir /root/autodl-tmp/aic_workspace/checkpoints/<编号>_<记号>_segformer_b4
```

配置使用单卡 batch size 1、AMP、梯度累积 4 步、AdamW、交叉熵 + 0.5 Lovász-Softmax、120000 次迭代。周期权重最多保留 1 个，另保存最佳 mIoU 权重。

选择真实最佳权重，批量预测到 `predictions/`：

```bash
aic-uav predict configs/segformer_b4_aic.py /root/autodl-tmp/aic_workspace/checkpoints/<编号>_<记号>_segformer_b4/best_mIoU.pth /root/autodl-tmp/aic_data/images /root/autodl-tmp/aic_workspace/predictions/<编号>_<记号>_segformer_b4
```

逐文件检查预测文件名、模式、尺寸和 ID：

```bash
aic-uav validate-submission /root/autodl-tmp/aic_data/images /root/autodl-tmp/aic_workspace/predictions/<编号>_<记号>_segformer_b4
```

校验通过后生成根目录无嵌套的提交包：

```bash
aic-uav package /root/autodl-tmp/aic_data/images /root/autodl-tmp/aic_workspace/predictions/<编号>_<记号>_segformer_b4 /root/autodl-tmp/aic_workspace/submissions/<编号>_<记号>_segformer_b4.zip
```

最佳权重的实际文件名以 MMEngine 训练输出为准；推理前应检查文件存在，不得照抄示例覆盖他人的结果。

## Git 与协作边界

- `.gitignore` 排除数据、权重、预测、ZIP、日志、环境文件、私钥、报名材料和 Word/PDF 附件。
- 自动化安全测试扫描 Git 跟踪文本，拒绝 SSH 端点、服务器连接信息和凭据赋值。
- 不删除他人的 checkpoints、logs 或后台任务；修改共享脚本/config 前先用 Git 记录。
- 参考依据及核验来源见 [docs/references.md](docs/references.md)。
