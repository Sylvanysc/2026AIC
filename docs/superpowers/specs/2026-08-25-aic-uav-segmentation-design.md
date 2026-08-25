# AIC 2026 无人机语义分割代码设计规格

## 1. 目标

在当前本地项目目录内创建一套精简、可测试的无人机航拍图像语义分割代码，采用单模型 SegFormer-B4，并以服务器已经存在的 OpenMMLab 环境为目标运行环境。

代码覆盖数据校验、训练/验证切分、训练配置、训练启动、批量推理、结果校验和提交 ZIP 打包。真实 GPU 性能、验证集 mIoU 和比赛测试集得分只有在对应环境完成实测后，才能作为已验证结果写入最终技术文档。

## 2. 已知约束

- 训练集包含 6996 对 1024×1024 RGB 图像和单通道标签。
- 初赛测试集包含 500 张 1024×1024 RGB PNG。
- 原始标签 ID 为 0–8，其中 ID 0 是忽略类，不参与 mIoU。
- 最终只允许一个模型，不使用多模型集成或额外数据。
- 允许使用公开的学术预训练权重。
- 提交结果必须为与测试图同名的 1024×1024 单通道、无调色板 PNG，像素值属于 0–8。
- 目标服务器环境为 Python 3.12.5、PyTorch 2.8.0+cu128、MMCV 2.1.0、MMEngine 0.10.7、MMSegmentation 1.2.2。
- 目标服务器数据根目录为 `/root/autodl-tmp/aic_data`。
- 不在代码、配置、文档或 Git 历史中保存服务器凭据。

## 3. 技术方案选择

采用 MMSegmentation 薄封装方案：继承官方 SegFormer-B4 配置，复用 MMEngine 训练循环、AMP、梯度累积、checkpoint、评估和官方推理接口，只实现比赛特有逻辑。

不采用以下方案：

- 不复制或修改 MMSegmentation 框架源码，因为这会增加代码量、维护成本和版本偏差风险。
- 不用纯 PyTorch 重写 SegFormer，因为这会扩大缺陷面，并提高公开预训练权重兼容性验证成本。

## 4. 项目结构

```text
2026AIC/
├── pyproject.toml
├── README.md
├── .gitignore
├── configs/
│   └── segformer_b4_aic.py
├── src/
│   └── aic_uav/
│       ├── __init__.py
│       ├── labels.py
│       ├── dataset.py
│       ├── split.py
│       ├── predict.py
│       ├── submission.py
│       └── cli.py
├── tests/
│   ├── fixtures/
│   ├── test_labels.py
│   ├── test_dataset.py
│   ├── test_split.py
│   ├── test_config.py
│   ├── test_predict.py
│   ├── test_submission.py
│   └── test_cli_e2e.py
└── docs/
    ├── references.md
    └── superpowers/specs/
```

模块职责：

- `labels.py`：唯一保存类别名称、原始/内部 ID 映射、忽略值和类别权重。
- `dataset.py`：检查目录、文件配对、文件格式、图像尺寸、颜色模式和标签取值。
- `split.py`：依据每张图的多标签存在向量，以种子 2026 生成确定性的 85%/15% 分层切分，不复制数据文件。
- `predict.py`：调用 MMSegmentation `init_model` 和 `inference_model` 批量预测，将内部 ID 0–7 还原为比赛 ID 1–8，并写入无调色板灰度 PNG。
- `submission.py`：逐文件验证测试结果并生成根目录无嵌套的 ZIP。
- `cli.py`：使用标准库 `argparse` 提供统一命令行入口。
- `configs/segformer_b4_aic.py`：模型、数据管线、损失、优化器、调度器和运行时的唯一训练配置。

CLI 子命令：

- `validate-data`
- `make-split`
- `train`
- `predict`
- `validate-submission`
- `package`

`train` 只通过官方 `Config.fromfile` 和 `Runner.from_cfg(...).train()` 启动训练，不实现自定义训练器。

## 5. 标签与数据流

训练时使用 `reduce_zero_label=True`：

- 原始 ID 0 转换为 `ignore_index=255`。
- 原始 ID 1–8 转换为模型内部 ID 0–7。
- SegFormer 解码头设置 `num_classes=8`。
- 推理得到内部 ID 0–7 后统一加 1，恢复为提交 ID 1–8。

提交中不主动生成忽略 ID 0。若后续需要针对无效区域输出 0，必须有单独规则依据、失败测试和用户批准。

## 6. 模型与训练配置

- 模型：SegFormer-B4 / MixVisionTransformer B4 / SegFormerHead。
- 预训练：OpenMMLab 公开的 ImageNet-1K `mit_b4_20220624-d588d980.pth`。
- 输入：1024×1024。
- 单卡 micro batch：1。
- AMP：启用动态 loss scaling。
- 梯度累积：4，等效 batch size 4。
- 梯度裁剪：`max_norm=1.0`。
- 优化器：AdamW，基础学习率 3e-5，betas (0.9, 0.999)，weight decay 0.01。
- 归一化层不衰减，解码头学习率倍率为 10。
- 学习率：1500 iteration 线性 warmup，随后 PolyLR。
- 最大训练：120000 micro iterations。
- 验证间隔：2000 iterations。
- 日志间隔：50 iterations。
- checkpoint：保存 mIoU 最优模型与最近模型，限制保留数量以控制磁盘占用。

损失函数：

```text
1.0 × Weighted CrossEntropy + 0.5 × Lovász-Softmax
```

内部类别顺序及 CE 权重：

```python
[0.4215, 0.5218, 0.7469, 0.8894, 1.6470, 0.4158, 0.8370, 2.5206]
```

对应背景、建筑、道路、水体、荒地、森林、农田、车辆。权重由服务器训练标签的有效像素频率采用平方根反频率并归一化得到。

训练增强：

- 随机缩放范围 0.5–2.0。
- 1024×1024 随机裁剪，`cat_max_ratio=0.95`。
- 水平与垂直翻转。
- 0/90/180/270 度整数旋转。
- PhotoMetricDistortion。
- 轻度高斯模糊。

首版不实现自定义稀有类别采样器，避免在类别权重、Lovász 和采样三处同时补偿而难以归因。

## 7. 错误处理

以下条件必须立即失败并返回非零退出状态，错误消息需包含具体路径和原因：

- 数据目录不存在或没有文件。
- 训练图像与标签数量或文件名集合不一致。
- 输入不是 PNG、1024×1024 或规定颜色模式。
- 标签包含 0–8 以外的值。
- 切分存在重复、遗漏或训练/验证交叉。
- checkpoint 缺失或加载失败。
- 预测图不是 1024×1024 单通道无调色板 PNG。
- 预测 ID 不属于 1–8。
- 预测文件名集合与测试集不一致。
- ZIP 含嵌套目录、非 PNG、缺失文件或额外文件。

不得静默跳过坏文件。

## 8. 测试策略与交付门禁

所有自有生产代码严格采用 Red-Green-Refactor：先写一个因功能缺失而正确失败的测试，再实现使其通过的最少代码。

测试层级：

1. 单元测试：标签映射、类别权重、数据检查、切分、PNG 输出、提交验证和 ZIP 结构。
2. 配置测试：加载完整 B4 配置并断言模型、类别数、损失、AMP、梯度累积和关键训练参数。
3. CPU 集成测试：用微型合成数据及轻量测试模型跑通加载、单步训练、预测、提交验证和打包。
4. CLI 端到端测试：覆盖 README 中出现的每条本项目命令。
5. 静态检查：Ruff。

本地交付门禁：

- Pytest 全部通过。
- Ruff 无错误。
- CPU 端到端链路通过。
- README 中的本项目命令均有自动化测试覆盖。

真实 SegFormer-B4 的 GPU 显存、训练速度、验证 mIoU、预测耗时和比赛测试集成绩必须等待服务器或比赛平台实测，不得以配置检查或 CPU 微型测试替代。

## 9. 文档与来源管理

`docs/references.md` 只收录比赛官方指导书、原始论文、DOI/arXiv 官方记录、OpenMMLab/PyTorch 官方文档和方法作者官方仓库。引用信息在写入前核对作者、题名、年份、会议及 DOI/arXiv 标识。

文档使用以下状态标签：

- 已由本地自动化测试验证。
- 仅通过配置或接口检查。
- 等待服务器 GPU 验证。
- 等待比赛平台评分。

README 只描述被测试覆盖的本项目命令，不将预期性能写成实测性能。最终技术方案文档只记录已有测试证据的代码行为和实验结果。

## 10. Git 与发布边界

本地初始化 Git，并最终将安全范围内的版本推送到 `https://github.com/Sylvanysc/2026AIC`。

允许进入仓库：

- `src/`
- `configs/`
- `tests/`
- `docs/`
- `pyproject.toml`
- `README.md`
- `.gitignore`

不得进入仓库：

- `报名材料/` 及其中的个人资料和图片。
- `.docx_review/`。
- 比赛指导书附件。
- 数据集、模型权重、checkpoint、训练日志、预测结果、提交 ZIP。
- SSH 或其他凭据。
- 虚拟环境、缓存和编辑器状态。

在完整测试通过前不推送实现版本。设计规格可以先作为独立提交保存在本地 Git 历史中。

## 11. 已核对的框架来源

- MMSegmentation 1.2.2 配置系统：<https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/docs/en/user_guides/1_config.md>
- MMSegmentation 1.2.2 推理接口：<https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/apis/inference.py>
- MMSegmentation 1.2.2 SegFormer-B4 1024 配置：<https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/segformer/segformer_mit-b4_8xb1-160k_cityscapes-1024x1024.py>
- MMEngine 优化器封装：<https://mmengine.readthedocs.io/en/latest/tutorials/optim_wrapper.html>

