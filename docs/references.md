# 参考依据与核验记录

核验日期：2026-08-25。论文元数据先由 arXiv/Crossref 提取，再与会议官方页面交叉核验；软件行为引用固定版本的官方发布页、文档或源码。

## 比赛规则

1. 《全球校园人工智能算法精英大赛·算法挑战赛·无人机低空航拍图像语义分割》，赛题指导书，2026。它是类别、数据格式与提交约束的原始依据。原附件只保留在本地工作区，不纳入 Git；文档未提供可核验的个人作者元数据，因此不补写作者。

## 方法论文

2. Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M. Alvarez, Ping Luo. “SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.” *Advances in Neural Information Processing Systems*, 34:12077–12090, 2021. [NeurIPS 官方页面](https://proceedings.neurips.cc/paper/2021/hash/64f1f27bf1b4ec22924fd0acb550c235-Abstract.html)，[arXiv:2105.15203](https://arxiv.org/abs/2105.15203)。作者、题名、卷、年份和页码由 NeurIPS 官方 BibTeX 核验。

3. Maxim Berman, Amal Rannen Triki, Matthew B. Blaschko. “The Lovász-Softmax Loss: A Tractable Surrogate for the Optimization of the Intersection-Over-Union Measure in Neural Networks.” *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4413–4421, 2018. [DOI: 10.1109/CVPR.2018.00464](https://doi.org/10.1109/CVPR.2018.00464)，[CVF 官方开放版本](https://openaccess.thecvf.com/content_cvpr_2018/html/Berman_The_LovaSz-Softmax_Loss_CVPR_2018_paper.html)。DOI 元数据与 CVF 作者、题名和页码一致。

## 框架与配置

4. OpenMMLab. MMSegmentation v1.2.2, 2023. [官方发布页](https://github.com/open-mmlab/mmsegmentation/releases/tag/v1.2.2)，[v1.2.2 配置指南](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/docs/en/user_guides/1_config.md)，[v1.2.2 推理 API 源码](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/apis/inference.py)。本项目的配置加载和推理入口据此固定。

5. OpenMMLab. SegFormer MiT-B4 1024×1024 Cityscapes config, MMSegmentation v1.2.2. [官方固定版本配置](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/segformer/segformer_mit-b4_8xb1-160k_cityscapes-1024x1024.py)。本项目采用其中的 B4 深度 `[3, 8, 27, 3]`、通道 `[64, 128, 320, 512]` 和官方 ImageNet 权重 URL。

6. OpenMMLab. MMEngine v0.10.7 OptimWrapper documentation. [固定版本 Runner 源码](https://mmengine.readthedocs.io/en/v0.10.7/_modules/mmengine/runner/runner.html)，[OptimWrapper 教程](https://mmengine.readthedocs.io/en/v0.10.7/tutorials/optim_wrapper.html)。`AmpOptimWrapper`、`accumulative_counts` 与梯度裁剪配置据此使用。

7. OpenMMLab. MMSegmentation 1.2.2 dataset documentation. [数据集指南](https://mmsegmentation.readthedocs.io/en/latest/advanced_guides/datasets.html)。其中明确 `reduce_zero_label=True` 将原始 0 映射为 255，并将其余标签减 1；这与本项目的 0 忽略、1–8 → 0–7 契约一致。
