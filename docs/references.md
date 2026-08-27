# 参考依据与核验记录

核验日期：2026-08-25。论文元数据先由 arXiv/Crossref 提取，再与会议官方页面交叉核验；软件行为引用固定版本的官方发布页、文档或源码。

## 比赛规则

1. 《全球校园人工智能算法精英大赛·算法挑战赛·无人机低空航拍图像语义分割》，赛题指导书，2026。它是类别、数据格式与提交约束的原始依据。原附件只保留在本地工作区，不纳入 Git；文档未提供可核验的个人作者元数据，因此不补写作者。

## 方法论文

2. Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M. Alvarez, Ping Luo. “SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.” *Advances in Neural Information Processing Systems*, 34:12077–12090, 2021. [NeurIPS 官方页面](https://proceedings.neurips.cc/paper/2021/hash/64f1f27bf1b4ec22924fd0acb550c235-Abstract.html)，[arXiv:2105.15203](https://arxiv.org/abs/2105.15203)。作者、题名、卷、年份和页码由 NeurIPS 官方 BibTeX 核验。

3. Maxim Berman, Amal Rannen Triki, Matthew B. Blaschko. “The Lovász-Softmax Loss: A Tractable Surrogate for the Optimization of the Intersection-Over-Union Measure in Neural Networks.” *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4413–4421, 2018. [DOI: 10.1109/CVPR.2018.00464](https://doi.org/10.1109/CVPR.2018.00464)，[CVF 官方开放版本](https://openaccess.thecvf.com/content_cvpr_2018/html/Berman_The_LovaSz-Softmax_Loss_CVPR_2018_paper.html)。DOI 元数据与 CVF 作者、题名和页码一致。

4. Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, Rohit Girdhar. “Masked-attention Mask Transformer for Universal Image Segmentation.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 1290–1299, 2022. [CVF 官方开放版本](https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.html)，[arXiv:2112.01527](https://arxiv.org/abs/2112.01527)。本项目的 query-based Mask2Former 解码头、masked attention 与匹配损失结构据此选型。

5. Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. “Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows.” *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 10012–10022, 2021. [CVF 官方开放版本](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html)，[arXiv:2103.14030](https://arxiv.org/abs/2103.14030)。Swin-B 的层数、通道、注意力头数和窗口结构以论文和官方实现为依据。

## 框架与配置

6. OpenMMLab. MMSegmentation v1.2.2, 2023. [官方发布页](https://github.com/open-mmlab/mmsegmentation/releases/tag/v1.2.2)，[v1.2.2 配置指南](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/docs/en/user_guides/1_config.md)，[v1.2.2 推理 API 源码](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/apis/inference.py)。本项目的配置加载和推理入口据此固定。

7. OpenMMLab. SegFormer MiT-B4 1024×1024 Cityscapes config, MMSegmentation v1.2.2. [官方固定版本配置](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/segformer/segformer_mit-b4_8xb1-160k_cityscapes-1024x1024.py)。本项目采用其中的 B4 深度 `[3, 8, 27, 3]`、通道 `[64, 128, 320, 512]` 和官方 ImageNet 权重 URL。

8. OpenMMLab. Mask2Former Swin-B 640×640 ADE20K config, MMSegmentation v1.2.2. [官方固定版本配置](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/mask2former/mask2former_swin-b-in1k-384x384-pre_8xb2-160k_ade20k-640x640.py)。本项目沿用其 Swin-B 主干、MSDeformAttn pixel decoder、9 层 transformer decoder、100 queries、Hungarian matching 与损失权重，并针对 8 类 1024×1024 航拍数据调整数据和显存配置。

9. OpenMMLab. MMDetection v3.3.0, 2023. [官方发布页](https://github.com/open-mmlab/mmdetection/releases/tag/v3.3.0)。MMSegmentation 1.2.2 的 Mask2Former 配置复用 MMDetection 注册的 pixel decoder、损失函数、matching cost、assigner 和 sampler，因此该依赖被显式固定并在训练前检查。

10. OpenMMLab. MMEngine v0.10.7 OptimWrapper documentation. [固定版本 Runner 源码](https://mmengine.readthedocs.io/en/v0.10.7/_modules/mmengine/runner/runner.html)，[OptimWrapper 教程](https://mmengine.readthedocs.io/en/v0.10.7/tutorials/optim_wrapper.html)。`AmpOptimWrapper`、`accumulative_counts` 与梯度裁剪配置据此使用。

11. OpenMMLab. MMSegmentation 1.2.2 dataset documentation. [数据集指南](https://mmsegmentation.readthedocs.io/en/latest/advanced_guides/datasets.html)。其中明确 `reduce_zero_label=True` 将原始 0 映射为 255，并将其余标签减 1；这与本项目的 0 忽略、1–8 → 0–7 契约一致。
