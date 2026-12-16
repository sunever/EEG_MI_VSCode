# 160 Hz 跨被试通道镜像实验

本目录复用组员 [sunever-patch-1 的固定版本](https://github.com/sunever/EEG_MI_VSCode/blob/d76a33ec63064452174033dd027c35bf35ba53f3/EEGMI_SCLDGN_VSCode.zip) 和 [BIAI dataset-v1.0](https://github.com/conan0133/BIAI/releases/tag/dataset-v1.0)。与根目录的 80 Hz 实验独立运行。默认仅跑第 1 折、种子 2026。单折结果不能直接与全部被试、多个种子的平均值比较。

## 运行

在仓库根目录按主 README 安装 Python 3.12、PyTorch 及 requirements.txt 中的依赖。以下命令在同一个环境里执行。

```bash
cd mirror_160hz
python prepare.py
python upstream/download_dataset.py
python compare.py --smoke
python compare.py --fold 1 --seed 2026
python report.py outputs/fold1_seed2026
python plot.py outputs/fold1_seed2026
```

- `prepare.py` 校验 ZIP 的 SHA-256，只提取代码和配置等必要文件。已有组员的压缩包可以用 `python prepare.py --archive /path/to/EEGMI_SCLDGN_VSCode.zip`。
- 已有发布数据时可跳过下载，给 `compare.py` 传 `--data-dir` 指向含四个频段 NPZ、元数据和划分的目录。`--cache` 可指定 NPY 缓存目录。首次运行需为下载和缓存预留约 7 GB 磁盘空间。
- 默认使用 CPU。可用 `--device cuda` 在已经分配并确认独占的 GPU 上运行。共享服务器按所在环境的独占与监控流程启动。输入视图按需缓存，完整实验需要约 6 GiB 输入张量空间，另需训练内存。
- `--smoke` 仅为每组配置做一步训练，输出到 `outputs/smoke`，用于检查流程。`--fold` 可取 1 至 5，`--seed` 控制训练随机性，划分种子固定。输出目录默认区分折与种子。重复运行可续跑已完成的学习率。换设备、改配置或改训练代码后请用不同的 `--out`。
- `report.py` 生成英文两页 PDF 和逐轮验证准确率图，适用于无中文字体的机器。`plot.py` 额外生成中文镜像消融图和损失曲线，可用 `--fonts` 指定包含 NotoSansCJK-Regular.ttc 和 NotoSansCJK-Bold.ttc 的目录。
- 已有组员完整结果时，用 `python seed_analysis.py /path/to/EEGMI_Full_Results.zip` 查看四个模型分折、分种子的被试均值 BA。训练和绘图不依赖该压缩包。

## 实验与评估

沿用上游 full.json 中的训练设置。标准化仅用训练被试估计。各学习率最多训练 100 轮，连续 20 轮验证 BA 未改善就早停。按验证 BA 选学习率和轮次，最终在测试被试上预测。逐轮同时记录普通准确率、BA 和交叉熵。选模不使用测试标签。

- 基线包括 Wide、Wide Matched、Fusion 和 Weighted。
- 在 Wide Matched 与 Fusion 上，训练时按试次以 50% 概率交换左右电极和标签。各频段同步交换，原始通道交换后再按目标通道标准化。投票将原信号的右手概率与镜像信号的左手概率取平均。直接预测和投票使用同一组权重。
- Fusion 另做两个独立对照。将参数平均起点从第 50 轮提前到第 20 轮，或将每批 4 人、每人每类 8 条改为 8 人、每人每类 4 条。两组均不叠加镜像。

`score.py <运行目录>` 可重新汇总各模型的逐试次预测。8 组训练配置对应 12 组测试结果。summary.csv 按被试等权汇总，paired.csv 给出按被试重采样 10,000 次的 BA 差值与区间。history.csv 保存所有候选学习率的训练记录，validation_accuracy.csv 只保留每个配置选中的学习率，selected_by_ba 标识最终选中的轮次。

通道镜像增强参考 [Wang 等，Channel Reflection](https://doi.org/10.1016/j.neunet.2024.106351)。数据来自 [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/)，来源和许可见提取后的 upstream/NOTICE.md。
