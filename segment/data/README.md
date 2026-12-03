# Paired datasets

原始 Dataset 返回 `reference`、`query` 和 `labels`。两张图为 RGB uint8 HWC，
`labels` 是与 Query 对齐的 uint8 mask，0 表示背景，255 表示前景。PSCD 默认以 `t0` 为 Query、`t1` 为参考图，
`mask_source="t1"` 时交换两者。VL-CMU-CD 以 `t0` 为 Query、`t1` 为参考图。
PSCD 和 VL-CMU-CD 的 `get_raw_sample()` 按时间顺序返回 `(t0, t1, labels)`。

## 原尺寸与指定尺寸

`TargetSizeDataset` 每个实例接受一个 `size=(H, W)`，长度与原始数据一致。
每次取样用 torchvision 的 `RandomResizedCrop.get_params` 在原图上选取一个窗口，
再用 `resized_crop` 将 Reference、Query 和 Label 的同一窗口缩放至 `H × W`。
`scale` 控制裁剪面积占原图的比例（默认 `(0.5, 1.0)`），`ratio` 控制窗口宽高比
（默认 `(0.8, 1.25)`）。RGB 使用双线性插值，Label 使用最近邻插值。窗口可能只包含背景。
采样不到满足范围的窗口时，torchvision 会回退到中心裁剪。PSCD 全景图使用默认范围时会触发这个回退。
随机缩放和裁剪使用当前进程的 PyTorch 随机状态，可由 Trainer 统一设种子，
多进程加载时沿用 DataLoader 为各 worker 初始化的随机状态。
`ProcessedDataset` 调用 processor，返回 `pixel_values`（Reference）、
`pixel_values_pair`（Query）和 int64 `labels`。标签在这一层从 0/255 转为 0/1。

```python
from segment.data import ProcessedDataset, SD1, TargetSizeDataset
from segment.models.scene_change import SceneChangeProcessor

raw = SD1()
processor = SceneChangeProcessor()
source = ProcessedDataset(raw, processor=processor)
target = ProcessedDataset(
    TargetSizeDataset(raw, size=(448, 672), scale=(0.5, 1.0)),
    processor=processor,
)
```

`ProcessedDataset` 默认将高、宽分别对齐到最近的 patch 倍数，最少为一个 patch。
例如 patch size 为 14 时，裁剪输出 `(450, 680)` 会对齐到 `(448, 686)`。
已对齐的图像和标签保留几何尺寸。原尺寸路径如果传入了显式 processor 尺寸配置，
则沿用该配置。同步翻转可在 `ProcessedDataset(hflip_prob=...)` 上启用。

`BucketBatchSampler` 按 `output_size(index)` 返回的最终 `(H, W)` 分桶，支持
`ConcatDataset` 和 `Subset`。固定目标尺寸直接计算，内置原始 Dataset 从图像头读取尺寸。
自定义 Dataset 可实现 `spatial_size(index)` 避免取样时解码图像。

```python
from torch.utils.data import ConcatDataset, DataLoader
from segment.data import BucketBatchSampler

dataset = ConcatDataset([source, target])
sampler = BucketBatchSampler(dataset, batch_size=2)
loader = DataLoader(dataset, batch_sampler=sampler)
```

默认使用 PyTorch 随机状态打乱桶内样本和 batch 顺序。开启 `drop_last=True` 时，
各桶不足一批的尾部样本会分别丢弃。

运行 `python -m segment.tools.preview_target_size --height 448 --width 672`
查看 SD1 两条路径的输出形状。

## MVTec AD 2

`from segment.data import MVTecAD2`

The default root is the repository's `data_/mvtec_ad_2`. An explicit root can
also be its parent or a single category directory. `categories=["can"]` selects
a subset; all locally available categories are otherwise discovered.

Each sample contains a normal **reference** from the same category's
`train/good` and a **query** from the selected split. Matching filenames in
public `good` and `bad` are **not** assumed to identify clean/defective twins.
References are selected by a stable hash of category, query folder, base image
ID and `reference_seed` (default 0). Variants of one query ID share a reference.
Train self-pairs are excluded; at least two normal images are needed for train.
References do not establish geometric correspondence: normal object appearance,
pose, texture and lighting can differ from the query.

| mode | query directory | labels |
| --- | --- | --- |
| `train` | `train/good` | zero mask |
| `val` | `validation/good` | zero mask |
| `test` | `test_public/good`, `test_public/bad` | zero for good; supplied mask for bad |
| `private` | `test_private` | omitted |
| `private-mixed` | `test_private_mixed` | omitted |

Public bad masks are loaded from `test_public/ground_truth/bad/<stem>_mask.png`
and binarized with `mask > 0`. Their coordinate system belongs to the **query**,
not the reference. `get_raw_sample(i)` returns RGB uint8 reference/query arrays
and an int64 mask, or `None` for private data. `dataset[i]` returns
`pixel_values`, `pixel_values_pair`, and (only for labeled splits) `labels`.
Horizontal flips affect both images and labels together. Image/mask dimensions
are checked; the loader does not register images or silently resize them.

`pairs` exposes immutable `MVTecAD2Pair` records (category, reference, query,
mask); `filenames` identifies queries relative to the resolved root.

### Training protocol warning

The CLI accepts `--dataset mvtec-ad2`; `--evaluate-test` uses the public test
split. **Official train/val have no anomalies. Training the existing supervised
cross-entropy segmentation head on these zero masks alone cannot learn anomaly
segmentation**; the factory emits a warning. Normal validation F1 is not an
appropriate criterion for selecting an anomaly segmentation model.

This first loader preserves the official splits. A useful training recipe needs
synthetic anomalies, an anomaly-detection objective, or a separate explicitly
supervised development split. If public labeled cases are split for supervised
experiments, keep all variants of each physical case together and do not report
those experiments as the original unsupervised benchmark. Private data must not
receive fabricated zero masks or enter supervised evaluation without ground truth.

Dataset usage follows the locally supplied MVTec AD 2 license
(CC BY-NC-SA 4.0); the loader does not alter those terms.
# PSCD 数据集

只提供加载和在线预处理代码，不复制/下载原始图片；不依赖参考项目、`py_utils`
或其 `data_factory`。Dataset 扫描 `t0` 下全部 PNG，并按同名文件配对。

## 本地目录

默认从仓库根目录的 `data_/PSCD` 查找；自动识别解压产生的下一层 `PSCD`。
也可以显式传入其他路径。数据根目录中应有 `t0`、`t1`、`mask_t0`、`mask_t1`，
同一样本使用相同 PNG 文件名。代码只要求当前选择的掩码目录存在。

## 使用

```python
from torch.utils.data import DataLoader
from segment.data import CroppedPSCD, DiffViewPSCD, PSCD, ProcessedDataset

dataset = ProcessedDataset(CroppedPSCD(), hflip_prob=0.5)
loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)
batch = next(iter(loader))
# pixel_values / pixel_values_pair: float32 [B,3,224,224]，范围 [0,1]
# labels: int64 [B,224,224]，0=未变化，1=变化
outputs = model(**batch)  # model 是 SceneChangeForSemanticSegmentation
outputs.loss.backward()

shifted = DiffViewPSCD(adjacent_distance=-1)
full = PSCD()
before, after, labels = full.get_raw_sample(0)  # uint8 HWC，uint8 HWC，uint8 HW（0/255）
```

- `PSCD` 返回整图。`ProcessedDataset` 使用默认 processor 时将高、宽对齐到 14 的整数倍。
- `CroppedPSCD`：每张原图默认生成 15 个 224×224 重叠块，横向步长 57、前缀 1。
  770 张原图对应 11,550 个裁剪样本。裁剪名称如 `00000000.3.png` 只是样本标识，
  不会生成这些文件。
- `DiffViewPSCD`：将 t0 第 i 块与 t1 第 i+distance 块配对；默认 ±1 位移 57 像素，
  每张原图保留 14 对。非重叠区域的 t0 标签置 0，复现参考策略，不设为 ignore。
  仅支持 t0 监督；普通数据集可用 `mask_source="t1"` 切换监督。
- `ProcessedDataset` 可接收自定义 `SceneChangeProcessor`；默认不做 ImageNet 标准化。
  原始 mask 为 0/255，`ProcessedDataset` 统一映射到 0/1。
- `filenames=["00000000.png", ...]` 可筛选原图子集。
- 同步水平翻转使用 PyTorch 随机数；默认关闭，可显式设置概率。

## 原始尺寸与参考协议的区别

本地下载数据的原图实际为 **4096×1152**；参考加载器硬编码 **1024×224**，
但没有提供把高分辨率图片转换到该尺寸的步骤。

本实现的裁剪版新增 `resize_panorama=True`（默认）：先将双图和标签同步缩放到
**1024×224**，再滑窗裁剪。RGB 用 PIL 双线性插值，二值标签用最近邻，保持 0/255。
这会改变原图宽高比，是当前数据的适配策略，**不声称与作者未公开的预处理一致**。
已有 1024×224 数据不会重复缩放；设置 `resize_panorama=False` 可严格要求输入该尺寸。
整图 `PSCD` 及它的 `get_raw_sample()` 不应用这一缩放。

`ProcessedDataset` 默认不做 mean/std 标准化，每个样本输出无 batch 轴的 Tensor 字典，
可直接由默认 DataLoader collate 成模型输入。整图尺寸较大，注意显存消耗。

## 可视化

[PSCD Viewer](../../apps/pscd_viewer/README.md) 可并排查看实际处理后的 Reference / Query /
Label RGB、监督坐标标签叠加，以及整图/裁剪/错位模式。仓库根目录启动：

```bash
python -m apps.pscd_viewer --no-browser
```

打开 http://127.0.0.1:7877 。默认使用当前本地 PSCD 数据，不加载模型或生成预测。

## 测试

仓库根目录运行（无下载，使用合成图片）：

```bash
python -m unittest segment.tests.test_pscd -v
```

## 来源与条款

固定划分与裁剪/错位协议来自 Chad Lin 的 MIT 项目
https://github.com/ChadLin9596/Robust-Scene-Change-Detection ，代码许可证见
[../LICENSE](../LICENSE) 和 [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
PSCD 原始数据另有使用条款：仅用于学术研究，未经许可不得再分发，论文使用须引用
Sakurada et al., *Weakly Supervised Silhouette-based Semantic Scene Change Detection* (2020)。
详见 https://kensakurada.github.io/pscd/term_of_use.html 及下载数据中的条款。

## VL-CMU-CD 数据集

`VLCMUCD` 和 `DiffViewVLCMUCD` 加载本地 VL-CMU-CD-binary255 数据，不会下载或复制原图。
默认识别仓库内的 `data_/VL-CMU-CD2/VL-CMU-CD-binary255`，也可传入该目录或其父目录。
数据需要采用以下结构，且 `t0`、`t1`、`mask` 中同名 PNG 一一配对：

```text
VL-CMU-CD-binary255/
├── train/{t0,t1,mask}/
└── test/{t0,t1,mask}/
```

```python
from torch.utils.data import DataLoader
from segment.data import DiffViewVLCMUCD, ProcessedDataset, VLCMUCD

dataset = ProcessedDataset(VLCMUCD())
batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=True)))
# pixel_values / pixel_values_pair: float32 [B,3,518,518] by default
# labels: int64 [B,518,518], 0=未变化，1=变化
outputs = model(**batch)

shifted = DiffViewVLCMUCD(adjacent_distance=1)
```

- Dataset 合并原始 `train`、`val`（如有）和 `test` 目录。每个样本从同一个来源目录读取图像和 mask。也支持直接包含 `t0`、`t1`、`mask` 的目录。
- 默认 `ProcessedDataset` 将 512×512 RGB 缩放到最近的 patch-size 14 倍数，即 518×518。`get_raw_sample(index)` 返回原始 uint8 RGB 与 uint8 0/255 标签。
- 标签采用 `mask > 0` 二值化。binary255 发布版的灰度标签含 0 到 255 之间的中间值；原始 Dataset 将所有非零值统一为 255，`ProcessedDataset` 再映射到变化类 1。
- `DiffViewVLCMUCD` 在同一 group 和视角内按序列编号排序。`adjacent_distance` 是序列位置偏移，支持正、负非零整数，标签来自 t0。
- `filenames=[...]` 可从全部来源中选取 PNG 子集。`hflip_prob` 默认关闭；需要数据增强时可在训练集显式设置。

离线合成数据测试：

```bash
python -m unittest segment.tests.test_vl_cmu_cd -v
```

VL-CMU-CD 的错位配对方法参考 Chad Lin 的 MIT 项目
https://github.com/ChadLin9596/Robust-Scene-Change-Detection 。数据文件的使用条件以其来源页面和数据发布许可为准。

### MVTec AD（原版）

`from segment.data import MVTec` 默认读取 `data_/mvtec`。每条样本包含同类别
`train/good` 参考图、`test/<defect>/<id>.png` 异常待检图，以及
`ground_truth/<defect>/<id>_mask.png` 二值标签。可用 `categories` 选择类别，
用 `reference_seed` 控制参考图和异常图的可复现打乱顺序。每个产品类别先合并
全部缺陷类型的异常图，再取 `max(正常图数量, 异常图数量)` 组配对，数量较少的一侧
循环取用。总长度为各类别配对数之和。标签坐标属于待检图。

运行 `python -m apps.mvtec_viewer --no-browser`，打开
`http://127.0.0.1:7880` 浏览原图、模型输入和 mask 叠加预览。

### BTAD

`from segment.data import BTAD` 默认读取 `data_/BTAD/BTech_Dataset_transformed`。
每条样本使用同类别 `train/ok` 的正常图作为参考、`test/ko` 的异常图作为 Query，
以及 `ground_truth/ko` 下文件名主干相同的 BMP 或 PNG 作为二值标签。
可用 `categories` 选择类别。配对规则与原版 MVTec AD 相同，每个类别分别打乱两侧，
循环使用数量较少的一侧。默认共有 `400 + 399 + 1000 = 1799` 组配对。

```python
from segment.data import BTAD

dataset = BTAD(categories=["01", "03"], reference_seed=0)
reference, query, label = dataset.get_raw_sample(0)
sample = dataset[0]  # reference、query、labels
```

浏览样本请运行 `python -m apps.btad_viewer --no-browser`，详见
[BTAD 查看器说明](../../apps/btad_viewer/README.md)。

### SD1 LabelMe

`SD1` 默认读取 `data_/SD1`。Reference 来自 `good/`，Query 来自 `bad/`。
每张异常图需要同名 LabelMe JSON，例如 `bad/a.jpg` 对应 `bad/a.json`。
LabelMe 的多边形在 Query 尺寸下合并为二值 mask，再与 Query 同步预处理。
Reference、Query 和 Label 默认保留顶部 `[0, 1891)` 行，沿用项目的 SD1 有效区域配置。
`valid_height` 可指定其他截止高度，传入 `None` 时读取全高。

参考图和异常图各自按 `reference_seed` 打乱，数量较少的一侧循环使用。
`SD1()` 构建完整配对。调用 `train_val_split()` 按配对索引划分并返回两个
`Subset`，可用 `val_fraction` 指定验证比例。
划分使用独立的 `seed`（默认 42），同一份数据、比例和 seed 会得到相同的索引。
原始异常图可能被多个配对复用，因此同一原图可能出现在两个子集中。

```python
from segment.data import SD1

dataset = SD1()
train_dataset, val_dataset = dataset.train_val_split(seed=42)
sample = val_dataset[0]  # reference、query、labels
```

运行 `python -m apps.sd1_labelme_viewer --no-browser` 浏览配对，详见
[SD1 LabelMe 查看器说明](../../apps/sd1_labelme_viewer/README.md)。

### VisA

`VisA` 默认读取 `data_/VisA_20220922`。Reference 来自同类的 `Data/Images/Normal`，
Query 来自 `Data/Images/Anomaly`。Query 与 `Data/Masks/Anomaly/<id>.png`
按文件名主干匹配，所有非零标签值统一为前景 255。

每个类别先按 `reference_seed` 打乱两侧，再循环使用较短的一侧，生成
`max(正常图数, 异常图数)` 条配对。本地 VisA 共 12 个类别、9,621 条配对。

```python
from segment.data import ProcessedDataset, VisA

raw = VisA(categories=["pcb1"])
sample = raw[0]  # reference、query、labels
inputs = ProcessedDataset(raw)[0]  # pixel_values、pixel_values_pair、labels
```

浏览样本请运行 `python -m apps.visa_viewer --no-browser`，详见
[VisA 查看器说明](../../apps/visa_viewer/README.md)。

## Copy-Paste 训练增强

训练入口默认对 SD1 训练集使用 Copy-Paste，应用概率为 `0.3`。可用 `--sd1-copy-paste-prob 0` 关闭。混合训练时 donor 仍取自划分后的 SD1 训练集。

SD1 的 donor 缺陷在粘贴前有 `0.8` 的概率在 `−180°` 到 `180°` 之间随机旋转。用 `--sd1-copy-paste-rotation-prob` 可调整概率。独立使用 wrapper 时，可以用 `rotation_prob` 启用旋转，并用 `rotation_range` 指定角度范围。

随机旋转前，SD1 默认以 `0.3` 的概率沿 donor 缺陷的旋转最小面积外接矩形的长短轴改变形状。设采样倍率为 `r`，长轴乘 `√r`、短轴除以 `√r`，连续几何下保持面积。用 `--sd1-copy-paste-ratio-prob` 调整概率，`--sd1-copy-paste-ratio-range 0.8 1.25` 指定倍率范围。独立使用 wrapper 时可设置 `ratio_prob` 和 `ratio_range`。

SD1 默认还对 donor 单独应用亮度和对比度扰动（概率 `0.5`、幅度各 `±10%`），融合时为每个缺陷独立采样不透明度 `0.85–1.0`，高斯羽化的 sigma 为 `0.3–0.7`。颜色、透明度和羽化仅作用于粘贴区域的 RGB，语义 mask 保持二值。

对应的训练选项为 `--sd1-copy-paste-color-prob`、`--sd1-copy-paste-opacity-range`、`--sd1-copy-paste-blend-mode` 和 `--sd1-copy-paste-blend-sigma-range`。纯硬粘贴可使用 `--sd1-copy-paste-opacity-range 1 1 --sd1-copy-paste-blend-mode hard`。

对选定的训练集使用 `CopyPasteDataset`，并将它放在 `ProcessedDataset` 之前。此增强需要 AlbumentationsX 2.6.6 或更新的 2.x 版本及 OpenCV，其他数据集 wrapper 无需安装它们。

```python
from segment.data import CopyPasteDataset, ProcessedDataset, SD1

train, val = SD1().train_val_split()
train = ProcessedDataset(CopyPasteDataset(train, prob=0.3, scale=(0.5, 1.0)))
val = ProcessedDataset(val)
```

默认从同一训练集的另一张待测图取一个连通缺陷。可以用 `donor_dataset` 指定单独的 donor 集，也可以用 `num_donors` 设置每次抽取的 donor 数。请使用仅包含训练样本的 donor 集。

AlbumentationsX 会裁紧 donor mask、等比例缩小并随机粘贴，允许覆盖已有缺陷。`scale` 是相对适配目标尺寸后的缩放范围。模板图保持原样，待测图和二维 `0/255` 语义 mask 同步更新。抽到的 donor 都没有缺陷时返回原样本。
