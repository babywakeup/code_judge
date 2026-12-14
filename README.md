# Code Judge

本仓库包含[周期模板匹配（Python）](periodic_template_matcher/README.md)、[周期模板匹配（C++）](periodic_template_matcher_cpp/README.md)和[双图变化分割](segment/README.md)。下面记录变化分割实验使用的通域和垂域数据，以及新环境中的复现步骤。

## 通域与垂域数据

`data_/` 位于仓库根目录，已被 Git 忽略。克隆仓库不会获得原图、标签或压缩包；加载器也不会自动下载。请从原发布渠道按许可证获取公开数据，或从有权限的备份恢复实验所用版本。解包后以目录树为准，不要让压缩包自带的父目录额外嵌套一层。

| 域 | 数据集 | `--dataset` | 复现时准备的数据 |
| --- | --- | --- | --- |
| 通域 · 场景变化 | [PSCD](https://kensakurada.github.io/pscd/) | `pscd` | `PSCD.zip`；保留同名的时相图和掩码，使用前确认[数据条款](https://kensakurada.github.io/pscd/term_of_use.html) |
| 通域 · 场景变化 | VL-CMU-CD | `vl-cmu-cd` | `VL-CMU-CD-binary255.zip`，即带 `t0`、`t1` 和二值监督掩码的 Binary255 版，不是任意原始 VL-CMU-CD 发布包 |
| 通域 · 工业异常 | [BTAD](https://github.com/pankajmishra000/VT-ADL) | `btad` | `BTAD.zip` 中的 `BTech_Dataset_transformed/`，类别为 `01`、`02`、`03` |
| 通域 · 工业异常 | [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) | `mvtec` | `mvtec_anomaly_detection.tar.xz`，使用原版 MVTec AD；本地另有 `mvtec_ad_2.tar.gz`，不用于下述六数据集混训 |
| 通域 · 工业异常 | [VisA](https://github.com/amazon-science/spot-diff) | `visa` | `VisA_20220922.tar`，保留 12 个类别的 `Data/` 目录及发布包中的 `split_csv/` |
| 垂域 · 项目缺陷 | SD1 LabelMe | `sd1` | 从有权限的备份恢复同一批 `good/`、`bad/` 图像和 LabelMe 标注；`source/SD-1/` 的 XML 标注不是该训练入口的输入，不能直接替换 |

### 落盘目录结构

以下列出加载器使用的路径和关键的发布包目录。`<类别>`、`<缺陷类型>`、`<id>` 为占位符，压缩包和缓存无需保留在数据目录中。

```text
data_/
├── PSCD/
│   ├── t0/<id>.png
│   ├── t1/<id>.png
│   ├── mask_t0/<id>.png
│   └── mask_t1/<id>.png
├── VL-CMU-CD2/
│   └── VL-CMU-CD-binary255/
│       ├── train/{t0,t1,mask}/<id>.png
│       └── test/{t0,t1,mask}/<id>.png
├── BTAD/
│   └── BTech_Dataset_transformed/
│       └── <类别>/
│           ├── train/ok/
│           ├── test/ko/
│           └── ground_truth/ko/
├── mvtec/
│   └── <类别>/
│       ├── train/good/
│       ├── test/<缺陷类型>/<id>.png
│       └── ground_truth/<缺陷类型>/<id>_mask.png
├── VisA_20220922/
│   ├── split_csv/
│   └── <类别>/Data/
│       ├── Images/Normal/
│       ├── Images/Anomaly/
│       └── Masks/Anomaly/<id>.png
└── SD1/
    ├── good/<正常图>.jpg
    └── bad/
        ├── <异常图>.jpg
        └── <异常图>.json
```

- **PSCD / VL-CMU-CD**：按同名 PNG 配对，默认以 `t1` 为参考图、`t0` 为待检图。PSCD 默认使用 `mask_t0`；VL-CMU-CD 的图像和 `mask` 必须来自同一个发布包子划分。
- **BTAD / MVTec AD / VisA**：同类别正常图作为参考、异常图作为待检图，两者不是同一产品的逐像素配准对。BTAD 和 VisA 的异常图和标签按文件名主干匹配；MVTec AD 标签另带 `_mask` 后缀。标签坐标属于待检图。
- **SD1**：每张异常图都要有同目录、同名（不含扩展名）的 LabelMe JSON。加载器将多边形转为二值掩码，默认保留图像顶部 1891 行。配对、预处理和 Copy-Paste 的细节见[数据适配器文档](segment/data/README.md)。

### 放好数据后检查

在仓库根目录用 Python 3.12+ 环境安装依赖，然后读取每个数据集的第一组参考图、待检图和标签。此检查不需要 GPU 或骨干权重。

```bash
python -m pip install -r segment/requirements.txt
python - <<'PY'
from segment.data import BTAD, MVTec, PSCD, SD1, VLCMUCD, VisA

for loader in (BTAD, MVTec, PSCD, SD1, VLCMUCD, VisA):
    dataset = loader()
    sample = dataset[0]
    assert sample['query'].shape[:2] == sample['labels'].shape, loader.__name__
    print(loader.__name__, len(dataset), sample['query'].shape)
PY
```

当前工作区的默认加载结果（**配对数，不是去重后的原图数**）：BTAD 1,799、MVTec AD 3,629、PSCD 770、SD1 7、VL-CMU-CD 4,161、VisA 9,621。若复现同一数据快照，可先核对这些数字，再确认文件清单；配对数相同不代表数据完全相同。

也可用只读查看器目检任意一组样本：[PSCD](apps/pscd_viewer/README.md)、[VL-CMU-CD](apps/vl_cmu_cd_viewer/README.md)、[BTAD](apps/btad_viewer/README.md)、[MVTec AD](apps/mvtec_viewer/README.md)、[VisA](apps/visa_viewer/README.md)、[SD1 LabelMe](apps/sd1_labelme_viewer/README.md)。

### 复现训练选集

以下命令使用 [train.sh](train.sh) 的训练参数，从本地 DINOv3 骨干初始化，不依赖脚本默认指向的历史 checkpoint。将 `/path/to/dinov3-vitb16-pretrain-lvd1689m` 换成本地权重目录；脚本以离线模式运行。若要从已有场景变化分割模型初始化，可改设 `INIT_MODEL` 为该模型目录。

```bash
# 垂域训练：只使用 SD1；单数据集可额外传 --data-root /path/to/SD1
PYTHON=python INIT_MODEL= CUDA_VISIBLE_DEVICES=0 bash train.sh \
  --backbone /path/to/dinov3-vitb16-pretrain-lvd1689m --dataset sd1

# 通域 + 垂域混训：六个数据集使用上述默认目录
PYTHON=python INIT_MODEL= CUDA_VISIBLE_DEVICES=0 bash train.sh \
  --backbone /path/to/dinov3-vitb16-pretrain-lvd1689m \
  --dataset btad mvtec pscd vl-cmu-cd visa sd1 --sd1-fraction 0.4
```

混训中的 `--sd1-fraction 0.4` 是严格下限：加载器按整份重复 SD1 训练子集，使其配对占比超过 40%，不是将占比固定为 40%。当前脚本的验证集来自 SD1，默认以种子 42 按配对索引划出约一半；同一原图可能被不同配对复用，不能把这个验证集当作原图级独立测试集。通域数据按项目加载规则组合，也不等同于各数据集的官方 benchmark。复跑同一实验时，建议保存数据版本或文件清单，并保留训练输出目录中的 `run_config.json`（包含启动参数和训练、验证配对数）。