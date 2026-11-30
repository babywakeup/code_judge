# MVTec AD 查看器

从仓库根目录运行：

```bash
python -m apps.mvtec_viewer --no-browser
```

打开 <http://127.0.0.1:7880>。默认读取 `data_/mvtec`，使用现有 `segment` Python 环境。
可用 `--dataset` 指定数据集根目录或单个类别目录，使用 `--host` 和 `--port`
设置监听地址。默认仅监听本机。

## 配对规则

| 内容 | 类别目录下的来源 |
| --- | --- |
| Reference | `train/good/*.png`，参与按 seed 打乱的配对 |
| Query | `test/<defect>/<id>.png`，仅包含异常样本 |
| Label | `ground_truth/<defect>/<id>_mask.png`，坐标与 Query 对齐 |

每个类别显示 `max(正常图数量, 异常图数量)` 组配对。两侧按 seed 分别打乱，数量较少的一侧循环取用。

参考图和待检图来自独立拍摄。Mask 标注待检图中的缺陷区域。

## 浏览样本

- 按类别筛选，使用索引、滑条或方向键切换样本，按 A / D 切换类别。
- 修改 seed 可重新排列配对。Raw 显示原图坐标，Processed 显示模型输入。
- 可在 Query 上叠加 Mask，查看异常像素占比并下载 PNG 预览。预览最长边为 1200 像素，像素占比在缩略前计算。

Python 加载方式见 [数据集说明](../../segment/data/README.md)。
