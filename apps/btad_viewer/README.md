# BTAD 查看器

从仓库根目录启动：

```bash
python -m apps.btad_viewer --no-browser
```

打开 <http://127.0.0.1:7881>。默认读取 `data_/BTAD/BTech_Dataset_transformed`。
`--dataset` 可指定 BTAD 外层目录、解包目录或单个类别目录。
`--host` 和 `--port` 可设置监听地址，默认仅监听本机。

| 内容 | 类别目录下的来源 |
| --- | --- |
| Reference | `train/ok` 的正常图，参与按 seed 打乱的配对 |
| Query | `test/ko` 的异常图 |
| Label | `ground_truth/ko` 下与 Query 同名的 BMP 或 PNG，按文件名主干匹配 |

每个类别显示 `max(正常图数量, 异常图数量)` 组配对。两侧按 seed 分别打乱，数量较少的一侧循环取用。

支持按类别筛选、按索引跳转、查看原图和模型输入、叠加 mask、查看异常像素占比和下载 PNG 预览。
按左右方向键切换样本，按 A / D 切换类别。预览最长边为 1200 像素，异常占比在缩略前统计。

Python 加载方式见 [数据集说明](../../segment/data/README.md)。
