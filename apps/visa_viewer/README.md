# VisA 查看器

从仓库根目录运行：

```bash
python -m apps.visa_viewer --no-browser
```

打开 <http://127.0.0.1:7883>。默认读取 `data_/VisA_20220922`。
`--dataset` 可指定数据集根目录或单个类别目录，`--host` 和 `--port`
可调整监听地址。

| 内容 | 类别目录下的路径 |
| --- | --- |
| Reference | `Data/Images/Normal/` 中的正常图 |
| Query | `Data/Images/Anomaly/` 中的异常图 |
| Label | `Data/Masks/Anomaly/` 下与 Query 文件主干同名的 PNG |

查看器支持类别筛选、配对 seed、原图及模型输入预览、Query 上的 mask 叠加和 PNG 预览下载。
按左右方向键切换样本，按 A / D 切换类别。

Python 接口见 [数据集说明](../../segment/data/README.md)。
