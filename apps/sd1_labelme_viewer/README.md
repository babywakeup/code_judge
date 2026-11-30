# SD1 LabelMe 查看器

从仓库根目录运行：

```bash
python -m apps.sd1_labelme_viewer --no-browser
```

打开 <http://127.0.0.1:7882>。默认读取 `data_/SD1`，可用 `--dataset` 指定包含
`good/` 和 `bad/` 的其他目录。使用 `--host` 和 `--port` 可调整监听地址。

| 内容 | 来源 |
| --- | --- |
| Reference | `good/` 中的正常图 |
| Query | `bad/` 中的异常图 |
| Label | `bad/` 中与 Query 同名的 LabelMe JSON，多边形填充为 1 |

两侧按 seed 分别打乱，数量较少的一侧循环使用。当前本地数据有 12 张正常图、
7 张带标注的异常图，共 12 组配对。

可切换原图与模型输入预览，查看标注面积、在 Query 上叠加 mask 并下载 PNG 预览。
按左右方向键翻页，也可按索引跳转。Label 图在读取时从 JSON 生成。

Python 接口见 [数据集说明](../../segment/data/README.md)。
