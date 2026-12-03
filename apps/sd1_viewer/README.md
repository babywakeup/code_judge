# SD-1 数据集观察器

在项目根目录运行。普通浏览只需 Python 3.10+ 标准库。

```powershell
.venv\Scripts\python.exe -m apps.sd1_viewer
```

自动打开 http://127.0.0.1:7875 。首次启动扫描 XML 可能需要十几秒，终端按 Ctrl+C 停止。

指定其他数据集或端口：

```powershell
python -m apps.sd1_viewer --dataset D:\\datasets\\SD-1 --port 7876 --no-browser
```

数据目录必须包含 `imgs/` 和 `Annotations/`。按相对目录与同名文件配对，如 `imgs/TN4FL0/a.jpg` 对应 `Annotations/TN4FL0/a.xml`，不会混用其他目录下的同名文件。支持 JPG、JPEG、PNG、BMP、WebP（解码取决于浏览器）及 Pascal VOC XML。

- 左侧按文件名、目录、标注类别、配对状态筛选，列表分页，方向键切换图片。
- 中间滚轮以鼠标为中心缩放，拖动平移；F 适应窗口，100% 按钮恢复原始比例，B 显隐标注。
- 点击矩形框或右侧标注查看缺陷局部、坐标和 difficult 属性；重叠框优先选择面积较小者。
- 右侧展开文件信息和数据集概览，点击类别统计可筛选。类别统计是全部 XML 的标注框数量，包含缺少图片的记录。
- 缺图片、缺 XML、损坏 XML 会单独提示。标注坐标原样展示，不自动转换 VOC 坐标约定；超出原图的部分由画布裁剪。

应用以只读方式访问数据。修改数据后重启服务重新索引。默认仅监听本机地址，所有页面资源均在本地。

## 分割推理

在已安装 `segment` 依赖的 Python 环境中，从项目根目录运行 `python -m apps.sd1_viewer --no-browser`。打开 `http://127.0.0.1:7875`，在左侧「配置路径」填写数据集目录、checkpoint 目录和模板图，然后点击「加载配置」。相对路径以服务的启动目录为准。加载成功后页面会刷新。只浏览数据时可以同时留空 checkpoint 和模板。

网页配置可通过本机监听地址使用。也可以用启动参数预填配置。

```bash
python -m apps.sd1_viewer \
  --dataset /path/to/SD-1 \
  --checkpoint outputs/dinov3-mixed-20261201-112826/checkpoint-5800 \
  --template /path/to/template.jpg \
  --no-browser
```

选中图片后点击「运行推理」。拖动「置信度阈值」滑块时，分数高于当前阈值的像素会实时以半透明红色叠加在原图上。阈值默认 50%，调整阈值无需重新推理。可以通过「预测叠层」显隐。模板需与待测图对齐且尺寸一致，可以在网页上重新加载配置来换模板。设备默认自动选择，可以传 `--device cpu` 或 `--device cuda:0`。

验证：

```powershell
.venv\Scripts\python.exe -m unittest tests.test_sd1_viewer
```
