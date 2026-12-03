"""Read-only VOC dataset viewer with optional change segmentation."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import shutil
from threading import Lock
from typing import Callable
from urllib.parse import parse_qs, urlsplit
import webbrowser
import xml.etree.ElementTree as ET

STATIC = Path(__file__).parent / 'static'
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'source' / 'SD-1'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


class Dataset:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        if not all((self.root / name).is_dir() for name in ('imgs', 'Annotations')):
            raise ValueError(f'数据集目录必须包含 imgs 和 Annotations：{self.root}')
        images, annotations = {}, {}
        for folder, extensions, target in (
            ('imgs', IMAGE_EXTENSIONS, images), ('Annotations', {'.xml'}, annotations)
        ):
            for path in sorted((self.root / folder).rglob('*')):
                if path.is_file() and path.suffix.lower() in extensions:
                    # Pair by relative path, never by basename alone.
                    key = path.relative_to(self.root / folder).with_suffix('').as_posix()
                    if key in target:
                        raise ValueError(f'存在同名的多个文件，无法唯一配对：{key}')
                    target[key] = path
        self.rows = []
        for index, key in enumerate(sorted(images.keys() | annotations.keys())):
            image, annotation = images.get(key), annotations.get(key)
            row = dict(id=index, key=key, group=key.split('/')[0], image=image,
                       annotation=annotation, width=None, height=None, objects=[], error=None,
                       status='paired' if image and annotation else 'image_only' if image else 'annotation_only')
            if annotation:
                try:
                    tree = ET.parse(annotation).getroot()
                    for dimension in ('width', 'height'):
                        value = tree.findtext(f'size/{dimension}')
                        row[dimension] = int(value) if value else None
                    for obj in tree.findall('object'):
                        box = [float(obj.findtext(f'bndbox/{n}', 'nan'))
                               for n in ('xmin', 'ymin', 'xmax', 'ymax')]
                        import math
                        if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                            raise ValueError('无效的矩形坐标')
                        row['objects'].append(dict(label=obj.findtext('name') or '未命名', box=box,
                                                   difficult=obj.findtext('difficult', '0')))
                except (ET.ParseError, ValueError, OSError) as exc:
                    row['error'] = str(exc)
            row['labels'] = sorted({obj['label'] for obj in row['objects']})
            self.rows.append(row)

    @staticmethod
    def public(row):
        return {key: value for key, value in row.items() if key not in ('image', 'annotation', 'objects')}

    def summary(self):
        counts = Counter(row['status'] for row in self.rows)
        return dict(root=str(self.root), images=sum(row['image'] is not None for row in self.rows),
                    annotations=sum(row['annotation'] is not None for row in self.rows),
                    paired=counts['paired'], image_only=counts['image_only'],
                    annotation_only=counts['annotation_only'], invalid=sum(bool(row['error']) for row in self.rows),
                    labels=dict(sorted(Counter(obj['label'] for row in self.rows for obj in row['objects']).items())),
                    groups=sorted({row['group'] for row in self.rows}))

    def query(self, q='', label='', group='', status='', offset=0, limit=80):
        rows = [row for row in self.rows if
                (not q or q.casefold() in row['key'].casefold()) and
                (not label or label in row['labels']) and
                (not group or group == row['group']) and
                (not status or (bool(row['error']) if status == 'invalid' else row['status'] == status))]
        offset, limit = max(0, int(offset)), max(1, min(200, int(limit)))
        return dict(total=len(rows), items=[self.public(row) for row in rows[offset:offset + limit]])

    def detail(self, index):
        row = self.rows[int(index)]
        return dict(self.public(row), objects=row['objects'],
                    image_url=f'/image/{index}' if row['image'] else None,
                    image_path=str(row['image']) if row['image'] else None,
                    annotation_path=str(row['annotation']) if row['annotation'] else None)


@dataclass(frozen=True)
class ViewerConfig:
    dataset: Dataset | None
    predict_overlay: Callable[..., bytes] | None = None
    template_name: str | None = None
    checkpoint: str = ''
    template: str = ''
    revision: int = 0

    def summary(self):
        data = self.dataset.summary() if self.dataset else dict(
            root='', images=0, annotations=0, paired=0, image_only=0,
            annotation_only=0, invalid=0, labels={}, groups=[],
        )
        return dict(data, prediction_template=self.template_name, revision=self.revision,
                    paths=dict(dataset=data['root'], checkpoint=self.checkpoint, template=self.template))


def make_server(dataset, host='127.0.0.1', port=7875, *,
                predict_overlay=None, template_name=None, checkpoint=None, template=None, device=None):
    prediction_lock = Lock()
    active = ViewerConfig(dataset, predict_overlay, template_name,
                          str(checkpoint or ''), str(template or ''))

    class Handler(BaseHTTPRequestHandler):
        def config_available(self):
            return self.server.server_address[0].startswith('127.')

        def current_revision(self, url, config):
            revision = parse_qs(url.query).get('revision')
            return revision is None or revision == [str(config.revision)]

        def do_GET(self):
            url = urlsplit(self.path)
            config = active
            dataset = config.dataset
            try:
                if url.path == '/api/summary':
                    return self.send_json(dict(config.summary(), config_available=self.config_available()))
                if url.path in ('/', '/app.js', '/style.css'):
                    return self.send_file(STATIC / ('index.html' if url.path == '/' else url.path[1:]))
                if not self.current_revision(url, config):
                    return self.send_json({'error': '配置已更新，请刷新页面'}, status=409)
                if url.path == '/api/items':
                    if dataset is None:
                        return self.send_json(dict(total=0, items=[]))
                    params = {key: values[0] for key, values in parse_qs(url.query).items()
                              if key in {'q', 'label', 'group', 'status', 'offset', 'limit'}}
                    return self.send_json(dataset.query(**params))
                if dataset is not None and url.path.startswith('/api/item/'):
                    return self.send_json(dataset.detail(self.index(url.path)))
                if dataset is not None and url.path.startswith('/image/'):
                    path = dataset.rows[self.index(url.path)]['image']
                    if path:
                        return self.send_file(path)
                self.send_error(404)
            except (ValueError, IndexError):
                self.send_error(404)
            except OSError:
                self.send_error(404, 'File unavailable')

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path == '/api/config':
                return self.configure()
            parts = url.path.split('/')
            if len(parts) != 4 or parts[1:3] != ['api', 'predict']:
                return self.send_error(404)
            if not prediction_lock.acquire(blocking=False):
                return self.send_json({'error': '服务正在加载配置或推理，请稍后重试'}, status=409)
            try:
                config = active
                if not self.current_revision(url, config):
                    return self.send_json({'error': '配置已更新，请刷新页面'}, status=409)
                if config.predict_overlay is None or config.dataset is None:
                    return self.send_json({'error': '服务未启用推理'}, status=503)
                try:
                    path = config.dataset.rows[self.index(parts[-1])]['image']
                except (ValueError, IndexError):
                    path = None
                if path is None:
                    return self.send_json({'error': '找不到待测图片'}, status=404)
                if parse_qs(url.query).get('format') == ['confidence']:
                    overlay = config.predict_overlay(path, confidence=True)
                else:
                    overlay = config.predict_overlay(path)
            except ValueError as exc:
                return self.send_json({'error': str(exc)}, status=422)
            except OSError:
                return self.send_json({'error': '无法读取待测图片'}, status=422)
            except RuntimeError as exc:
                self.log_error('Prediction failed: %s', exc)
                return self.send_json({'error': '模型推理失败，请查看服务日志'}, status=500)
            finally:
                prediction_lock.release()
            return self.send_bytes(overlay, 'image/png')

        def configure(self):
            nonlocal active
            host_header = self.headers.get('Host', '')
            origin = self.headers.get('Origin')
            if (not self.config_available()
                    or host_header.split(':', 1)[0].lower() not in {'localhost', self.server.server_address[0]}
                    or (origin is not None and origin != f'http://{host_header}')):
                return self.send_json({'error': '请通过本机地址修改配置'}, status=403)
            if self.headers.get_content_type() != 'application/json':
                return self.send_json({'error': '配置请求必须使用 JSON'}, status=415)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16384:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict) or any(
                    not isinstance(data.get(key), str) for key in ('dataset', 'checkpoint', 'template')
                ):
                    raise ValueError
                dataset, checkpoint, template = (data[key].strip() for key in ('dataset', 'checkpoint', 'template'))
            except ValueError:
                return self.send_json({'error': '无效的配置请求'}, status=400)
            if not dataset or bool(checkpoint) != bool(template):
                return self.send_json({'error': '请填写数据集路径，checkpoint 和模板需同时填写'}, status=422)
            if not prediction_lock.acquire(blocking=False):
                return self.send_json({'error': '服务正在加载配置或推理，请稍后重试'}, status=409)
            try:
                loaded_dataset = Dataset(Path(dataset).expanduser())
                predictor = None
                template_name = None
                if checkpoint:
                    checkpoint_path = Path(checkpoint).expanduser().resolve()
                    template_path = Path(template).expanduser().resolve()
                    if not checkpoint_path.is_dir():
                        raise ValueError(f'找不到 checkpoint 目录：{checkpoint_path}')
                    if not template_path.is_file():
                        raise ValueError(f'找不到模板图：{template_path}')
                    checkpoint, template = str(checkpoint_path), str(template_path)
                    if active.predict_overlay and (checkpoint, template) == (active.checkpoint, active.template):
                        predictor = active.predict_overlay
                    else:
                        predictor = load_predictor(checkpoint_path, template_path, device)
                    template_name = template_path.name
                active = ViewerConfig(loaded_dataset, predictor, template_name, checkpoint, template,
                                      active.revision + 1)
            except (ValueError, OSError, ImportError, RuntimeError) as exc:
                return self.send_json({'error': str(exc)}, status=422)
            finally:
                prediction_lock.release()
            return self.send_json({'ok': True})

        @staticmethod
        def index(path):
            token = path.rsplit('/', 1)[-1]
            if not token.isdecimal():
                raise ValueError('Invalid ID')
            return int(token)

        def send_json(self, data, status=200):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_bytes(body, 'application/json; charset=utf-8', status)

        def send_bytes(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path):
            with path.open('rb') as stream:
                self.send_response(200)
                self.send_header('Content-Type', mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
                self.send_header('Content-Length', str(path.stat().st_size))
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)

    return ThreadingHTTPServer((host, port), Handler)


def load_predictor(checkpoint, template, device):
    import numpy as np
    from PIL import Image
    from segment.segmenter import Segmenter

    segmenter = Segmenter(checkpoint, template, device=device)

    def predict_overlay(path, *, confidence=False):
        if confidence:
            # Rounding up preserves strict comparisons at whole-percent thresholds.
            scores = np.ceil(segmenter.predict_confidence(path) * 100).astype(np.uint8)
            result = Image.fromarray(scores)
        else:
            mask = Image.fromarray(segmenter.predict(path))
            result = Image.new('RGBA', mask.size, (255, 64, 80, 0))
            result.putalpha(mask.point([0] + [130] * 255))
        buffer = BytesIO()
        result.save(buffer, format='PNG')
        return buffer.getvalue()

    return predict_overlay


def main():
    parser = argparse.ArgumentParser(description='SD-1 图片 / VOC 标注只读浏览器')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7875)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='完整分割模型 checkpoint 目录')
    parser.add_argument('--template', type=Path, help='启动时绑定的模板图')
    parser.add_argument('--device', help='推理设备，如 cpu 或 cuda:0，默认自动选择')
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.template is None):
        parser.error('--checkpoint 和 --template 必须同时提供')
    try:
        dataset = None
        root = args.dataset
        if root is None and DEFAULT_ROOT.is_dir():
            root = DEFAULT_ROOT
        if root is not None:
            print(f'正在扫描数据集：{root}', flush=True)
            dataset = Dataset(root)
        predictor = None
        if args.checkpoint is not None:
            print(f'正在加载推理模型：{args.checkpoint}', flush=True)
            predictor = load_predictor(args.checkpoint, args.template, args.device)
        server = make_server(dataset, args.host, args.port, predict_overlay=predictor,
                             template_name=args.template.name if args.template else None,
                             checkpoint=args.checkpoint.resolve() if args.checkpoint else None,
                             template=args.template.resolve() if args.template else None,
                             device=args.device)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    address = f'http://{args.host}:{server.server_port}'
    print(f'打开 {address} （Ctrl+C 退出）', flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
