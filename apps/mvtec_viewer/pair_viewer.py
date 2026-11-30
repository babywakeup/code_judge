"""Shared HTTP and preview code for the MVTec AD and BTAD viewers."""

import argparse
import base64
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import RLock
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np
from PIL import Image
import torch

from segment.data import ProcessedDataset

STATIC = Path(__file__).parent / "static"
PREVIEW_EDGE = 1200


def png_url(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


class Viewer:
    """Cache bounded datasets and previews; never load a model or modify files."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.lock = RLock()
        dataset = self.dataset("test", "all", 0)
        self.root = dataset.root
        self.categories = dataset.categories

    def options(self, mode="test", category="all", reference_seed="0", view="raw", query_type="all"):
        if mode not in {"train", "val", "test", "private", "private-mixed"}:
            raise ValueError("Invalid mode")
        if category != "all" and category not in self.categories:
            raise ValueError("Unknown category")
        if view not in {"raw", "processed"}:
            raise ValueError("view must be raw or processed")
        if query_type not in {"all", "bad", "good"}:
            raise ValueError("query_type must be all, bad or good")
        if mode != "test" and query_type != "all":
            raise ValueError("Query filtering is only available for public test")
        try:
            if isinstance(reference_seed, (bool, float)):
                raise ValueError()
            seed = int(reference_seed)
        except (ValueError, TypeError) as exc:
            raise ValueError("reference_seed must be an integer") from exc
        if not 0 <= seed <= 2147483647:
            raise ValueError("reference_seed must be between 0 and 2147483647")
        return mode, category, seed, view, query_type

    @lru_cache(maxsize=32)
    def indices(self, mode, category, seed, query_type):
        dataset = self.dataset(mode, category, seed)
        indices = tuple(index for index, pair in enumerate(dataset.pairs)
                        if query_type == "all" or (pair.mask is not None) == (query_type == "bad"))
        if not indices:
            raise ValueError("No samples match the selected query type")
        return indices

    def info(self, **params):
        mode, category, seed, view, query_type = self.options(**params)
        with self.lock:
            dataset = self.dataset(mode, category, seed)
            indices = self.indices(mode, category, seed, query_type)
            counts = {name: 0 for name in dataset.categories}
            starts = []
            previous = None
            for index, source_index in enumerate(indices):
                pair = dataset.pairs[source_index]
                counts[pair.category] += 1
                if pair.category != previous:
                    starts.append(index)
                    previous = pair.category
            return dict(root=str(dataset.root), categories=self.categories,
                        category=category, mode=mode, reference_seed=seed, view=view,
                        total=len(indices), query_type=query_type,
                        category_counts=counts, category_starts=starts,
                        has_labels=dataset.has_labels, preview_edge=PREVIEW_EDGE)

    def sample(self, index="0", **params):
        options = self.options(**params)
        try:
            if isinstance(index, (bool, float)):
                raise ValueError()
            index = int(index)
        except (ValueError, TypeError) as exc:
            raise ValueError("index must be an integer") from exc
        with self.lock:
            return self._sample(index, *options)

    @lru_cache(maxsize=4)
    def _sample(self, index, mode, category, seed, view, query_type):
        dataset = self.dataset(mode, category, seed)
        indices = self.indices(mode, category, seed, query_type)
        if not 0 <= index < len(indices):
            raise IndexError("Sample index out of range")
        source_index = indices[index]
        pair = dataset.pairs[source_index]
        with Image.open(pair.query) as image:
            original_size = list(image.size)
        if view == "raw":
            sample = dataset[source_index]
            reference, query, labels = sample["reference"], sample["query"], sample["labels"]
        else:
            with torch.no_grad():
                sample = ProcessedDataset(dataset)[source_index]
            reference, query = (
                sample[key].permute(1, 2, 0).mul(255).round().clamp(0, 255).to(torch.uint8).numpy()
                for key in ("pixel_values", "pixel_values_pair")
            )
            labels = sample["labels"].numpy() if "labels" in sample else None
        height, width = query.shape[:2]
        scale = min(1, PREVIEW_EDGE / max(width, height))
        display_size = [max(1, round(width * scale)), max(1, round(height * scale))]
        foreground_value = 255 if view == "raw" else 1
        foreground = None if labels is None else labels == foreground_value
        # Pixel statistics are computed BEFORE reducing image transport size.
        changed_pixels = None if foreground is None else int(foreground.sum())
        changed_ratio = None if foreground is None else float(foreground.mean())
        if display_size != [width, height]:
            query = np.array(Image.fromarray(query).resize(
                tuple(display_size), Image.Resampling.BILINEAR))
            if foreground is not None:
                foreground = np.array(Image.fromarray(foreground.astype(np.uint8)).resize(
                    tuple(display_size), Image.Resampling.NEAREST)).astype(bool)
        ref_height, ref_width = reference.shape[:2]
        ref_scale = min(1, PREVIEW_EDGE / max(ref_width, ref_height))
        if ref_scale < 1:
            reference = np.array(Image.fromarray(reference).resize(
                (max(1, round(ref_width * ref_scale)), max(1, round(ref_height * ref_scale))),
                Image.Resampling.BILINEAR))
        images = dict(reference=png_url(reference), query=png_url(query), label=None, overlay=None)
        if foreground is not None:
            images["label"] = png_url(foreground.astype(np.uint8) * 255)
            overlay = query.copy()
            overlay[foreground] = np.rint(
                query[foreground] * 0.55 + np.array([255, 75, 110]) * 0.45).astype(np.uint8)
            images["overlay"] = png_url(overlay)
        return dict(index=index, total=len(indices), filename=dataset.filenames[source_index],
                dataset_index=source_index, query_type=query_type,
                    category=pair.category, mode=mode, view=view, reference_seed=seed,
                    reference_file=pair.reference.relative_to(dataset.root).as_posix(),
                    query_file=pair.query.relative_to(dataset.root).as_posix(),
                    mask_file=None if pair.mask is None else pair.mask.relative_to(dataset.root).as_posix(),
                    query_kind="unknown" if not dataset.has_labels else ("bad" if pair.mask else "good"),
                    has_labels=dataset.has_labels, original_size=original_size,
                    source_size=[width, height], display_size=display_size,
                    changed_pixels=changed_pixels, changed_ratio=changed_ratio,
                    pixels=width * height, images=images)


def make_server(viewer, host, port, *, index_page):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path in {"/api/info", "/api/sample"}:
                    query = parse_qs(url.query, keep_blank_values=True)
                    allowed = {"mode", "category", "reference_seed", "view", "query_type"}
                    if url.path == "/api/sample":
                        allowed.add("index")
                    if set(query) - allowed or any(len(values) != 1 for values in query.values()):
                        raise ValueError("Unexpected or repeated parameters")
                    params = {key: values[0] for key, values in query.items()}
                    data = viewer.info(**params) if url.path == "/api/info" else viewer.sample(**params)
                    return self.send_json(data)
                routes = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
                if url.path in routes:
                    path = index_page if url.path == "/" else STATIC / routes[url.path]
                    kind = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[path.suffix]
                    return self.send_body(200, path.read_bytes(), kind + "; charset=utf-8")
                self.send_json({"error": "Not found"}, 404)
            except (ValueError, TypeError, IndexError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except OSError:
                self.send_json({"error": "Dataset file unavailable"}, 404)

        def send_body(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, status=200):
            self.send_body(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                           "application/json; charset=utf-8")

    return ThreadingHTTPServer((host, port), Handler)


def run_viewer(viewer_class, dataset_name, default_root, port, *, index_page):
    parser = argparse.ArgumentParser(description=f"{dataset_name} reference/query 与异常标注查看器")
    parser.add_argument("--dataset", type=Path, default=default_root)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        viewer = viewer_class(args.dataset)
        server = make_server(viewer, args.host, args.port, index_page=index_page)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    address = f"http://{args.host}:{server.server_port}"
    print(f"{dataset_name}：{viewer.root}\nViewer：{address}（Ctrl+C 退出）", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
