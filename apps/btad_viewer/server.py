"""Local viewer for labeled BTAD anomaly pairs."""

from pathlib import Path

from apps.mvtec_viewer.pair_viewer import make_server as serve_pairs, run_viewer
from apps.mvtec_viewer.server import Viewer as AnomalyViewer
from segment.data import BTAD

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data_" / "BTAD"
INDEX_PAGE = Path(__file__).with_name("index.html")


class Viewer(AnomalyViewer):
    dataset_class = BTAD
    default_root = DEFAULT_ROOT


def make_server(viewer, host="127.0.0.1", port=7881):
    return serve_pairs(viewer, host, port, index_page=INDEX_PAGE)


def main():
    run_viewer(Viewer, "BTAD", DEFAULT_ROOT, 7881, index_page=INDEX_PAGE)
