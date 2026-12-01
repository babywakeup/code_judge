"""Local viewer for labeled VisA anomaly pairs."""

from pathlib import Path

from apps.mvtec_viewer.pair_viewer import make_server as serve_pairs, run_viewer
from apps.mvtec_viewer.server import Viewer as AnomalyViewer
from segment.data import VisA

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data_" / "VisA_20220922"
INDEX_PAGE = Path(__file__).with_name("index.html")


class Viewer(AnomalyViewer):
    dataset_class = VisA
    default_root = DEFAULT_ROOT


def make_server(viewer, host="127.0.0.1", port=7883):
    return serve_pairs(viewer, host, port, index_page=INDEX_PAGE)


def main():
    run_viewer(Viewer, "VisA", DEFAULT_ROOT, 7883, index_page=INDEX_PAGE)
