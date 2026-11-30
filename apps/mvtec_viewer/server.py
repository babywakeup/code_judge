"""Local viewer for labeled MVTec AD anomaly pairs."""

from functools import lru_cache
from pathlib import Path

from apps.mvtec_viewer.pair_viewer import Viewer as PairViewer, make_server as serve_pairs, run_viewer
from segment.data import MVTec

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data_" / "mvtec"
INDEX_PAGE = Path(__file__).with_name("index.html")


class Viewer(PairViewer):
    dataset_class = MVTec
    default_root = DEFAULT_ROOT

    def __init__(self, root=None):
        super().__init__(self.default_root if root is None else root)

    def options(self, mode="test", category="all", reference_seed="0", view="raw", query_type="bad"):
        if mode != "test" or query_type not in {"all", "bad"}:
            raise ValueError("Viewer requires anomalous test queries")
        return super().options(mode, category, reference_seed, view, query_type)

    @lru_cache(maxsize=16)
    def dataset(self, mode, category, seed):
        return self.dataset_class(self.root, reference_seed=seed,
                                  categories=None if category == "all" else (category,))


def make_server(viewer, host="127.0.0.1", port=7880):
    return serve_pairs(viewer, host, port, index_page=INDEX_PAGE)


def main():
    run_viewer(Viewer, "MVTec AD", DEFAULT_ROOT, 7880, index_page=INDEX_PAGE)
