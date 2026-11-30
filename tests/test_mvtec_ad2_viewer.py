"""Read-only MVTec viewer image, HTTP and frontend state contracts."""

import base64
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image
import torch

from apps.mvtec_ad2_viewer.server import Viewer, make_server
from segment.data import MVTecAD2


def decode(url):
    with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return np.array(image)


class MVTecAD2ViewerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.root = self.parent / "mvtec_ad_2"
        for category in ("can", "rice"):
            for folder in ("train/good", "validation/good", "test_public/good",
                           "test_public/bad", "test_public/ground_truth/bad",
                           "test_private", "test_private_mixed"):
                (self.root / category / folder).mkdir(parents=True)
            for folder, names, value in (
                ("train/good", ("000_regular", "001_regular"), 20),
                ("validation/good", ("000_regular",), 50),
                ("test_public/good", ("000_regular",), 80),
                ("test_public/bad", ("001_regular", "001_shift_1"), 140),
                ("test_private", ("000_regular",), 180),
                ("test_private_mixed", ("000_mixed",), 200),
            ):
                for name in names:
                    array = np.full((30, 44, 3), value, dtype=np.uint8)
                    array[:, :8] += 5
                    Image.fromarray(array).save(self.root / category / folder / f"{name}.png")
            mask = np.zeros((30, 44), dtype=np.uint8)
            mask[:, :8] = 127
            for name in ("001_regular", "001_shift_1"):
                Image.fromarray(mask).save(
                    self.root / category / "test_public/ground_truth/bad" / f"{name}_mask.png")
        self.viewer = Viewer(self.parent)

    def test_info_and_category_roots(self):
        info = self.viewer.info()
        self.assertEqual(info["total"], 6)
        self.assertEqual(info["category_counts"], {"can": 3, "rice": 3})
        self.assertEqual(info["category_starts"], [0, 3])
        self.assertEqual(self.viewer.info(category="rice")["total"], 3)
        self.assertEqual(Viewer(self.root / "can").info()["categories"], ("can",))
        self.assertEqual(self.viewer.info(mode="train")["total"], 4)
        self.assertEqual(self.viewer.info(mode="val")["total"], 2)

    def test_anomaly_filter_provides_reference_query_and_real_mask(self):
        info = self.viewer.info(query_type="bad")
        self.assertEqual(info["total"], 4)
        self.assertEqual(info["category_starts"], [0, 2])
        self.assertEqual(info["category_counts"], {"can": 2, "rice": 2})
        for index in range(info["total"]):
            sample = self.viewer.sample(index=index, query_type="bad")
            self.assertEqual(sample["query_kind"], "bad")
            self.assertIn("/train/good/", sample["reference_file"])
            self.assertIn("/test_public/bad/", sample["query_file"])
            self.assertTrue(sample["mask_file"].endswith("_mask.png"))
            self.assertTrue(decode(sample["images"]["label"]).any())
        self.assertEqual(self.viewer.sample(query_type="bad")["dataset_index"], 1)
        self.assertEqual(self.viewer.info(query_type="good")["total"], 2)
        with self.assertRaises(IndexError):
            self.viewer.sample(index=4, query_type="bad")
        for kwargs in ({"query_type": "invalid"}, {"mode": "private", "query_type": "bad"}):
            with self.assertRaises(ValueError):
                self.viewer.info(**kwargs)

    def test_raw_images_labels_and_query_overlay(self):
        result = self.viewer.sample(index=1)
        ds = MVTecAD2(self.root, mode="test")
        reference, query, labels = ds.get_raw_sample(1)
        np.testing.assert_array_equal(decode(result["images"]["reference"]), reference)
        np.testing.assert_array_equal(decode(result["images"]["query"]), query)
        np.testing.assert_array_equal(decode(result["images"]["label"]), labels * 255)
        foreground = labels == 1
        overlay = decode(result["images"]["overlay"])
        np.testing.assert_array_equal(overlay[~foreground], query[~foreground])
        expected = np.rint(query[foreground] * .55 + np.array([255, 75, 110]) * .45).astype(np.uint8)
        np.testing.assert_array_equal(overlay[foreground], expected)
        self.assertEqual(result["changed_pixels"], 30 * 8)
        self.assertEqual(result["query_kind"], "bad")
        self.assertEqual(result["source_size"], [44, 30])
        self.assertIs(self.viewer.sample(index=1), result)

    def test_processed_images_match_dataset(self):
        result = self.viewer.sample(index=1, view="processed")
        source = MVTecAD2(self.root, mode="test")[1]
        for key, source_key in (("reference", "pixel_values"), ("query", "pixel_values_pair")):
            expected = source[source_key].permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
            np.testing.assert_array_equal(decode(result["images"][key]), expected)
        np.testing.assert_array_equal(decode(result["images"]["label"]), source["labels"].numpy() * 255)
        self.assertEqual(result["original_size"], [44, 30])
        self.assertEqual(result["source_size"], [42, 28])

    def test_normal_and_private_label_semantics(self):
        normal = self.viewer.sample(index=0)
        self.assertEqual(normal["changed_pixels"], 0)
        self.assertEqual(normal["query_kind"], "good")
        self.assertFalse(decode(normal["images"]["label"]).any())
        for mode in ("private", "private-mixed"):
            for view in ("raw", "processed"):
                result = self.viewer.sample(mode=mode, view=view)
                self.assertFalse(result["has_labels"])
                self.assertIsNone(result["images"]["label"])
                self.assertIsNone(result["images"]["overlay"])
                self.assertIsNone(result["changed_pixels"])
                self.assertIsNone(result["changed_ratio"])
                self.assertIsNone(result["mask_file"])
                self.assertEqual(result["query_kind"], "unknown")

    def test_preview_limit_does_not_change_statistics(self):
        category = self.root / "can"
        for folder in ("train/good", "test_public/bad"):
            for path in (category / folder).glob("*.png"):
                Image.fromarray(np.full((600, 1500, 3), 80, dtype=np.uint8)).save(path)
        mask = np.zeros((600, 1500), dtype=np.uint8)
        mask[:, :100] = 255
        for path in (category / "test_public/ground_truth/bad").glob("*.png"):
            Image.fromarray(mask).save(path)
        viewer = Viewer(self.root)
        result = viewer.sample(index=1)
        self.assertEqual(result["display_size"], [1200, 480])
        self.assertEqual(result["source_size"], [1500, 600])
        self.assertEqual(decode(result["images"]["query"]).shape, (480, 1200, 3))
        self.assertEqual(result["changed_pixels"], 60000)
        self.assertAlmostEqual(result["changed_ratio"], 1 / 15)

    def test_seed_and_options(self):
        first = self.viewer.sample(index=1, reference_seed="123")
        second = Viewer(self.root).sample(index=1, reference_seed="123")
        self.assertEqual(first["reference_file"], second["reference_file"])
        variant = self.viewer.sample(index=2, reference_seed="123")
        self.assertEqual(first["reference_file"], variant["reference_file"])
        for options in ({"mode": "invalid"}, {"category": "../can"}, {"view": "invalid"},
                        {"reference_seed": "1.5"}, {"reference_seed": "-1"},
                        {"reference_seed": "2147483648"}, {"index": "x"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.viewer.sample(**options)
        with self.assertRaises(IndexError):
            self.viewer.sample(index=-1)

    def test_http_resources_and_validation(self):
        server = make_server(self.viewer, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"),
                           ("/style.css", "text/css"), ("/api/info", "application/json")):
            with urlopen(base + path) as response:
                self.assertIn(kind, response.headers["Content-Type"])
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
                self.assertTrue(response.read())
        with urlopen(base + "/api/sample?mode=private&category=can&reference_seed=3") as response:
            sample = json.load(response)
        self.assertFalse(sample["has_labels"])
        self.assertIsNone(sample["images"]["label"])
        with urlopen(base + "/api/sample?query_type=bad&category=can&index=0") as response:
            sample = json.load(response)
        self.assertEqual(sample["query_kind"], "bad")
        self.assertEqual(sample["dataset_index"], 1)
        self.assertTrue(sample["mask_file"].endswith("_mask.png"))
        for path, status in (("/../../segment/LICENSE", 404),
                             ("/api/sample?index=-1", 400), ("/api/info?root=/etc", 400),
                             ("/api/info?mode=test&mode=train", 400),
                             ("/api/info?category=missing", 400),
                             ("/api/sample?reference_seed=1.5", 400)):
            with self.assertRaises(HTTPError) as caught:
                urlopen(base + path)
            self.assertEqual(caught.exception.code, status)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for frontend checks")
    def test_frontend_syntax_private_state_and_stale_requests(self):
        source = Path(__file__).resolve().parents[1] / "apps/mvtec_ad2_viewer/static/app.js"
        result = subprocess.run([shutil.which("node"), "--check", str(source)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        script = r'''
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const nodes = new Map();
function node(id) {
  if (!nodes.has(id)) nodes.set(id, {
    value: ({mode:"test", category:"all", reference_seed:"0", view:"raw", query_type:"bad"})[id] || "0",
    checked: true, hidden: false, disabled: false,
    classList: {toggle(){}}, addEventListener(){}, setAttribute(k,v){this[k]=v;},
    removeAttribute(k){delete this[k];}, replaceChildren(){}
  });
  return nodes.get(id);
}
function sample(mode) {
  const labels = mode !== "private";
  return {index:0,total:1,filename:"can/query.png",category:"can",query_kind:labels?"bad":"unknown",
    reference_seed:0,has_labels:labels,changed_ratio:labels?.1:null,changed_pixels:labels?10:null,
    pixels:100,reference_file:"can/train/good/000.png",query_file:"can/query.png",mask_file:null,
    original_size:[10,10],source_size:[10,10],display_size:[10,10],view:"raw",
    images:{reference:"data:reference",query:"data:query",label:labels?"data:label":null,overlay:labels?"data:overlay":null}};
}
function info() {return {total:1,root:"local",categories:["can"],category_starts:[0]};}
const context = {console,URLSearchParams,AbortController,
  Option:function(text,value){this.value=value;},
  document:{getElementById:node,addEventListener(){}},
    fetch:async path => {
        const params = new URLSearchParams(path.split("?")[1]);
        assert.equal(params.get("query_type"), params.get("mode") === "test" ? "bad" : "all");
        return {ok:true,json:async()=>path.startsWith("/api/info")?info():sample(params.get("mode"))};
    }};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),context);
const flush = () => new Promise(resolve=>setImmediate(resolve));
(async()=>{
  await flush();
  assert.equal(node("query").src,"data:overlay");
  assert.equal(node("download-label").hidden,false);
  node("mode").value="private";
  await vm.runInContext("load(true)",context);
  assert.equal(node("label").hidden,true);
  assert.equal(node("label").src,undefined);
  assert.equal(node("download-label").href,undefined);
  assert.equal(node("hidden-label").hidden,false);
  assert.equal(node("query").src,"data:query");
  assert.equal(node("overlay").disabled,true);
  assert.equal(node("ratio").textContent,"未公开");
  // Deliberately ignore abort in fake fetch to verify generation guards.
  let release;
  context.fetch = path => path.startsWith("/api/info")
    ? Promise.resolve({ok:true,json:async()=>info()})
    : new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>sample("private")});});
  const old = vm.runInContext("load(true)",context);
  await flush();
  context.fetch = async path=>({ok:true,json:async()=>path.startsWith("/api/info")?info():sample("test")});
  node("mode").value="test";
  await vm.runInContext("load(true)",context);
  release(); await old;
  assert.equal(node("label").hidden,false);
  assert.equal(node("hidden-label").hidden,true);
  assert.equal(node("query").src,"data:overlay");
  context.fetch=async()=>({ok:false,json:async()=>({error:"invalid seed"})});
  await vm.runInContext("load(true)",context);
  assert.equal(node("triptych").hidden,true);
  assert.equal(node("error").hidden,false);
  assert.equal(node("prev").disabled,true);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which("node"), "-e", script, str(source)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
