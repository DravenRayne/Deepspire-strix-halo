#!/usr/bin/env python3
"""CPU tests for the generated compare_logits.py quality-panel validator."""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "build", "src", "tools", "models",
                    "deepseek41flash", "compare_logits.py")


def load_tool():
    spec = importlib.util.spec_from_file_location("compare_logits", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_panel(root, *, n_docs=2, tokens=5, mutate=None):
    panel = os.path.join(root, "panel")
    os.makedirs(os.path.join(panel, "ids"), exist_ok=True)
    docs = []
    domains = {}
    token_count = tokens
    for i in range(n_docs):
        doc_id = f"doc_{i}"
        domain = "code" if i % 2 == 0 else "prose"
        domains[domain] = domains.get(domain, 0) + 1
        raw = ",".join(str((j + i) % 8) for j in range(token_count)).encode()
        written = raw
        if mutate == f"ids_{i}":
            written = raw[:-1] + (b"7" if not raw.endswith(b"7") else b"6")
        ids_file = f"ids/{doc_id}.ids"
        with open(os.path.join(panel, ids_file), "wb") as f:
            f.write(written)
        docs.append({
            "id": doc_id, "domain": domain, "ids_file": ids_file,
            "token_count": token_count,
            "scored_transitions": token_count - 1,
            "ids_sha256": sha(raw),
            "source": {"kind": "test"}, "selection": "test",
        })
    manifest = {
        "schema": "deepspire-exl3-quality-panel-v1",
        "panel": {
            "documents": n_docs, "domains": domains,
            "tokens_per_document": token_count,
            "scored_transitions_per_document": token_count - 1,
            "scored_positions": n_docs * (token_count - 1),
        },
        "documents": docs,
    }
    if mutate == "schema":
        manifest["schema"] = "bogus"
    if mutate == "doc_count":
        manifest["panel"]["documents"] += 1
    if mutate == "domain_count":
        manifest["panel"]["domains"]["code"] += 1
    if mutate == "token_count":
        manifest["documents"][0]["token_count"] += 1
    with open(os.path.join(panel, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return panel, docs


def write_logits(run_dir, docs, vocab, *, fill=0.0, mutate_row=None):
    for doc_index, doc in enumerate(docs):
        d = os.path.join(run_dir, doc["id"])
        os.makedirs(d, exist_ok=True)
        rows = np.full((doc["ids"].size, vocab), fill, dtype=np.float32)
        if mutate_row == (doc_index, doc["ids"].size - 1):
            rows[-1, -1] = np.nan
        rows.tofile(os.path.join(d, "logits.f32"))


class QualityToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(TOOL):
            raise unittest.SkipTest("generated compare_logits.py absent")
        cls.mod = load_tool()
        cls.orig_vocab = cls.mod.VOCAB
        cls.mod.VOCAB = 8

    @classmethod
    def tearDownClass(cls):
        cls.mod.VOCAB = cls.orig_vocab

    def test_panel_validation_hashes_schema_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel, docs = write_panel(tmp)
            manifest, _, loaded = self.mod.load_panel(panel)
            self.assertEqual(len(loaded), 2)
            for mutate in ("ids_0", "schema", "doc_count", "domain_count",
                           "token_count"):
                root = os.path.join(tmp, mutate)
                os.makedirs(root)
                bad, _ = write_panel(root, mutate=mutate)
                with self.assertRaises(ValueError):
                    self.mod.load_panel(bad)

    def test_finite_checks_unscored_final_row_and_nll_kl(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel, docs = write_panel(tmp)
            m, _, loaded = self.mod.load_panel(panel)
            ref = os.path.join(tmp, "ref")
            run = os.path.join(tmp, "run")
            write_logits(ref, loaded, self.mod.VOCAB, fill=0.0)
            write_logits(run, loaded, self.mod.VOCAB, fill=0.0)
            _, _, _, summary = self.mod.score_panel_run(run, loaded, True)
            expected_nll = np.log(self.mod.VOCAB)
            self.assertAlmostEqual(summary["nll"], expected_nll, places=6)
            self.assertTrue(summary["finite"])
            comp = self.mod.compare_panel_runs(ref, run, loaded)
            self.assertEqual(comp["dNLL"], 0.0)
            self.assertEqual(comp["kl_ref_run"]["mean"], 0.0)
            self.assertEqual(comp["top1_agreement"], 1.0)
            self.assertTrue(comp["finite"])
            bad = os.path.join(tmp, "bad")
            write_logits(bad, loaded, self.mod.VOCAB, fill=0.0,
                         mutate_row=(0, loaded[0]["ids"].size - 1))
            _, _, _, bad_summary = self.mod.score_panel_run(bad, loaded, True)
            self.assertFalse(bad_summary["finite"])
            self.assertFalse(self.mod.compare_panel_runs(ref, bad, loaded)["finite"])

    def test_block_se_document_boundaries_and_tail(self):
        # Two documents of 150 transitions each: blocks stay within each doc
        # and the final partial block is included (4 blocks total).
        stats = self.mod.block_and_document_stats(
            [np.zeros(150), np.ones(150)])
        self.assertEqual(stats["blocks"], 4)
        self.assertEqual(stats["documents"], 2)
        self.assertAlmostEqual(stats["block_se_100"], 0.288675, places=5)
        self.assertAlmostEqual(stats["document_se"], 0.5, places=5)
        self.assertIsNotNone(stats["document_bootstrap_ci95"])

    def test_k_slice_boundary_overlap_is_explicit_disjoint_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel, docs = write_panel(tmp, n_docs=1, tokens=5)
            _, _, loaded = self.mod.load_panel(panel)
            # Load ids as int arrays in the mod.VOCAB=8 world (already loaded).
            sidecar = os.path.join(tmp, "sidecar")
            os.makedirs(sidecar)
            with open(os.path.join(sidecar, "manifest.tsv"), "w") as f:
                f.write("layer\texpert\tw1_k\tw2_k\tw3_k\n")
                for layer in range(40):
                    f.write(f"{layer}\t0\t1\t1\t1\n")
                    f.write(f"{layer}\t1\t2\t2\t2\n")
            ref = os.path.join(tmp, "ref")
            run = os.path.join(tmp, "run")
            write_logits(ref, loaded, self.mod.VOCAB, fill=0.0)
            write_logits(run, loaded, self.mod.VOCAB, fill=0.0)
            # Route each position: layers 0..29 low (18*30=540 projections),
            # layers 30..39 high (18*10=180) -> 75%/25% both thresholds true.
            for doc in loaded:
                d = os.path.join(run, doc["id"])
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "routes.txt"), "w") as f:
                    for pos in range(doc["ids"].size - 1):
                        for layer in range(40):
                            e = 0 if layer < 30 else 1
                            f.write(f"{pos} {layer} " + " ".join([str(e)] * 6) + "\n")
            ks = self.mod.k_slices(run, panel, loaded, sidecar, ref, [run])
            self.assertEqual(ks["bin_counts"], {"overlap": 4})
            self.assertEqual(ks["route_conditioning"],
                             "shared_route_trace_for_all_runs")
            self.assertEqual(ks["runs"]["run"]["bins"]["overlap"]["positions"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
