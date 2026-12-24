#!/usr/bin/env python3
"""Consistency checks for the tracked Session 9 records and report."""

import glob
import hashlib
import json
import math
import os
import re
import statistics
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "benchmarks", "data")
REPORT = os.path.join(ROOT, "reports", "0029-exl3-session9-evaluation.md")
SUMMARY = os.path.join(DATA, "20261223-201500-s9-summary.json")
QUALITY = os.path.join(DATA, "20261223-201500-s9-quality-report.json")
QUALITY_AB = os.path.join(DATA, "20261223-201500-s9-quality-bf16-vs-fp32.json")
PANEL_MANIFEST = os.path.join(ROOT, "benchmarks", "quality", "panel", "manifest.json")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prefill_stats(path):
    doc = load(path)
    out = {}
    for rec in doc["records"]:
        size = rec.get("requested_tokens")
        if size is None:
            continue
        out.setdefault(size, {"measured": [], "warmup": []})
        phase = rec.get("phase", "measured")
        out[size].setdefault(phase, []).append(rec["prefill_tok_s"])
    result = {}
    for size, phases in out.items():
        vals = [v for v in phases.get("measured", []) if isinstance(v, (int, float))]
        if vals:
            result[size] = {
                "values": vals,
                "n": len(vals),
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
            }
    return result


def decode_stats(path):
    doc = load(path)
    out = {}
    for name in ("code-greedy", "prose-greedy", "reasoning-greedy"):
        measured = [r for r in doc["records"]
                    if r.get("workload") == "decode" and r["name"] == name
                    and r.get("phase") == "measured"]
        cold = [r for r in doc["records"]
                if r.get("workload") == "decode" and r["name"] == name
                and r.get("phase") == "warmup"]
        vals = [r["decode_tok_s"] for r in measured
                if isinstance(r.get("decode_tok_s"), (int, float))]
        acc = [r["draft_acceptance_pct"] for r in measured
               if isinstance(r.get("draft_acceptance_pct"), (int, float))]
        out[name] = {
            "n": len(vals),
            "median": statistics.median(vals),
            "min": min(vals),
            "max": max(vals),
            "acceptance": statistics.median(acc) if acc else None,
            "cold": cold[0]["decode_tok_s"] if cold else None,
        }
    return doc, out


class S9ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = load(SUMMARY)
        cls.quality = load(QUALITY)
        cls.quality_ab = load(QUALITY_AB)
        with open(REPORT, encoding="utf-8") as f:
            cls.report = f.read()
        cls.flat_report = re.sub(r"\s+", " ", cls.report)

    def test_prefill_aggregates_match_raw_records_and_report(self):
        expected = {
            "exl3_cold": ("20261223-195459-s9-exl3-cold-first-prefill.json",
                          {4096: 907.3255, 16384: 1295.3126, 32768: 1360.5530}),
            "exl3_warm": ("20261223-195737-s9-exl3-prefill.json",
                          {4096: 1083.1610, 16384: 1352.7579, 32768: 1382.1932}),
            "iq2_cold": ("20261223-200602-s9-iq2-cold-first-prefill.json",
                         {4096: 1036.4724, 16384: 1539.4792, 32768: 1557.5832}),
            "iq2_warm": ("20261223-200817-s9-iq2-prefill.json",
                         {4096: 1397.8154, 16384: 1570.7030, 32768: 1605.5064}),
            "bf16_16k": ("20261223-200445-s9-exl3-bf16-prefill-16k.json",
                         {16384: 1280.6451}),
        }
        for label, (name, medals) in expected.items():
            stats = prefill_stats(os.path.join(DATA, name))
            for size, median in medals.items():
                self.assertAlmostEqual(stats[size]["median"], median, places=3)
                self.assertEqual(stats[size]["n"],
                                 3 if "warm" in label else 1)
            if label == "iq2_warm":
                self.assertAlmostEqual(stats[16384]["median"], 1570.7030116440285, places=6)
                self.assertAlmostEqual(stats[16384]["min"], 1559.2319747439265, places=6)
                self.assertAlmostEqual(stats[16384]["max"], 1570.929248625143, places=6)
            raw = load(os.path.join(DATA, name))
            sizes = raw["summary"]["prefill"]["by_size"]
            for size, entry in stats.items():
                got = sizes[str(size)]
                self.assertEqual(got["n"], entry["n"])
                self.assertAlmostEqual(got["median_tok_s"], entry["median"], places=9)
                self.assertAlmostEqual(got["min_tok_s"], entry["min"], places=9)
                self.assertAlmostEqual(got["max_tok_s"], entry["max"], places=9)

        for text in ("907.3", "1,295.3", "1,360.6", "1,083.2", "1,352.8",
                     "1,382.2", "1,036.5", "1,539.5", "1,557.6", "1,397.8",
                     "1,570.7", "1,605.5", "1,280.6", "1,559.2", "1,570.9",
                     "n=3", "n=1"):
            self.assertIn(text, self.report, text)
        self.assertNotIn("1,567.0", self.report)

    def test_decode_summary_cache_and_agent_match_raw(self):
        summary = self.summary
        mapping = {
            ("exl3", "decode_dspark"): "20261223-195859-s9-exl3-decode-dspark.json",
            ("exl3", "decode_nodspark"): "20261223-200232-s9-exl3-decode-nodspark.json",
            ("iq2", "decode_dspark"): "20261223-200940-s9-iq2-decode-dspark.json",
            ("iq2", "decode_nodspark"): "20261223-201316-s9-iq2-decode-nodspark.json",
            ("exl3", "decode_bf16"): "20261223-200432-s9-exl3-bf16-decode.json",
        }
        for (lane, key), name in mapping.items():
            _, stats = decode_stats(os.path.join(DATA, name))
            for workload, entry in stats.items():
                got = summary[lane][key][workload]
                self.assertEqual(got["n"], entry["n"])
                self.assertEqual(entry["n"], 6)
                self.assertAlmostEqual(got["median_tok_s"], entry["median"], places=9)
                self.assertAlmostEqual(got["min_tok_s"], entry["min"], places=9)
                self.assertAlmostEqual(got["max_tok_s"], entry["max"], places=9)
                self.assertAlmostEqual(got["cold_first_tok_s"], entry["cold"], places=9)
                if entry["acceptance"] is not None:
                    self.assertAlmostEqual(got["median_acceptance_pct"],
                                           entry["acceptance"], places=9)
                else:
                    self.assertIsNone(got["median_acceptance_pct"])

        exl3_agent = summary["exl3"]["agent"]
        self.assertEqual(exl3_agent["prompt_tokens"], 712)
        self.assertEqual(exl3_agent["generated_tokens"], 325)
        raw_agent = load(os.path.join(DATA, "20261223-195917-s9-exl3-agent.json"))
        self.assertEqual(raw_agent["records"][0]["prompt_tokens"], 712)
        self.assertEqual(raw_agent["records"][0]["generated_tokens"], 325)
        self.assertEqual(sum(exl3_agent["per_turn"][i]["prompt_tokens"]
                             for i in range(4)), 712)
        self.assertEqual(sum(exl3_agent["per_turn"][i]["generated_tokens"]
                             for i in range(4)), 325)
        self.assertIn("712 prompt", self.flat_report)
        self.assertIn("325 generated", self.flat_report)
        self.assertNotIn("711 prompt", self.report)
        self.assertNotIn("321 generated", self.report)

        # Prompt-cache counts and derived warm-cached percentages.
        for lane, name, total, cached in (
            ("exl3", "20261223-195905-s9-exl3-cache.json", 4129, 4126),
            ("iq2", "20261223-200945-s9-iq2-cache.json", 4130, 4126),
        ):
            raw = load(os.path.join(DATA, name))["records"][0]
            self.assertEqual(raw["prompt_tokens"], total)
            self.assertEqual(raw["warm_cached_tokens"], cached)
            self.assertEqual(raw["warm_prefill_tokens"], total - cached)
            self.assertEqual(summary[lane]["cache"], raw)
            self.assertAlmostEqual(100.0 * cached / total, 99.9, delta=0.05)
        self.assertIn("4,126/4,129", self.report)
        self.assertIn("4,126/4,130", self.report)

        # Acceptance percentages quoted in the report.
        for lane in ("exl3", "iq2"):
            med = summary[lane]["decode_dspark"]
            for workload, expected in (("code-greedy", "90.2%"),
                                       ("prose-greedy", "62.6%"),
                                       ("reasoning-greedy", "81.4%")):
                if lane == "iq2":
                    expected = {"code-greedy": "83.2",
                                "prose-greedy": "55.9",
                                "reasoning-greedy": "79.3"}[workload]
                else:
                    expected = expected.rstrip("%")
                self.assertTrue(
                    f"{med[workload]['median_acceptance_pct']:.1f}" == expected,
                    (lane, workload, med[workload]["median_acceptance_pct"]))
        self.assertIn("90.2%", self.report)
        self.assertIn("83.2", self.report)

    def test_cache_budgets_are_recorded_and_reported_uncontrolled(self):
        records = {
            "exl3_dspark": "20261223-195859-s9-exl3-decode-dspark.json",
            "iq2_dspark": "20261223-200940-s9-iq2-decode-dspark.json",
            "bf16_dspark": "20261223-200432-s9-exl3-bf16-decode.json",
            "exl3_nodspark": "20261223-200232-s9-exl3-decode-nodspark.json",
            "iq2_nodspark": "20261223-201316-s9-iq2-decode-nodspark.json",
        }
        budgets = {}
        for key, name in records.items():
            doc = load(os.path.join(DATA, name))
            cmd = doc["provenance"]["server_cmdline"]
            match = re.search(r"--expert-cache-bytes (\d+)", cmd)
            self.assertIsNotNone(match, key)
            budgets[key] = int(match.group(1))
        self.assertEqual(budgets["exl3_dspark"], 93211593643)
        self.assertEqual(budgets["iq2_dspark"], 97925591983)
        self.assertEqual(budgets["bf16_dspark"], 93663689643)
        self.assertEqual(budgets["exl3_nodspark"], 98085125939)
        self.assertEqual(budgets["iq2_nodspark"], 102846183223)
        diff = budgets["iq2_dspark"] - budgets["exl3_dspark"]
        self.assertEqual(diff, 4713998340)
        self.assertAlmostEqual(diff / 2**30, 4.390253, places=4)
        self.assertAlmostEqual(budgets["exl3_dspark"] / 2**30, 86.810061, places=4)
        self.assertAlmostEqual(budgets["iq2_dspark"] / 2**30, 91.200314, places=4)
        self.assertIn("uncontrolled tuned-maximum", self.flat_report)
        self.assertIn("4.39 GiB", self.flat_report)
        self.assertIn("86.81", self.report)
        self.assertIn("91.20", self.report)
        self.assertIn("86.81 GiB", self.flat_report)
        self.assertNotIn("86.67", self.report)

    def test_s9_raw_provenance_omissions_documented(self):
        for name in ("20261223-195859-s9-exl3-decode-dspark.json",
                     "20261223-200940-s9-iq2-decode-dspark.json"):
            env = load(os.path.join(DATA, name))["provenance"]["environment"]
            self.assertNotIn("DS41_DS_EXPERT_TOPP", env)
            self.assertNotIn("DS41_DS_EXPERT_MIN_K", env)
        for phrase in ("Provenance limitation", "DS41_DS_EXPERT_TOPP",
                       "DS41_DS_EXPERT_MIN_K", "not recorded as raw data",
                       "quality JSON", "per-lane", "not self-contained"):
            self.assertIn(phrase, self.report, phrase)

    def test_quality_report_consistency(self):
        manifest_sha = sha256_file(PANEL_MANIFEST)
        self.assertEqual(self.quality["panel_manifest_sha256"], manifest_sha)
        self.assertEqual(self.summary["quality"]["panel_manifest_sha256"], manifest_sha)
        self.assertEqual(self.quality["positions"], 8192)
        self.assertEqual(self.quality["documents"], 32)
        self.assertEqual(len(self.quality["lanes"]), 3)

        for lane_name, lane in self.quality["lanes"].items():
            docs = lane["per_document"]
            self.assertEqual(len(docs), 32, lane_name)
            self.assertEqual(lane["positions"], 8192)
            self.assertEqual(sum(d["positions"] for d in docs), 8192)
            self.assertTrue(lane["finite"])
            weighted = sum(d["nll"] * d["positions"] for d in docs) / 8192
            self.assertAlmostEqual(weighted, lane["nll"], places=12)
            self.assertAlmostEqual(math.exp(lane["nll"]), lane["ppl"], places=10)
            self.assertEqual(set(lane["per_domain"]),
                             {"code", "prose", "reasoning", "wiki"})
            by_domain = {}
            for d in docs:
                by_domain.setdefault(d["domain"], []).append(d)
            for domain, domain_docs in by_domain.items():
                got = lane["per_domain"][domain]
                self.assertEqual(got["positions"], 2048)
                self.assertEqual(got["documents"], [d["id"] for d in domain_docs])
                wn = sum(d["nll"] * d["positions"] for d in domain_docs) / 2048
                self.assertAlmostEqual(got["nll"], wn, places=12)
                self.assertAlmostEqual(got["ppl"], math.exp(wn), places=10)
            self.assertEqual(set(lane["logits_sha256_by_doc"]),
                             {d["id"] for d in docs})
            for d in docs:
                self.assertEqual(lane["logits_sha256_by_doc"][d["id"]],
                                 d["logits_sha256"])
            summary_lane = self.summary["quality"]["lanes"][lane_name]
            self.assertAlmostEqual(summary_lane["nll"], lane["nll"], places=12)
            self.assertAlmostEqual(summary_lane["ppl"], lane["ppl"], places=10)

        ref = self.quality["lanes"]["iq2-xxs"]
        comps = {c["run"]: c for c in self.quality["comparisons"]}
        for run_name in ("exl3-fp32", "exl3-bf16"):
            run = self.quality["lanes"][run_name]
            comp = comps[run_name]
            self.assertEqual(comp["ref"], "iq2-xxs")
            self.assertEqual(comp["positions"], 8192)
            self.assertAlmostEqual(comp["nll"], run["nll"], places=12)
            self.assertAlmostEqual(comp["dNLL"], run["nll"] - ref["nll"], places=12)
            self.assertAlmostEqual(comp["ref_nll"], ref["nll"], places=12)
            self.assertGreater(comp["block_se_100"], 0)
            self.assertTrue(comp["finite"])
            self.assertGreater(comp["top1_agreement"], 0.0)
            self.assertLess(comp["top1_agreement"], 1.0)
            for kl in ("kl_ref_run", "kl_run_ref"):
                self.assertLessEqual(comp[kl]["mean"], comp[kl]["p99"])
                self.assertLessEqual(comp[kl]["p99"], comp[kl]["max"])
            ratio = abs(comp["dNLL"]) / comp["block_se_100"]
            if run_name == "exl3-fp32":
                self.assertAlmostEqual(ratio, 1.16, places=2)
            else:
                self.assertAlmostEqual(ratio, 1.33, places=2)
        self.assertAlmostEqual(
            abs(comps["exl3-fp32"]["dNLL"]), 0.014724, places=5)
        self.assertAlmostEqual(
            comps["exl3-fp32"]["block_se_100"], 0.01266, places=5)

        # BF16-vs-FP32 A/B and determinism.
        ab_lanes = self.quality_ab["lanes"]
        self.assertEqual(set(ab_lanes),
                         {"exl3-fp32", "exl3-bf16", "exl3-bf16-repeat"})
        self.assertEqual(ab_lanes["exl3-bf16"]["nll"],
                         ab_lanes["exl3-bf16-repeat"]["nll"])
        for lane in ab_lanes.values():
            for d in lane["per_document"]:
                self.assertEqual(
                    lane["logits_sha256_by_doc"][d["id"]],
                    d["logits_sha256"])
        ab_comps = {c["run"]: c for c in self.quality_ab["comparisons"]}
        self.assertAlmostEqual(ab_comps["exl3-bf16"]["dNLL"], -0.003084, places=5)
        self.assertAlmostEqual(ab_comps["exl3-bf16"]["block_se_100"], 0.00344, places=5)

        # K slices: counts, derived percentages, histogram totals, overlap caveat.
        ks = self.quality["k_slices"]
        self.assertEqual(ks["positions"], 8192)
        self.assertEqual(ks["bin_counts"], {"low_k": 1140, "high_k": 7015, "overlap": 37})
        self.assertEqual(sum(ks["bin_counts"].values()), 8192)
        self.assertAlmostEqual(100.0 * 1140 / 8192, 13.9, places=1)
        self.assertAlmostEqual(100.0 * 7015 / 8192, 85.6, places=1)
        self.assertAlmostEqual(100.0 * 37 / 8192, 0.5, places=1)
        hist = ks["width_histogram"]
        self.assertEqual(sum(hist["gate_up"].values()), 3932160)
        self.assertEqual(sum(hist["down"].values()), 1966080)
        self.assertEqual(sum(hist["all"].values()), 5898240)
        self.assertEqual(hist["all"]["1"] + hist["all"]["15"] +
                         hist["all"]["2"] + hist["all"]["25"], 5898240)
        cov = ks["projection_coverage"]
        self.assertEqual(cov["routed_expert_slots"], 1966080)
        self.assertEqual(cov["positions_with_all_40_layers"], 8192)
        for run_name, run in ks["runs"].items():
            self.assertEqual(sum(b["positions"] for b in run["bins"].values()),
                             8192, run_name)
            self.assertAlmostEqual(
                run["dNLL_vs_ref"],
                run["nll"] - self.quality["lanes"]["iq2-xxs"]["nll"], places=12)

        # Report wording: preliminary caveats, block-SE/doc caveat, overlap and
        # FP32-route conditioning, and no leftover "complementary" claim.
        for phrase in ("preliminary", "95%", "includes zero", "block SE",
                       "keeps 100-token blocks inside each document",
                       "includes the final partial block",
                       "FP32-route-conditioned", "37 positions",
                       "not complementary", "overlap", "wiki", "+0.0845",
                       "+0.07303", "−0.01472", "0.01266", "per-lane"):
            self.assertIn(phrase, self.flat_report, phrase)
        self.assertNotIn("thresholds are complementary on this panel",
                         self.flat_report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
