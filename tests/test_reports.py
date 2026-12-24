#!/usr/bin/env python3
"""Consistency checks for the tracked Session 9 records and report."""

import csv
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
S9B_SUMMARY = os.path.join(DATA, "20261224-103114-s9b-summary.json")
S9B_REPORT = os.path.join(ROOT, "reports", "0030-exl3-matched-cache-speed.md")
V08_SUMMARY = os.path.join(DATA, "20261224-161842-v0.8-default-exl3-summary.json")
V08_REPORT = os.path.join(ROOT, "reports", "0031-v0.8-default-exl3-frozen-benchmark.md")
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


class S9bMatchedCacheTests(unittest.TestCase):
    """Consistency checks for the S9b matched-cache paired benchmark."""

    TAGS = (
        "s9b-exl3-cold-first-prefill", "s9b-exl3-prefill",
        "s9b-exl3-decode-dspark", "s9b-exl3-cache", "s9b-exl3-agent",
        "s9b-exl3-decode-nodspark",
        "s9b-iq2-cold-first-prefill", "s9b-iq2-prefill",
        "s9b-iq2-decode-dspark", "s9b-iq2-cache", "s9b-iq2-agent",
        "s9b-iq2-decode-nodspark",
    )
    BUDGET = 85899345920
    BINARY = "d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83"
    SIDECAR_ID = "59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71"

    @classmethod
    def setUpClass(cls):
        cls.summary = load(S9B_SUMMARY)
        with open(S9B_REPORT, encoding="utf-8") as f:
            cls.report = f.read()
        cls.flat_report = re.sub(r"\s+", " ", cls.report)
        cls.docs = {}
        cls.files = {}
        for tag in cls.TAGS:
            name = cls.summary["files"][tag]
            cls.files[tag] = name
            cls.docs[tag] = load(os.path.join(DATA, name))

    def test_raw_records_provenance_and_matched_cache(self):
        environments = {}
        for tag, doc in self.docs.items():
            prov = doc["provenance"]
            manifest = doc["run_manifest"]
            self.assertEqual(prov["tag"], tag)
            self.assertEqual(manifest["schema"], "deepriver-benchmark-run-manifest-v1")
            self.assertTrue(manifest["provenance_complete"], tag)
            self.assertEqual(manifest["provenance_errors"], [], tag)
            self.assertEqual(manifest["git"]["commit"],
                             "e91c5beaf601025195f004b92b05955a1b732a67")
            self.assertEqual(len(manifest["server"]["argv"]) > 0, True)
            self.assertTrue(isinstance(manifest["server"]["pid"], int))
            self.assertEqual(manifest["server"]["executable_sha256"], self.BINARY)
            self.assertEqual(manifest["artifacts"]["engine_binary_local_sha256"], self.BINARY)
            self.assertEqual(
                self.summary["provenance"]["model_manifest_sha256"],
                manifest["artifacts"]["model_manifest_sha256"])
            self.assertEqual(
                manifest["artifacts"]["patches_sha256sums_sha256"],
                "406d744160360c5eb86911403374f294c99b4e5f573c8aca451ad75b75f16f87")
            self.assertEqual(
                manifest["artifacts"]["patched_tree_manifest_sha256"],
                "edfc9c66b92c49246647a91821e71f41bfe2844479fd577e9d8294b48b652c1f")
            self.assertEqual(
                manifest["artifacts"]["build_info_sha256"],
                "6b5bd90e2e262c4582298cce4b09640931be98a875afd0d29b09fe3233348aaa")

            # Identical explicit cache budget on both lanes, in both cmdline and env.
            cmd = manifest["server"]["cmdline"]
            match = re.search(r"--expert-cache-bytes (\d+)", cmd)
            self.assertIsNotNone(match, tag)
            self.assertEqual(int(match.group(1)), self.BUDGET, tag)
            self.assertEqual(
                manifest["server"]["environment"]["EXPERT_CACHE_BYTES"],
                str(self.BUDGET), tag)
            self.assertEqual(self.summary["provenance"]["cache_budgets_by_tag"][tag],
                             self.BUDGET)
            self.assertEqual(self.summary["provenance"]["cache_budget_gib"], 80.0)

            # Lane selection is the only sidecar difference.
            env = manifest["server"]["environment"]
            sidecar = manifest["sidecar"]
            if tag.startswith("s9b-exl3"):
                self.assertTrue(sidecar["configured"], tag)
                self.assertEqual(sidecar["sidecar_id"], self.SIDECAR_ID)
                self.assertEqual(
                    sidecar["path"],
                    "/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar-v071")
                self.assertEqual(
                    sidecar["current_sha256"],
                    "e7135af5d87c5699218312563b23d989a27bdb18d6fa76a8be1550d9ec54dab2")
                self.assertEqual(
                    sidecar["manifest_json_sha256"],
                    "82712ce78ecb0b6b1ca5051f1fe78b82ca6227ba47cc8fc6102b8f2de5dd1a8b")
                self.assertIn("--exl3-expert-sidecar", cmd)
                self.assertEqual(env["DS41_EXL3_CHUNK_ROWS"], "9216")
                self.assertEqual(env["DS41_EXL3_GROUPED"], "1")
                self.assertEqual(env["DS41_EXL3_ROUND_BF16"], "0")
                self.assertIn("DS41_EXL3_SIDECAR", env)
            else:
                self.assertFalse(sidecar["configured"], tag)
                self.assertIsNone(sidecar["sidecar_id"])
                self.assertNotIn("--exl3-expert-sidecar", cmd)
                for key in ("DS41_EXL3_SIDECAR", "DS41_EXL3_CHUNK_ROWS",
                            "DS41_EXL3_GROUPED", "DS41_EXL3_ROUND_BF16"):
                    self.assertNotIn(key, env, tag)
            expected_dspark = "0" if "nodspark" in tag else "1"
            self.assertEqual(env["DSPARK_ENABLED"], expected_dspark, tag)
            self.assertEqual(env["DS41_WIDE_SPLIT"], "1")
            self.assertEqual(env["DS41_WIDE_PREFILL_ROWS"], "9216")
            self.assertEqual(env["DS41_DS_EXPERT_TOPP"], "0.60")
            self.assertEqual(env["DS41_DS_EXPERT_MIN_K"], "2")
            self.assertEqual(env["DS41_EXPERT_HOTNESS"], "0")
            self.assertEqual(env["DS41_PREFILL_BATCH"], "2048")
            self.assertEqual(env["PREFILL_BATCH"], "2048")
            self.assertEqual(env["CONTEXT"], "1048576")
            self.assertEqual(env["SESSIONS"], "1")
            self.assertEqual(env["MEMORY_PROFILE"], "maximum")
            self.assertEqual(env["VISION_ENABLED"], "1")
            self.assertEqual(self.summary["provenance"]["environment_by_tag"][tag], env)
            environments[tag] = env

        common = self.summary["common_environment"]
        for key, value in common.items():
            for tag, env in environments.items():
                self.assertEqual(env.get(key), value, (tag, key))
        self.assertEqual(common["DS41_DS_EXPERT_TOPP"], "0.60")
        self.assertEqual(common["DS41_DS_EXPERT_MIN_K"], "2")
        self.assertEqual(common["DS41_EXPERT_HOTNESS"], "0")
        self.assertFalse(any("exl3" in tag and not doc["run_manifest"]["sidecar"]["configured"]
                             for tag, doc in self.docs.items()))

    def test_decode_pair_aggregates_and_report_numbers(self):
        expected = {
            ("exl3", "decode_dspark", "code-greedy"):
                (51.9164, 49.8837, 52.6038, 86.9565, 32.5860),
            ("exl3", "decode_dspark", "prose-greedy"):
                (26.8979, 25.3627, 27.6830, 52.3570, 21.6371),
            ("exl3", "decode_dspark", "reasoning-greedy"):
                (49.2457, 49.1853, 49.5358, 84.3542, 39.2502),
            ("iq2", "decode_dspark", "code-greedy"):
                (57.4797, 56.4333, 57.6745, 90.5848, 38.9533),
            ("iq2", "decode_dspark", "prose-greedy"):
                (28.3736, 27.3891, 28.6437, 50.4673, 21.7595),
            ("iq2", "decode_dspark", "reasoning-greedy"):
                (52.1210, 51.3291, 52.7455, 85.3982, 40.4202),
            ("exl3", "decode_nodspark", "code-greedy"):
                (22.3616, 22.2037, 22.4874, None, 18.4213),
            ("exl3", "decode_nodspark", "prose-greedy"):
                (22.6216, 22.4168, 22.6879, None, 19.7055),
            ("exl3", "decode_nodspark", "reasoning-greedy"):
                (22.4656, 22.3405, 22.4897, None, 20.1495),
            ("iq2", "decode_nodspark", "code-greedy"):
                (24.6852, 23.7394, 24.6959, None, 20.2204),
            ("iq2", "decode_nodspark", "prose-greedy"):
                (24.6712, 24.6041, 24.7043, None, 19.9273),
            ("iq2", "decode_nodspark", "reasoning-greedy"):
                (24.5843, 24.5665, 24.6047, None, 20.9125),
        }
        # Recompute every aggregate directly from the raw records.
        for lane in ("exl3", "iq2"):
            for arm in ("decode_dspark", "decode_nodspark"):
                name = self.files[f"s9b-{lane}-{'decode-dspark' if arm == 'decode_dspark' else 'decode-nodspark'}"]
                raw = self.docs[f"s9b-{lane}-{'decode-dspark' if arm == 'decode_dspark' else 'decode-nodspark'}"]
                for workload in ("code-greedy", "prose-greedy", "reasoning-greedy"):
                    measured = [r for r in raw["records"]
                                if r.get("workload") == "decode"
                                and r["name"] == workload
                                and r.get("phase") == "measured"]
                    cold = [r for r in raw["records"]
                            if r.get("workload") == "decode"
                            and r["name"] == workload
                            and r.get("phase") == "warmup"]
                    values = [r["decode_tok_s"] for r in measured]
                    accs = [r["draft_acceptance_pct"] for r in measured
                            if isinstance(r.get("draft_acceptance_pct"), (int, float))]
                    entry = self.summary[lane][arm][workload]
                    self.assertEqual(entry["n"], 6)
                    self.assertEqual(entry["source"], name)
                    self.assertAlmostEqual(entry["median_tok_s"], statistics.median(values), places=12)
                    self.assertAlmostEqual(entry["min_tok_s"], min(values), places=12)
                    self.assertAlmostEqual(entry["max_tok_s"], max(values), places=12)
                    self.assertAlmostEqual(entry["cold_first_tok_s"], cold[0]["decode_tok_s"], places=12)
                    if accs:
                        self.assertAlmostEqual(
                            entry["median_acceptance_pct"], statistics.median(accs), places=12)
                    else:
                        self.assertIsNone(entry["median_acceptance_pct"])
                    med, lo, hi, acc, cold_first = expected[(lane, arm, workload)]
                    self.assertAlmostEqual(entry["median_tok_s"], med, places=3)
                    self.assertAlmostEqual(entry["min_tok_s"], lo, places=3)
                    self.assertAlmostEqual(entry["max_tok_s"], hi, places=3)
                    self.assertAlmostEqual(entry["cold_first_tok_s"], cold_first, places=3)
                    if acc is not None:
                        self.assertAlmostEqual(entry["median_acceptance_pct"], acc, places=3)

        # Determinism anomaly: EXL3 DSpark-on prose has 4 hashes, all else 1.
        for key, entry in self.summary["determinism"].items():
            expected_count = 4 if key == "exl3/decode_dspark/prose-greedy" else 1
            self.assertEqual(entry["text_sha256_count"], expected_count, key)
            self.assertEqual(entry["output_sha256_count"], expected_count, key)

        # Paired comparisons are derived exactly from the lane medians.
        for key, comp in self.summary["comparisons"]["decode"].items():
            arm, workload = key.split("/", 1)
            e = self.summary["exl3"][f"decode_{arm}"][workload]["median_tok_s"]
            i = self.summary["iq2"][f"decode_{arm}"][workload]["median_tok_s"]
            self.assertAlmostEqual(comp["exl3_median_tok_s"], e, places=12)
            self.assertAlmostEqual(comp["iq2_median_tok_s"], i, places=12)
            self.assertAlmostEqual(comp["delta_tok_s"], e - i, places=12)
            self.assertAlmostEqual(comp["delta_pct"], 100.0 * (e / i - 1.0), places=12)
        for key in ("dspark/code-greedy", "dspark/prose-greedy",
                    "dspark/reasoning-greedy", "nodspark/code-greedy",
                    "nodspark/prose-greedy", "nodspark/reasoning-greedy"):
            comp = self.summary["comparisons"]["decode"][key]
            self.assertLess(comp["delta_tok_s"], 0)
            self.assertLess(comp["delta_pct"], 0)

        for text in ("51.92", "49.88–52.60", "57.48", "56.43–57.67",
                     "26.90", "25.36–27.68", "28.37", "27.39–28.64",
                     "49.25", "49.19–49.54", "52.12", "51.33–52.75",
                     "22.36", "24.69", "22.62", "24.67", "22.47", "24.58",
                     "−9.7%", "−5.2%", "−5.5%", "−9.4%", "−8.3%", "−8.6%",
                     "85,899,345,920", "80.00", "not text-deterministic",
                     "four distinct text/output hashes",
                     "supersedes **only** the S9 speed-cache-budget caveat"):
            self.assertIn(text, self.report, text)
        self.assertIn("matched", self.flat_report)

    def test_prefill_cache_agent_and_log_summary(self):
        # Recompute fresh-prefill aggregates from raw records.
        prefill_expected = {
            ("exl3", "prefill_cold", "4096"): (796.1975, 1),
            ("exl3", "prefill_cold", "16384"): (1226.9556, 1),
            ("exl3", "prefill_cold", "32768"): (1366.9884, 1),
            ("iq2", "prefill_cold", "4096"): (1046.1672, 1),
            ("iq2", "prefill_cold", "16384"): (1469.7056, 1),
            ("iq2", "prefill_cold", "32768"): (1587.6900, 1),
            ("exl3", "prefill_warm", "4096"): (1033.9073, 3),
            ("exl3", "prefill_warm", "16384"): (1330.4083, 3),
            ("exl3", "prefill_warm", "32768"): (1369.1055, 3),
            ("iq2", "prefill_warm", "4096"): (1288.5448, 3),
            ("iq2", "prefill_warm", "16384"): (1550.3245, 3),
            ("iq2", "prefill_warm", "32768"): (1531.1032, 3),
        }
        for lane in ("exl3", "iq2"):
            for phase, tag in (
                ("prefill_cold", f"s9b-{lane}-cold-first-prefill"),
                ("prefill_warm", f"s9b-{lane}-prefill"),
            ):
                doc = self.docs[tag]
                for size in ("4096", "16384", "32768"):
                    recs = [r for r in doc["records"]
                            if r.get("workload") == "prefill"
                            and r.get("requested_tokens") == int(size)]
                    measured = [r for r in recs if r.get("phase", "measured") == "measured"]
                    vals = [r["prefill_tok_s"] for r in measured]
                    entry = self.summary[lane][phase][size]
                    self.assertEqual(entry["n"], len(vals))
                    self.assertAlmostEqual(entry["median_tok_s"], statistics.median(vals), places=12)
                    self.assertAlmostEqual(entry["min_tok_s"], min(vals), places=12)
                    self.assertAlmostEqual(entry["max_tok_s"], max(vals), places=12)
                    self.assertTrue(all(r.get("cached_tokens") == 0 for r in recs))
                    med, n = prefill_expected[(lane, phase, size)]
                    self.assertEqual(entry["n"], n)
                    self.assertAlmostEqual(entry["median_tok_s"], med, places=3)
        for key, comp in self.summary["comparisons"]["prefill"].items():
            phase, size = key.split("/")
            e = self.summary["exl3"][phase][size]["median_tok_s"]
            i = self.summary["iq2"][phase][size]["median_tok_s"]
            self.assertAlmostEqual(comp["delta_tok_s"], e - i, places=12)
            self.assertAlmostEqual(comp["delta_pct"], 100.0 * (e / i - 1.0), places=12)
            self.assertLess(comp["delta_tok_s"], 0)

        for text in ("796.20", "1,046.17", "1,226.96", "1,469.71",
                     "1,366.99", "1,587.69", "1,033.91", "1,288.54",
                     "1,330.41", "1,550.32", "1,369.11", "1,531.10",
                     "−23.9%", "−16.5%", "−13.9%", "−19.8%", "−14.2%", "−10.6%"):
            self.assertIn(text, self.report, text)

        # Cache/agent blocks are copied from the raw records; log extracts show
        # 80.00 GiB allocated and all wide acquires mapped with no releases.
        for lane in ("exl3", "iq2"):
            cache_doc = self.docs[f"s9b-{lane}-cache"]
            agent_doc = self.docs[f"s9b-{lane}-agent"]
            self.assertEqual(self.summary[lane]["cache"], cache_doc["records"][0])
            self.assertEqual(self.summary[lane]["agent"], agent_doc["records"][0])
            for arm in ("log", "log_nodspark"):
                log = self.summary[lane][arm]
                self.assertEqual(log.get("expert_cache_allocated_gib_values"), [80.0])
                self.assertTrue(log.get("expert_seed"))
                self.assertTrue(log.get("expert_cache_intervals"))
                self.assertTrue(log.get("load_completed"))
            # Only the DSpark-on process also ran the prefill campaigns.
            log = self.summary[lane]["log"]
            self.assertEqual(len(log.get("wide_prefill_acquires", [])), 16)
            for line in log["wide_prefill_acquires"]:
                self.assertIn("mapped=1", line)
                self.assertIn("released_bytes=0", line)
            self.assertEqual(self.summary[lane]["log_nodspark"].get(
                "wide_prefill_acquires", []), [])
        self.assertEqual(self.summary["exl3"]["cache"]["warm_cached_tokens"], 4126)
        self.assertEqual(self.summary["iq2"]["cache"]["warm_cached_tokens"], 4124)
        self.assertIn("4,126/4,129", self.report)
        self.assertIn("4,124/4,128", self.report)

    def test_raw_records_indexed_and_sanitized(self):
        index_path = os.path.join(DATA, "index.csv")
        with open(index_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("tag", "").startswith("s9b-")]
        self.assertEqual({r["tag"] for r in rows}, set(self.TAGS))
        for tag in self.TAGS:
            self.assertEqual(sum(1 for r in rows if r["tag"] == tag),
                             len(self.docs[tag]["records"]), tag)
        for tag in self.TAGS:
            text = json.dumps(self.docs[tag], ensure_ascii=False)
            for forbidden in ("/" + "srv" + "/models",
                              "/" + "home" + "/draven",
                              "framework" + "-node-1"):
                self.assertNotIn(forbidden, text, tag)


class V08DefaultExl3Tests(unittest.TestCase):
    """Consistency checks for the v0.8.0 default EXL3 frozen benchmark."""

    TAGS = (
        "v0.8-default-exl3-cold-first-prefill",
        "v0.8-default-exl3-decode",
        "v0.8-default-exl3-prefill",
        "v0.8-default-exl3-cache",
        "v0.8-default-exl3-agent",
    )
    BINARY = "d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83"
    SIDECAR_ID = "59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71"

    @classmethod
    def setUpClass(cls):
        cls.summary = load(V08_SUMMARY)
        with open(V08_REPORT, encoding="utf-8") as f:
            cls.report = f.read()
        cls.docs = {}
        for tag in cls.TAGS:
            cls.docs[tag] = load(os.path.join(DATA, cls.summary["files"][tag]))

    def test_provenance_and_default_lane(self):
        self.assertTrue(self.summary["validation"]["provenance_complete_all"])
        self.assertTrue(self.summary["validation"]["provenance_errors_all_empty"])
        self.assertTrue(self.summary["validation"]["exl3_sidecar_configured_all"])
        self.assertEqual(self.summary["validation"]["same_server_pid"], 1)
        for tag, doc in self.docs.items():
            manifest = doc["run_manifest"]
            self.assertEqual(manifest["tag"], tag)
            self.assertTrue(manifest["provenance_complete"], tag)
            self.assertEqual(manifest["provenance_errors"], [], tag)
            self.assertEqual(manifest["server"]["executable_sha256"], self.BINARY)
            self.assertEqual(manifest["artifacts"]["engine_binary_local_sha256"], self.BINARY)
            self.assertEqual(manifest["sidecar"]["sidecar_id"], self.SIDECAR_ID)
            argv = manifest["server"]["argv"]
            self.assertIn("Deepspire-V4.1-Flash-EXL3", argv)
            self.assertIn("blackriver-deepriver-flash-1214", argv)
            self.assertIn("ds-v4.1-flash-1214", argv)
            self.assertIn("--exl3-expert-sidecar", argv)
            self.assertEqual(manifest["artifacts"]["model_manifest_sha256"],
                             self.summary["artifacts"]["model_manifest_sha256"])
        self.assertEqual(self.summary["frozen_decode"]["code-greedy"]["text_sha256_count"], 1)
        self.assertEqual(self.summary["frozen_decode"]["reasoning-greedy"]["text_sha256_count"], 1)
        self.assertEqual(self.summary["frozen_decode"]["prose-greedy"]["text_sha256_count"], 2)

    def test_cache_and_report_numbers(self):
        self.assertEqual(self.summary["cache"]["warm_cached_tokens"], 4127)
        self.assertEqual(self.summary["cache"]["warm_prefill_tokens"], 0)
        self.assertEqual(self.summary["cold_first_prefill"]["cached_tokens"], 0)
        for rec in self.summary["frozen_prefill"]:
            self.assertEqual(rec["cached_tokens"], 0)
        for needle in ("52.24", "27.86", "48.45", "883.91", "954.40",
                       "1,241.05", "1,319.83", "1,366.01", "84.84",
                       "23.99", "59d408df"):
            self.assertIn(needle, self.report)

    def test_raw_records_indexed_and_sanitized(self):
        index_path = os.path.join(DATA, "index.csv")
        with open(index_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if r.get("tag", "").startswith("v0.8-default-exl3-")]
        self.assertEqual({r["tag"] for r in rows}, set(self.TAGS))
        for tag in self.TAGS:
            self.assertEqual(sum(1 for r in rows if r["tag"] == tag),
                             len(self.docs[tag]["records"]), tag)
            text = json.dumps(self.docs[tag], ensure_ascii=False)
            for forbidden in ("/" + "srv" + "/models",
                              "/" + "home" + "/draven",
                              "framework" + "-node-1"):
                self.assertNotIn(forbidden, text, tag)
        summary_text = json.dumps(self.summary, ensure_ascii=False)
        for forbidden in ("/" + "srv" + "/models", "/" + "home" + "/draven"):
            self.assertNotIn(forbidden, summary_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
