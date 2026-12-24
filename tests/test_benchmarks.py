#!/usr/bin/env python3
"""CPU-only tests for benchmark campaign provenance and run manifests."""

import hashlib
import json
import os
import shlex
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import campaign  # noqa: E402

SRV_MODELS = "/" + "srv" + "/models"
MNT_MODELS = "/" + "mnt" + "/models"
LEGACY_HOST = "framework" + "-node-1"


def make_proc(proc_root, pid, argv, environ, exe_path=None):
    d = os.path.join(proc_root, str(pid))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "cmdline"), "wb") as f:
        f.write(b"\0".join(a.encode() for a in argv) + b"\0")
    with open(os.path.join(d, "environ"), "wb") as f:
        f.write(b"\0".join(e.encode() for e in environ) + b"\0")
    if exe_path:
        os.symlink(exe_path, os.path.join(d, "exe"))


class BenchmarkProvenanceTests(unittest.TestCase):
    def test_quoted_sidecar_path_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = os.path.join(tmp, "side car", "dir")
            os.makedirs(sidecar)
            with open(os.path.join(sidecar, "CURRENT"), "w", encoding="utf-8") as f:
                f.write("sidecar_id=abc123\n")
            cmdline = shlex.join([
                "/opt/deepriver/bin/gufo", "serve", "llm",
                "--exl3-expert-sidecar", sidecar, "--port", "8091",
            ])
            path, sidecar_id = campaign._sidecar_id_from_cmdline(cmdline)
            self.assertEqual(path, sidecar)
            self.assertEqual(sidecar_id, "abc123")
            path, sidecar_id = campaign._sidecar_id_from_cmdline(
                ["gufo", "serve", "llm",
                 "--exl3-expert-sidecar=" + sidecar])
            self.assertEqual(path, sidecar)
            self.assertEqual(sidecar_id, "abc123")

    def test_quoted_sidecar_does_not_fall_back_to_campaign_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("DS41_EXL3_SIDECAR")
            os.environ["DS41_EXL3_SIDECAR"] = tmp
            try:
                path, sidecar_id = campaign._sidecar_id_from_cmdline(
                    "gufo serve llm --port 8091")
                self.assertEqual((path, sidecar_id), ("", ""))
            finally:
                if old is None:
                    os.environ.pop("DS41_EXL3_SIDECAR", None)
                else:
                    os.environ["DS41_EXL3_SIDECAR"] = old
            # Server environment is allowed when the server is bound.
            sidecar = os.path.join(tmp, "sidecar")
            os.makedirs(sidecar)
            with open(os.path.join(sidecar, "manifest.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"sidecar_id": "frommanifest"}, f)
            path, sidecar_id = campaign._sidecar_id_from_cmdline(
                ["gufo", "serve", "llm"],
                {"DS41_EXL3_SIDECAR": sidecar})
            self.assertEqual(path, sidecar)
            self.assertEqual(sidecar_id, "frommanifest")

    def test_url_pid_selection_nul_parsing_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = os.path.join(tmp, "proc")
            os.makedirs(proc_root)
            exe = os.path.join(tmp, "gufo")
            with open(exe, "wb") as f:
                f.write(b"fake-engine-binary")
            exe_sha = hashlib.sha256(b"fake-engine-binary").hexdigest()
            sidecar = os.path.join(tmp, "side car")
            os.makedirs(sidecar)
            with open(os.path.join(sidecar, "CURRENT"), "w", encoding="utf-8") as f:
                f.write("sidecar_id=deadbeef\n")
            with open(os.path.join(sidecar, "manifest.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"sidecar_id": "deadbeef"}, f)
            argv = [
                exe, "serve", "llm", "--host", "0.0.0.0", "--port", "8091",
                "--model", SRV_MODELS + "/model.gguf",
                "--exl3-expert-sidecar", sidecar,
            ]
            env = [
                "DS41_EXL3_ROUND_BF16=0",
                "DS41_DS_EXPERT_TOPP=0.60",
                "DS41_DS_EXPERT_MIN_K=2",
                "SECRET_TOKEN=do-not-record",
                "PREFILL_BATCH=2048",
            ]
            make_proc(proc_root, 111, argv, env, exe_path=exe)
            make_proc(proc_root, 222, [
                exe, "serve", "llm", "--host", "127.0.0.1", "--port", "9999",
            ], ["SECRET_TOKEN=other"], exe_path=exe)
            make_proc(proc_root, 333, [
                "/usr/bin/python3", "script.py", "--port", "8091",
            ], [], exe_path="/usr/bin/python3")

            self.assertEqual(
                campaign.find_server_pid("http://127.0.0.1:8091", proc_root),
                111)
            self.assertIsNone(
                campaign.find_server_pid("http://127.0.0.1:1234", proc_root))

            parsed_argv, raw_cmd = campaign._read_proc_cmdline(111, proc_root)
            self.assertEqual(parsed_argv, argv)
            self.assertTrue(raw_cmd.endswith(b"\0"))
            parsed_env, raw_env = campaign._read_proc_environ(111, proc_root)
            self.assertEqual(parsed_env["DS41_DS_EXPERT_TOPP"], "0.60")
            self.assertEqual(parsed_env["PREFILL_BATCH"], "2048")
            self.assertIn(b"SECRET_TOKEN=do-not-record\0", raw_env)
            exe_path, digest = campaign._proc_exe_and_hash(111, proc_root)
            self.assertEqual(exe_path, exe)
            self.assertEqual(digest, exe_sha)

            preflight_path = os.path.join(tmp, "preflight.json")
            with open(preflight_path, "w", encoding="utf-8") as f:
                json.dump({"ok": True, "config": {
                    "model": SRV_MODELS + "/model.gguf",
                    "host": LEGACY_HOST,
                }}, f)
            manifest = campaign.build_run_manifest(
                "unit", "http://127.0.0.1:8091",
                proc_root=proc_root, preflight_path=preflight_path)
            self.assertTrue(manifest["provenance_complete"],
                            manifest["provenance_errors"])
            self.assertEqual(manifest["server"]["pid"], 111)
            self.assertEqual(manifest["server"]["executable_sha256"], exe_sha)
            self.assertEqual(manifest["server"]["cmdline_nul_sha256"],
                             hashlib.sha256(raw_cmd).hexdigest())
            self.assertEqual(manifest["server"]["environ_nul_sha256"],
                             hashlib.sha256(raw_env).hexdigest())
            server_env = manifest["server"]["environment"]
            self.assertEqual(server_env["DS41_DS_EXPERT_TOPP"], "0.60")
            self.assertEqual(server_env["DS41_DS_EXPERT_MIN_K"], "2")
            self.assertEqual(server_env["PREFILL_BATCH"], "2048")
            self.assertNotIn("SECRET_TOKEN", server_env)
            self.assertEqual(manifest["sidecar"]["path"], sidecar)
            self.assertEqual(manifest["sidecar"]["sidecar_id"], "deadbeef")
            self.assertEqual(manifest["model"]["path"], "/opt/models/model.gguf")
            self.assertEqual(manifest["preflight"]["snapshot"]["config"]["host"], "<host>")
            self.assertEqual(
                manifest["preflight"]["snapshot"]["config"]["model"],
                "/opt/models/model.gguf")
            self.assertEqual(manifest["host"]["hostname"], "<host>")
            with open(os.path.join(
                    ROOT, "config", "model-manifest.json"), "rb") as mf:
                model_manifest_sha = hashlib.sha256(mf.read()).hexdigest()
            self.assertEqual(
                manifest["artifacts"]["model_manifest_sha256"],
                model_manifest_sha)
            flat = campaign.legacy_provenance(manifest)
            self.assertEqual(flat["sidecar_id"], "deadbeef")
            self.assertEqual(flat["server_pid"], 111)
            self.assertTrue(flat["provenance_complete"])
            self.assertEqual(flat["hostname"], "<host>")

    def test_missing_server_and_unresolved_sidecar_mark_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = os.path.join(tmp, "proc")
            os.makedirs(proc_root)
            old = os.environ.get("DS41_EXL3_SIDECAR")
            os.environ["DS41_EXL3_SIDECAR"] = os.path.join(tmp, "campaign-env")
            try:
                manifest = campaign.build_run_manifest(
                    "missing", "http://127.0.0.1:8091",
                    proc_root=proc_root,
                    preflight_path=os.path.join(tmp, "none.json"))
                self.assertFalse(manifest["provenance_complete"])
                self.assertIsNone(manifest["server"]["pid"])
                self.assertIsNone(manifest["server"]["executable_sha256"])
                self.assertEqual(manifest["server"]["environment"], {})
                self.assertIsNone(manifest["sidecar"]["sidecar_id"])
                self.assertFalse(manifest["sidecar"]["configured"])
                self.assertTrue(manifest["provenance_errors"])
                flat = campaign.legacy_provenance(manifest)
                self.assertIsNone(flat["sidecar_id"])
                self.assertFalse(flat["provenance_complete"])
            finally:
                if old is None:
                    os.environ.pop("DS41_EXL3_SIDECAR", None)
                else:
                    os.environ["DS41_EXL3_SIDECAR"] = old

            exe = os.path.join(tmp, "gufo")
            with open(exe, "wb") as f:
                f.write(b"x")
            missing_sidecar = os.path.join(tmp, "missing-sidecar")
            make_proc(proc_root, 42, [
                exe, "serve", "llm", "--host", "127.0.0.1", "--port", "8091",
                "--exl3-expert-sidecar", missing_sidecar,
            ], [], exe_path=exe)
            manifest = campaign.build_run_manifest(
                "unresolved", "http://127.0.0.1:8091",
                proc_root=proc_root,
                preflight_path=os.path.join(tmp, "none.json"))
            self.assertFalse(manifest["provenance_complete"])
            self.assertTrue(manifest["sidecar"]["configured"])
            self.assertIsNone(manifest["sidecar"]["sidecar_id"])
            self.assertTrue(any("sidecar_id" in e
                                for e in manifest["provenance_errors"]))

    def test_manifest_file_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "artifact.bin")
            with open(path, "wb") as f:
                f.write(b"hello manifest")
            self.assertEqual(
                campaign._sha256_file(path),
                hashlib.sha256(b"hello manifest").hexdigest())
            self.assertEqual(campaign._sha256_file(
                os.path.join(tmp, "missing")), "")

    def test_hostname_and_private_path_sanitized(self):
        host = os.uname().nodename
        self.assertEqual(campaign.sanitize(host), "<host>")
        self.assertEqual(campaign.sanitize(LEGACY_HOST), "<host>")
        self.assertEqual(campaign.sanitize(MNT_MODELS + "/x"), "/opt/models/x")
        self.assertEqual(
            campaign.sanitize(SRV_MODELS + "/deepriver/x"),
            "/opt/models/deepriver/x")


if __name__ == "__main__":
    unittest.main(verbosity=2)
