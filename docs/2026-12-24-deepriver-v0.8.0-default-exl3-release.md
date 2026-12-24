# Deepspire v0.8.0 — default EXL3 lane shift and opt-in IQ2_XXS fallback

Date: 2026-12-24  
Release: **v0.8.0**  
Branch: `main`  
Base: `86cfc67` (`docs(readme): tighten README and remove duplicated release validation logs`)  
Engine binary/patches: unchanged from v0.7.2
(`bin/gufo` SHA-256 `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`,
25 patches)

## 1. Outcome

| Gate | Result |
| --- | --- |
| Default lane | **shifted to EXL3**: `flash` is the Mia 1.55 bpw routed-expert lane (98.72 GiB sidecar, 15,360 records) with primary served name `Deepspire-V4.1-Flash-EXL3` and legacy aliases `blackriver-deepriver-flash-1214` / `ds-v4.1-flash-1214`; fails closed with setup/fallback instructions when the sidecar is missing/unreadable/invalid; no silent GGUF fallback |
| Opt-in fallback | `flash-iq2` (`Deepspire-V4.1-Flash-IQ2XXS`) and `flash-iq2-uncensored` are the explicit faster/lower-quality IQ2_XXS GGUF fallbacks (no Mia pack/sidecar; suppress global EXL3 env unless explicitly overridden); `flash-exl3` remains a legacy alias for `flash`; `flash-uncensored` is EXL3 primary |
| Default resolution | bare `./start.sh` applies `DEEPRIVER_DEFAULT_PROFILE` (tracked/built-in `flash`); `none`/`off` opts out; `--profile` wins; `--list-profiles` marks default/availability; `--print-config` prints served names/aliases and routed lane |
| Getting Started | one-command `scripts/setup-models.sh` plus exact manual README §3 commands: pinned AtomicChat base (IQ2_XXS only), pinned raw MicaQuant MRE IQ2_XXS drafter (SHA-256 checked; no padding), pinned Mia source pack, local sidecar build + full verify (expected identity), overlay block, dry-run/start/health/Paris smoke, disk plan (~445 GiB peak / ~335 GiB steady / ~236 GiB fallback), explicit fallback instructions |
| Assets | `config/model-manifest.json` pins raw MicaQuant MRE drafter (`c9247319…`, 4,139,505,728 B, SHA-256 `7e530a85…`) and records EXL3 source/sidecar identity; `config/deepriver.local.env.example` is EXL3-primary; the old 8,506,279,680-byte padded drafter is not required |
| Tests/gates | **pass**: `tests/test_tools.py` (new default/explicit EXL3 fail-closed, default resolution/opt-out, alias, `flash-iq2` suppression, legacy alias, list-profiles default/availability and setup-helper tests), `test_benchmarks.py`, `test_reports.py`, `test_exl3_ref.py`, `test_exl3_sidecar.py`, `test_quality_tools.py`, `scripts/test-loader.sh`, `scripts/check-static.sh`, `scripts/check-publication.sh`, `scripts/check-publication.sh --history` |
| Live smoke | **pass**: default `./start.sh --yes --wait` loaded the default EXL3 lane with the raw MicaQuant drafter and sidecar (`sidecar_id=59d408df…`), `/v1/models` listed `Deepspire-V4.1-Flash-EXL3` + both legacy aliases, greedy capital-of-France returned `Paris` via both primary and `ds-v4.1-flash-1214`, `./stop.sh` clean |
| Setup helper run | **pass** on lab assets with `--skip-download --keep-source`: manifest sizes, drafter SHA-256, `model_compat_check.py` and full sidecar verify (15,360 records, 106,005,135,360 bytes) passed; existing verified sidecar skipped rebuild |
| Benchmarks | fresh default EXL3 frozen greedy suite recorded (`benchmarks/data/20261224-*-v0.8-default-exl3-*.json`); historical S14 suite reframed as the opt-in IQ2_XXS baseline; S9b remains the matched-cache paired comparison (see §5) |

## 2. Profile/config/launcher changes

- `config/model-profiles.json`: top-level `"default": "flash"`; `flash` is
  EXL3 (`exl3: "sidecar"`, `default: true`, deepspire served name, both legacy
  aliases); `flash-exl3` hidden legacy alias; `flash-iq2` opt-in GGUF fallback;
  `flash-uncensored` EXL3 + LoRA; `flash-iq2-uncensored` GGUF + LoRA; other
  profiles unchanged except aliases normalize to lists where needed.
- `start.sh`: default profile resolution (`DEEPRIVER_DEFAULT_PROFILE`, built-in
  `flash`, `none`/`off` opt-out); multiple served aliases forwarded as repeated
  `--served-model-name`; `--list-profiles` `default` column; actionable
  fail-closed EXL3 setup/fallback hint (including preflight sidecar/manifest
  rejection); explicit opt-in override on `flash-iq2` still works; legacy
  `flash-exl3`; usage/help updated.
- Configs: `config/deepriver.env` documents default EXL3 + `DEEPRIVER_DEFAULT_PROFILE`;
  `config/deepriver.local.env.example` is EXL3-primary with raw MRE drafter and
  fallback/profile comments; `config/deepriver.validation.env` notes inherited
  default EXL3 and `flash-iq2` alternative; local untracked lab overlay switched
  to raw drafter path and updated comments.
- `config/model-manifest.json`: raw MicaQuant MRE drafter path/size/sha256 plus
  top-level `drafter` and `exl3_sidecar` provenance blocks; manifest note updated.

## 3. Setup helper and README

- Added executable `scripts/setup-models.sh` with `--models-dir`,
  `--download-only`, `--skip-download`, `--skip-sidecar-build`,
  `--keep-source`, `--write-config`, `--dry-run`, `--help`; pinned revisions/
  hashes, `hf download --include` filters for AtomicChat, full sidecar build/
  verify with expected sidecar_id/fingerprint, idempotent skip of verified
  assets, refuses to overwrite a corrupted existing sidecar or existing local
  overlay, removes the Mia source pack after verification by default, disk
  headroom estimate and warnings.
- README rewritten Getting Started (§3) with helper + exact manual commands,
  overlay block, smoke, fallback path and disk plan; current-state table,
  architecture, limitations, profiles/EXL3 section, patches/validation and
  licensing refreshed.
- `docs/INSTALLATION.md` §5 links to README exact commands while keeping the
  pinned layout/manifest/verification summary; `docs/OPERATIONS.md`,
  `docs/MEMORY-BUDGET.md`, `docs/KNOWN_ISSUES.md` (DR-18 rewrite, DR-21
  provisioning), `docs/EXL3-PORT.md` (§19), `docs/ARCHITECTURE.md`,
  `docs/BUILD.md`, `STRIX-HALO.md`, `CONTRIBUTING.md`, `PROJECT_STATUS.md`,
  `CHANGELOG.md`, `README.md` updated. Historical v0.7.x records retain their
  original opt-in context.

## 4. Raw drafter compatibility

The pinned MicaQuant MRE IQ2_XXS drafter raw 4,139,505,728-byte file
(`sha256 7e530a85…`) was reconstructed from the lab's sparse-padded copy by
truncating the trailing padding (hash matched the pinned raw digest), verified
by the helper, and tested live in the default EXL3 lane; the standalone engine
loaded it without padding and `model_compat_check.py` accepted its metadata. The old padded file was only
needed by a retired external launcher size guard and is not part of the new
setup path; legacy overlays pointing at it still work via the non-pinned
optional-file path.

## 5. Benchmark framing and evidence

- Existing Session 14 frozen greedy records (`20261222-*-s14-*`) are relabelled
  as the **opt-in IQ2_XXS GGUF fallback baseline** (14-patch binary, 88.79 GiB
  cache, lab construct block enabled).
- Existing S9b paired records (`20261224-*-s9b-*`, report 0030) remain the
  matched-cache (80.00 GiB explicit) EXL3 vs IQ2_XXS comparison with caveats
  unchanged (decode −5.2% to −9.7%, DSpark-off −8.3% to −9.4%, prefill
  −10.6% to −23.9%; EXL3 DSpark-on prose hash nondeterminism).
- Fresh default-lane EXL3 frozen suite recorded 2026-12-24 on the unchanged
  v0.7.1 25-patch binary with the default launcher/profile (resolved expert
  cache 84.47 GiB automatic, disk cache on, hotness persisted, no construct
  block): raw records `benchmarks/data/20261224-*-v0.8-default-exl3-*.json`
  and report `reports/0031-v0.8-default-exl3-frozen-benchmark.md`. Details in
  `docs/VALIDATION.md` §25 and `docs/BENCHMARKING.md` §0.

## 6. Final state

- Release: tag/release **v0.8.0** (breaking default/profile semantics);
  migration notes: existing `--profile flash` users now get EXL3 (set
  `DEEPRIVER_DEFAULT_PROFILE=flash-iq2` or pass `--profile flash-iq2` for the
  previous IQ2_XXS GGUF lane); legacy `flash-exl3` and both served aliases
  keep working; engine binary/patches/format unchanged.
- Canonical binary: `bin/gufo` SHA-256
  `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`,
  25 patches unchanged.
- No private/machine-specific paths added to tracked files; examples use
  `/opt/models/deepriver`.
