# BrainSniffer

[Português](README.pt-BR.md) · **English**

[![CI](https://github.com/Bruno-BRG/brainsniffer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Bruno-BRG/brainsniffer/actions/workflows/ci.yml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

Research prototype in Python 3.12 that estimates, from frontal EEG, a continuous BIS-like value and a discrete BIS-related stage. The initial model is a compact 1-D CNN; the system also covers public dataset acquisition, preprocessing, patient/case-level splitting, training and streaming replay. The interface is a command-line interface (CLI); the project has no web interface.

## ⚖️ License: CC BY-NC-SA 4.0 — no commercial use

<a href="LICENSE"><img src="docs/artigo/assets/cc-by-nc-sa.png" alt="CC BY-NC-SA 4.0" width="176"></a>

> **Free for research and teaching. Any commercial use is prohibited.**
> This applies to the whole project: code, documentation, paper, figures, reports and trained weights.

| | |
|---|---|
| ✅ **Allowed** | Use, study and adapt it for **research, teaching and personal non-commercial purposes**, crediting the author ([`CITATION.cff`](CITATION.cff)). |
| ✅ **Allowed** | Redistribute modified versions **under the same license**, CC BY-NC-SA 4.0, keeping them open. |
| ❌ **Prohibited** | **Any commercial use**: selling it, embedding it in a product, offering it as a paid service or using it in any for-profit activity. |
| ❌ **Prohibited** | Relicensing derivative works under other terms, closing the source or imposing additional restrictions. |

Full legal text in [`LICENSE`](LICENSE) · [license summary](https://creativecommons.org/licenses/by-nc-sa/4.0/) · thesis PDF carrying the license: [`docs/artigo/tcc_brainsniffer_cc-by-nc-sa.pdf`](docs/artigo/tcc_brainsniffer_cc-by-nc-sa.pdf).
Commercial use only with the author's prior written permission.

> **Clinical disclaimer:** this repository is not a medical device and must not, on its own, guide anesthetic dosing or surgical decisions. The MVP's "ground truth" is the published BIS, which is a processed monitor index and not an absolute measure of consciousness. Any clinical use would require a prospective protocol, ethics approval, multicenter external validation, safety analysis, alarm management and regulatory assessment.

## Repository layout

The full folder map is in [`OVERVIEW.md`](OVERVIEW.md#estrutura-do-repositório) (Portuguese); in short:

| Path | What it is |
|---|---|
| `src/brainsniffer/` | Product code: CLI and config + `data/` (reading/preprocessing), `nets/` (CNN architectures) and `pipeline/` (training, metrics, baseline, replay/stream) |
| `models/` | Trained artifacts: `.pt` (weights, kept out of Git) + `.json` (model card/hash, versioned) |
| `reports/` | Evidence JSONs for the paper (holdouts, bootstrap, Pk, calibration); frozen |
| `data/` | Locally downloaded data (Figshare/VitalDB); not redistributed, kept out of Git |
| `tests/` | Pipeline tests; run in CI together with `ruff` |
| `scripts/` | Thesis PDF build + one-off reanalyses that generate `reports/` |
| `examples/` | Signal manifest sheets for bench/stream use (template + synthetic) |
| `docs/` | Thesis paper, slides and talk script |

## Features and supporting documentation

<details>
<summary>Technical inventory and project documents</summary>


- Credential-free download of the [EEG and BIS raw data](https://doi.org/10.6084/m9.figshare.5589841.v1) dataset, published on Figshare under CC BY 4.0, with size and MD5 checks against the official manifest.
- Selective download of cases from the [VitalDB Open Dataset](https://vitaldb.net/docs/?documentId=OpenDataset/Overview.md), using the `subjectid` from the public map to group reoperations when available.
- Mixed Figshare + VitalDB corpus manifest with gates for finiteness, gaps, valid BIS, per-window quality, hashes and separation between training and external holdout.
- VitalDB normalization preserves the declared unit, track names/IDs and dataset origin; amplitude and montage are never converted silently.
- Reading of MATLAB v7.3 files (`EEG` and `bis`) with a fallback for classic MAT.
- Non-overlapping 5 s windows at 128 Hz, aligned to the corresponding BIS point.
- Band-pass filter, 50 Hz notch, handling of non-finite samples and a quality heuristic exposed in the CLI and in the reports.
- Default quality gate of 0.20 for training and inference; the downloaded corpus has 24 files, but `case24` fails the scale audit and is excluded from the default checkpoint.
- 1-D CNN with regression bounded to 0–100 and mapping to four stages: `deep`, `general`, `light`, `awake`.
- Case-level split before evaluation, so neighboring windows from the same patient do not leak between sets.
- Simulated replay with buffering, configurable emission and exponential smoothing to demonstrate the streaming inference path.
- Experimental JSONL bridge input in the CLI, with timestamps, rate conversion and JSON output; the device driver and the bridge remain the lab's responsibility.
- Spectral baseline with band power, entropy, edge frequency, RMS and line length to compare the CNN against an interpretable reference.
- Latency benchmark of the streaming path, with p50/p95 per chunk and fraction of the real-time budget.
- Download (`download-data`, `download-vitaldb`), training (`train`, `train-corpus`), JSONL bridge (`stream-json`, `audit-json`) and device sheet (`validate-intake`) are CLI operations.
- Written thesis paper in LaTeX using the SBC format in [`docs/artigo/tcc_brainsniffer.tex`](docs/artigo/tcc_brainsniffer.tex), with references in [`docs/artigo/referencias.bib`](docs/artigo/referencias.bib), template files in [`docs/artigo/latex/`](docs/artigo/latex/) and the compiled PDF in [`docs/artigo/tcc_brainsniffer.pdf`](docs/artigo/tcc_brainsniffer.pdf).
- Documentation index in [`docs/README.md`](docs/README.md): paper, figures and history.
- VitalDB download and exploratory evaluation without retraining are done through the CLI (`download-vitaldb` and `evaluate-external`).
- The `stream-json --report` CLI records the session audit as JSON without storing
  raw EEG.
- Fill in the device JSON manifest and validate it with `validate-intake`
  before reusing it in the session via `--metadata-file`.
- The device JSON sheet can be validated before bench work with
  `validate-intake`; `--require-intake` turns that sheet into a gate before
  JSONL inference.
- The gate requires a microvolt unit compatible with preprocessing, a nominal
  range/saturation and documented processing/gain; it does no silent scale
  conversion.
- In the streaming CLI, pass `--fail-on-audit` explicitly to stop
  capture when the audit rejects the session; this flag is off by default.
- Streams can carry a manifest of unit, channel position, reference and
  montage; `--require-metadata` blocks inference when these fields are not
  documented.
- In the CLI, `--require-timestamps` requires valid per-sample timestamps, in
  addition to the explicit `--require-metadata` and `--require-intake` gates.
- To keep the manifest versioned alongside the study, fill in the template
  [`examples/stream_metadata.template.json`](examples/stream_metadata.template.json)
  and pass `--metadata-file` to the `audit-json` or `stream-json` commands.
  Conflicts between the file, flags and JSON chunks make the session fail explicitly.

</details>

## Installation

With `uv`:

```bash
uv sync --extra dev
```

The project pins Python 3.12 in [`.python-version`](.python-version) and declares `requires-python = ">=3.12,<3.13"`. On a machine without Python 3.12, `uv` can download an isolated interpreter; do not mix the project environment with the system Python.

## Citation and reproducibility

When using BrainSniffer in academic work, cite the software with the metadata in
[`CITATION.cff`](CITATION.cff), also available under **Cite this repository** on
GitHub. The project is distributed under the
[CC BY-NC-SA 4.0](LICENSE) license: free for research and teaching, commercial
use prohibited, and derivative works must use the same license. Third-party
datasets and artifacts remain subject to the licenses and terms of their sources.

To rebuild the declared environment and run the automated checks:

```bash
uv sync --locked --extra dev
uv run --locked --extra dev pytest -q
```

The experiment commands are under [Quick start](#quick-start).

### Reproduction limits

Installation consumes `uv.lock` and should fail if it diverges from the project,
instead of resolving freely with `pip install .`. The current lock points to
Torch from PyPI, including CUDA dependencies on Linux: the environment is not
CPU-only and is not guaranteed to be small, and wheel availability still needs
integration validation.

Treat checkpoints and any pickle-serialized artifact as **trusted-source-only**
inputs. Pickle can execute code during deserialization; do not load uploads or
paths supplied by third parties. This guidance neither certifies nor anticipates
the security contract of each loader.

For a presentation, freeze data, checkpoint, reports and configuration before
the session, record their hashes and keep them read-only. Do not train,
download data or replace the model during the session; prepare a new version and
repeat the check outside it. This is an operational requirement, not a claim
that the filesystem already enforces immutability.
Parallel fixes and CI are not declared approved by this text.

## Quick start

### CLI — preparation and experiments

The commands below are independent options, **not a required sequence**.
Downloads access the network; training and evaluations may write artifacts. Run
only the operation you need, outside the presentation session.

<details>
<summary>Download, training, evaluation and benchmark commands</summary>

```bash
# download all 24 cases into data/raw/
uv run brainsniffer download-data

# selective exploratory external evaluation; repeat --case for other cases
uv run brainsniffer download-vitaldb --case 1 --out data/vitaldb

# download VitalDB cases meant for the training pool (do not use the holdout directory)
uv run brainsniffer download-vitaldb --case 20 --case 27 --out data/vitaldb_train_v2

# audit Figshare + training VitalDB and keep data/vitaldb_external_v2 as the clean locked cohort
uv run brainsniffer build-corpus --figshare-dir data/raw \
  --vitaldb-train-dir data/vitaldb_train_v2 \
  --vitaldb-external-dir data/vitaldb_external_v2 \
  --out reports/corpus_manifest.json

# train a candidate with sampling balanced by group and by source
uv run brainsniffer train-corpus --manifest reports/corpus_manifest.json \
  --checkpoint models/brainsniffer_corpus_fixed.pt

# inspect the cases present
uv run brainsniffer inspect-data

# initial training; increase epochs only after validating the protocol
uv run brainsniffer train --epochs 10 --min-quality 0.2 --checkpoint models/brainsniffer_cnn.pt

# if a protocol measures BIS delay, record it explicitly (seconds)
# uv run brainsniffer train --label-offset-seconds 5 --checkpoint models/offset.pt

# recompute the checkpoint's metrics on the same test cases and save an audit
uv run brainsniffer evaluate --checkpoint models/brainsniffer_cnn.pt \
  --report reports/figshare_holdout_evaluation.json \
  --bootstrap-samples 1000 --bootstrap-seed 42

# recompute the saved holdout of a candidate trained from the manifest
uv run brainsniffer evaluate --manifest reports/corpus_manifest.json \
  --checkpoint models/brainsniffer_corpus_fixed.pt

# exploratory sensitivity to BIS alignment, without retraining
uv run brainsniffer evaluate-offset --data-dir data/raw \
  --checkpoint models/brainsniffer_cnn.pt \
  --offset-seconds -20 -15 -10 -5 0 5 10 15 20 \
  --report reports/offset_sensitivity.json

# evaluate a normalized external file without retraining
uv run brainsniffer evaluate-external --checkpoint models/brainsniffer_cnn.pt \
  --case data/vitaldb/vitaldb_case1.npz \
  --case data/vitaldb/vitaldb_case2.npz

# evaluate every clean VitalDB case in the locked cohort, without missing any
uv run brainsniffer evaluate-external --data-dir data/vitaldb_external_v2 \
  --checkpoint models/brainsniffer_cnn.pt --bootstrap-samples 1000 \
  --bootstrap-seed 42 --report reports/vitaldb_external_validation.json

# preflight a JSONL bridge before feeding the CNN
cat chunks.jsonl | uv run brainsniffer audit-json

# simulated replay of a case as an EEG stream
uv run brainsniffer replay --case 1 --checkpoint models/brainsniffer_cnn.pt

# replay a normalized VitalDB case as an EEG stream; fails closed on NaN/Inf
uv run brainsniffer replay --case 1 --data-dir data/vitaldb \
  --checkpoint models/brainsniffer_cnn.pt

# compare against the spectral baseline (case-level split)
uv run brainsniffer benchmark-baseline

# sensitivity analysis with 5 patient-level folds
uv run brainsniffer benchmark-baseline --folds 5

# measure inference-path latency
uv run brainsniffer benchmark-latency --iterations 30

```

</details>

The CLI replay simulates the online path and therefore rejects `NaN`/`Inf`
samples before the causal filter. The replay and the other retrospective
inspections of recorded files preserve signal gaps: missing points stay missing,
and the quality score remains that of the original signal. This convenience does
not change the online estimator nor validate a live acquisition.

### Architecture and training experiments

The default checkpoint still uses `Conv1DDepthEstimator`, preserving
compatibility with existing experiments. For new studies, the package also
exports `RobustConv1DDepthEstimator`, a residual CNN with GroupNorm,
depthwise-separable convolutions, dilated context and `predict_with_uncertainty`
via MC Dropout. The training configuration logs per-epoch metrics and offers
early stopping, adaptive learning-rate reduction, gradient clipping,
deterministic reproducibility and mixed precision on CUDA only. These
features are experimental and do not constitute clinical validation.

### Device sheet

Before connecting a physical device, copy and fill in the versioned manifest:

```bash
cp examples/stream_metadata.template.json examples/stream_metadata.local.json
uv run brainsniffer validate-intake \
  --metadata-file examples/stream_metadata.local.json
```

The command only succeeds when manufacturer, model, firmware/software, bridge,
rate, unit, channel, reference, montage, nominal range and processing/gain
are documented. The unit must be microvolts compatible with the model;
conversions must happen in the bridge. `ready_for_bench` means ready for the
technical preflight; it does not mean clinical validation.
To apply the same gate to the stream:

```bash
vendor-bridge | uv run brainsniffer stream-json \
  --checkpoint models/brainsniffer_cnn.pt \
  --metadata-file examples/stream_metadata.local.json \
  --require-metadata --require-intake --require-timestamps --fail-on-audit \
  --report registros/sessao.json
```

### Experimental JSONL bridge

Besides `replay` of recordings, the CLI accepts JSON input, one line per chunk
on standard input, to integrate your own driver; there is no device
capture.

LSL support was removed. Reports and historical documents of LSL trials
preserve past evidence and do not represent current software capability.

Input format:

```json
{"samples": [0.1, 0.2, 0.0], "sampling_rate": 128, "timestamps": [1710000000.0, 1710000000.0078125, 1710000000.015625], "metadata": {"unit": "uV", "channel_name": "Fpz", "reference": "linked ears", "montage": "frontal referenced"}}
```

```bash
cat chunks.jsonl | uv run brainsniffer stream-json --checkpoint models/brainsniffer_cnn.pt

# explicit block for acquisition without a complete signal manifest
cat chunks.jsonl | uv run brainsniffer stream-json \
  --checkpoint models/brainsniffer_cnn.pt --require-metadata
```

To produce a session report without storing raw EEG:

```bash
cat chunks.jsonl | uv run brainsniffer stream-json \
  --checkpoint models/brainsniffer_cnn.pt \
  --report registros/sessao.json
```

The versioned report includes the checkpoint hash, Python environment,
preprocessing configuration, stride, metadata gate and signal diagnostics; it
does not contain EEG samples.
It also explicitly declares `intended_use=research_only`, with no support for
clinical decisions and no control of anesthetic delivery.
With `--fail-on-audit`, a finite or continuous capture ends with an error as soon
as the audit rejects a sample, gap, timestamp, quality or structural condition;
the partial report is preserved. Without that option, exploration mode remains
available and bad windows lead to abstention.

When provided, `metadata.sampling_rate` is also compared with the effective rate
of the chunks, and a mismatch ends the stream before inference.
The temporal gap criterion is configurable with `--max-gap-factor` in
`stream-json` and `audit-json` and is saved in the session report.

The JSON must provide `sampling_rate` or receive `--source-rate`; if both are
missing, the process assumes 128 Hz and warns on stderr. The rate must stay
constant during the stream. The polyphase resampler keeps overlap/state across
chunks to convert other rates to the model's 128 Hz; the CLI flushes the tail
when a finite JSONL ends. This path still has to be measured on real hardware
before a prospective study. The bridge does not validate the signal nor turn
the research prototype into clinical equipment.

`evaluate-external` also shows per-case metrics, finiteness diagnostics of the
raw signal and an exploratory case-clustered bootstrap. The CLI uses seed
42 by default, accepts `--bootstrap-seed` and records the seed and the number of
resamples in the JSON to allow auditable repetition. `audit-json` is an
engineering preflight: it reports rate, finiteness, saturation, flat line,
timestamps and gaps. The score is not a clinical confidence and an `ok` report
does not authorize use on patients.
When the `audit-json` report is `ok=false`, the command exits with code 1,
so the gate can be used in bench/CI automation.

New checkpoints record the SHA-256/size manifest of the input files;
`evaluate` checks those files before recomputing metrics and flags when a
smoke-test checkpoint has a different window scope from the full evaluation.

For a quick smoke test, use `--max-windows 512`. The training default is `--min-quality 0.2`; use `--min-quality 0` only to audit the raw data, as it can reintroduce saturated windows.

### Tracked data and artifacts

The code is CC BY-NC-SA 4.0, but the data have their own terms. The repository
**does not redistribute data derived from VitalDB**: the `vitaldb_case*.npz`
files are generated locally by `download-vitaldb`, under the VitalDB data use
agreement, and stay out of Git (`data/vitaldb/*.npz` in `.gitignore`). On
2026-09-24 the 15 VitalDB-derived files were removed from the index **and from
history**; clones made before that date may still contain them and should be
treated as outdated.

On 2026-10-26 history was rewritten again to also remove the 24 Figshare `.mat`
files and the `.pt` checkpoints (`brainsniffer_cnn.pt` and
`brainsniffer_corpus_fixed.pt`). **No data and no trained weights are published
in this repository.** Clones made before that date may still contain them and
should be treated as outdated.

- **Data:** `download-data` downloads the 24 files of the
  [EEG and BIS raw data](https://doi.org/10.6084/m9.figshare.5589841.v1) corpus
  (Figshare, CC BY 4.0) into `data/raw/`, and `download-vitaldb` downloads VitalDB
  cases into `data/vitaldb*/`. Both stay out of Git and are downloaded by whoever
  runs the system.
- **Weights:** the `.pt` files stay only on the machine that trains them (`train`
  and `train-corpus` rebuild them). The `.json` sidecars (configuration, metrics
  and SHA-256) remain versioned to audit the reports.

### VitalDB license and terms

When this project obtained and used the VitalDB Open Dataset, it was distributed
under **CC BY-NC-SA 4.0** and a
[Data Use Agreement](https://vitaldb.net/dataset/) ("Data Use Agreement" section).
The current terms (checked on 2026-12-15) moved to **CC BY 4.0**, which allows
commercial use; this project still follows the terms in force when its data were
obtained. Those terms required, among other points of the agreement:

- use **for research and development only**; **commercial use is prohibited**;
- **do not disclose the data** to anyone not engaged by the user, without the
  provider's consent;
- **do not attempt to identify individuals** from the data;
- cite the provider: Lee H-C et al., *VitalDB, a high-fidelity multi-parameter
  vital signs database in surgical patients*, Scientific Data, 2022.

Weights trained on VitalDB (for example, the `corpus_fixed` candidate) are a
derivative of these data and must be treated as **restricted to research, with
no commercial use and under the same license as the source (CC BY-NC-SA 4.0)**,
which is also the license of this whole project. Anyone downloading VitalDB data
today should read the version currently in force at vitaldb.net.

The project's CC BY-NC-SA 4.0 license does not relicense third-party data,
checkpoints or reports. Preserve the attribution and terms of Figshare
(CC BY 4.0), follow the VitalDB agreement and do not assume that being in Git
amounts to permission for redistribution or clinical use.

## Label interpretation

The dataset provides EEG and BIS, not an independent clinical diagnosis of consciousness. The code keeps the BIS regression and builds a research taxonomy with half-open intervals: `[0,40) deep`, `[40,60) general`, `[60,80) light`, `[80,100] awake`. This taxonomy follows the literature that uses four BIS bands, but any presentation of the result must always show the value, the stage, the signal quality and the origin of the label.

## References guiding the design decisions

1. Ma, L. (2017). *EEG and BIS raw data*. Figshare. [DOI and dataset](https://doi.org/10.6084/m9.figshare.5589841.v1).
2. Nsugbe, E. & Connelly, S. (2022). *Multiscale depth of anaesthesia prediction for surgery using frontal cortex electroencephalography*. [PMC9160818](https://pmc.ncbi.nlm.nih.gov/articles/PMC9160818/). Describes 128 Hz EEG, BIS every 5 s and four BIS-derived states.
3. Lee et al. (2022). *VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients*. [PMC9178032](https://pmc.ncbi.nlm.nih.gov/articles/PMC9178032/). Describes the external perioperative corpus and its signal structure.
4. Park, Y. et al. (2020). *A Real-Time Depth of Anesthesia Monitoring System Based on Deep Neural Network...*. [PubMed 32746339](https://pubmed.ncbi.nlm.nih.gov/32746339/). Supports investigating a compact CNN for inference on a low-cost device, without turning the result into a clinical claim.
5. Shi et al. (2023). *Estimating the Depth of Anesthesia from EEG Signals Based on a Deep Residual Shrinkage Network*. [PubMed 36679805](https://pubmed.ncbi.nlm.nih.gov/36679805/). Example of regressing a monitor index from four channels.
6. Hajat, Ahmad & Andrzejowski (2017). *The role and limitations of EEG-based depth of anaesthesia monitoring*. [PubMed 28044337](https://pubmed.ncbi.nlm.nih.gov/28044337/). Grounds the caution around BIS, paralysis and clinical context.
7. *Open Reimplementation of the BIS Algorithms for Depth of Anesthesia* (2022). [PMC9481655](https://pmc.ncbi.nlm.nih.gov/articles/PMC9481655/). Reference for distinguishing a proprietary index, intermediate signals and independent validation.
8. FDA, K202621. [Indications and comparison of EEG-based proprietary indices](https://www.accessdata.fda.gov/cdrh_docs/pdf20/K202621.pdf). Regulatory record describing 0–100 indices and the 40–60 reference range as a monitoring aid.

## Possible future research

Later studies could broaden the comparison with the spectral/entropy baseline,
measure latency on the target hardware or evaluate another center/dataset under a
pre-registered protocol. These are possible continuations, not a list of
obligations for the undergraduate demonstration. Any new conclusion must respect
case-level separation and report errors, association and per-band performance;
random windows do not demonstrate generalization to new patients.

The VitalDB adapter downloads only the `BIS/EEG1_WAV` and `BIS/BIS` tracks of the requested case and writes a normalized `.npz` at 128 Hz. The VitalDB license/terms must be read before use; these files are not automatically mixed into Figshare training.
