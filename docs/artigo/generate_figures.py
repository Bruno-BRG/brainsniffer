"""Render audited historical report snapshots as conventional Matplotlib article figures.

Historical metrics are not recomputed. The exploratory EWMA post-processing is
read from its own audited snapshot (frozen predictions, no retraining), and the
trajectory EWMA is derived at plot time from the saved audit arrays. Explicit
--infer-trajectory runs bounded CPU inference on the complete, preselected
case19; default runs never infer, download or train. --trajectory redraws its
saved audit arrays without inference.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUTPUT = Path(__file__).resolve().parent / "figures"

# Paleta Okabe-Ito, segura para daltonismo. A cor e' reforco, nunca o unico canal:
# cada serie mantem marcador e estilo de linha proprios, entao a leitura sobrevive
# a uma impressao em preto e branco (ver docs/artigo/figures/README.md).
COLOR_ACTIVE = "#0072B2"  # azul: checkpoint ativo (treinado so no Figshare)
COLOR_MIXED = "#D55E00"  # vermelho: candidato misto
COLOR_BASELINE = "#009E73"  # verde: baseline espectral (RF)
COLOR_REFERENCE = "#333333"  # cinza escuro: rotulo de referencia, sem arm
# Azul-claro de Okabe-Ito para a predicao bruta na trajetoria. O bruto e o EWMA
# saem do mesmo checkpoint, entao os dois sao azuis; sem um tom separado as duas
# curvas se confundem onde andam juntas. O tom claro tambem abre 70 pontos de
# luminancia em relacao ao azul cheio, que e' o que sobrevive em preto e branco.
COLOR_CNN_RAW = "#56B4E9"
COLOR_ELEGIBLE = "#0072B2"  # barras/rotulos do pool elegivel
COLOR_QUARANTINE = "#E69F00"  # ambar: quarentena de desenvolvimento
COLOR_FROZEN = "#9E9E9E"  # cinza: congelados fora do pool

REPORT_FILES = (
    "corpus_manifest.json",
    "figshare_holdout_evaluation.json",
    "lsl_synthetic_intake_session.json",
    "lsl_synthetic_session.json",
    "mixed_fixed_figshare_holdout.json",
    "mixed_vitaldb_external.json",
    "offset_sensitivity.json",
    "vitaldb_external_validation.json",
)

PK_FILES = (
    "pk_figshare_active.json",
    "pk_figshare_mixed.json",
    "pk_vitaldb_active.json",
    "pk_vitaldb_mixed.json",
)
PK_HOLDOUTS = (
    ("Figshare", "pk_figshare_active.json", "pk_figshare_mixed.json"),
    ("VitalDB", "pk_vitaldb_active.json", "pk_vitaldb_mixed.json"),
)

MODEL_FILES = ("brainsniffer_cnn.json", "brainsniffer_corpus_fixed.json")

CALIBRATION_FILE = "calibration_analysis.json"
# Ordem de exibição (Figshare em cima, VitalDB embaixo): braço, rótulo, marcador,
# cor, estilo do IC e preenchimento do marcador. Cor e marcador separam CNN ativo
# (círculo azul), CNN misto (quadrado vermelho) e baseline espectral (diamante verde).
CALIBRATION_ARMS = (
    ("cnn_active_figshare", "Figshare (ativo)", "o", COLOR_ACTIVE, "-", True),
    ("cnn_mixed_figshare", "Figshare (misto)", "s", COLOR_MIXED, "--", False),
    ("rf_spectral_figshare", "Figshare (RF espectral)", "D", COLOR_BASELINE, ":", True),
    ("cnn_active_vitaldb", "VitalDB (ativo)", "o", COLOR_ACTIVE, "-", True),
    ("cnn_mixed_vitaldb", "VitalDB (misto)", "s", COLOR_MIXED, "--", False),
    ("rf_spectral_vitaldb", "VitalDB (RF espectral)", "D", COLOR_BASELINE, ":", True),
)
CALIBRATION_CROSSCHECKS = (
    ("cnn_active_figshare", "figshare_holdout_evaluation.json"),
    ("cnn_mixed_figshare", "mixed_fixed_figshare_holdout.json"),
    ("cnn_active_vitaldb", "vitaldb_external_validation.json"),
    ("cnn_mixed_vitaldb", "mixed_vitaldb_external.json"),
)

EWMA_FILE = "ewma_postprocess.json"
# Varredura exploratória do EWMA causal (pós-hoc, sem retreino). Chave no relatório,
# benchmark, braço, chave no relatório de calibração e snapshot de Pk bruto (o RF
# espectral não tem relatório de Pk próprio).
EWMA_ARMS = (
    ("figshare_holdout__ativo", "figshare_holdout", "ativo",
     "cnn_active_figshare", "pk_figshare_active.json"),
    ("figshare_holdout__misto", "figshare_holdout", "misto",
     "cnn_mixed_figshare", "pk_figshare_mixed.json"),
    ("figshare_holdout__rf_spectral", "figshare_holdout", "rf_spectral",
     "rf_spectral_figshare", None),
    ("vitaldb_external__ativo", "vitaldb_external", "ativo",
     "cnn_active_vitaldb", "pk_vitaldb_active.json"),
    ("vitaldb_external__misto", "vitaldb_external", "misto",
     "cnn_mixed_vitaldb", "pk_vitaldb_mixed.json"),
    ("vitaldb_external__rf_spectral", "vitaldb_external", "rf_spectral",
     "rf_spectral_vitaldb", None),
)
EWMA_SPANS = (1, 2, 3, 5, 10, 15)
EWMA_BOOTSTRAP_SPANS = (1, 5, 10)
EWMA_BOOTSTRAP_ARMS = ("ativo", "misto")
EWMA_REFERENCE_SPAN = 10
EWMA_BENCHMARKS = (("figshare_holdout", "Figshare"), ("vitaldb_external", "VitalDB"))
# Referência publicada no mesmo corpus com suavização EWMA: TCN-BiLSTM com atenção
# (Scientific Reports, 2026). O 6,03 +/- 0,38 vem do protocolo por sujeito
# (GroupKFold), onde o alpha e escolhido por fold e recai com mais frequencia em
# 0,05 ou 0,10; o alpha converte para span 2/alpha - 1 e para lag medio
# (1-alpha)/alpha janelas, a mesma definicao usada aqui. Isso situa a suavizacao
# deles entre 45 e 95 s de idade media -- bem a direita de toda a varredura desta
# cadeia. O alpha = 0,35 aparece so nas curvas de sensibilidade dos splits
# aleatorios, outro regime de avaliacao, e por isso nao ancora a comparacao.
SUKRITI_MAE = 6.03
SUKRITI_MAE_SD = 0.38
SUKRITI_ALPHA_MIN = 0.05
SUKRITI_ALPHA_MAX = 0.10
SUKRITI_LAG_MIN_SECONDS = 5.0 * (1.0 - SUKRITI_ALPHA_MAX) / SUKRITI_ALPHA_MAX
SUKRITI_LAG_MAX_SECONDS = 5.0 * (1.0 - SUKRITI_ALPHA_MIN) / SUKRITI_ALPHA_MIN
# Série da varredura: braço, rótulo, marcador, cor, preenchido, estilo de linha.
EWMA_SWEEP_STYLE = (
    ("ativo", "CNN ativo", "o", COLOR_ACTIVE, True, "-"),
    ("misto", "CNN misto", "s", COLOR_MIXED, False, "--"),
    ("rf_spectral", "RF espectral", "D", COLOR_BASELINE, True, ":"),
)
# Chave no relatório de calibração -> chave no relatório de EWMA.
EWMA_FOR_CALIBRATION = {
    "cnn_active_figshare": "figshare_holdout__ativo",
    "cnn_mixed_figshare": "figshare_holdout__misto",
    "rf_spectral_figshare": "figshare_holdout__rf_spectral",
    "cnn_active_vitaldb": "vitaldb_external__ativo",
    "cnn_mixed_vitaldb": "vitaldb_external__misto",
    "rf_spectral_vitaldb": "vitaldb_external__rf_spectral",
}


def report_value(report: dict[str, Any], *keys: str) -> Any:
    value: Any = report
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"missing report field: {'.'.join(keys)}")
        value = value[key]
    return value


def ewma_block(ewma: dict[str, Any], benchmark: str, arm: str, span: int) -> dict[str, Any]:
    """Bloco auditado da varredura EWMA para benchmark, braço e span."""
    block = report_value(ewma, "arms", f"{benchmark}__{arm}", "by_span", str(span))
    ensure(isinstance(block, dict), f"missing EWMA block {benchmark}__{arm} span {span}")
    return block


def ensure(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_reports() -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for name in REPORT_FILES:
        path = REPORTS / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        ensure(isinstance(payload, dict), f"{name} must contain a JSON object")
        loaded[name] = payload
    return loaded


def load_pk_reports() -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for name in PK_FILES:
        path = REPORTS / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        ensure(isinstance(payload, dict), f"{name} must contain a JSON object")
        loaded[name] = payload
    return loaded


def audit_pk_reports(
    reports: dict[str, dict[str, Any]], pk_reports: dict[str, dict[str, Any]]
) -> None:
    """Check Pk snapshots against the audited historical aggregates."""
    pairs = (
        ("figshare_holdout_evaluation.json", "pk_figshare_active.json"),
        ("mixed_fixed_figshare_holdout.json", "pk_figshare_mixed.json"),
        ("vitaldb_external_validation.json", "pk_vitaldb_active.json"),
        ("mixed_vitaldb_external.json", "pk_vitaldb_mixed.json"),
    )
    for hist_name, pk_name in pairs:
        hist = reports[hist_name]
        pk_report = pk_reports[pk_name]
        ensure(pk_report.get("scope") == "research_only", f"unsafe scope in {pk_name}")
        ensure(pk_report.get("retrained") is False, f"retrain flag in {pk_name}")
        hist_metrics = metrics(hist)
        overall = pk_report.get("metrics", {})
        hist_n = float(hist_metrics.get("n", 0))
        ensure(float(pk_report.get("n_windows", 0)) == hist_n, f"n mismatch in {pk_name}")
        ensure(float(overall.get("n", 0)) == hist_n, f"overall n mismatch in {pk_name}")
        for key in ("mae", "rmse", "bias", "pearson_r"):
            a = float(hist_metrics[key])
            b = float(overall[key])
            ensure(abs(a - b) < 1e-4, f"{key} drift in {pk_name}: {a} vs {b}")
        pk_value = float(pk_report["pk"])
        ensure(0.0 <= pk_value <= 1.0, f"Pk outside [0, 1] in {pk_name}")
        interval = pk_report.get("pk_bootstrap", {})
        ensure(bool(interval), f"missing Pk bootstrap in {pk_name}")
        lower = float(interval["lower_95"])
        upper = float(interval["upper_95"])
        ensure(lower <= pk_value <= upper, f"Pk outside its interval in {pk_name}")
        ensure(
            int(pk_report.get("bootstrap_samples", 0)) == 1000,
            f"unexpected Pk bootstrap count in {pk_name}",
        )
        ensure(int(pk_report.get("bootstrap_seed", -1)) == 42, f"seed drift in {pk_name}")


def audit_calibration(calibration: dict[str, Any], reports: dict[str, dict[str, Any]]) -> None:
    """Check the calibration snapshot against the audited historical aggregates."""
    ensure(calibration.get("scope") == "research_only", "unsafe calibration scope")
    ensure(calibration.get("retrained") is False, "calibration unexpectedly retrained")
    ensure(
        int(calibration.get("bootstrap_samples", 0)) == 1000,
        "unexpected calibration bootstrap count",
    )
    ensure(int(calibration.get("bootstrap_seed", -1)) == 42, "calibration seed drift")
    arms = calibration.get("arms")
    ensure(isinstance(arms, dict), "calibration arms missing")
    ensure(
        set(arms) == {key for key, *_ in CALIBRATION_ARMS},
        "calibration arms changed",
    )
    for key, *_ in CALIBRATION_ARMS:
        arm = arms[key]
        line = arm["calibration_line"]
        ensure(
            line.get("x") == "referência BIS" and line.get("y") == "predição",
            f"calibration axes changed in {key}",
        )
        ensure(int(line.get("bootstrap_samples", 0)) == 1000,
               f"unexpected slope bootstrap count in {key}")
        ensure(int(line.get("bootstrap_seed", -1)) == 42, f"slope seed drift in {key}")
        slope = float(line["slope"])
        ensure(
            float(line["slope_ci95_lower"]) <= slope <= float(line["slope_ci95_upper"]),
            f"slope outside its interval in {key}",
        )
        intercept = float(line["intercept"])
        ensure(
            float(line["intercept_ci95_lower"]) <= intercept
            <= float(line["intercept_ci95_upper"]),
            f"intercept outside its interval in {key}",
        )
        icc = float(arm["icc_2_1_absolute_agreement"])
        ensure(-1.0 <= icc <= 1.0, f"ICC outside [-1, 1] in {key}")
        fraction = float(arm["fraction_abs_error_le_10"])
        ensure(0.0 <= fraction <= 1.0, f"error fraction outside [0, 1] in {key}")
        ensure(
            abs(float(arm["bias"]) - float(arm["bland_altman"]["bias"])) < 1e-9,
            f"bias drift in {key}",
        )
        ensure(int(arm["n"]) > 0 and int(arm["n_cases"]) > 0, f"missing sample size in {key}")
    for key, name in CALIBRATION_CROSSCHECKS:
        arm = arms[key]
        historical = metrics(reports[name])
        ensure(int(arm["n"]) == int(historical["n"]), f"calibration n drift in {key}")
        ensure(
            abs(float(arm["mae"]) - float(historical["mae"])) < 1e-4,
            f"calibration mae drift in {key}",
        )


def load_calibration(
    reports: dict[str, dict[str, Any]], attempts: int = 10, delay_seconds: float = 3.0
) -> dict[str, Any]:
    """Load the calibration snapshot, tolerating an in-flight rewrite."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            path = REPORTS / CALIBRATION_FILE
            payload = json.loads(path.read_text(encoding="utf-8"))
            ensure(isinstance(payload, dict), f"{CALIBRATION_FILE} must contain a JSON object")
            audit_calibration(payload, reports)
            return payload
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            last_error = error
            if attempt + 1 < attempts:
                print(f"retrying {CALIBRATION_FILE} in {delay_seconds:g}s ({error})")
                time.sleep(delay_seconds)
    raise ValueError(f"invalid {CALIBRATION_FILE} after {attempts} attempts: {last_error}")


def audit_ewma(
    ewma: dict[str, Any],
    calibration: dict[str, Any],
    pk_reports: dict[str, dict[str, Any]],
) -> None:
    """Check the exploratory EWMA snapshot against the audited historical aggregates."""
    ensure(ewma.get("scope") == "research_only", "unsafe EWMA scope")
    ensure(ewma.get("retrained") is False, "EWMA unexpectedly retrained")
    ensure(
        int(ewma.get("bootstrap_samples", 0)) == 1000,
        "unexpected EWMA bootstrap count",
    )
    ensure(int(ewma.get("bootstrap_seed", -1)) == 42, "EWMA seed drift")
    ensure(tuple(ewma.get("spans", ())) == EWMA_SPANS, "EWMA spans changed")
    ensure(
        tuple(ewma.get("bootstrap_spans", ())) == EWMA_BOOTSTRAP_SPANS,
        "EWMA bootstrap spans changed",
    )
    arms = ewma.get("arms")
    ensure(isinstance(arms, dict), "EWMA arms missing")
    ensure(set(arms) == {key for key, *_ in EWMA_ARMS}, "EWMA arms changed")
    calibration_arms = calibration["arms"]
    for key, benchmark, arm, calibration_key, pk_name in EWMA_ARMS:
        block = arms[key]
        ensure(
            block.get("benchmark") == benchmark and block.get("arm") == arm,
            f"EWMA identity drift in {key}",
        )
        by_span = block.get("by_span")
        ensure(isinstance(by_span, dict), f"EWMA spans missing in {key}")
        ensure(
            set(by_span) == {str(span) for span in EWMA_SPANS},
            f"EWMA span grid changed in {key}",
        )
        reference = calibration_arms[calibration_key]
        ensure(int(block["n_windows"]) == int(reference["n"]), f"EWMA n drift in {key}")
        ensure(
            int(block["n_cases"]) == int(reference["n_cases"]),
            f"EWMA case count drift in {key}",
        )
        raw_metrics = by_span["1"]["metrics"]
        for metric in ("mae", "rmse", "bias", "pearson_r"):
            ensure(
                abs(float(raw_metrics[metric]) - float(reference[metric])) < 1e-4,
                f"EWMA span 1 {metric} differs from raw in {key}",
            )
        if pk_name is not None:
            ensure(
                abs(float(by_span["1"]["pk"]) - float(pk_reports[pk_name]["pk"])) < 1e-4,
                f"EWMA span 1 Pk differs from raw in {key}",
            )
        expected_bootstrap = (
            {str(span) for span in EWMA_BOOTSTRAP_SPANS}
            if arm in EWMA_BOOTSTRAP_ARMS
            else set()
        )
        observed_bootstrap = {
            span for span, payload in by_span.items() if "case_bootstrap" in payload
        }
        ensure(
            observed_bootstrap == expected_bootstrap,
            f"EWMA bootstrap spans changed in {key}",
        )
        for span in EWMA_SPANS:
            payload = by_span[str(span)]
            pk_value = float(payload["pk"])
            ensure(0.0 <= pk_value <= 1.0, f"EWMA Pk outside [0, 1] in {key} span {span}")
            calibration_payload = payload["calibration"]
            slope = float(calibration_payload["slope"])
            ensure(math.isfinite(slope), f"EWMA slope not finite in {key} span {span}")
            icc = float(calibration_payload["icc_2_1_absolute_agreement"])
            ensure(-1.0 <= icc <= 1.0, f"EWMA ICC outside [-1, 1] in {key} span {span}")
            for metric in (
                "mae",
                "rmse",
                "bias",
                "pearson_r",
                "stage_accuracy",
                "stage_macro_f1",
            ):
                ensure(
                    math.isfinite(float(payload["metrics"][metric])),
                    f"EWMA {metric} not finite in {key} span {span}",
                )
        for span in expected_bootstrap:
            for metric, interval in by_span[span]["case_bootstrap"].items():
                ensure(
                    float(interval["lower_95"]) <= float(interval["mean"])
                    <= float(interval["upper_95"]),
                    f"EWMA bootstrap interval disordered in {key} span {span}: {metric}",
                )


def load_ewma(
    calibration: dict[str, Any],
    pk_reports: dict[str, dict[str, Any]],
    attempts: int = 10,
    delay_seconds: float = 3.0,
) -> dict[str, Any]:
    """Load the exploratory EWMA snapshot, tolerating an in-flight rewrite."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            path = REPORTS / EWMA_FILE
            payload = json.loads(path.read_text(encoding="utf-8"))
            ensure(isinstance(payload, dict), f"{EWMA_FILE} must contain a JSON object")
            audit_ewma(payload, calibration, pk_reports)
            return payload
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            last_error = error
            if attempt + 1 < attempts:
                print(f"retrying {EWMA_FILE} in {delay_seconds:g}s ({error})")
                time.sleep(delay_seconds)
    raise ValueError(f"invalid {EWMA_FILE} after {attempts} attempts: {last_error}")


def audit_reports(reports: dict[str, dict[str, Any]]) -> None:
    """Reject inconsistent snapshots before any chart is rendered."""

    evaluation_names = (
        "corpus_manifest.json",
        "figshare_holdout_evaluation.json",
        "mixed_fixed_figshare_holdout.json",
        "mixed_vitaldb_external.json",
        "offset_sensitivity.json",
        "vitaldb_external_validation.json",
    )
    for name in evaluation_names:
        ensure(reports[name].get("scope") == "research_only", f"unsafe scope in {name}")

    for name in ("lsl_synthetic_intake_session.json", "lsl_synthetic_session.json"):
        scope = report_value(reports[name], "scope")
        ensure(scope.get("intended_use") == "research_only", f"unsafe LSL scope in {name}")
        ensure(scope.get("clinical_decision_support") is False, f"clinical flag set in {name}")
        ensure(scope.get("controls_anesthetic_delivery") is False, f"control flag set in {name}")

    figshare = reports["figshare_holdout_evaluation.json"]
    mixed_figshare = reports["mixed_fixed_figshare_holdout.json"]
    offset = reports["offset_sensitivity.json"]
    vitaldb = reports["vitaldb_external_validation.json"]
    mixed_vitaldb = reports["mixed_vitaldb_external.json"]
    corpus = reports["corpus_manifest.json"]

    figshare_cases = report_value(figshare, "test_cases")
    ensure(figshare_cases == report_value(mixed_figshare, "case_ids"), "Figshare holdouts differ")
    ensure(figshare_cases == report_value(offset, "test_cases"), "offset split differs")
    ensure(
        report_value(figshare, "n_test_windows") == report_value(mixed_figshare, "n_windows"),
        "Figshare window counts differ",
    )
    ensure(
        report_value(vitaldb, "case_ids") == report_value(mixed_vitaldb, "case_ids"),
        "VitalDB holdouts differ",
    )
    ensure(
        report_value(vitaldb, "n_windows") == report_value(mixed_vitaldb, "n_windows"),
        "VitalDB window counts differ",
    )

    active_per_case = {row["case_id"]: row for row in report_value(vitaldb, "per_case")}
    mixed_per_case = {row["case_id"]: row for row in report_value(mixed_vitaldb, "per_case")}
    ensure(active_per_case.keys() == mixed_per_case.keys(), "VitalDB per-case IDs differ")
    for case_id in active_per_case:
        ensure(
            active_per_case[case_id]["n_windows"] == mixed_per_case[case_id]["n_windows"],
            f"VitalDB per-case grain differs for {case_id}",
        )

    frozen_ids = [case["case_id"] for case in report_value(corpus, "frozen_external_cases")]
    ensure(set(frozen_ids) == set(report_value(vitaldb, "case_ids")), "frozen holdout IDs differ")

    preprocessing = report_value(corpus, "preprocess_config")
    keys = (
        "sampling_rate",
        "window_seconds",
        "lowcut_hz",
        "highcut_hz",
        "notch_hz",
        "causal",
        "label_offset_seconds",
    )
    for name in evaluation_names[1:]:
        candidate = report_value(reports[name], "preprocess_config")
        ensure(
            all(candidate[key] == preprocessing[key] for key in keys),
            f"preprocessing mismatch in {name}",
        )

    bootstrap_names = (
        "figshare_holdout_evaluation.json",
        "mixed_fixed_figshare_holdout.json",
        "vitaldb_external_validation.json",
        "mixed_vitaldb_external.json",
    )
    settings = {
        (
            report_value(reports[name], "bootstrap_samples"),
            report_value(reports[name], "bootstrap_seed"),
        )
        for name in bootstrap_names
    }
    ensure(len(settings) == 1, "bootstrap settings differ between reports")
    ensure(offset.get("retained_model_and_weights") is True, "offset model was not retained")
    ensure(offset.get("retained_split_by_case") is True, "offset split was not retained")
    ensure(offset.get("retrained") is False, "offset analysis unexpectedly retrained the model")

    for name, count_key, metrics_key in (
        ("mixed_fixed_figshare_holdout.json", "n_windows", "metrics"),
        ("vitaldb_external_validation.json", "n_windows", "metrics"),
        ("mixed_vitaldb_external.json", "n_windows", "metrics"),
    ):
        expected = float(report_value(reports[name], count_key))
        observed = float(report_value(reports[name], metrics_key, "n"))
        ensure(expected == observed, f"metric n differs from n_windows in {name}")


# Physical width matches the SBC text block exactly (A4 21 cm - 3 cm - 3 cm = 15 cm),
# so TeX inserts the figures at scale 1 and the point sizes below survive unscaled.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)
WIDTH = 15 / 2.54
COLORS = (COLOR_ACTIVE, COLOR_MIXED)
MARKERS = ("o", "s")
LABELS = ("Ativo", "Misto fixo")
HOLDOUTS = (
    "figshare_holdout_evaluation.json",
    "mixed_fixed_figshare_holdout.json",
    "vitaldb_external_validation.json",
    "mixed_vitaldb_external.json",
)


def save_figure(fig, name, sources):
    source_text = "; ".join(sources)
    fig.savefig(
        OUTPUT / f"{name}.png", dpi=300, metadata={"Sources": source_text, "Scope": "research_only"}
    )
    # O dpi tambem vale para o PDF: sem ele o Matplotlib rasteriza o
    # espectrograma a 100 dpi (o default de figure.dpi) e a unica parte raster da
    # figura sai borrada ao lado do texto e das linhas, que sao vetoriais. Nao
    # encolhe nem engorda as outras oito, que nao tem conteudo rasterizado.
    fig.savefig(
        OUTPUT / f"{name}.pdf",
        dpi=300,
        metadata={
            "Subject": source_text,
            "CreationDate": None,
            "ModDate": None,
            "Creator": "BrainSniffer / Matplotlib",
        },
    )
    plt.close(fig)


def metrics(report):
    return report.get("recomputed_test_metrics", report.get("metrics"))


def point(ax, x, y, model, **kwargs):
    return ax.plot(
        x,
        y,
        marker=MARKERS[model],
        color=COLORS[model],
        markerfacecolor=COLORS[model] if model == 0 else "white",
        markersize=5,
        linestyle="none",
        **kwargs,
    )


def ewma_marker(model):
    """Marcador do EWMA exploratório: mesma forma do braço, metade esquerda preenchida."""
    return {
        "marker": MARKERS[model],
        "color": COLORS[model],
        "markerfacecolor": COLORS[model] if model == 0 else "white",
        "markerfacecoloralt": "white" if model == 0 else COLORS[model],
        "fillstyle": "left",
        "markersize": 5.5,
        "linestyle": "none",
    }


def ewma_point(ax, x, y, model, **kwargs):
    return ax.plot(x, y, **ewma_marker(model), **kwargs)


def figure_comparison(reports, ewma):
    fig = plt.figure(figsize=(WIDTH, 3.65), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.05, 1.35))
    series = (
        ("ativo", False, COLOR_ACTIVE, COLOR_ACTIVE, "", "CNN ativa (bruto)"),
        ("ativo", True, "#7FB7DC", COLOR_ACTIVE, "///", "CNN ativa (EWMA 10)"),
        ("misto", False, COLOR_MIXED, COLOR_MIXED, "", "CNN mista (bruto)"),
        ("misto", True, "#F1A77B", COLOR_MIXED, "///", "CNN mista (EWMA 10)"),
    )
    offsets = (-0.27, -0.09, 0.09, 0.27)
    bar_height = 0.16
    panel_specs = (
        ("mae", "(a) MAE agregado (menor melhor)", (0.0, 11.4), "{:.2f}", [0, 3, 6, 9, 10]),
        (
            "pearson_r",
            "(b) Pearson r agregado (maior melhor)",
            (0.0, 1.06),
            "{:.3f}",
            [0.0, 0.25, 0.50, 0.75, 1.0],
        ),
    )

    for i, (metric, title, limits, fmt, ticks) in enumerate(panel_specs):
        ax = fig.add_subplot(grid[i, 0])
        for source, benchmark in enumerate(("figshare_holdout", "vitaldb_external")):
            for idx, (arm, smoothed, fill, edge, hatch, _) in enumerate(series):
                if smoothed:
                    block = ewma_block(ewma, benchmark, arm, EWMA_REFERENCE_SPAN)
                    val = float(block["metrics"][metric])
                else:
                    arm_idx = 0 if arm == "ativo" else 1
                    val = float(metrics(reports[HOLDOUTS[2 * source + arm_idx]])[metric])
                ensure(
                    limits[0] <= val <= limits[1],
                    f"aggregate {metric} outside axis: {benchmark} {arm}",
                )
                y = source + offsets[idx]
                ax.barh(
                    y,
                    val,
                    height=bar_height,
                    color=fill,
                    edgecolor=edge,
                    hatch=hatch,
                    linewidth=0.75,
                )
                ax.text(
                    val + (limits[1] - limits[0]) * 0.015,
                    y,
                    fmt.format(val).replace(".", ","),
                    va="center",
                    ha="left",
                    fontsize=6.8,
                    color=".15",
                )
        if metric == "mae":
            ax.axvline(10.0, color=".45", linewidth=0.8, linestyle="--")
            ax.text(9.85, 1.43, "régua 10", fontsize=6.5, color=".35", ha="right", va="bottom")
        ax.set(
            yticks=[0, 1],
            yticklabels=["Figshare", "VitalDB"],
            xlim=limits,
            xticks=ticks,
            ylim=(1.50, -0.45),
        )
        ax.set_title(title, fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", color=".9", linewidth=0.5)

    ax = fig.add_subplot(grid[:, 1])
    active = {r["case_id"]: r for r in reports[HOLDOUTS[2]]["per_case"]}
    mixed = {r["case_id"]: r for r in reports[HOLDOUTS[3]]["per_case"]}
    ids = sorted(active, key=lambda k: mixed[k]["mae"] - active[k]["mae"])
    improved = 0
    for y, key in enumerate(ids):
        a_val = float(active[key]["mae"])
        m_val = float(mixed[key]["mae"])
        better = m_val < a_val
        if better:
            improved += 1
        ax.plot(
            [a_val, m_val],
            [y, y],
            color="#009E73" if better else ".55",
            linewidth=1.3 if better else 0.9,
            linestyle="-" if better else "--",
            zorder=2,
        )
        ax.plot(
            a_val,
            y,
            marker="o",
            color=COLOR_ACTIVE,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=5.4,
            linestyle="none",
            zorder=3,
        )
        ax.plot(
            m_val,
            y,
            marker="s",
            color=COLOR_MIXED,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=5.0,
            linestyle="none",
            zorder=4,
        )
    ax.text(
        0.96,
        0.04,
        f"Mista melhora {improved}/{len(ids)} casos",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color="#00664B",
        bbox={"facecolor": "#EAF7F2", "edgecolor": "#009E73", "linewidth": 0.6, "pad": 2.4},
    )
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                color=COLOR_ACTIVE,
                markeredgecolor="white",
                markersize=5.5,
                linestyle="none",
                label="CNN ativa",
            ),
            Line2D(
                [],
                [],
                marker="s",
                color=COLOR_MIXED,
                markeredgecolor="white",
                markersize=5.2,
                linestyle="none",
                label="CNN mista",
            ),
        ],
        loc="upper right",
        frameon=False,
        fontsize=7.2,
        handletextpad=0.3,
    )
    ax.set(
        yticks=range(len(ids)),
        yticklabels=[f"caso {k.split('case')[-1]}" for k in ids],
        ylim=(len(ids) - 0.4, -0.75),
        xlim=(0, 24),
        xticks=[0, 6, 12, 18, 24],
        xlabel="MAE bruto (pontos BIS)",
    )
    ax.set_title(f"(c) VitalDB: {len(ids)} casos pareados", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=".9", linewidth=0.5)
    legend_handles = [
        Patch(facecolor=fill, edgecolor=edge, hatch=hatch, linewidth=0.8, label=label)
        for _, _, fill, edge, hatch, label in series
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=7.5,
        columnspacing=1.2,
        handlelength=1.8,
    )
    save_figure(fig, "comparison", [f"reports/{n}" for n in (*HOLDOUTS, EWMA_FILE)])


def figure_bootstrap_offset(reports, ewma):
    """Incerteza por caso (bootstrap agrupado) e sensibilidade ao offset do rótulo.

    Funde as antigas figuras separadas: os dois painéis de IC 95% por caso ocupam
    uma linha cada e a varredura de offset divide a terceira linha. Os mesmos
    relatórios auditados entram, sem recálculo de métrica.

    A varredura de offset tem um único checkpoint (``offset_sensitivity.json``
    guarda só o ativo), então os dois painéis usam a cor e a forma do ativo; os
    títulos (c) e (d) é que separam MAE de Pearson.
    """
    fig = plt.figure(figsize=(WIDTH, 4.2), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.15, 1.15, 0.9))
    labels = ["Figshare · ativo", "Figshare · misto", "VitalDB · ativo", "VitalDB · misto"]
    smoothed_arms = (
        ("figshare_holdout", "ativo"),
        ("figshare_holdout", "misto"),
        ("vitaldb_external", "ativo"),
        ("vitaldb_external", "misto"),
    )
    for row, (metric, title, limits) in enumerate(
        (
            ("pearson_r", "(a) Pearson r por caso", (-1, 1)),
            ("mae", "(b) MAE por caso (pontos BIS)", (0, 16)),
        )
    ):
        ax = fig.add_subplot(grid[row, :])
        for y, name in enumerate(HOLDOUTS):
            report = reports[name]
            ci = report["case_bootstrap"][metric]
            lo, hi = ci["lower_95"], ci["upper_95"]
            observed = metrics(report)[metric]
            ensure(limits[0] <= lo <= hi <= limits[1], f"interval outside axis: {name}")
            raw_y = y - 0.17
            arm_color = COLORS[y % 2]
            ax.hlines(
                raw_y, lo, hi, color=arm_color, linestyles="solid" if y % 2 == 0 else "dashed"
            )
            ax.plot([lo, hi], [raw_y, raw_y], "|", color=arm_color, markersize=6)
            point(ax, observed, raw_y, y % 2)
            benchmark, arm = smoothed_arms[y]
            smoothed = ewma_block(ewma, benchmark, arm, EWMA_REFERENCE_SPAN)
            smoothed_ci = smoothed["case_bootstrap"][metric]
            smoothed_value = float(smoothed["metrics"][metric])
            smoothed_lo, smoothed_hi = smoothed_ci["lower_95"], smoothed_ci["upper_95"]
            ensure(
                limits[0] <= smoothed_lo <= smoothed_hi <= limits[1],
                f"EWMA interval outside axis: {name}",
            )
            ewma_y = y + 0.17
            ax.hlines(
                ewma_y, smoothed_lo, smoothed_hi, color=arm_color, linestyles=(0, (1.0, 1.4))
            )
            ax.plot(
                [smoothed_lo, smoothed_hi], [ewma_y, ewma_y], "|",
                color=arm_color, markersize=5,
            )
            ewma_point(ax, smoothed_value, ewma_y, y % 2)
        ax.set(
            yticks=range(4),
            yticklabels=labels,
            ylim=(3.68, -0.68),
            xlim=limits,
            title=title,
        )
        ax.grid(axis="x", color=".9", linewidth=0.5)
        if metric == "pearson_r":
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.axvline(0, color=".5", linewidth=0.7)
        else:
            ax.set_xticks([0, 4, 8, 12, 16])
        if row == 0:
            ax.legend(
                handles=[
                    Line2D(
                        [], [], color=".25", linewidth=1.2, linestyle="-", marker="|",
                        markersize=6, label="bruto (IC 95% por caso)",
                    ),
                    Line2D(
                        [], [], color=".25", linewidth=1.2, linestyle=(0, (1.0, 1.4)), marker="|",
                        markersize=5, label="EWMA span 10 (IC 95% por caso)",
                    ),
                ],
                loc="upper left",
                frameon=False,
                fontsize=8,
            )

    rows = reports["offset_sensitivity.json"]["results"]
    offsets = [r["offset_seconds"] for r in rows]
    for column, (metric, title, limits) in enumerate(
        (
            ("mae", "(c) MAE vs offset do rótulo", (6.7, 7.3)),
            ("pearson_r", "(d) Pearson r vs offset do rótulo", (0.76, 0.805)),
        )
    ):
        ax = fig.add_subplot(grid[2, column])
        ax.plot(
            offsets,
            [r["metrics"][metric] for r in rows],
            marker=MARKERS[0],
            color=COLOR_ACTIVE,
            linestyle="-",
            markerfacecolor=COLOR_ACTIVE,
            markersize=4,
        )
        ax.axvline(0, color=".5", linewidth=0.7, linestyle=":")
        ax.set(
            xlim=(-22, 22),
            ylim=limits,
            xticks=[-20, -10, 0, 10, 20],
            xlabel="Offset do rótulo BIS (s)",
            title=title,
        )
        ax.grid(axis="y", color=".9", linewidth=0.5)

    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=COLOR_ACTIVE, markerfacecolor=COLOR_ACTIVE,
                   markersize=5, linestyle="none", label=LABELS[0]),
            Line2D([], [], marker="s", color=COLOR_MIXED, markerfacecolor="white",
                   markersize=5, linestyle="none", label=LABELS[1]),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    save_figure(
        fig,
        "bootstrap_offset",
        ["reports/offset_sensitivity.json"] + [f"reports/{n}" for n in (*HOLDOUTS, EWMA_FILE)],
    )


def figure_pipeline(reports):
    corpus = reports["corpus_manifest.json"]
    models = [json.loads((ROOT / "models" / n).read_text()) for n in MODEL_FILES]
    active, fixed = models
    for model, report in zip(models, (reports[HOLDOUTS[0]], reports[HOLDOUTS[1]]), strict=True):
        ensure(model["checkpoint_sha256"] == report["checkpoint_sha256"], "checkpoint mismatch")
    split_keys = ("train_cases", "validation_cases", "test_cases")
    active_split = [len(active["split"][k]) for k in split_keys]
    fixed_split = [len(fixed["split"][k]) for k in split_keys]
    eligible_cases = int(corpus["summary"]["eligible_training_cases"])
    eligible_windows = int(corpus["summary"]["eligible_training_windows"])
    src_summary = corpus["summary"]["source_summary"]
    figshare_elig = int(src_summary["figshare"]["eligible_cases"])
    vitaldb_elig = int(src_summary["vitaldb"]["eligible_cases"])
    ensure(figshare_elig + vitaldb_elig == eligible_cases, "eligible pool sum mismatch")
    ensure(active["dataset_summary"]["n_cases"] == figshare_elig, "active case count changed")
    n_figshare_holdout = len(reports[HOLDOUTS[0]]["test_cases"])
    n_vitaldb_holdout = len(reports[HOLDOUTS[2]]["case_ids"])
    fixed_groups = set().union(*(set(v) for v in fixed["split"].values()))
    n_fixed_groups = int(fixed["dataset_summary"]["n_groups"])
    ensure(len(fixed_groups) == n_fixed_groups, "fixed splits overlap")
    ensure(sum(fixed_split) == n_fixed_groups, "fixed split sum mismatch")
    fixed_figshare = sum(g.startswith("figshare:") for g in fixed_groups)
    fixed_vitaldb = sum(g.startswith("vitaldb:") for g in fixed_groups)
    ensure(
        fixed_figshare + n_figshare_holdout == figshare_elig,
        "fixed Figshare + holdout mismatch",
    )
    ensure(fixed_vitaldb == vitaldb_elig, "fixed VitalDB count mismatch")
    fixed_train_fig = sum(g.startswith("figshare:") for g in fixed["split"]["train_cases"])
    fixed_train_vit = sum(g.startswith("vitaldb:") for g in fixed["split"]["train_cases"])
    ensure(
        not fixed_groups.intersection(
            f"figshare:case:{k}" for k in reports[HOLDOUTS[0]]["test_cases"]
        ),
        "historical Figshare holdout entered fixed development",
    )
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    # Cada checkpoint mantém a cor do seu braço nas figuras de resultado (azul
    # para o ativo, vermelho para o misto); os blocos compartilhados ficam neutros.
    # As duas matizes tem luminância quase igual (231,7 contra 231,0), então o
    # preenchimento sozinho não sobrevive à impressão em preto e branco: por isso
    # cada caixa de braço carrega o mesmo marcador que o identifica nas demais
    # figuras (círculo cheio = ativo, quadrado aberto = misto).
    neutral = {"facecolor": "#F2F2F2", "edgecolor": "#666666"}
    active_tint = {"facecolor": "#DCEAF4", "edgecolor": COLOR_ACTIVE}
    mixed_tint = {"facecolor": "#FBE3D4", "edgecolor": COLOR_MIXED}

    def box(x, y, text, width=0.43, height=0.17, tint=None, marker=None):
        ax.add_patch(
            Rectangle(
                (x - width / 2, y - height / 2),
                width,
                height,
                linewidth=1.0,
                **(tint or neutral),
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=9, linespacing=1.3)
        if marker is not None:
            style, color = marker
            ax.plot(
                [x - width / 2 + 0.008],
                [y],
                marker=style,
                markersize=5,
                markeredgewidth=0.9,
                markeredgecolor=color,
                markerfacecolor=color if style == "o" else "white",
                linestyle="none",
            )

    def arrow(start, end):
        ax.annotate(
            "", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": ".25", "lw": 0.8}
        )

    windows_pt = f"{eligible_windows:,}".replace(",", ".")
    box(
        0.5,
        0.90,
        f"Arquivos retrospectivos: {eligible_cases} casos / {windows_pt} janelas\n"
        f"{figshare_elig} Figshare + {vitaldb_elig} VitalDB elegíveis",
        width=0.65,
        height=0.15,
    )
    box(
        0.25, 0.65,
        f"Ativo: {figshare_elig} casos Figshare\n"
        f"Treino / validação / teste: {' / '.join(map(str, active_split))}",
        tint=active_tint, marker=("o", COLOR_ACTIVE),
    )
    box(
        0.75, 0.65,
        f"Misto: {n_fixed_groups} grupos ({fixed_figshare} + {fixed_vitaldb})\n"
        f"Treino / validação / teste: {' / '.join(map(str, fixed_split))}",
        tint=mixed_tint, marker=("s", COLOR_MIXED),
    )
    arrow((0.36, 0.825), (0.25, 0.735))
    arrow((0.64, 0.825), (0.75, 0.735))
    box(
        0.25, 0.39, f"CNN ativa\nAjuste: {active_split[0]} Figshare", height=0.15,
        tint=active_tint, marker=("o", COLOR_ACTIVE),
    )
    box(
        0.75,
        0.39,
        f"CNN mista fixa\nAjuste: {fixed_train_fig} Figshare + {fixed_train_vit} VitalDB",
        height=0.15,
        tint=mixed_tint,
        marker=("s", COLOR_MIXED),
    )
    arrow((0.25, 0.565), (0.25, 0.465))
    arrow((0.75, 0.565), (0.75, 0.465))
    box(
        0.5,
        0.12,
        "Avaliação dos dois checkpoints e do RF espectral (sem ajuste)\n"
        f"{n_figshare_holdout} casos Figshare + {n_vitaldb_holdout} "
        "casos VitalDB (coorte travada limpa)",
        width=0.86,
        height=0.17,
    )
    arrow((0.25, 0.315), (0.35, 0.205))
    arrow((0.75, 0.315), (0.65, 0.205))
    save_figure(
        fig, "pipeline", ["reports/corpus_manifest.json"] + [f"models/{n}" for n in MODEL_FILES]
    )


TRAJECTORY = ROOT / "tmp/pdfs/trajectory-audit"


def infer_trajectory():
    """No case/segment search: case19 fixed before observing predictions."""
    from dataclasses import asdict

    import numpy as np
    import torch

    from brainsniffer.config import DEFAULT_MIN_SIGNAL_QUALITY
    from brainsniffer.data.mat_reader import load_case
    from brainsniffer.data.preprocess import make_windows
    from brainsniffer.pipeline.training import load_checkpoint, predict_model, sha256_file

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    source = ROOT / "data/raw/case19.mat"
    checkpoint = ROOT / "models/brainsniffer_cnn.pt"
    model, config, payload = load_checkpoint(checkpoint, device="cpu")
    ensure("case19" in payload["split"]["test_cases"], "case19 is not holdout")
    expected = next(r for r in payload["input_files"] if Path(r["path"]).name == source.name)
    ensure(sha256_file(source) == expected["sha256"], "case19 input hash mismatch")
    case = load_case(source)
    ensure(config.label_offset_seconds == 0, "illustration requires unchanged zero offset")
    windows = make_windows(case, config, min_quality=DEFAULT_MIN_SIGNAL_QUALITY)
    ensure(len(windows.bis) > 0, "no accepted windows")
    prediction = predict_model(model, windows.signals, device="cpu", batch_size=64)
    # Full reference grid, including invalid labels and windows rejected by quality.
    # NaNs remain NaNs: never connect across omitted windows by compressing time.
    times = np.arange(case.bis.size) * case.label_interval_seconds
    reference = case.bis.astype(float).copy()
    reference[~np.isfinite(reference) | (reference < 0) | (reference > 100)] = np.nan
    raw = np.full(times.shape, np.nan)
    indices = np.rint((windows.start_seconds + config.label_offset_seconds)
                      / case.label_interval_seconds).astype(int)
    raw[indices] = prediction
    ensure(np.allclose(reference[indices], windows.bis), "target alignment mismatch")
    error = prediction.astype(float) - windows.bis
    TRAJECTORY.mkdir(parents=True, exist_ok=True)
    np.savez(TRAJECTORY / "case19.npz", reference_seconds=times, reference_bis=reference,
             cnn_raw_bis=raw, accepted_start_seconds=windows.start_seconds,
             available_after_seconds=windows.start_seconds + config.window_seconds,
             quality=windows.quality)
    np.savetxt(TRAJECTORY / "case19.csv", np.column_stack((times, reference, raw)),
               delimiter=",", header="reference_seconds,reference_bis,cnn_raw_bis", comments="")
    audit = {
        "scope": "research_only", "case": "case19", "selection":
        "Fixed a priori for consistency with the coordinator's existing smoke demo; "
        "complete recording, no performance-based case or segment search.",
        "source_sha256": sha256_file(source), "checkpoint_sha256": sha256_file(checkpoint),
        "preprocess_config": asdict(config), "min_quality": DEFAULT_MIN_SIGNAL_QUALITY,
        "device": "cpu", "threads": 2, "batch_size": 64, "torch": str(torch.__version__),
        "numpy": np.__version__, "n_windows": len(prediction),
        "duration_seconds": case.duration_seconds, "reference_points": len(times),
        "missing_reference_points": int(np.isnan(reference).sum()),
        "missing_prediction_points": int(np.isnan(raw).sum()),
        "complete_eeg_windows": (case.eeg.size - config.window_samples)
        // config.window_samples + 1,
        "reference_without_complete_eeg_window": int(np.sum(
            times + config.window_seconds > case.duration_seconds)),
        "rejected_quality_windows": int(np.sum(np.isnan(raw[
            times + config.window_seconds <= case.duration_seconds]))),
        "raw_eeg_nonfinite": int((~np.isfinite(case.eeg)).sum()),
        "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()), "pearson_r": float(np.corrcoef(windows.bis, prediction)[0, 1]),
        "alignment": "Offline target=start+offset rounded to BIS grid; availability=start+5s "
        "plus processing, not measured replay latency. No shifting, no EWMA.",
        "source_code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in (
            ROOT / "src/brainsniffer/data/preprocess.py",
            ROOT / "src/brainsniffer/pipeline/training.py",
            ROOT / "src/brainsniffer/data/mat_reader.py")},
    }
    (TRAJECTORY / "case19.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


def figure_trajectory():
    import numpy as np

    with np.load(TRAJECTORY / "case19.npz", allow_pickle=False) as saved:
        time = saved["reference_seconds"] / 60
        reference, raw = saved["reference_bis"], saved["cnn_raw_bis"]
    audit = json.loads((TRAJECTORY / "case19.json").read_text())
    # EWMA causal do span de referência, derivada aqui das predições salvas
    # (mesma regra do relatório: alpha = 2/(span+1), um caso, sem olhar o futuro).
    alpha = 2.0 / (EWMA_REFERENCE_SPAN + 1.0)
    smoothed = np.full(raw.shape, np.nan)
    state: float | None = None
    for index in np.flatnonzero(np.isfinite(raw)):
        value = float(raw[index])
        state = value if state is None else alpha * value + (1.0 - alpha) * state
        smoothed[index] = state
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.1), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
    axes[0].plot(time, reference, color=COLOR_REFERENCE, linestyle="-",
                 label="BIS referência (linha contínua)", linewidth=1.1)
    axes[0].plot(time, raw, color=COLOR_CNN_RAW, linestyle="--", dashes=(4, 2),
                 label="CNN ativa bruta (linha tracejada)", linewidth=0.8)
    axes[0].plot(time, smoothed, color=COLOR_ACTIVE, linestyle=":", linewidth=1.9,
                 label="CNN ativa EWMA span 10 (linha pontilhada)")
    axes[0].set(ylabel="Índice (pontos BIS)", ylim=(0, 100),
                title="Figshare, caso 19 · gravação completa · comparação offline")
    axes[0].legend(frameon=False, loc="upper center")
    axes[1].plot(time, raw - reference, color=COLOR_MIXED, linestyle="-", linewidth=0.7)
    axes[1].axhline(0, color=".4", linewidth=0.7)
    axes[1].set(ylabel="Erro (pontos BIS)", xlabel="Tempo da referência desde o início (min)")
    for ax in axes:
        ax.set_xlim(0, max(audit["duration_seconds"] / 60, time[-1]))
        ax.grid(color=".9", linewidth=0.5)
    save_figure(fig, "bis_trajectory", ["data/raw/case19.mat", "models/brainsniffer_cnn.pt",
                                      "tmp/pdfs/trajectory-audit/case19.json"])


def figure_pk(pk_reports: dict[str, dict[str, Any]], ewma: dict[str, Any]) -> None:
    """Prediction probability Pk grouped by model (bruto vs EWMA span 10) across benchmarks."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), layout="constrained", sharey=True)
    panels = (
        ("figshare_holdout", "(a) Figshare (5 casos)", 0),
        ("vitaldb_external", "(b) VitalDB (15 casos)", 2),
    )
    arms = (
        ("ativo", "CNN ativa", COLOR_ACTIVE, "#7FB7DC"),
        ("misto", "CNN mista", COLOR_MIXED, "#F1A77B"),
        ("rf_spectral", "RF espectral", COLOR_BASELINE, "#8AD8C0"),
    )
    bar_width = 0.34
    for ax, (benchmark, title, pk_offset) in zip(axes, panels, strict=True):
        ax.axhline(0.5, color=".4", linewidth=0.9, linestyle="--", zorder=1)
        for idx, (arm, _, solid_color, light_color) in enumerate(arms):
            if idx < 2:
                report = pk_reports[PK_FILES[pk_offset + idx]]
                interval = report["pk_bootstrap"]
                raw_val = float(report["pk"])
                low, high = float(interval["lower_95"]), float(interval["upper_95"])
                ensure(0.0 <= low <= raw_val <= high <= 1.0, f"Pk interval invalid: {raw_val}")
            else:
                raw_val = float(ewma_block(ewma, benchmark, arm, 1)["pk"])
                low = high = raw_val
            ewma_val = float(ewma_block(ewma, benchmark, arm, EWMA_REFERENCE_SPAN)["pk"])
            ensure(
                0.4 <= raw_val <= 1.0 and 0.4 <= ewma_val <= 1.0,
                f"Pk outside axis: {benchmark}",
            )

            x_raw = idx - 0.18
            x_ewma = idx + 0.18
            ax.bar(
                x_raw,
                raw_val - 0.40,
                bottom=0.40,
                width=bar_width,
                color=solid_color,
                edgecolor=".15",
                linewidth=0.7,
                zorder=2,
            )
            if idx < 2:
                ax.errorbar(
                    x_raw,
                    raw_val,
                    yerr=[[raw_val - low], [high - raw_val]],
                    fmt="none",
                    ecolor=".1",
                    elinewidth=1.0,
                    capsize=2.6,
                    zorder=4,
                )
            ax.bar(
                x_ewma,
                ewma_val - 0.40,
                bottom=0.40,
                width=bar_width,
                color=light_color,
                edgecolor=solid_color,
                hatch="///",
                linewidth=0.8,
                zorder=2,
            )
            raw_top = (high if idx < 2 else raw_val) + 0.012
            ewma_top = ewma_val + 0.012
            if abs(x_ewma - x_raw) < 0.45 and abs(raw_top - ewma_top) < 0.035:
                ewma_top = max(ewma_top, raw_top + 0.025)
            ax.text(
                x_raw,
                raw_top,
                f"{raw_val:.3f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=6.7,
                color=".1",
            )
            ax.text(
                x_ewma,
                ewma_top,
                f"{ewma_val:.3f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=6.7,
                color=".1",
            )
        ax.text(
            2.92,
            0.506,
            "acaso\n0,50",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color=".35",
            linespacing=1.05,
        )
        ax.set(
            title=title,
            xticks=range(len(arms)),
            xticklabels=[label for _, label, _, _ in arms],
            xlim=(-0.50, 2.98),
            ylim=(0.40, 0.94),
            yticks=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=".9", linewidth=0.5)
    axes[0].set_ylabel("$P_K$ (1 = ordem perfeita · 0,5 = acaso)")
    fig.legend(
        handles=[
            Patch(
                facecolor=".45",
                edgecolor=".15",
                linewidth=0.7,
                label="Bruto (barra = IC 95% nos braços CNN)",
            ),
            Patch(
                facecolor=".82",
                edgecolor=".35",
                hatch="///",
                linewidth=0.8,
                label="EWMA span 10",
            ),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    save_figure(fig, "pk_prediction", [f"reports/{n}" for n in (*PK_FILES, EWMA_FILE)])


def ewma_lag_seconds(span: int) -> float:
    """Idade média das amostras do EWMA causal: (span - 1) / 2 janelas de 5 s."""
    return 5.0 * (span - 1) / 2.0


def figure_ewma_tradeoff(ewma: dict[str, Any]) -> None:
    """Atraso contra erro no Figshare, com a referência publicada como faixa.

    O eixo x é a idade média das amostras do filtro, e não o span: é a única
    grandeza comparável ao EWMA do TCN-BiLSTM. Sob avaliação por sujeito o alpha
    dele é escolhido por fold, com 0,05 e 0,10 predominantes, o que cai entre 45
    e 95 s nesta convenção, enquanto a varredura inteira daqui cabe em 35 s. A
    faixa cinza é o intervalo de erro que ele próprio reporta; a figura mostra
    onde a comparação deixa de ser de ordem de grandeza e quanto atraso o
    resultado comparável custou lá. O anel no span 5 marca a comparação principal.
    """
    spans = EWMA_SPANS
    lags = [ewma_lag_seconds(span) for span in spans]
    # Autoral no tamanho final (0,88 da largura do texto, como no artigo), para o
    # TeX inserir sem reescalar e os tamanhos de ponto sobreviverem.
    fig, ax = plt.subplots(figsize=(WIDTH * 0.88, 2.45), layout="constrained")

    # Região em que o modelo publicado opera sob avaliação por sujeito.
    ax.axvspan(SUKRITI_LAG_MIN_SECONDS, SUKRITI_LAG_MAX_SECONDS, color=".93", zorder=0)
    low, high = SUKRITI_MAE - SUKRITI_MAE_SD, SUKRITI_MAE + SUKRITI_MAE_SD
    ax.axhspan(low, high, color=".88", zorder=0)
    ax.axhline(SUKRITI_MAE, color=".55", linewidth=0.8, linestyle="--", zorder=1)

    for arm, series_label, marker, color, filled, linestyle in EWMA_SWEEP_STYLE:
        values = [
            float(ewma_block(ewma, "figshare_holdout", arm, span)["metrics"]["mae"])
            for span in spans
        ]
        ax.plot(
            lags,
            values,
            marker=marker,
            color=color,
            linestyle=linestyle,
            linewidth=1.1,
            markersize=5,
            markerfacecolor=color if filled else "white",
            label=series_label,
        )

    # Rótulos de span sobre a curva misto: com o eixo estendido até a faixa
    # deles, os rótulos de tick do lado esquerdo se sobreporiam.
    mixed = [
        float(ewma_block(ewma, "figshare_holdout", "misto", span)["metrics"]["mae"])
        for span in spans
    ]
    for span, lag, value in zip(spans, lags, mixed):
        ax.annotate(
            str(span),
            (lag, value),
            xytext=(0, -6),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.5,
            color=".3",
            zorder=6,
        )

    # Anel no ponto da comparação principal: span 5, de 10 s de idade média.
    matched_span = 5
    matched_lag = ewma_lag_seconds(matched_span)
    matched_mae = float(
        ewma_block(ewma, "figshare_holdout", "misto", matched_span)["metrics"]["mae"]
    )
    ax.plot(
        [matched_lag],
        [matched_mae],
        marker="o",
        markersize=12,
        markerfacecolor="none",
        markeredgecolor=COLOR_MIXED,
        markeredgewidth=1.0,
        linestyle="none",
        zorder=5,
    )
    ax.text(
        0.995,
        high,
        f"TCN-BiLSTM {SUKRITI_MAE:.2f} $\\pm$ {SUKRITI_MAE_SD:.2f}".replace(".", ","),
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=".35",
    )
    ax.text(
        (SUKRITI_LAG_MIN_SECONDS + SUKRITI_LAG_MAX_SECONDS) / 2.0,
        5.33,
        "TCN-BiLSTM sob avaliação\npor sujeito: 45 a 95 s",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=".35",
    )
    ax.set(
        xlabel="idade média das amostras (s); cada número é o span do EWMA",
        ylabel="MAE (pontos BIS)",
        xlim=(-2, 100),
        ylim=(5.3, 9.25),
        xticks=[0, 25, 50, 75, 100],
        yticks=[5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0],
    )
    ax.grid(axis="y", color=".9", linewidth=0.5)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, bbox_to_anchor=(1.0, 1.0))
    save_figure(fig, "ewma_tradeoff", [f"reports/{EWMA_FILE}"])


def figure_corpus_panels(reports):
    """Composição do corpus e mapa de qualidade, em duas colunas legíveis."""
    corpus = reports["corpus_manifest.json"]
    summary = corpus.get("summary", {})
    ensure(isinstance(summary, dict), "corpus summary missing")
    cases = [record for record in corpus.get("cases", []) if isinstance(record, dict)]
    ensure(bool(cases), "corpus case list missing")
    ensure(
        len(cases) == int(summary.get("total_files", -1)),
        "corpus case count differs from total_files",
    )
    roles = {record.get("role") for record in cases}
    ensure(
        roles <= {"development_pool", "frozen_external"},
        f"unexpected corpus roles: {sorted(roles - {'development_pool', 'frozen_external'})}",
    )
    statuses = {record.get("quality_status") for record in cases}
    ensure(
        statuses <= {"include", "quarantine"},
        f"unexpected quality statuses: {sorted(statuses - {'include', 'quarantine'})}",
    )

    sources = ("figshare", "vitaldb")
    names = {"figshare": "Figshare", "vitaldb": "VitalDB"}
    eligible: list[int] = []
    quarantined: list[int] = []
    frozen: list[int] = []
    frozen_failing: list[int] = []
    for source in sources:
        selected = [record for record in cases if record.get("source_key") == source]
        ensure(bool(selected), f"corpus source missing: {source}")
        external = [record for record in selected if record.get("role") == "frozen_external"]
        eligible.append(
            sum(
                1
                for record in selected
                if record.get("role") == "development_pool"
                and record.get("quality_status") == "include"
            )
        )
        quarantined.append(
            sum(
                1
                for record in selected
                if record.get("role") == "development_pool"
                and record.get("quality_status") == "quarantine"
            )
        )
        frozen.append(len(external))
        frozen_failing.append(
            sum(1 for record in external if record.get("quality_status") != "include")
        )
    totals = [
        part_eligible + part_quarantine + part_frozen
        for part_eligible, part_quarantine, part_frozen in zip(
            eligible, quarantined, frozen, strict=True
        )
    ]
    # Categorias mutuamente exclusivas derivadas de role/quality_status, pois o
    # source_summary do manifesto soma os congelados em quarantined_cases.
    ensure(
        sum(totals) == int(summary.get("total_files", -1)),
        "corpus composition differs from total_files",
    )
    ensure(
        sum(eligible) == int(summary.get("eligible_training_cases", -1)),
        "eligible training cases differ",
    )
    ensure(
        sum(quarantined) == int(summary.get("quarantined_development_cases", -1)),
        "development quarantine differs",
    )
    ensure(
        sum(frozen) == int(summary.get("frozen_external_cases", -1)),
        "frozen external cases differ",
    )
    ensure(
        sum(eligible) + sum(quarantined) == int(summary.get("development_cases", -1)),
        "development pool size differs",
    )
    source_summary = summary.get("source_summary", {})
    ensure(
        isinstance(source_summary, dict) and bool(source_summary),
        "corpus source summary missing",
    )
    for index, source in enumerate(sources):
        expected = source_summary.get(source, {})
        ensure(isinstance(expected, dict), f"missing source summary: {source}")
        ensure(
            int(expected.get("cases", -1)) == totals[index],
            f"case total differs for {source}",
        )
        ensure(
            int(expected.get("eligible_cases", -1)) == eligible[index],
            f"eligible cases differ for {source}",
        )
        ensure(
            int(expected.get("frozen_external_cases", -1)) == frozen[index],
            f"frozen external cases differ for {source}",
        )
        ensure(
            int(expected.get("quarantined_cases", -1))
            == quarantined[index] + frozen_failing[index],
            f"quarantine accounting differs for {source}",
        )

    fig, grid = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 3.10),
        layout="constrained",
        gridspec_kw={"width_ratios": (0.80, 1.20)},
    )
    ax = grid[0]
    positions = list(range(len(sources)))
    ax.bar(
        positions,
        eligible,
        0.5,
        label="Elegíveis p/ treino",
        color=COLOR_ELEGIBLE,
        edgecolor="#1A5B85",
    )
    ax.bar(
        positions,
        quarantined,
        0.5,
        label="Quarentena (dev.)",
        color=COLOR_QUARANTINE,
        edgecolor="#A66A00",
        hatch="///",
        bottom=eligible,
    )
    frozen_bottom = [
        part_eligible + part_quarantine
        for part_eligible, part_quarantine in zip(eligible, quarantined, strict=True)
    ]
    ax.bar(
        positions,
        frozen,
        0.5,
        label="Congelados (teste)",
        color=COLOR_FROZEN,
        edgecolor="#6E6E6E",
        hatch="xx",
        bottom=frozen_bottom,
    )
    for position, total in enumerate(totals):
        ax.text(position, total + 2.4, f"{total} casos", ha="center", fontsize=8, color=".3")
    frozen_total = sum(frozen)
    frozen_failing_total = sum(frozen_failing)
    if frozen_total > 0 and frozen_failing_total > 0:
        anchor = max(range(len(sources)), key=lambda index: frozen[index])
        ensure(frozen[anchor] > 0, "frozen annotation without frozen cases")
        ax.text(
            anchor,
            frozen_bottom[anchor] + frozen[anchor] / 2,
            f"{frozen_failing[anchor]} de {frozen[anchor]}\nreprovam\nnos gates",
            ha="center",
            va="center",
            fontsize=6.3,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.85},
        )
    ax.set(
        xticks=positions,
        xticklabels=[names.get(source, source) for source in sources],
        ylabel="Casos",
        ylim=(0, max(totals) * 1.62),
    )
    ax.set_title(f"(a) Composição ({sum(totals)} casos)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.0, loc="upper left", borderaxespad=0.4)

    ax = grid[1]
    quarantine_cases = [
        record
        for record in cases
        if record.get("role") == "development_pool" and record.get("quality_status") == "quarantine"
    ]
    ensure(len(quarantine_cases) == sum(quarantined), "quarantine cases mismatch")
    reason_labels = {
        "bis_zero_fraction_above_gate": "BIS=0 bruto > 10%",
        "accepted_bis_zero_above_gate": "BIS=0 pós > 3%",
        "accepted_window_fraction_below_gate": "Aceitas < 80%",
        "no_accepted_windows": "Zero aceitas",
        "global_quality_below_gate": "Qualidade < 0,35",
        "bis_low_variance": "Desvio BIS < 2,0",
    }
    reason_counts: dict[str, int] = {}
    for record in quarantine_cases:
        for reason in record.get("exclusion_reasons", []):
            ensure(reason in reason_labels, f"unmapped quarantine reason: {reason}")
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    ordered_reasons = sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))
    ensure(bool(ordered_reasons), "no quarantine reasons found")
    y_pos = list(range(len(ordered_reasons)))
    counts = [count for _, count in ordered_reasons]
    max_count = max(counts)
    ax.barh(
        y_pos,
        counts,
        height=0.58,
        color=COLOR_QUARANTINE,
        edgecolor="#A66A00",
        linewidth=0.8,
    )
    for idx, count in enumerate(counts):
        ax.text(
            count + max_count * 0.03,
            idx,
            f"{count}",
            va="center",
            ha="left",
            fontsize=8,
            color=".2",
        )
    ax.text(
        0.97,
        0.08,
        "Um caso pode falhar\nem >1 critério.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color=".35",
    )
    ax.set(
        yticks=y_pos,
        yticklabels=[reason_labels[key] for key, _ in ordered_reasons],
        xlabel="Casos reprovados",
        xlim=(0, max_count * 1.24),
        ylim=(len(ordered_reasons) - 0.4, -0.6),
    )
    ax.set_title(f"(b) Quarentena ({len(quarantine_cases)} casos)", fontsize=9.5, loc="right")

    grid[0].grid(axis="y", color=".9", linewidth=0.5)
    grid[1].grid(axis="x", color=".9", linewidth=0.5)
    for axis in grid:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    save_figure(fig, "corpus_panels", ["reports/corpus_manifest.json"])


def figure_training_panels(reports, calibration, ewma):
    """Histórico de treino do checkpoint ativo e calibração medida por braço."""
    model = json.loads((ROOT / "models" / MODEL_FILES[0]).read_text())
    history = model.get("history", [])
    ensure(isinstance(history, list) and bool(history), "training history missing")
    arms = calibration["arms"]
    ensure(set(arms) == {key for key, *_ in CALIBRATION_ARMS}, "calibration arms changed")

    fig, grid = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 3.0),
        layout="constrained",
        gridspec_kw={"width_ratios": (1, 1.25)},
    )

    ax = grid[0]
    rows = [row for row in history if isinstance(row, dict)]
    epochs = [float(row.get("epoch", index + 1)) for index, row in enumerate(rows)]
    for key, label, marker, color, style in (
        ("train_loss", "Loss treino", "o", COLOR_ACTIVE, "-"),
        ("validation_mae", "MAE validação", "s", COLOR_MIXED, "--"),
        ("validation_rmse", "RMSE validação", "^", COLOR_BASELINE, ":"),
    ):
        values = [float(row[key]) for row in rows if key in row]
        if len(values) != len(epochs):
            continue
        ax.plot(
            epochs,
            values,
            marker=marker,
            color=color,
            linewidth=1.2,
            label=label,
            linestyle=style,
        )
    ax.set(
        title="(a) Histórico de treino e validação",
        xlabel="Época",
        ylabel="Loss / pontos BIS",
        xticks=epochs,
        ylim=(0, max(float(row.get("validation_rmse", 0)) for row in rows) * 1.25),
    )
    # Embaixo à esquerda, a faixa livre: no canto superior a legenda caía sobre a
    # curva de RMSE, que é justamente a mais alta das três.
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        fontsize=8,
        loc="lower left",
        borderaxespad=0.4,
    )

    # Dot-and-whisker da inclinação de calibração. Linha de cima: bruto, com IC 95%
    # por bootstrap por caso; linha de baixo: EWMA span 10 (pós-hoc, sem IC, que não
    # existe). x = 1 é identidade e x = 0 é ausência de calibração; à direita, o
    # ICC(2,1) absoluto de cada versão e a fração bruta de janelas com |erro| <= 10.
    ax = grid[1]
    annotation_x = 1.04
    for row, (key, label, marker, color, style, filled) in enumerate(CALIBRATION_ARMS):
        arm = arms[key]
        line = arm["calibration_line"]
        slope = float(line["slope"])
        low = float(line["slope_ci95_lower"])
        upper = float(line["slope_ci95_upper"])
        ensure(low <= slope <= upper, f"slope outside its interval in {key}")
        raw_y = row - 0.10
        ax.hlines(raw_y, low, upper, color=color, linewidth=1.3, linestyles=style)
        ax.plot(
            [low, upper],
            [raw_y, raw_y],
            marker="|",
            color=color,
            linestyle="none",
            markersize=5,
        )
        ax.plot(
            slope,
            raw_y,
            marker=marker,
            color=color,
            markerfacecolor=color if filled else "white",
            markersize=5.5,
            linestyle="none",
        )
        benchmark, arm_key = EWMA_FOR_CALIBRATION[key].split("__")
        smoothed = ewma_block(ewma, benchmark, arm_key, EWMA_REFERENCE_SPAN)
        smoothed_slope = float(smoothed["calibration"]["slope"])
        ensure(-0.25 <= smoothed_slope <= 1.62, f"EWMA slope outside axis in {key}")
        smoothed_y = row + 0.10
        ax.plot(
            [slope, smoothed_slope],
            [raw_y, smoothed_y],
            color=".7",
            linewidth=0.6,
            linestyle=(0, (1, 1.6)),
        )
        ax.plot(
            smoothed_slope,
            smoothed_y,
            marker=marker,
            color=color,
            markerfacecolor=color,
            markerfacecoloralt="white",
            fillstyle="left",
            markersize=5.5,
            linestyle="none",
        )
        icc = float(arm["icc_2_1_absolute_agreement"])
        smoothed_icc = float(smoothed["calibration"]["icc_2_1_absolute_agreement"])
        fraction = float(arm["fraction_abs_error_le_10"]) * 100.0
        # Duas linhas, não três: com três a anotação ficava mais alta que o passo
        # entre as linhas do painel e os textos de linhas vizinhas se sobrepunham.
        ax.text(
            annotation_x,
            row,
            f"ICC {icc:.2f}→{smoothed_icc:.2f}".replace(".", ",")
            + "\n"
            + f"{fraction:.1f}% ≤10".replace(".", ","),
            fontsize=6.2,
            color=".25",
            ha="left",
            va="center",
            linespacing=1.15,
        )
    separator = len(CALIBRATION_ARMS) / 2 - 0.5
    ax.axhline(separator, color=".85", linewidth=0.6, zorder=1)
    ax.axvline(0.0, color=".45", linewidth=0.8, linestyle=":", zorder=1)
    ax.axvline(1.0, color=".45", linewidth=0.8, linestyle="--", zorder=1)
    handles = []
    # Rotulos curtos: o nome completo de cada braco ja esta no rotulo do eixo y
    # ("Figshare (ativo)", "VitalDB (RF espectral)"), entao a legenda so precisa
    # ligar marcador a braco. Com os nomes longos ela ficava mais larga que o
    # painel e vazava pela borda direita em qualquer arranjo de colunas.
    for index, legend_label in enumerate(("Ativo", "Misto", "RF")):
        _, _, marker, color, _, filled = CALIBRATION_ARMS[index]
        drawn = ax.plot(
            [],
            [],
            marker=marker,
            color=color,
            markerfacecolor=color if filled else "white",
            markersize=5.5,
            linestyle="none",
            label=legend_label,
        )
        handles.extend(drawn)
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            color=COLORS[0],
            markerfacecolor=COLORS[0],
            markerfacecoloralt="white",
            fillstyle="left",
            markersize=5.5,
            linestyle="none",
            label="EWMA span 10",
        )
    )
    # Cabeçalho da coluna de anotações, na faixa livre acima da primeira linha.
    # A explicação que estava no rótulo do eixo x cabe aqui, em duas linhas.
    ax.text(
        annotation_x,
        -1.00,
        "ICC bruto→EWMA\n% janelas ≤10",
        fontsize=6.2,
        color=".35",
        ha="left",
        va="center",
        linespacing=1.15,
    )
    ax.set(
        title="(b) Calibração: inclinação\n(bruto: IC 95% · EWMA sem IC)",
        # Três linhas curtas: em duas, a segunda linha fica mais larga que o
        # painel e o "identidade" sai cortado na borda direita da figura.
        xlabel="Predito ~ referência\nx = 0: sem calibração\nx = 1: identidade",
        yticks=range(len(CALIBRATION_ARMS)),
        yticklabels=[label for _, label, *_ in CALIBRATION_ARMS],
        # Faixas livres em cima (cabeçalho) e embaixo (legenda em uma linha). A
        # legenda em coluna não cabia na faixa de baixo e subia sobre VitalDB.
        ylim=(len(CALIBRATION_ARMS) - 0.55 + 1.0, -1.30),
        xlim=(-0.25, 1.66),
        xticks=[0, 0.5, 1],
    )
    ax.grid(axis="x", color=".9", linewidth=0.5)
    ax.legend(
        handles=handles,
        loc="lower center",
        fontsize=6,
        ncol=4,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.3,
        borderpad=0.2,
    )

    for axis in grid:
        axis.grid(color=".9", linewidth=0.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    save_figure(
        fig,
        "training_panels",
        [f"models/{MODEL_FILES[0]}", f"reports/{CALIBRATION_FILE}", f"reports/{EWMA_FILE}"],
    )


def case19_spectrogram(config):
    """Espectrograma causal do caso 19 inteiro, na base de tempo do rótulo BIS.

    Descritivo do sinal, sem inferência: o EEG completo passa pelo mesmo
    pré-processamento causal em streaming das janelas de cima e o espectrograma
    usa a janela de 5 s do modelo com avanço de 2,5 s (resolução de 0,2 Hz na
    frequência). Devolve frequências, minutos do espectrograma, PSD em dB e a
    referência BIS no grid do rótulo, com inválidos como NaN.
    """
    import numpy as np
    from scipy.signal import spectrogram

    from brainsniffer.data.mat_reader import load_case
    from brainsniffer.data.preprocess import StreamingPreprocessor

    case = load_case(ROOT / "data" / "raw" / "case19.mat")
    ensure(case.sampling_rate == config.sampling_rate, "taxa de amostragem do caso 19 mudou")
    processed = StreamingPreprocessor(config).process(case.eeg) * float(config.amplitude_scale_uv)
    nperseg = config.window_samples
    frequencies, seconds, power = spectrogram(
        processed,
        fs=config.sampling_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="density",
    )
    band = (frequencies >= config.lowcut_hz) & (frequencies <= config.highcut_hz)
    ensure(bool(band.any()), "banda do pre-processamento nao intersecta o espectrograma")
    power_db = 10.0 * np.log10(np.maximum(power[band], 1e-12))
    # Quedas de eletrodo (no caso 19, uma a cada ~10 min) deixam a janela de 5 s
    # constante. Sem potencia, elas virariam listras escuras que se leem como
    # silencio do EEG; mascarar como NaN mostra "sem dado", que e' o correto.
    half = nperseg // 2
    centers = np.rint(seconds * config.sampling_rate).astype(int)
    flatlined = np.array(
        [np.nanstd(case.eeg[max(center - half, 0):center + half]) < 1.0 for center in centers]
    )
    ensure(bool(flatlined.any()), "nenhuma queda de eletrodo detectada no caso 19")
    power_db[:, flatlined] = np.nan
    ensure(bool(np.isfinite(power_db).any()), "espectrograma inteiramente nao finito")
    # Referência no grid completo do rótulo: inválidos viram NaN e nunca são ligados.
    reference_seconds = np.arange(case.bis.size) * case.label_interval_seconds
    reference = case.bis.astype(float).copy()
    reference[~np.isfinite(reference) | (reference < 0) | (reference > 100)] = np.nan
    ensure(bool(np.isfinite(reference).any()), "referencia BIS ausente no caso 19")
    return frequencies[band], seconds / 60.0, power_db, reference_seconds / 60.0, reference


def figure_eeg_windows():
    """Janelas do caso 19 antes/depois do pipeline e espectrograma da gravação toda.

    Extrai diretamente de ``data/raw/case19.mat`` as duas janelas representativas
    de 5 s (índices 377, BIS 30; e 853, BIS 75) e traça o espectrograma causal dos
    72 minutos ao lado da referência BIS.
    """
    import numpy as np

    from brainsniffer.config import PreprocessConfig
    from brainsniffer.data.mat_reader import load_case
    from brainsniffer.data.preprocess import StreamingPreprocessor

    case = load_case(ROOT / "data" / "raw" / "case19.mat")
    config = PreprocessConfig()
    ensure(float(case.sampling_rate) == float(config.sampling_rate), "taxa inesperada")
    w = config.window_samples
    time = np.arange(w) / config.sampling_rate
    panels = (
        (377, "Trecho limpo", "(a)", (-50, 54), "pico: 38 → 36 µV", (0.03, 0.96, "top")),
        (
            853,
            "Trecho com pico",
            "(b)",
            (-140, 128),
            "pico contido: 125 → 88 µV",
            (0.03, 0.25, "bottom"),
        ),
    )
    fig = plt.figure(figsize=(WIDTH, 4.45), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=(1.18, 1.75))
    windows = outer[0].subgridspec(1, 2)
    for col, (idx, desc, tag, ylim, badge, (bx, by, bva)) in enumerate(panels):
        raw = np.asarray(case.eeg[idx * w : (idx + 1) * w], dtype=np.float64)
        bis = float(case.bis[idx])
        processed = StreamingPreprocessor(config).process(raw) * float(config.amplitude_scale_uv)
        ax = fig.add_subplot(windows[0, col])
        ax.plot(
            time,
            raw,
            color="#D55E00",
            linewidth=0.85,
            linestyle="--",
            alpha=0.85,
            label="EEG bruto (µV)",
        )
        ax.plot(
            time,
            processed,
            color=COLOR_ACTIVE,
            linewidth=0.95,
            label="Após filtro causal e clip",
        )
        if col == 0:
            ax.set_ylabel("Amplitude (µV)")
        else:
            ax.axhline(-100.0, color=".45", linewidth=0.75, linestyle=":")
            ax.text(0.12, -106.0, "clip −100 µV", fontsize=6.5, color=".35", va="top")
            ax.legend(loc="upper left", frameon=False, fontsize=7.0)
        ax.text(
            bx,
            by,
            badge,
            transform=ax.transAxes,
            ha="left",
            va=bva,
            fontsize=6.8,
            color=".2",
            bbox={"facecolor": "white", "edgecolor": ".8", "linewidth": 0.5, "pad": 1.6},
        )
        ax.set(
            xlabel="Tempo na janela (s)",
            xlim=(0, 5),
            ylim=ylim,
        )
        ax.set_title(f"{tag} {desc} (BIS {bis:.0f})", fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color=".9", linewidth=0.5)

    frequencies, spectro_minutes, power_db, bis_minutes, reference = case19_spectrogram(config)
    # O painel de baixo tem escala de tempo propria (minutos), entao nao compartilha
    # eixo com as janelas de cima; espectrograma e BIS compartilham entre si, e a
    # coluna estreita da direita abriga a barra de cores sem desalinhar os dois.
    lower = outer[1].subgridspec(2, 2, width_ratios=(1, 0.022), height_ratios=(1.75, 1.15))
    spectro_ax = fig.add_subplot(lower[0, 0])
    low, high = (float(value) for value in np.nanpercentile(power_db, (5.0, 99.5)))
    mesh = spectro_ax.pcolormesh(
        spectro_minutes,
        frequencies,
        power_db,
        shading="auto",
        # turbo em vez de viridis: a potencia sobe do azul ao vermelho, que e' a
        # leitura que a maioria espera num espectrograma. O viridis e' mais
        # uniforme em luminancia, mas aqui a banda que interessa (beta/gama) sai
        # verde e se confunde com o fundo; no turbo ela sai quente e destaca.
        cmap="turbo",
        vmin=low,
        vmax=high,
        rasterized=True,
    )
    spectro_ax.set(
        ylabel="Freq. (Hz)",
        title="(c) Espectrograma do caso 19 (72 min) e a referência BIS",
        ylim=(config.lowcut_hz, config.highcut_hz),
    )
    fig.colorbar(mesh, cax=fig.add_subplot(lower[0, 1])).set_label("PSD (dB)", fontsize=9)

    bis_ax = fig.add_subplot(lower[1, 0], sharex=spectro_ax)
    bis_ax.plot(bis_minutes, reference, color=COLOR_REFERENCE, linewidth=0.9)
    bis_ax.set(
        xlabel="Tempo desde o início da gravação (min)",
        ylabel="BIS ref.",
        ylim=(0, 100),
    )
    bis_ax.grid(color=".9", linewidth=0.5)
    fig.add_subplot(lower[1, 1]).axis("off")
    save_figure(fig, "eeg_windows", ["data/raw/case19.mat"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer-trajectory", action="store_true",
                        help="CPU inference on full preselected case19; no training/download")
    parser.add_argument("--trajectory", action="store_true", help="plot existing trajectory audit")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = load_reports()
    audit_reports(reports)
    pk_reports = load_pk_reports()
    audit_pk_reports(reports, pk_reports)
    calibration = load_calibration(reports)
    ewma = load_ewma(calibration, pk_reports)
    # Ordem de chamada acompanha a ordem das figuras no artigo.
    figure_pipeline(reports)
    if (ROOT / "data" / "raw" / "case19.mat").exists():
        figure_eeg_windows()
    figure_comparison(reports, ewma)
    figure_pk(pk_reports, ewma)
    figure_bootstrap_offset(reports, ewma)
    figure_ewma_tradeoff(ewma)
    figure_corpus_panels(reports)
    figure_training_panels(reports, calibration, ewma)
    if args.infer_trajectory:
        infer_trajectory()
    if args.infer_trajectory or args.trajectory:
        figure_trajectory()
    print(
        f"audited {len(reports)} report snapshots + {len(pk_reports)} Pk snapshots "
        f"+ {CALIBRATION_FILE} + {EWMA_FILE}; generated historical figures"
    )


if __name__ == "__main__":
    main()
