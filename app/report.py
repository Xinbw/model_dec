"""Aggregate-only result metrics and offline JSON/HTML reports.

No model input, image, per-sample prediction, exception traceback or filesystem
path is exported by default.  Aggregate output is not a privacy guarantee: a
class containing very few records may still be identifiable to its owner.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

STATUSES = frozenset({"completed", "failed", "not_supported", "not_executed", "partial"})
METRIC_STATUSES = STATUSES | {"not_computable"}

# An explicit allowlist is intentional: new upstream data fields stay local until
# they are reviewed, rather than silently becoming report output.
_SAFE_FIELDS = frozenset({
    "schema_version", "title", "run", "run_id", "status", "reason_code", "reason_codes",
    "started_at", "finished_at", "duration_seconds", "device", "dtype", "batch_size",
    "seed", "torch_version", "cuda_version", "cudnn_version", "version", "commit",
    "dependency_versions", "runtime", "hardware", "cpu", "gpu", "peak_memory_bytes",
    "peak_gpu_memory_bytes", "model", "dataset", "name", "model_name", "dataset_name",
    "model_version", "dataset_version", "model_sha256", "dataset_sha256", "mapping_sha256",
    "config_sha256", "indices_sha256", "sample_count", "count", "labels", "class_name",
    "class_index", "dataset_label", "model_index", "class_mapping_confirmed", "confirmed_by",
    "confirmed_at", "mapping_snapshot", "class_mapping", "preprocessing", "input_shape",
    "output_type", "attack_output_type", "logits_source", "logits_verified", "determinism",
    "determinism_check", "atol", "rtol", "repeat_count", "prediction_change_count",
    "logit_max_abs_diff", "logit_mean_abs_diff", "rng_policy", "probability_source",
    "tests", "attacks", "components", "corruptions", "test_name", "method", "mode",
    "threat_model", "norm", "epsilon", "eps", "eps_step", "steps", "iterations",
    "restarts", "targeted", "query_budget", "severity", "corruption_name", "parameters",
    "parameter_source", "parameter_version", "parameter_value", "transform_library",
    "transform_version", "input_range", "indices_count", "metrics", "metric_semantics",
    "numerator", "denominator", "value", "unit", "clean_accuracy", "adversarial_accuracy",
    "robust_accuracy", "attack_success_rate", "accuracy", "per_class", "confusion_matrix",
    "matrix", "true_count", "correct_count", "initially_correct", "attacked_successfully",
    "unevaluated_count", "invalid_count", "component_status", "correct", "total", "classes",
    "paired_accuracy_drop", "clean_correct_to_error", "clean_correct_to_error_given_correct",
    "attack_policy", "metric_status", "missing_components", "conditions", "completed_count",
    "failed_count", "limitations", "warnings", "notes", "reason", "error_code", "errors",
    "metrics_version", "risk_context", "output_control", "sample_exported", "results", "scope",
    "settings", "counts", "diagnostics", "clean_correct", "unresolved", "successful_attacks",
    "robust_correct", "post_attack_correct", "empirical_robust_accuracy", "post_attack_accuracy",
    "candidate_validation", "finite_invalid", "pixel_range_invalid", "budget_invalid", "max_linf",
    "tolerance", "repeats", "max_abs_logits_difference", "mean_abs_logits_difference",
    "prediction_changes_across_repeats", "rng_reset_between_runs", "result", "installed_commit",
    "expected_commit", "autoattack_commit", "step_size", "calls", "candidates", "elapsed_seconds",
    "apgd-ce", "apgd-t", "fab-t", "square", "FGSM", "PGD", "AutoAttack", "class_id",
    "intensity_label", "sigma", "radius", "value_add", "rng_strategy", "implementation",
    "data_kind", "declaration", "model_training_mode", "max_abs_diff", "mean_abs_diff",
    "prediction_changes", "preprocess_version", "source", "output_shape", "git_commit",
    "sample_policy", "standard_version", "target_classes", "n_target_classes", "n_queries",
    "model_output_type", "autoattack_version", "square_query_budget", "standard_components",
    "kind", "mean", "std", "image_size", "resize_mode", "dataset_identity_schema",
    "noise", "blur", "brightness", "normal", "fgsm", "pgd", "autoattack",
})

# Data-bearing fields remain excluded recursively even when nested in a safe
# mapping.  Explicit opt-in should be used only for locally authorized output.
_SENSITIVE_FIELDS = frozenset({
    "samples", "sample", "raw", "raw_data", "raw_inputs", "inputs", "images", "image",
    "image_bytes", "image_path", "predictions", "prediction", "predictions_by_sample",
    "per_sample", "sample_records", "sample_ids", "labels_by_sample", "y_true", "y_pred",
    "y_clean", "y_adv", "logits", "probabilities", "adversarial_examples", "traceback",
    "stderr", "stdout", "stack", "file_path", "path", "absolute_path", "notes", "reason",
    "warnings", "limitations", "error_message", "message", "exceptions",
})


def _coerce_scalar(value: Any) -> Any:
    """Convert standard Python/NumPy-like scalars into valid strict JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("NaN and infinity cannot be used in a report; use null and a status")
        return value
    if hasattr(value, "item"):
        try:
            return _coerce_scalar(value.item())
        except (ValueError, TypeError):
            pass
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")


def _safe_tree(value: Any, *, include_sensitive: bool, in_mapping_snapshot: bool = False) -> Any:
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            key = str(key)
            if not include_sensitive:
                if key in _SENSITIVE_FIELDS:
                    continue
                # Class labels and dependency names may legitimately be dict keys;
                # mapping snapshot keys may be digit class indices only.
                if key not in _SAFE_FIELDS and not (in_mapping_snapshot and key.isdecimal()):
                    continue
            clean[key] = _safe_tree(item, include_sensitive=include_sensitive,
                                    in_mapping_snapshot=(key in {"mapping_snapshot", "per_class"}))
        return clean
    if isinstance(value, (list, tuple)):
        return [_safe_tree(x, include_sensitive=include_sensitive,
                           in_mapping_snapshot=in_mapping_snapshot) for x in value]
    return _coerce_scalar(value)


def _metric(numerator: int, denominator: int, semantics: str, *, state: str = "completed") -> dict[str, Any]:
    if state not in METRIC_STATUSES:
        raise ValueError(f"Invalid metric state: {state}")
    if denominator < 0 or numerator < 0 or numerator > denominator:
        raise ValueError("Invalid metric numerator/denominator")
    if denominator == 0:
        return {"status": "not_computable", "numerator": numerator, "denominator": denominator,
                "value": None, "metric_semantics": semantics}
    if state != "completed":
        return {"status": state, "numerator": numerator, "denominator": denominator,
                "value": None, "metric_semantics": semantics}
    return {"status": state, "numerator": numerator, "denominator": denominator,
            "value": numerator / denominator, "metric_semantics": semantics}


def _label(value: Any) -> str | int:
    value = _coerce_scalar(value)
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("labels must be integer indices or strings")
    return value


def summarize_classification(
    y_true: Sequence[Any],
    y_clean: Sequence[Any],
    y_adv: Sequence[Any] | None = None,
    labels: Sequence[Any] | None = None,
    *,
    evaluated_mask: Sequence[bool] | None = None,
    invalid_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute aggregate clean and adversarial metrics without saving samples.

    Attack policy: originally incorrect samples may remain unchanged.  For an
    originally correct sample, the attack must be evaluated and valid; otherwise
    the complete robustness/attack metrics are partial with null values.  When
    y_adv is None adversarial metrics are not run.  No sample-level records are
    returned, and matrices contain only aggregated counts.
    """
    truth = [_label(v) for v in y_true]
    clean = [_label(v) for v in y_clean]
    n = len(truth)
    if len(clean) != n:
        raise ValueError("true and clean prediction arrays have different lengths")
    if labels is None:
        # Stable deterministic order even if classes are strings or integers.
        classes = sorted(set(truth) | set(clean), key=lambda x: (type(x).__name__, str(x)))
    else:
        classes = [_label(v) for v in labels]
        if len(set(classes)) != len(classes):
            raise ValueError("labels are not unique")
        if not set(truth).issubset(classes) or not set(clean).issubset(classes):
            raise ValueError("true or clean prediction not in declared class mapping")
    idx = {c: i for i, c in enumerate(classes)}
    matrix = [[0 for _ in classes] for _ in classes]
    for t, p in zip(truth, clean):
        matrix[idx[t]][idx[p]] += 1
    good = [t == p for t, p in zip(truth, clean)]
    n_good = sum(good)
    per_class = []
    for cls in classes:
        cls_n = sum(t == cls for t in truth)
        cls_good = sum(t == cls and p == cls for t, p in zip(truth, clean))
        per_class.append({"class_name": cls, "accuracy": _metric(cls_good, cls_n,
                          "clean_correct_for_class / true_samples_for_class")})
    result: dict[str, Any] = {
        "sample_count": n,
        "labels": classes,
        "clean_accuracy": _metric(n_good, n, "clean_correct / all_samples"),
        "confusion_matrix": {"labels": classes, "matrix": matrix,
                             "metric_semantics": "rows=true classes; columns=predicted classes"},
        "per_class": per_class,
    }
    if y_adv is None:
        if evaluated_mask is not None or invalid_mask is not None:
            raise ValueError("mask was provided without attack predictions")
        return result

    if len(y_adv) != n:
        raise ValueError("attack predictions and true labels have different lengths")
    if evaluated_mask is None:
        evaluated = [v is not None for v in y_adv]
    else:
        if len(evaluated_mask) != n:
            raise ValueError("evaluated mask has different length")
        if any(not isinstance(x, bool) for x in evaluated_mask):
            raise ValueError("evaluated mask must contain booleans")
        evaluated = list(evaluated_mask)
    if invalid_mask is None:
        invalid = [False] * n
    else:
        if len(invalid_mask) != n or any(not isinstance(x, bool) for x in invalid_mask):
            raise ValueError("invalid mask must contain one boolean per sample")
        invalid = list(invalid_mask)
    adv = []
    for i, v in enumerate(y_adv):
        if evaluated[i] and v is None:
            raise ValueError("evaluated sample has no attack prediction")
        if not evaluated[i] and v is not None:
            raise ValueError("prediction supplied for a sample marked not evaluated")
        x = _label(v) if v is not None else None
        if x is not None and x not in idx:
            raise ValueError("attack prediction not in declared class mapping")
        adv.append(x)

    # A skipped original error is not a missing robust candidate, but attack
    # policy explicitly preserves its clean prediction for post-attack accuracy.
    unresolved = sum(1 for i in range(n) if good[i] and (not evaluated[i] or invalid[i]))
    invalid_n = sum(1 for x in invalid if x)
    hits = sum(1 for i in range(n) if good[i] and evaluated[i] and not invalid[i] and adv[i] != truth[i])
    attack_status = "partial" if unresolved or invalid_n else "completed"
    final_adv = [adv[i] if evaluated[i] and not invalid[i] else clean[i] for i in range(n)]
    post_correct = sum(t == p for t, p in zip(truth, final_adv))
    result.update({
        "attack_policy": "skipped_original_errors_preserve_clean; invalid_or_unevaluated_originally_correct_is_unresolved",
        "unevaluated_count": sum(1 for i in range(n) if good[i] and not evaluated[i]),
        "invalid_count": invalid_n,
        "attack_success_rate": _metric(hits, n_good,
             "originally_correct_and_valid_attack_misclassified / originally_correct", state=attack_status),
        "robust_accuracy": _metric(n_good - hits, n,
             "originally_correct_and_not_broken_by_valid_attack / all_samples", state=attack_status),
        "adversarial_accuracy": _metric(post_correct, n,
             "correct_after_attack_or_preserved_clean / all_samples", state=attack_status),
    })
    for row in per_class:
        cls = row["class_name"]
        originally_right = sum(1 for i in range(n) if truth[i] == cls and good[i])
        cls_hits = sum(1 for i in range(n) if truth[i] == cls and good[i] and evaluated[i]
                       and not invalid[i] and adv[i] != truth[i])
        cls_unresolved = any(truth[i] == cls and good[i] and (not evaluated[i] or invalid[i])
                             for i in range(n))
        row["attack_success_rate"] = _metric(cls_hits, originally_right,
             "class_originally_correct_and_valid_attack_misclassified / class_originally_correct",
             state="partial" if cls_unresolved else "completed")
    return result


def render_html(payload: Mapping[str, Any]) -> str:
    """Render already-sanitized data with HTML escaping and no active scripts."""
    def render(value: Any) -> str:
        if isinstance(value, Mapping):
            return "<dl>" + "".join(
                f"<dt>{escape(str(k), quote=True)}</dt><dd>{render(v)}</dd>"
                for k, v in value.items()
            ) + "</dl>"
        if isinstance(value, (list, tuple)):
            return "<ol>" + "".join(f"<li>{render(x)}</li>" for x in value) + "</ol>"
        if value is None:
            return '<span class="muted">未计算 / 未提供</span>'
        if isinstance(value, bool):
            return "是" if value else "否"
        return escape(str(value), quote=True)
    title = escape(str(payload.get("title", "AI 模型评测报告")), quote=True)
    sections = []
    for key, value in payload.items():
        if key == "title":
            continue
        sections.append(f"<section><h2>{escape(str(key), quote=True)}</h2>{render(value)}</section>")
    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{title}</title>"
            "<style>body{font:15px/1.6 system-ui,sans-serif;color:#152238;background:#f4f7fb;margin:0}"
            "main{max-width:1020px;margin:40px auto;padding:0 18px}h1{font-size:30px}"
            "section{background:white;border:1px solid #dce4ef;border-radius:12px;padding:18px 24px;"
            "margin:16px 0;overflow-wrap:anywhere}h2{font-size:18px;color:#23527e}"
            "dl{display:grid;grid-template-columns:minmax(140px,30%) 1fr;gap:5px 16px}"
            "dt{font-weight:600;color:#46586b}dd{margin:0}ol{padding-left:24px}"
            ".muted{color:#777}footer{color:#617084;font-size:13px;margin:24px 0}"
            "@media(max-width:600px){dl{display:block}dd{margin:0 0 10px}}"
            "</style></head><body><main>"
            f"<h1>{title}</h1><p>结果仅适用于报告所列模型、样本与测试条件。</p>"
            + "".join(sections) + "<footer>默认只输出受控的汇总字段；结果不构成安全认证。</footer>"
            "</main></body></html>")


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".report-", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def write_reports(payload: Mapping[str, Any], output_dir: str | Path, *, allow_sensitive: bool = False) -> dict[str, str]:
    """Write strict-JSON and offline HTML; no samples are exported by default.

    Unknown fields are dropped in default mode.  Passing allow_sensitive=True is
    a user-side explicit authorization, not a guarantee of secure sharing.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("report payload must be a mapping")
    safe_payload = _safe_tree(payload, include_sensitive=allow_sensitive)
    safe_payload.setdefault("schema_version", "1.0")
    safe_payload.setdefault("title", "AI 模型可信与安全评测报告")
    safe_payload["output_control"] = {"sample_exported": bool(allow_sensitive)}
    safe_payload["scope"] = ("结果仅反映已执行测试、所列模型、数据和条件；未执行、失败或不支持不等于通过；"
                             "有限攻击可能高估该样本集最坏情况的鲁棒准确率，不代表安全认证。")
    document = json.dumps(safe_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    out = Path(output_dir)
    json_path, html_path = out / "result.json", out / "report.html"
    _write_atomic(json_path, document)
    _write_atomic(html_path, render_html(safe_payload))
    return {"json": str(json_path), "html": str(html_path)}
