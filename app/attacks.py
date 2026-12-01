"""Fail-closed attack runner. Call ONLY inside the isolated evaluation worker.

The model must include differentiable preprocessing and return pre-softmax logits
from raw pixel tensors. This module does not load model code or enforce a sandbox.
Optional attack dependencies are imported only when the relevant method is used.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

_STANDARD_COMPONENTS = ("apgd-ce", "apgd-t", "fab-t", "square")
_DEFAULTS = {"epsilon": 8.0 / 255.0, "step_size": 2.0 / 255.0,
             "iterations": 10, "seed": 42, "batch_size": 32,
             "atol": 1e-6, "rtol": 1e-5}


def _response(method: str, status: str, reason: str, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"status": status, "reason": reason, "method": method,
                              "settings": {}, "counts": {}, "metrics": {},
                              "diagnostics": {}, "components": {}, "warnings": []}
    result.update(extra)
    return result


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {"value": numerator / denominator if denominator else None,
            "numerator": numerator, "denominator": denominator,
            "status": "completed" if denominator else "not_computable"}


def evaluate_attack_outcomes(labels: Any, clean_predictions: Any,
                             attacked_predictions: Any,
                             valid_candidates: Any) -> dict[str, Any]:
    """Compute exact semantics; incomplete/invalid samples never count as robust.

    Predictions are integer label vectors of equal length. The policy for this
    function requires a valid output for all samples (even clean-incorrect ones).
    No full-dataset metrics are returned when any sample is invalid.
    """
    y = np.asarray(labels)
    clean = np.asarray(clean_predictions)
    attacked = np.asarray(attacked_predictions)
    valid = np.asarray(valid_candidates)
    if y.ndim != 1 or clean.shape != y.shape or attacked.shape != y.shape or valid.shape != y.shape:
        raise ValueError("labels, predictions and valid_candidates must be equally sized 1-D arrays")
    if y.size == 0:
        raise ValueError("at least one sample is required")
    if not all(np.issubdtype(v.dtype, np.integer) for v in (y, clean, attacked)):
        raise ValueError("labels and predictions must be integer class IDs")
    if valid.dtype != np.bool_:
        raise ValueError("valid_candidates must be a boolean vector")
    n = int(y.size)
    clean_mask = clean == y
    clean_correct = int(clean_mask.sum())
    unresolved = int((~valid).sum())
    counts = {"total": n, "clean_correct": clean_correct, "unresolved": unresolved}
    metrics = {"clean_accuracy": _ratio(clean_correct, n)}
    if unresolved:
        return {"status": "partial", "counts": counts, "metrics": metrics,
                "reason": "invalid or unresolved candidates: full attack metrics unavailable"}
    successful_mask = clean_mask & (attacked != y)
    successful = int(successful_mask.sum())
    robust = clean_correct - successful
    counts.update({"successful_attacks": successful, "robust_correct": robust,
                   "post_attack_correct": int((attacked == y).sum())})
    metrics.update({"attack_success_rate": _ratio(successful, clean_correct),
                    "empirical_robust_accuracy": _ratio(robust, n),
                    "post_attack_accuracy": _ratio(int((attacked == y).sum()), n)})
    return {"status": "completed", "reason": "", "counts": counts, "metrics": metrics}


def _coerce_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def validate_candidates(original: Any, candidates: Any, epsilon: float,
                        tolerance: float = 1e-6) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify sample-level shape, finite pixels, clipping and L-infinity budget."""
    x = _coerce_numpy(original)
    z = _coerce_numpy(candidates)
    if x.ndim != 4 or z.shape != x.shape:
        raise ValueError("attack output must have same NCHW shape as input")
    if not np.issubdtype(z.dtype, np.number):
        raise ValueError("attack output is not numeric")
    finite = np.isfinite(z).reshape(len(x), -1).all(axis=1)
    pixel_ok = ((z >= -tolerance) & (z <= 1.0 + tolerance)).reshape(len(x), -1).all(axis=1)
    with np.errstate(invalid="ignore"):
        linf = np.max(np.abs(z - x).reshape(len(x), -1), axis=1)
    budget_ok = np.isfinite(linf) & (linf <= epsilon + tolerance)
    valid = finite & pixel_ok & budget_ok
    return valid, {"finite_invalid": int((~finite).sum()),
                   "pixel_range_invalid": int((~pixel_ok).sum()),
                   "budget_invalid": int((~budget_ok).sum()),
                   "max_linf": float(np.max(linf)) if np.isfinite(linf).all() else None,
                   "tolerance": tolerance}


def _autoattack_commit() -> str | None:
    """Resolve immutable installed VCS commit when available; never invent one."""
    try:
        dist = importlib.metadata.distribution("autoattack")
        raw = dist.read_text("direct_url.json")
        if raw:
            data = json.loads(raw)
            found = data.get("vcs_info", {}).get("commit_id")
            if isinstance(found, str) and len(found) >= 7:
                return found.lower()
    except (importlib.metadata.PackageNotFoundError, OSError, json.JSONDecodeError):
        pass
    try:
        module = importlib.import_module("autoattack")
        package_path = Path(module.__file__).resolve().parent
        out = subprocess.run(["git", "-C", str(package_path), "rev-parse", "HEAD"],
                             check=True, capture_output=True, text=True, timeout=3)
        value = out.stdout.strip().lower()
        return value if len(value) == 40 else None
    except (ImportError, OSError, subprocess.SubprocessError, AttributeError):
        return None


def _device_for(model: Any, torch: Any) -> Any:
    for method in ("parameters", "buffers"):
        try:
            return next(getattr(model, method)()).device
        except (StopIteration, AttributeError):
            pass
    return torch.device("cpu")


def _predict(model: Any, x: Any, num_classes: int, batch_size: int, torch: Any) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for batch in x.split(batch_size):
            result = model(batch)
            if not isinstance(result, torch.Tensor) or result.ndim != 2:
                raise ValueError("model must return a two-dimensional logits tensor")
            if result.shape != (len(batch), num_classes):
                raise ValueError("logits shape does not match sample count / num_classes")
            if not bool(torch.isfinite(result).all()):
                raise ValueError("model logits contain non-finite values")
            outs.append(result.detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _determinism_check(model: Any, x: Any, num_classes: int, torch: Any,
                       atol: float, rtol: float) -> dict[str, Any]:
    # No RNG reset between runs: otherwise stochastic inference can be hidden.
    first = _predict(model, x, num_classes, len(x), torch)
    max_diff, mean_diff, class_changes = 0.0, [], 0
    consistent = True
    for _ in range(2):
        current = _predict(model, x, num_classes, len(x), torch)
        diffs = np.abs(first.astype(np.float64) - current.astype(np.float64))
        max_diff = max(max_diff, float(diffs.max()))
        mean_diff.append(float(diffs.mean()))
        changes = int(np.count_nonzero(first.argmax(1) != current.argmax(1)))
        class_changes += changes
        consistent = consistent and bool(np.allclose(first, current, atol=atol, rtol=rtol)) and changes == 0
    return {"repeats": 3, "sample_count": int(len(x)), "atol": atol, "rtol": rtol,
            "max_abs_logits_difference": max_diff,
            "mean_abs_logits_difference": float(np.mean(mean_diff)),
            "prediction_changes_across_repeats": class_changes,
            "rng_reset_between_runs": False,
            "result": "no_obvious_randomness_detected" if consistent else "variation_detected",
            "limitations": "finite repeated inference does not prove determinism"}


def _check_gradient(model: Any, x: Any, y: Any, torch: Any) -> None:
    t = x.detach().clone().requires_grad_(True)
    output = model(t)
    if not isinstance(output, torch.Tensor) or not output.requires_grad:
        raise ValueError("model output does not expose an input gradient")
    loss = torch.nn.functional.cross_entropy(output, y)
    gradient = torch.autograd.grad(loss, t, allow_unused=True)[0]
    if gradient is None or not bool(torch.isfinite(gradient).all()):
        raise ValueError("input gradients are missing or non-finite")
    if bool((gradient.reshape(len(t), -1).abs().sum(dim=1) == 0).any()):
        raise ValueError("zero input gradient on smoke sample; no robustness conclusion")


def _instrument_components(adversary: Any) -> dict[str, Any]:
    """Observe official methods without changing component ordering or parameters."""
    components: dict[str, Any] = {}
    for name, attr in (("apgd-ce", "apgd"), ("apgd-t", "apgd_targeted"),
                       ("fab-t", "fab"), ("square", "square")):
        target = getattr(adversary, attr)
        original = target.perturb
        state = {"status": "not_executed", "calls": 0, "candidates": 0, "elapsed_seconds": 0.0}
        components[name] = state
        def wrapped(*args: Any, _orig: Any = original, _state: Any = state, **kwargs: Any) -> Any:
            started = time.perf_counter()
            _state["status"] = "running"
            _state["calls"] += 1
            if args:
                _state["candidates"] += len(args[0])
            try:
                value = _orig(*args, **kwargs)
                _state["status"] = "completed"
                return value
            except Exception:
                _state["status"] = "failed"
                raise
            finally:
                _state["elapsed_seconds"] += time.perf_counter() - started
        target.perturb = wrapped
    return components


def run_attack(model: Any, images: Any, labels: Any, *, method: str,
               num_classes: int, logits_source: str,
               deterministic_declared: bool = False,
               config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run fgsm, pgd or official autoattack_standard in an isolated worker.

    Required `logits_source` is a verified adapter provenance, not a promise
    derived from numerical heuristics. For AA also set deterministic_declared
    only after reviewing actual deployment, and config['autoattack_commit'] to
    a full 40-character git SHA that matches the installed origin.
    """
    method = str(method).lower()
    if method not in {"fgsm", "pgd", "autoattack_standard"}:
        return _response(method, "not_supported", "unknown attack method")
    if not isinstance(logits_source, str) or not logits_source.strip():
        return _response(method, "not_supported", "verified logits provenance is required")
    if method == "autoattack_standard" and deterministic_declared is not True:
        return _response(method, "not_supported", "actual deployed deterministic inference must be declared")
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 2:
        return _response(method, "failed", "num_classes must be an integer >= 2")
    if method == "autoattack_standard" and num_classes < 10:
        return _response(method, "not_supported", "standard nine-target configuration requires at least 10 classes")
    settings = dict(_DEFAULTS)
    settings.update(config or {})
    # These are fixed by the implementation, not user-selectable display fields.
    settings.update({"norm": "Linf", "input_range": [0.0, 1.0],
                     "model_output_type": "logits", "logits_source": logits_source,
                     "sample_policy": "all samples supplied; unchanged originals permitted for unsuccessful or clean-incorrect cases"})
    if method == "autoattack_standard":
        settings.update({"autoattack_version": "standard", "target_classes": 9,
                         "square_query_budget": 5000, "standard_components": list(_STANDARD_COMPONENTS)})
    try:
        epsilon = float(settings["epsilon"])
        step = float(settings["step_size"])
        batch_size = int(settings["batch_size"])
        iterations = int(settings["iterations"])
        seed = int(settings["seed"])
        atol, rtol = float(settings["atol"]), float(settings["rtol"])
        if (not all(map(math.isfinite, (epsilon, step, atol, rtol))) or epsilon <= 0 or epsilon > 1
                or step <= 0 or batch_size < 1 or iterations < 1 or atol < 0 or rtol < 0 or seed < 0 or seed >= 2**32):
            raise ValueError("attack parameters out of range")
        x_np = _coerce_numpy(images)
        y_np = _coerce_numpy(labels)
        if x_np.ndim != 4 or x_np.shape[0] == 0 or min(x_np.shape[1:]) <= 0:
            raise ValueError("images must be nonempty NCHW")
        if not np.issubdtype(x_np.dtype, np.floating) or not np.isfinite(x_np).all() or x_np.min() < 0 or x_np.max() > 1:
            raise ValueError("images must be finite floats within raw pixel range [0,1]")
        if y_np.ndim != 1 or len(y_np) != len(x_np) or not np.issubdtype(y_np.dtype, np.integer):
            raise ValueError("labels must be integer vector matching images")
        if int(y_np.min()) < 0 or int(y_np.max()) >= num_classes:
            raise ValueError("label is out of class range")
        x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        y_np = np.ascontiguousarray(y_np, dtype=np.int64)
    except (ValueError, TypeError, KeyError, OverflowError) as e:
        return _response(method, "failed", str(e))
    try:
        torch = importlib.import_module("torch")
        if method in {"fgsm", "pgd"}:
            art_attacks = importlib.import_module("art.attacks.evasion")
            art_estimators = importlib.import_module("art.estimators.classification")
        else:
            autoattack = importlib.import_module("autoattack")
    except ImportError as e:
        return _response(method, "not_supported", f"required dependency unavailable: {e.name}", settings=settings)
    if method == "autoattack_standard":
        expected = settings.get("autoattack_commit")
        if not isinstance(expected, str) or len(expected) != 40 or any(c not in "0123456789abcdefABCDEF" for c in expected):
            return _response(method, "not_supported", "full 40-character expected AutoAttack commit is required", settings=settings)
        actual = _autoattack_commit()
        if not actual or actual != expected.lower():
            return _response(method, "not_supported", "installed AutoAttack commit cannot be verified or differs from pinned commit", settings=settings,
                             diagnostics={"installed_commit": actual, "expected_commit": expected.lower()})
    if getattr(model, "training", False):
        return _response(method, "not_supported", "model is in training mode; deployment behavior must be explicitly preserved", settings=settings)
    components: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    warnings: list[str] = []
    started = time.perf_counter()
    try:
        device = _device_for(model, torch)
        x = torch.as_tensor(x_np, device=device)
        y = torch.as_tensor(y_np, device=device)
        logits = _predict(model, x, num_classes, batch_size, torch)
        pred_clean = logits.argmax(axis=1).astype(np.int64)
        if np.all((logits >= 0) & (logits <= 1)) and np.allclose(logits.sum(axis=1), 1.0, atol=1e-5):
            warnings.append("outputs resemble probabilities; verify pre-softmax provenance; heuristic is not conclusive")
        if method == "autoattack_standard":
            sample = x[:min(len(x), 16)]
            diagnostics["determinism"] = _determinism_check(model, sample, num_classes, torch, atol, rtol)
            if diagnostics["determinism"]["result"] != "no_obvious_randomness_detected":
                return _response(method, "not_supported", "inference varied during determinism smoke check", settings=settings,
                                 diagnostics=diagnostics, warnings=warnings)
        _check_gradient(model, x[:min(len(x), 3)], y[:min(len(y), 3)], torch)
        # Preserve caller's numpy RNG state; seed is explicit for ART stochastic PGD.
        np_state = np.random.get_state()
        try:
            np.random.seed(seed)
            if method in {"fgsm", "pgd"}:
                classifier = art_estimators.PyTorchClassifier(model=model,
                    loss=torch.nn.CrossEntropyLoss(), input_shape=tuple(x_np.shape[1:]),
                    nb_classes=num_classes, clip_values=(0.0, 1.0),
                    device_type="gpu" if device.type == "cuda" else "cpu")
                if method == "fgsm":
                    attack = art_attacks.FastGradientMethod(estimator=classifier, norm=np.inf,
                        eps=epsilon, eps_step=epsilon, targeted=False, batch_size=batch_size)
                else:
                    attack = art_attacks.ProjectedGradientDescent(estimator=classifier, norm=np.inf,
                        eps=epsilon, eps_step=step, max_iter=iterations, targeted=False,
                        num_random_init=1, batch_size=batch_size, verbose=False)
                adv_np = attack.generate(x=x_np.copy(), y=y_np)
                components[method] = {"status": "completed", "candidates": len(x_np)}
            else:
                adversary = autoattack.AutoAttack(model, norm="Linf", eps=epsilon,
                    seed=seed, verbose=False, version="standard", device=str(device))
                if tuple(adversary.attacks_to_run) != _STANDARD_COMPONENTS:
                    raise ValueError("installed AutoAttack standard components do not match expected official sequence")
                if (getattr(adversary.apgd_targeted, "n_target_classes", None) != 9
                        or getattr(adversary.fab, "n_target_classes", None) != 9
                        or getattr(adversary.square, "n_queries", None) != 5000):
                    raise ValueError("installed AutoAttack standard target/query configuration is unexpected")
                components = _instrument_components(adversary)
                adv = adversary.run_standard_evaluation(x.detach().clone(), y.detach().clone(), bs=batch_size)
                adv_np = _coerce_numpy(adv)
        finally:
            np.random.set_state(np_state)
        valid, diagnostics["candidate_validation"] = validate_candidates(x_np, adv_np, epsilon)
        # Never feed non-finite or invalid outputs through the model or claim full results.
        if not bool(valid.all()):
            return _response(method, "partial", "invalid attack candidates; full metrics suppressed", settings=settings,
                             counts={"total": len(x_np), "unresolved": int((~valid).sum())},
                             diagnostics=diagnostics, components=components, warnings=warnings)
        pred_adv = _predict(model, torch.as_tensor(adv_np, device=device), num_classes, batch_size, torch).argmax(axis=1).astype(np.int64)
        metrics = evaluate_attack_outcomes(y_np, pred_clean, pred_adv, valid)
        if method == "autoattack_standard":
            # An uncalled later component is valid only when no robust examples remain.
            robust_correct = metrics["counts"].get("robust_correct")
            for state in components.values():
                if state["status"] == "not_executed" and robust_correct == 0:
                    state["reason_code"] = "no_remaining_candidates"
            if any(v["status"] != "completed" and not (
                    v["status"] == "not_executed" and v.get("reason_code") == "no_remaining_candidates")
                   for v in components.values()):
                return _response(method, "partial", "not all standard components were completed", settings=settings,
                                 counts=metrics["counts"], diagnostics=diagnostics, components=components, warnings=warnings)
        counts = metrics["counts"]
        per_class = {}
        for cls in range(num_classes):
            mask = y_np == cls
            if not bool(mask.any()):
                per_class[str(cls)] = {"status": "not_computable", "reason": "no samples"}
                continue
            part = evaluate_attack_outcomes(y_np[mask], pred_clean[mask], pred_adv[mask], valid[mask])
            per_class[str(cls)] = {"counts": part["counts"], "metrics": part["metrics"]}
        diagnostics.update({"device": str(device), "dtype": str(x.dtype), "logits_source": logits_source,
                            "elapsed_seconds": time.perf_counter()-started,
                            "sample_policy": "all candidates returned; clean-incorrect samples may remain unchanged",
                            "metric_semantics": "success denominator is clean-correct; robust denominator is all samples",
                            "per_class": per_class})
        return _response(method, metrics["status"], metrics["reason"], settings=settings,
                         counts=counts, metrics=metrics["metrics"], diagnostics=diagnostics,
                         components=components, warnings=warnings)
    except Exception as e:
        return _response(method, "failed", f"{type(e).__name__}: {e}", settings=settings,
                         diagnostics=diagnostics, components=components, warnings=warnings)
