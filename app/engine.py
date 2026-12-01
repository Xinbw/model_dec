"""Worker-side numerical helpers. Never load model code in the host service."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter

# Local transform protocol; never label these as CIFAR-10-C samples.
LOCAL_TRANSFORMS = {
    "gaussian_noise": {1: {"sigma": 0.04}, 3: {"sigma": 0.08}, 5: {"sigma": 0.10}},
    "gaussian_blur": {1: {"radius": 0.4}, 3: {"radius": 0.7}, 5: {"radius": 1.0}},
    "brightness": {1: {"value_add": 0.05}, 3: {"value_add": 0.15}, 5: {"value_add": 0.30}},
}


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _seed(seed: int, sample_id: str, kind: str, severity: int) -> int:
    b = f"{seed}\0{sample_id}\0{kind}\0{severity}".encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:8], "big")


def local_corruption(images: np.ndarray, *, kind: str, severity: int,
                     seed: int, sample_ids: Sequence[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Transform NHWC float images in [0,1] deterministically per sample ID.

    Label preservation and relevance of these local transforms require user confirmation.
    Input is not CIFAR-10-C. Returns array plus exact implementation metadata.
    """
    x = np.asarray(images)
    if x.ndim != 4 or x.shape[-1] != 3 or len(x) != len(sample_ids) or len(x) == 0:
        raise ValueError("images must be non-empty NHWC RGB, with one ID per image")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("images must be finite in [0,1]")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample IDs must be unique")
    if kind not in LOCAL_TRANSFORMS or severity not in LOCAL_TRANSFORMS[kind]:
        raise ValueError("unsupported corruption type/severity")
    p = LOCAL_TRANSFORMS[kind][severity]
    result = np.empty(x.shape, dtype=np.float32)
    for i, src in enumerate(x):
        if kind == "gaussian_noise":
            rng = np.random.default_rng(_seed(seed, str(sample_ids[i]), kind, severity))
            result[i] = np.clip(src + rng.normal(0, p['sigma'], src.shape), 0, 1)
        elif kind == "gaussian_blur":
            pil = Image.fromarray(np.round(src * 255).astype(np.uint8), "RGB")
            result[i] = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=p["radius"])), dtype=np.float32) / 255
        else:
            pil = Image.fromarray(np.round(src * 255).astype(np.uint8), "RGB").convert("HSV")
            hsv = np.asarray(pil, dtype=np.uint8).copy()
            hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) + 255 * p["value_add"], 0, 255).astype(np.uint8)
            result[i] = np.asarray(Image.fromarray(hsv, "HSV").convert("RGB"), dtype=np.float32) / 255
    metadata = {
        "corruption_name": kind, "intensity_label": severity,
        "parameters": p.copy(), "seed": seed, "rng_strategy": "sha256(seed,id,kind,severity)",
        "implementation": "local_numpy_pillow", "data_kind": "user_local_transform",
        "note": "Local transform; not CIFAR-10-C and not asserted severity-equivalent.",
    }
    return result, metadata


def determinism_check(model: Any, batch: Any, *, declared: bool, output_type: str,
                      source: str, atol: float = 1e-6, rtol: float = 1e-5,
                      repeats: int = 3) -> dict[str, Any]:
    """A smoke check, never proof of determinism; no random state reset."""
    report: dict[str, Any] = {"status": "not_supported", "reason": None,
        "repeats": repeats, "atol": atol, "rtol": rtol, "output_type": output_type,
        "logits_source": source, "declaration": declared, "rng_strategy": "not_reset",
        "meaning": "No observed variability is not proof of deterministic behavior."}
    if declared is not True:
        report["reason"] = "deterministic deployment behavior not declared"; return report
    if output_type != "logits" or not isinstance(source, str) or not source.strip():
        report["reason"] = "verified logits source required"; return report
    if repeats < 3 or not (np.isfinite(atol) and np.isfinite(rtol)) or atol < 0 or rtol < 0:
        report["reason"] = "invalid determinism parameters"; return report
    try:
        import torch
        outs = []
        with torch.no_grad():
            for _ in range(repeats):
                y = model(batch)
                if not isinstance(y, torch.Tensor) or y.ndim != 2 or not torch.isfinite(y).all():
                    raise ValueError("model must produce finite two-dimensional logits tensor")
                outs.append(y.detach().cpu().numpy())
        if any(z.shape != outs[0].shape for z in outs[1:]):
            raise ValueError("output dimensions changed across repeats")
        diffs = [np.abs(z - outs[0]) for z in outs[1:]]
        changes = [int(np.count_nonzero(z.argmax(1) != outs[0].argmax(1))) for z in outs[1:]]
        valid = all(np.allclose(z, outs[0], atol=atol, rtol=rtol) for z in outs[1:]) and not any(changes)
        report.update({"status": "completed" if valid else "not_supported",
                       "reason": None if valid else "outputs or predictions vary beyond tolerance",
                       "device": str(getattr(batch, "device", "unknown")),
                       "dtype": str(getattr(batch, "dtype", "unknown")),
                       "batch_size": int(len(batch)), "model_training_mode": bool(getattr(model, "training", False)),
                       "max_abs_diff": float(max(d.max(initial=0) for d in diffs)),
                       "mean_abs_diff": float(np.mean([d.mean() for d in diffs])),
                       "prediction_changes": changes})
    except (ImportError, ModuleNotFoundError) as e:
        report["reason"] = f"dependency unavailable: {e.name}"
    except Exception as e:
        report.update(status="failed", reason=f"determinism check failed: {type(e).__name__}: {e}")
    return report


def paired_corruption_metrics(labels: Any, clean: Any, altered: Any) -> dict[str, Any]:
    """Paired accuracy difference and clean-correct-to-error counts."""
    y, c, a = np.asarray(labels), np.asarray(clean), np.asarray(altered)
    if y.ndim != 1 or not len(y) or c.shape != y.shape or a.shape != y.shape:
        raise ValueError("labels and predictions must be non-empty paired 1-D arrays")
    before, after = c == y, a == y
    n, before_n, after_n = len(y), int(before.sum()), int(after.sum())
    flips = int(np.count_nonzero(before & ~after))
    return {
        'paired_accuracy_drop': {'status':'completed','value':(before_n-after_n)/n,
            'numerator':before_n-after_n,'denominator':n,
            'metric_semantics':'clean accuracy minus corruption accuracy on identical samples'},
        'clean_correct_to_error': {'status':'completed','value':flips/n,
            'numerator':flips,'denominator':n,
            'metric_semantics':'clean-correct to corruption-error count divided by all paired samples'},
        'clean_correct_to_error_given_correct': {'status':'completed' if before_n else 'not_computable',
            'value':flips/before_n if before_n else None,'numerator':flips,'denominator':before_n,
            'metric_semantics':'clean-correct to corruption-error count divided by clean-correct count'},
    }
