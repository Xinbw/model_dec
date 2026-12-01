"""Isolated evaluation worker. Never invoke it as a host-side fallback.

CLI input/output are fixed to /work/input/job.json and /work/output. The
launcher must provide actual isolation; the environment marker only prevents
accidental invocation and is NOT proof of a sandbox. No user module imports.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from . import engine as engine_module

from .adapters import (AdapterError, DependencyUnavailable, iter_image_batches,
    load_cifar10_binary, load_cifar10c, load_manifest, load_model, map_labels,
    sha256_file, validate_mapping)
from .attacks import run_attack
from .engine import determinism_check, local_corruption, paired_corruption_metrics, stable_hash
from .report import summarize_classification, write_reports

INPUT_ROOT = Path('/work/input')
OUTPUT_ROOT = Path('/work/output')
# Release-reviewed, immutable list; never take this list from the uploaded job.
# No version has been reviewed in this environment: .pt/.pth fail closed.
APPROVED_TORCH_VERSIONS: tuple[str, ...] = ()
CIFAR_REFERENCE_PARAMS = {
    'gaussian_noise': {1:{'sigma':0.04},3:{'sigma':0.08},5:{'sigma':0.10}},
    'gaussian_blur': {1:{'sigma':0.4},3:{'sigma':0.7},5:{'sigma':1.0}},
    'brightness': {1:{'value_add':0.05},3:{'value_add':0.15},5:{'value_add':0.30}},
}


def _dependency_versions() -> list[dict[str, str]]:
    versions = []
    for package in ('torch','torchvision','numpy','Pillow','safetensors',
                    'adversarial-robustness-toolbox','autoattack','robustbench'):
        try:
            v = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            v = 'not_installed_or_unknown'
        versions.append({'name':package,'version':v})
    return versions



class JobError(ValueError):
    pass


def _input_path(root: Path, value: Any, *, want_dir: bool = False) -> Path:
    if not isinstance(value, str) or not value or '\x00' in value:
        raise JobError('input paths must be non-empty relative strings')
    rel = Path(value)
    if rel.is_absolute() or '..' in rel.parts:
        raise JobError('input path outside mounted input root')
    try:
        root = root.resolve(strict=True)
        resolved = (root / rel).resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise JobError('missing input or path outside mounted root') from exc
    if want_dir and not resolved.is_dir():
        raise JobError('expected input directory')
    if not want_dir and not resolved.is_file():
        raise JobError('expected input file')
    return resolved


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise JobError(f'{name} must be an object')
    return value


def _int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise JobError(f'{name} must be an integer in [{low},{high}]')
    return value


def _model_factory(name: str, classes: int):
    """Only reviewed, installed package constructors; never import user path."""
    if name == 'torchvision_resnet18':
        from torchvision.models import resnet18
        return lambda: resnet18(weights=None, num_classes=classes)
    if name == 'robustbench_standard_cifar10':
        if classes != 10:
            raise JobError('RobustBench Standard requires exactly 10 classes')
        from robustbench.model_zoo.architectures.wide_resnet import WideResNet
        return lambda: WideResNet(depth=28, widen_factor=10)
    raise JobError('unsupported model factory; no user-supplied import paths accepted')


def _preprocess_model(base: Any, prep: dict[str, Any], torch: Any):
    kind = prep.get('kind')
    if kind == 'identity':
        if set(prep) - {'kind'}:
            raise JobError('identity preprocessing does not accept additional parameters')
        return base
    if kind != 'normalize':
        raise JobError('preprocessing.kind must be identity or normalize')
    mean, std = prep.get('mean'), prep.get('std')
    if not isinstance(mean, list) or not isinstance(std, list) or len(mean) != 3 or len(std) != 3:
        raise JobError('normalization requires three-channel mean and std')
    try:
        m, s = [float(v) for v in mean], [float(v) for v in std]
    except (ValueError, TypeError) as exc:
        raise JobError('invalid normalization values') from exc
    if not np.isfinite(m).all() or not np.isfinite(s).all() or any(v <= 0 for v in s):
        raise JobError('invalid normalization values')
    class NormalizeAndModel(torch.nn.Module):
        def __init__(self, underlying):
            super().__init__()
            self.underlying = underlying
            self.register_buffer('mean', torch.tensor(m).reshape(1,3,1,1))
            self.register_buffer('std', torch.tensor(s).reshape(1,3,1,1))
        def forward(self, x):
            return self.underlying((x-self.mean)/self.std)
    return NormalizeAndModel(base)


def _predict(model: Any, arr: np.ndarray, num_classes: int, batch_size: int, device: Any, torch: Any) -> np.ndarray:
    parts = []
    with torch.no_grad():
        for start in range(0, len(arr), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(arr[start:start + batch_size], dtype=np.float32)).to(device)
            y = model(x)
            if not isinstance(y, torch.Tensor) or tuple(y.shape) != (len(x), num_classes):
                raise JobError('model output shape or class count mismatch')
            if not bool(torch.isfinite(y).all()):
                raise JobError('model produced non-finite output')
            parts.append(y.argmax(dim=1).detach().cpu().numpy().astype(np.int64))
    return np.concatenate(parts)


def _dataset(root: Path, dataset: dict[str, Any], batch: int):
    kind = dataset.get('kind')
    size = dataset.get('image_size')
    resize_mode = dataset.get('image_resize_mode', 'bilinear')
    if resize_mode not in ('bilinear', 'bicubic'):
        raise JobError('image_resize_mode must be bilinear or bicubic')
    if size is not None:
        if not isinstance(size, list) or len(size) != 2:
            raise JobError('image_size must be [height,width]')
        size = (_int(size[0], 'image height', 1, 4096), _int(size[1], 'image width', 1, 4096))
    if kind == 'manifest':
        manifest = _input_path(root, dataset.get('manifest'))
        image_root = _input_path(root, dataset.get('root'), want_dir=True)
        records = load_manifest(manifest, image_root)
        if len(records) > 10000:
            raise JobError('manifest exceeds initial maximum of 10000 samples')
        batches = []
        loaded_bytes = 0
        for item in iter_image_batches(records, batch_size=batch, size=size, resize_mode=resize_mode):
            loaded_bytes += item[1].nbytes
            if loaded_bytes > 512 * 1024 * 1024:
                raise JobError('decoded dataset exceeds 512 MiB initial worker limit')
            batches.append(item)
        ids = sum((item[0] for item in batches), [])
        fingerprint = stable_hash({'schema':'image-manifest-v1', 'samples':[
            {'id':r['id'], 'label':r['label'], 'sha256':sha256_file(r['path'])} for r in records]})
        return np.concatenate([item[1] for item in batches]), np.concatenate([item[2] for item in batches]), ids, None, fingerprint
    if kind == 'cifar10':
        if size is not None and size != (32, 32):
            raise JobError('CIFAR10 public pairing requires image size 32x32')
        data_dir = _input_path(root, dataset.get('root'), want_dir=True)
        indices = dataset.get('indices')
        if indices is not None and not isinstance(indices, list):
            raise JobError('indices must be a list')
        bin_file = _input_path(root, str(Path(dataset['root']) / 'test_batch.bin'))
        images, labels, idx = load_cifar10_binary(data_dir, indices=indices)
        return images, labels, [str(int(i)) for i in idx], idx, sha256_file(bin_file)
    raise JobError('dataset.kind must be manifest or cifar10')


def _attack_indices(value: Any, total: int) -> np.ndarray:
    """Return unique positions in loaded dataset; no implicit resampling."""
    if value is None:
        return np.arange(total, dtype=np.int64)
    if not isinstance(value, list) or not value:
        raise JobError('attack_indices must be a non-empty list of unique dataset positions')
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= total for i in value):
        raise JobError('attack_indices contain invalid positions')
    if len(set(value)) != len(value):
        raise JobError('attack_indices contain duplicates')
    return np.asarray(value, dtype=np.int64)


def _attack_reason_code(response: dict[str, Any]) -> str:
    # Strict finite codes; never expose arbitrary dependency exception strings.
    reason = str(response.get('reason','')).lower()
    for needle, code in (
        ('dependency unavailable', 'dependency_unavailable'),
        ('zero input gradient', 'input_gradient_zero'),
        ('input gradients are missing or non-finite', 'input_gradient_missing_or_nonfinite'),
        ('does not require grad', 'input_gradient_unavailable'),
        ('logits shape does not match', 'model_output_shape_invalid'),
        ('model logits contain non-finite', 'model_output_nonfinite'),
        ('nine-target', 'class_count_unsupported'),
        ('logits provenance', 'logits_unverified'),
        ('deterministic', 'determinism_unverified'),
        ('inference varied', 'determinism_check_failed'),
        ('commit', 'autoattack_commit_unverified'),
        ('training mode', 'training_mode_unsupported'),
        ('invalid attack candidates', 'invalid_attack_candidates'),
        ('not all standard components', 'standard_components_incomplete'),
    ):
        if needle in reason:
            return code
    return 'attack_' + str(response.get('status','failed'))


def _test_status(tests: list[dict[str, Any]]) -> str:
    if not tests:
        return 'failed'
    statuses = [x.get('status') for x in tests]
    if all(s == 'completed' for s in statuses):
        return 'completed'
    if any(s == 'completed' for s in statuses):
        return 'partial'
    if all(s == 'not_supported' for s in statuses):
        return 'not_supported'
    return 'failed'


def evaluate_job(job: dict[str, Any], *, input_root: Path) -> dict[str, Any]:
    """Run inside the isolated container; no network or user Python import."""
    t0 = time.monotonic()
    job = _require_dict(job, 'job')
    if job.get('schema_version') != '1.0':
        raise JobError('schema_version must equal 1.0')
    model_cfg = _require_dict(job.get('model'), 'model')
    dataset = _require_dict(job.get('dataset'), 'dataset')
    run = _require_dict(job.get('run'), 'run')
    tests_cfg = _require_dict(job.get('tests'), 'tests')
    classes = _int(model_cfg.get('num_classes'), 'num_classes', 2, 1000)
    batch_size = _int(run.get('batch_size', 32), 'batch_size', 1, 512)
    seed = _int(run.get('seed', 42), 'seed', 0, 2**32-1)
    if model_cfg.get('output_type') != 'logits' or model_cfg.get('logits_verified') is not True:
        raise JobError('reviewed built-in factory requires explicitly confirmed logits')
    if model_cfg.get('production_mode') not in ('eval', 'train'):
        raise JobError('production_mode must be explicitly declared')
    if model_cfg.get('determinism') not in ('deterministic','stochastic','unknown'):
        raise JobError('determinism must be explicitly declared')
    if not isinstance(model_cfg.get('model_version'), str) or not model_cfg['model_version'].strip():
        raise JobError('model_version required')
    if not isinstance(dataset.get('dataset_version'), str) or not dataset['dataset_version'].strip():
        raise JobError('dataset_version required')
    mapping = validate_mapping(_require_dict(job.get('mapping'),'mapping'), classes)
    if mapping['model_version'] != model_cfg['model_version'] or mapping['dataset_version'] != dataset['dataset_version']:
        raise JobError('confirmed mapping versions do not match model and dataset')
    weights = _input_path(input_root, model_cfg.get('weights'))
    weight_fmt = model_cfg.get('weights_format')
    expected_sha = model_cfg.get('weights_sha256')
    if not isinstance(expected_sha,str) or len(expected_sha) != 64 or sha256_file(weights) != expected_sha.lower():
        raise JobError('model weight hash missing or mismatched')
    if weight_fmt not in ('safetensors','state_dict'):
        raise JobError('unsupported weights format')
    if weight_fmt == 'state_dict' and not APPROVED_TORCH_VERSIONS:
        raise JobError('state_dict disabled: no release-reviewed PyTorch versions')
    try:
        import torch
        device_name = run.get('device','cpu')
        if device_name not in ('cpu','cuda'):
            raise JobError('device must be cpu or cuda')
        if device_name == 'cuda' and not torch.cuda.is_available():
            raise JobError('CUDA unavailable')
        device = torch.device(device_name)
        factory = _model_factory(model_cfg.get('factory'), classes)
        built = load_model({'factory': factory, 'weights_path':str(weights), 'weights_format':weight_fmt,
            'model_version':model_cfg['model_version'], 'logits_source':model_cfg.get('logits_source'),
            'determinism':model_cfg['determinism'], 'production_mode':model_cfg['production_mode'],
            'approved_torch_versions':list(APPROVED_TORCH_VERSIONS)})
    except (ImportError, ModuleNotFoundError, DependencyUnavailable) as exc:
        raise DependencyUnavailable(f'runtime dependency unavailable: {exc}') from exc
    model = _preprocess_model(built.model, _require_dict(model_cfg.get('preprocessing'),'preprocessing'), torch).to(device)
    # Preserve declared production state; do not call eval merely to pass checks.
    model.train(model_cfg['production_mode'] == 'train')
    images, raw_y, ids, cifar_idx, dataset_fingerprint = _dataset(input_root, dataset, batch_size)
    labels = map_labels(raw_y, mapping)
    xshape = model_cfg.get('input_shape')
    if not isinstance(xshape,list) or list(images.shape[1:]) != xshape:
        raise JobError('input shape does not match approved model input_shape')
    # A caller must confirm that any configured resizing and preprocessing match production.
    if model_cfg.get('preprocessing_confirmed') is not True:
        raise JobError('production preprocessing must be explicitly confirmed')
    torch.manual_seed(seed)
    clean = _predict(model, images, classes, batch_size, device, torch)
    clean_metrics = summarize_classification(labels.tolist(), clean.tolist(), labels=list(range(classes)))
    tests = [{'test_name':'normal','status':'completed','sample_count':len(labels),'indices_sha256':stable_hash(ids),'metrics':clean_metrics}]
    if tests_cfg.get('clean', True) is not True:
        raise JobError('clean baseline is mandatory')
    requested_corruptions = tests_cfg.get('corruptions', [])
    if not isinstance(requested_corruptions,list) or len(requested_corruptions)>9:
        raise JobError('corruptions must be a list of at most 9 cases')
    for case in requested_corruptions:
        case = _require_dict(case,'corruption')
        kind, severity = case.get('kind'), case.get('severity')
        _int(severity,'severity',1,5)
        if kind not in ('gaussian_noise','gaussian_blur','brightness') or severity not in (1,3,5):
            raise JobError('unsupported corruption/level')
        info: dict[str,Any] = {'test_name':'corruption','corruption_name':kind,'severity':severity,'sample_count':len(labels),'indices_sha256':stable_hash(ids)}
        try:
            if dataset['kind'] == 'cifar10':
                croot = _input_path(input_root,dataset.get('cifar10c_root'),want_dir=True)
                altered, y2, cidx = load_cifar10c(croot,kind,severity,indices=cifar_idx,expected_labels=raw_y)
                if not np.array_equal(y2,raw_y) or not np.array_equal(cidx,cifar_idx):
                    raise JobError('CIFAR10-C pairing mismatch')
                info.update({'parameter_source':'CIFAR-10-C pre-generated; reference script parameters not independently verified', 'parameter_version':'unknown', 'parameters':CIFAR_REFERENCE_PARAMS[kind][severity], 'dataset_sha256':sha256_file(croot / (kind + '.npy'))})
            else:
                if dataset.get('local_perturbation_labels_confirmed') is not True:
                    info.update({'status':'not_supported','reason_code':'labels_not_confirmed'})
                    tests.append(info); continue
                hwc = np.ascontiguousarray(images.transpose(0,2,3,1))
                changed, meta = local_corruption(hwc,kind=kind,severity=severity,seed=seed,sample_ids=ids)
                altered = np.ascontiguousarray(changed.transpose(0,3,1,2))
                info.update({'parameter_source':meta['implementation'],'parameters':meta['parameters'], 'seed':seed, 'rng_policy':meta['rng_strategy'], 'transform_library':'numpy/Pillow', 'transform_version':f'numpy={np.__version__};Pillow={PIL.__version__};engine_sha256={sha256_file(engine_module.__file__)}'})
            pred = _predict(model, altered, classes, batch_size, device, torch)
            metrics = summarize_classification(labels.tolist(),pred.tolist(),labels=list(range(classes)))
            metrics.update(paired_corruption_metrics(labels, clean, pred))
            info.update({'status':'completed','metrics':metrics})
        except Exception as exc:
            info.update({'status':'failed','reason_code':f'corruption_{type(exc).__name__}'})
        tests.append(info)
    attack_list = tests_cfg.get('attacks', [])
    if not isinstance(attack_list,list) or len(attack_list)>3 or len(set(attack_list))!=len(attack_list):
        raise JobError('attacks must be a unique list')
    attack_cfg = _require_dict(tests_cfg.get('attack_config', {}),'attack_config')
    permitted = {'fgsm','pgd','autoattack_standard'}
    if any(not isinstance(x,str) or x not in permitted for x in attack_list):
        raise JobError('unknown attack requested')
    attack_idx = _attack_indices(tests_cfg.get('attack_indices'), len(images))
    attack_images, attack_labels = images[attack_idx], labels[attack_idx]
    attack_ids = [ids[i] for i in attack_idx.tolist()]
    smoke = determinism_check(model, torch.from_numpy(np.ascontiguousarray(attack_images[:min(len(attack_images),8)])).to(device),
        declared=model_cfg['determinism']=='deterministic',output_type=model_cfg['output_type'],
        source=model_cfg.get('logits_source',''))
    for name in attack_list:
        attack = run_attack(model, attack_images, attack_labels, method=name, num_classes=classes,
            logits_source=model_cfg.get('logits_source'),
            deterministic_declared=(model_cfg['determinism']=='deterministic' and smoke['status']=='completed'),
            config={**attack_cfg, 'seed':seed, 'batch_size':batch_size})
        attack['test_name'] = name
        attack['sample_count'] = len(attack_ids)
        attack['indices_sha256'] = stable_hash(attack_ids)
        if attack.get('reason'):
            attack['reason_code'] = _attack_reason_code(attack)
        tests.append(attack)
    return {
        'schema_version':'1.0', 'title':'AI model trust evaluation', 'status':_test_status(tests),
        'model':{'name':model_cfg.get('factory'), 'model_version':built.metadata['model_version'],
            'model_sha256':built.metadata['weights_sha256'], 'output_type':model_cfg['output_type'],
            'logits_source':built.metadata['logits_source'], 'logits_verified':model_cfg['logits_verified'],
            'determinism':model_cfg['determinism'], 'input_shape':model_cfg['input_shape'],
            'preprocessing':{'kind':model_cfg['preprocessing']['kind'],
                'mean':model_cfg['preprocessing'].get('mean'), 'std':model_cfg['preprocessing'].get('std'),
                'image_size':dataset.get('image_size'), 'resize_mode':('Pillow-' + dataset.get('image_resize_mode', 'bilinear').upper()) if dataset['kind'] == 'manifest' and dataset.get('image_size') else 'none'}},
        'dataset':{'name':dataset['kind'],'dataset_version':dataset['dataset_version'],'sample_count':len(labels),
            'indices_sha256':stable_hash(ids), 'dataset_sha256':dataset_fingerprint,
            'dataset_identity_schema':'image-manifest-v1' if dataset['kind']=='manifest' else 'cifar10-binary-file-v1'},
        'class_mapping':mapping,
        'determinism_check':smoke,
        'run':{'device':device_name,'batch_size':batch_size,'seed':seed,'torch_version':str(torch.__version__), 'config_sha256':stable_hash(job),
            'duration_seconds':time.monotonic()-t0,'cpu':platform.machine(),
            'cuda_version':str(torch.version.cuda) if torch.version.cuda else None,
            'cudnn_version':str(torch.backends.cudnn.version()) if torch.backends.cudnn.version() else None,
            'dependency_versions':_dependency_versions()},
        'tests':tests,
    }


def _reason_code(exc: Exception) -> str:
    # Reasons are categorical and do not reveal customer paths, sample IDs or exception text.
    if isinstance(exc, DependencyUnavailable):
        message = str(exc).lower()
        for name in ("safetensors", "torchvision", "robustbench", "torch"):
            if name in message:
                return "dependency_" + name + "_unavailable"
        return "runtime_dependency_unavailable"
    if isinstance(exc, (FileNotFoundError, OSError)):
        return "input_missing_or_unreadable"
    if isinstance(exc, json.JSONDecodeError):
        return "job_json_invalid"
    if isinstance(exc, AdapterError):
        return "adapter_validation_failed"
    if isinstance(exc, JobError):
        text = str(exc).lower()
        if "hash" in text:
            return "weight_hash_mismatch"
        if "path" in text or "root" in text:
            return "input_path_invalid"
        if "mapping" in text:
            return "mapping_confirmation_invalid"
        if "preprocessing" in text:
            return "preprocessing_confirmation_invalid"
        if "state_dict" in text:
            return "state_dict_disabled_pending_review"
        if "cuda" in text:
            return "cuda_unavailable"
        if "factory" in text:
            return "model_factory_unsupported"
        return "job_validation_failed"
    return "worker_runtime_failed"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.environ.get('AI_TRUST_ISOLATED_WORKER') != '1':
        print('Refusing to run: start through the isolated launcher.', file=sys.stderr)
        return 2
    if len(argv) != 2 or argv[0] != '/work/input/job.json' or argv[1] != '/work/output':
        print('Invalid fixed worker invocation.', file=sys.stderr)
        return 2
    start = time.monotonic()
    try:
        job_path = _input_path(INPUT_ROOT,'job.json')
        if job_path.stat().st_size > 2 * 1024 * 1024:
            raise JobError('job too large')
        job = json.loads(job_path.read_text(encoding='utf-8'))
        payload = evaluate_job(job,input_root=INPUT_ROOT)
    except Exception as exc:
        payload = {'schema_version':'1.0','title':'AI model trust evaluation','status':'failed',
            'run':{'duration_seconds':time.monotonic()-start},
            'tests':[{'test_name':'preflight','status':'failed','reason_code':_reason_code(exc)}]}
    try:
        write_reports(payload,OUTPUT_ROOT,allow_sensitive=False)
    except Exception as exc:
        print(f'report write failed: {type(exc).__name__}', file=sys.stderr)
        return 3
    return 0 if payload['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
