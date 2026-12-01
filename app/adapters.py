"""Dataset/model adapters; model loading belongs ONLY inside an isolated worker.

This module does not import torch or run user model code at import time.  A
factory passed to :func:`load_model` must already have been reviewed by the
operator. A Python sub-process is not a security boundary. The caller must
establish and verify the container/VM isolation before importing or calling it.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image


class AdapterError(ValueError):
    """Invalid or inconsistent model/data configuration."""


class DependencyUnavailable(RuntimeError):
    """An optional runtime dependency needed for this operation is absent."""


@dataclass(frozen=True)
class LoadedModel:
    """A model plus operator-supplied declarations, not verified guarantees."""
    model: Any
    metadata: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise AdapterError(f'{field} must be an integer')
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) and value and value.strip().lstrip('-').isdigit():
        return int(value.strip())
    raise AdapterError(f'{field} must be an integer')


def _inside_root(root: Path, entry: str, *, max_bytes: int = 64 * 1024 * 1024) -> Path:
    if not isinstance(entry, str) or not entry or '\x00' in entry:
        raise AdapterError('path must be nonempty and contain no NUL')
    rel = Path(entry)
    if rel.is_absolute() or '..' in rel.parts:
        raise AdapterError(f'absolute or parent-relative image path rejected: {entry!r}')
    try:
        path = (root / rel).resolve(strict=True)
        path.relative_to(root)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise AdapterError(f'image path missing or outside data root: {entry!r}') from exc
    if not path.is_file():
        raise AdapterError(f'image path must be a regular file: {entry!r}')
    if path.stat().st_size > max_bytes:
        raise AdapterError(f'image exceeds file size limit: {entry!r}')
    return path


def load_manifest(manifest_path: str | Path, root_dir: str | Path) -> list[dict[str, Any]]:
    """Load CSV or JSON image manifest into ``id``, absolute ``path``, ``label``.

    CSV must include id,path,label; JSON is a list of objects with those fields.
    Paths are relative to root_dir and must resolve to regular files inside it.
    A later open must still be performed in the restricted worker: path checks do
    not prevent an adversary racing changes to a writable tree.
    """
    root = Path(root_dir).resolve(strict=True)
    if not root.is_dir():
        raise AdapterError('root_dir must be a directory')
    manifest = Path(manifest_path).resolve(strict=True)
    if manifest.stat().st_size > 16 * 1024 * 1024:
        raise AdapterError('manifest exceeds 16 MiB')
    suffix = manifest.suffix.lower()
    with manifest.open('r', encoding='utf-8-sig', newline='') as handle:
        if suffix == '.csv':
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise AdapterError('manifest requires unique CSV column names')
            if not {'id', 'path', 'label'}.issubset(reader.fieldnames):
                raise AdapterError('manifest CSV requires id,path,label')
            rows = list(reader)
        elif suffix == '.json':
            rows = json.load(handle)
        else:
            raise AdapterError('manifest must be CSV or JSON')
    if not isinstance(rows, list) or not rows:
        raise AdapterError('manifest must contain at least one sample')
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise AdapterError(f'row {i} is not an object')
        identifier = row.get('id')
        if not isinstance(identifier, str) or not identifier.strip():
            raise AdapterError(f'row {i} has empty id')
        identifier = identifier.strip()
        if identifier in seen:
            raise AdapterError(f'duplicate sample id {identifier!r}')
        label = _integer(row.get('label'), f'row {i} label')
        if label < 0:
            raise AdapterError(f'row {i} label must be nonnegative')
        path = _inside_root(root, row.get('path'))
        seen.add(identifier)
        out.append({'id': identifier, 'path': str(path), 'label': label})
    return out


def read_image(path: str | Path, size: tuple[int, int] | None = None,
               max_pixels: int = 16_000_000, *, resize_mode: str = 'bilinear') -> np.ndarray:
    """Load RGB image as CHW float32 [0,1]; optional size is (height,width).

    Any resizing occurs before the attack's x in pixel space; record this choice.
    Never use this to alter a user's agreed production preprocessing silently.
    """
    if resize_mode not in ('bilinear', 'bicubic'):
        raise AdapterError('resize_mode must be bilinear or bicubic')
    try:
        with Image.open(path) as im:
            if im.width * im.height > max_pixels:
                raise AdapterError('image dimensions exceed limit')
            im = im.convert('RGB')
            if size is not None:
                if len(size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in size):
                    raise AdapterError('size must contain positive integer height,width')
                if size[0] * size[1] > max_pixels:
                    raise AdapterError('requested image dimensions exceed limit')
                interpolation = Image.Resampling.BILINEAR if resize_mode == 'bilinear' else Image.Resampling.BICUBIC
                im = im.resize((size[1], size[0]), interpolation)
            arr = np.asarray(im, dtype=np.float32) / np.float32(255.0)
    except (OSError, Image.DecompressionBombError) as exc:
        raise AdapterError(f'cannot safely decode image: {path}') from exc
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def iter_image_batches(records: Sequence[Mapping[str, Any]], *, batch_size: int,
                       size: tuple[int, int] | None = None, resize_mode: str = 'bilinear'):
    """Yield ids, image batch and dataset labels; no implicit label remapping."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise AdapterError('batch_size must be a positive integer')
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        images = [read_image(r['path'], size=size, resize_mode=resize_mode) for r in chunk]
        try:
            stacked = np.stack(images)
        except ValueError as exc:
            raise AdapterError('image dimensions differ; specify an approved input size') from exc
        yield ([str(r['id']) for r in chunk], stacked,
               np.asarray([_integer(r['label'], 'label') for r in chunk], dtype=np.int64))


def validate_mapping(mapping: Mapping[str, Any], num_classes: int) -> dict[str, Any]:
    """Validate a confirmed one-to-one dataset-label/output-index mapping.

    Confirmation verifies structure, not the truth of a user's assertion. The
    returned hash is SHA-256 of the canonical full mapping snapshot; an optional
    supplied hash must agree with that computed snapshot.
    """
    if not isinstance(mapping, Mapping):
        raise AdapterError('mapping confirmation must be an object')
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise AdapterError('num_classes must be >= 2')
    if mapping.get('class_mapping_confirmed') is not True:
        raise AdapterError('class mapping has not been explicitly confirmed')
    for key in ('confirmed_by', 'confirmed_at', 'model_version', 'dataset_version'):
        if not isinstance(mapping.get(key), str) or not mapping[key].strip():
            raise AdapterError(f'{key} is required')
    try:
        dt = datetime.fromisoformat(mapping['confirmed_at'].replace('Z', '+00:00'))
    except (ValueError, TypeError) as exc:
        raise AdapterError('confirmed_at must be ISO 8601 with timezone') from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise AdapterError('confirmed_at must include timezone')
    snapshot = mapping.get('mapping_snapshot')
    if not isinstance(snapshot, list) or len(snapshot) != num_classes:
        raise AdapterError('mapping_snapshot must cover every output exactly once')
    rows = []
    for i, row in enumerate(snapshot):
        if not isinstance(row, Mapping):
            raise AdapterError(f'mapping row {i} is invalid')
        index = _integer(row.get('model_index'), f'mapping row {i} model_index')
        label = _integer(row.get('dataset_label'), f'mapping row {i} dataset_label')
        name = row.get('class_name')
        if not isinstance(name, str) or not name.strip():
            raise AdapterError(f'mapping row {i} class_name is required')
        if label < 0:
            raise AdapterError('dataset_label must be nonnegative')
        rows.append({'model_index': index, 'class_name': name.strip(), 'dataset_label': label})
    if {r['model_index'] for r in rows} != set(range(num_classes)):
        raise AdapterError('model indices must be exactly 0..num_classes-1')
    if len({r['dataset_label'] for r in rows}) != num_classes:
        raise AdapterError('dataset labels must be unique')
    if len({r['class_name'] for r in rows}) != num_classes:
        raise AdapterError('class names must be unique')
    rows.sort(key=lambda x: x['model_index'])
    canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    digest = hashlib.sha256(canonical).hexdigest()
    declared = mapping.get('mapping_sha256')
    if declared is not None and declared != digest:
        raise AdapterError('mapping_sha256 does not match canonical snapshot')
    return {'class_mapping_confirmed': True, 'confirmed_by': mapping['confirmed_by'].strip(),
            'confirmed_at': dt.isoformat(), 'model_version': mapping['model_version'].strip(),
            'dataset_version': mapping['dataset_version'].strip(), 'mapping_snapshot': rows,
            'mapping_sha256': digest, 'notes': str(mapping.get('notes', ''))}


def map_labels(labels: Sequence[int] | np.ndarray, mapping: Mapping[str, Any]) -> np.ndarray:
    """Convert validated dataset labels to model output indices, fail closed."""
    entries = mapping.get('mapping_snapshot', [])
    reverse = {r['dataset_label']: r['model_index'] for r in entries}
    converted = []
    for label in labels:
        value = _integer(label, 'dataset label')
        if value not in reverse:
            raise AdapterError(f'dataset label {value} absent from confirmed mapping')
        converted.append(reverse[value])
    return np.asarray(converted, dtype=np.int64)


def _indices(indices: Sequence[int] | np.ndarray | None, size: int) -> np.ndarray:
    if indices is None:
        return np.arange(size, dtype=np.int64)
    arr = np.asarray(indices)
    if arr.ndim != 1 or arr.dtype.kind not in 'iu' or len(arr) == 0:
        raise AdapterError('indices must be a non-empty one-dimensional integer sequence')
    if np.any(arr < 0) or np.any(arr >= size) or len(np.unique(arr)) != len(arr):
        raise AdapterError('indices must be unique and within dataset bounds')
    return arr.astype(np.int64)


def load_cifar10_binary(data_dir: str | Path, indices: Sequence[int] | np.ndarray | None = None):
    """Read the official CIFAR-10 binary *test_batch.bin* without pickle.

    Dataset download and safe archive extraction are intentionally external.
    Returns (images NCHW float32 [0,1], labels int64, original indices).
    """
    path = Path(data_dir) / 'test_batch.bin'
    if path.stat().st_size != 10000 * 3073:
        raise AdapterError('CIFAR-10 test_batch.bin must contain exactly 10,000 records')
    raw = np.memmap(path, mode='r', dtype=np.uint8).reshape(10000, 3073)
    selected = _indices(indices, 10000)
    labels = np.asarray(raw[selected, 0], dtype=np.int64)
    if np.any(labels >= 10):
        raise AdapterError('invalid CIFAR-10 labels')
    images = np.asarray(raw[selected, 1:], dtype=np.float32).reshape(-1, 3, 32, 32) / np.float32(255.0)
    return images, labels, selected


CIFAR10C_CORRUPTIONS = frozenset({'gaussian_noise', 'gaussian_blur', 'brightness'})


def load_cifar10c(data_dir: str | Path, corruption: str, severity: int,
                   indices: Sequence[int] | np.ndarray | None = None,
                   expected_labels: Sequence[int] | np.ndarray | None = None):
    """Read selected official pre-generated CIFAR-10-C records without pickle.

    Returns (images, labels, original indices). ``expected_labels`` when supplied
    must be the base CIFAR-10 labels for the selected indices, in the same order.
    """
    if corruption not in CIFAR10C_CORRUPTIONS:
        raise AdapterError(f'unsupported corruption: {corruption!r}')
    if isinstance(severity, bool) or not isinstance(severity, (int, np.integer)) or severity not in (1, 2, 3, 4, 5):
        raise AdapterError('severity must be an integer from 1 through 5')
    root = Path(data_dir).resolve(strict=True)
    x_path = _inside_root(root, corruption + '.npy', max_bytes=512 * 1024 * 1024)
    y_path = _inside_root(root, 'labels.npy', max_bytes=10 * 1024 * 1024)
    try:
        images_all = np.load(x_path, mmap_mode='r', allow_pickle=False)
        labels_all = np.load(y_path, mmap_mode='r', allow_pickle=False)
    except (ValueError, OSError) as exc:
        raise AdapterError('invalid CIFAR-10-C data or labels') from exc
    if images_all.shape != (50000, 32, 32, 3) or images_all.dtype != np.uint8:
        raise AdapterError('CIFAR-10-C data must have shape 50000,32,32,3 and dtype uint8')
    if labels_all.shape not in ((10000,), (50000,)) or labels_all.dtype.kind not in 'iu':
        raise AdapterError('CIFAR-10-C labels must be integer array of length 10000 or 50000')
    selected = _indices(indices, 10000)
    offsets = (severity - 1) * 10000 + selected
    label_offsets = offsets if labels_all.shape[0] == 50000 else selected
    labels = np.asarray(labels_all[label_offsets], dtype=np.int64)
    if np.any(labels < 0) or np.any(labels >= 10):
        raise AdapterError('invalid CIFAR-10-C labels')
    if expected_labels is not None:
        expected = np.asarray(expected_labels)
        if expected.shape != labels.shape or not np.array_equal(labels, expected):
            raise AdapterError('CIFAR-10-C labels do not match paired original labels')
    images = np.asarray(images_all[offsets], dtype=np.float32).transpose(0, 3, 1, 2) / np.float32(255.0)
    return np.ascontiguousarray(images), labels, selected


def load_model(spec: Mapping[str, Any]) -> LoadedModel:
    """Load reviewed PyTorch model weights. Call only *inside isolated worker*.

    Required spec: reviewed factory callable ``factory``, ``weights_path``,
    ``weights_format`` (safetensors|state_dict), ``model_version``,
    ``logits_source``, ``determinism`` (deterministic|stochastic|unknown), and
    ``production_mode`` (eval|train). For state_dict also supply an exact,
    release-reviewed ``approved_torch_versions`` list supplied by trusted release
    configuration, never by an untrusted uploaded model. Version review and
    sandbox setup are external responsibilities; no bool flag can ensure them.
    Model output/source declarations are unverified until preflight checks.
    """
    if not isinstance(spec, Mapping):
        raise AdapterError('model spec must be a mapping')
    for key in ('model_version', 'logits_source'):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise AdapterError(f'{key} is required')
    if spec.get('determinism') not in ('deterministic', 'stochastic', 'unknown'):
        raise AdapterError('determinism must be deterministic, stochastic or unknown')
    mode = spec.get('production_mode')
    if mode not in ('eval', 'train'):
        raise AdapterError('production_mode must explicitly be eval or train')
    factory = spec.get('factory')
    if not callable(factory):
        raise AdapterError('a reviewed model factory callable is required')
    format_name = spec.get('weights_format')
    if format_name not in ('safetensors', 'state_dict'):
        raise AdapterError('weights_format must be safetensors or state_dict')
    path = Path(spec.get('weights_path', '')).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > int(spec.get('max_weight_bytes', 4 * 1024**3)):
        raise AdapterError('weight file invalid or exceeds size limit')
    try:
        import torch
    except ImportError as exc:
        raise DependencyUnavailable('PyTorch is required to load the model') from exc
    approved = spec.get('approved_torch_versions', [])
    if format_name == 'state_dict':
        if not isinstance(approved, list) or str(torch.__version__) not in approved:
            raise AdapterError('exact PyTorch version is not in the release-reviewed state_dict allowlist')
        state = torch.load(str(path), map_location='cpu', weights_only=True)
    else:
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise DependencyUnavailable('safetensors is required for this weight format') from exc
        state = load_file(str(path), device='cpu')
    if not isinstance(state, Mapping) or not state:
        raise AdapterError('weights must be a nonempty state_dict mapping')
    maximum_elements = int(spec.get('max_weight_elements', 1_000_000_000))
    total = 0
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise AdapterError('state_dict must contain only named tensors')
        total += tensor.numel()
        if total > maximum_elements:
            raise AdapterError('weight element count exceeds limit')
    model = factory()
    if not isinstance(model, torch.nn.Module):
        raise AdapterError('factory must return torch.nn.Module')
    model.load_state_dict(state, strict=True)
    model.eval() if mode == 'eval' else model.train()
    return LoadedModel(model=model, metadata={'model_version': spec['model_version'].strip(),
        'logits_source': spec['logits_source'].strip(), 'determinism': spec['determinism'],
        'production_mode': mode, 'weights_format': format_name,
        'weights_sha256': sha256_file(path), 'torch_version': str(torch.__version__),
        'weight_elements': total})
