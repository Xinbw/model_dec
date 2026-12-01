import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.adapters import (
    AdapterError, DependencyUnavailable, iter_image_batches, load_cifar10_binary,
    load_cifar10c, load_manifest, load_model, map_labels, read_image, validate_mapping,
)

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def mapping(self):
        return {'class_mapping_confirmed': True, 'confirmed_by': 'operator',
                'confirmed_at': '2026-11-30T12:00:00+08:00', 'model_version': 'v1',
                'dataset_version': 'd1', 'mapping_snapshot': [
                    {'model_index': 1, 'class_name': 'cat', 'dataset_label': 5},
                    {'model_index': 0, 'class_name': 'dog', 'dataset_label': 9},
                ]}

    def test_confirmed_mapping_is_hashed_and_maps_labels(self):
        normalized = validate_mapping(self.mapping(), 2)
        self.assertEqual([0, 1], [r['model_index'] for r in normalized['mapping_snapshot']])
        self.assertEqual([1, 0, 1], map_labels([5, 9, 5], normalized).tolist())
        self.assertEqual(64, len(normalized['mapping_sha256']))
        self.assertEqual(normalized['mapping_sha256'], validate_mapping(normalized, 2)['mapping_sha256'])
        with self.assertRaises(AdapterError):
            map_labels([6], normalized)
        with self.assertRaises(AdapterError):
            map_labels([5.0], normalized)

    def test_mapping_rejects_unconfirmed_duplicate_and_tampered(self):
        item = self.mapping(); item['class_mapping_confirmed'] = False
        with self.assertRaises(AdapterError): validate_mapping(item, 2)
        item = self.mapping(); item['mapping_snapshot'][0]['dataset_label'] = 9
        with self.assertRaises(AdapterError): validate_mapping(item, 2)
        item = validate_mapping(self.mapping(), 2); item['mapping_snapshot'][0]['class_name'] = 'changed'
        with self.assertRaises(AdapterError): validate_mapping(item, 2)
        item = self.mapping(); item['confirmed_at'] = '2026-11-30T12:00:00'
        with self.assertRaises(AdapterError): validate_mapping(item, 2)

    def test_manifest_image_loading_and_escape(self):
        Image.new('RGB', (4, 3), color=(255, 0, 0)).save(self.root / 'sample.png')
        manifest = self.root / 'm.csv'; manifest.write_text('id,path,label\ns1,sample.png,5\n', encoding='utf-8')
        rows = load_manifest(manifest, self.root)
        self.assertEqual(5, rows[0]['label'])
        ids, images, labels = next(iter_image_batches(rows, batch_size=1, size=(3, 4)))
        self.assertEqual(['s1'], ids); self.assertEqual((1, 3, 3, 4), images.shape)
        self.assertEqual(1.0, float(images[0, 0, 0, 0])); self.assertEqual([5], labels.tolist())
        manifest.write_text('id,path,label\ns1,../outside.png,5\n', encoding='utf-8')
        with self.assertRaises(AdapterError): load_manifest(manifest, self.root)
        manifest.write_text('id,path,label\ns1,sample.png,5\ns1,sample.png,5\n', encoding='utf-8')
        with self.assertRaises(AdapterError): load_manifest(manifest, self.root)

    def test_symlink_escape_and_manifest_shape(self):
        outside = self.root.parent / (self.root.name + '_outside.png')
        try:
            Image.new('RGB', (2, 2)).save(outside)
            (self.root / 'escape.png').symlink_to(outside)
            manifest = self.root / 'm.json'
            manifest.write_text(json.dumps([{'id':'x','path':'escape.png','label':0}]))
            with self.assertRaises(AdapterError): load_manifest(manifest, self.root)
        finally:
            outside.unlink(missing_ok=True)

    def test_cifar_binary_uses_correct_channels_and_index(self):
        path = self.root / 'test_batch.bin'
        with path.open('wb') as f:
            f.truncate(10000 * 3073)
            f.seek(7 * 3073)
            f.write(bytes([4]) + bytes([255]) * 1024 + bytes(2048))
        x, y, indices = load_cifar10_binary(self.root, [7])
        self.assertEqual((1, 3, 32, 32), x.shape)
        self.assertEqual([4], y.tolist()); self.assertEqual([7], indices.tolist())
        self.assertEqual(1.0, float(x[0, 0, 0, 0])); self.assertEqual(0.0, float(x[0, 1, 0, 0]))
        with self.assertRaises(AdapterError): load_cifar10_binary(self.root, [7, 7])

    def test_cifar_c_severity_index_and_label_pairing(self):
        images = np.lib.format.open_memmap(self.root / 'gaussian_noise.npy', mode='w+',
                   dtype=np.uint8, shape=(50000,32,32,3))
        images[20007, 0, 0] = [255, 128, 0]; images.flush(); del images
        labels = np.zeros(10000, dtype=np.int64); labels[7] = 4
        np.save(self.root / 'labels.npy', labels)
        x, y, idx = load_cifar10c(self.root, 'gaussian_noise', 3, [7], [4])
        self.assertEqual([4], y.tolist()); self.assertEqual([7], idx.tolist())
        self.assertEqual(1.0, float(x[0, 0, 0, 0]))
        self.assertAlmostEqual(128/255, float(x[0, 1, 0, 0]), places=6)
        with self.assertRaises(AdapterError): load_cifar10c(self.root, 'gaussian_noise', 3, [7], [2])
        with self.assertRaises(AdapterError): load_cifar10c(self.root, '../labels', 3, [7])
        with self.assertRaises(AdapterError): load_cifar10c(self.root, 'gaussian_noise', 3.0, [7])

    def test_missing_model_dependencies_are_explicit(self):
        import importlib.util
        if importlib.util.find_spec('torch') is not None:
            self.skipTest('test applies to no-torch environment')
        weights = self.root / 'w.safetensors'; weights.write_bytes(b'not-read')
        spec = dict(factory=lambda:None,weights_path=str(weights),weights_format='safetensors',
                    model_version='v',logits_source='test',determinism='deterministic', production_mode='eval')
        with self.assertRaises(DependencyUnavailable): load_model(spec)

if __name__ == '__main__':
    unittest.main()
