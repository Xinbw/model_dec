import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from app.cli import _job_directory, run_job

class CliTests(unittest.TestCase):
    def test_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                _job_directory(Path(root), '../outside')

    def test_worker_partial_never_marked_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inp=root/'job'/'input'; inp.mkdir(parents=True)
            (inp/'job.json').write_text('{}')
            def fake_runner(config):
                (config.output_dir/'result.json').write_text(json.dumps({'status':'partial'}))
                return SimpleNamespace(status='failed',exit_code=2)
            with patch('app.cli.run_in_sandbox', side_effect=fake_runner):
                result=run_job('job',job_root=root,image_id='sha256:'+'a'*64)
            self.assertEqual(result['result']['status'],'partial')

    def test_container_failure_overrides_forged_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inp=root/'job'/'input'; inp.mkdir(parents=True)
            (inp/'job.json').write_text('{}')
            def fake_runner(config):
                (config.output_dir/'result.json').write_text('{"status":"completed"}')
                return SimpleNamespace(status='failed',exit_code=2)
            with patch('app.cli.run_in_sandbox', side_effect=fake_runner):
                result=run_job('job',job_root=root,image_id='sha256:'+'a'*64)
            self.assertEqual(result['result']['status'],'failed')

if __name__ == '__main__':
    unittest.main()
