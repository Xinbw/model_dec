from __future__ import annotations

import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from app.web import create_server


class WebTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'jobs'
        self.root.mkdir()
        job = self.root / 'demo' / 'input'
        job.mkdir(parents=True)
        (job / 'job.json').write_text('{}', encoding='utf8')
        self.invocations = []
        def launch(name):
            self.invocations.append(name)
            output = self.root / name / 'runs' / 'one'
            output.mkdir(parents=True, exist_ok=True)
            (output / 'report.html').write_text('<script>alert(1)</script>', encoding='utf8')
            (output / 'result.json').write_text('{"status":"partial"}', encoding='utf8')
            return {'result': {'status': 'partial'}, 'output_dir': str(output)}
        self.server = create_server(launch, self.root)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def post(self, job='demo', token=True, origin=None):
        headers={'Content-Type': 'application/json'}
        if token: headers['X-Local-Token']=self.server.state.token
        if origin: headers['Origin']=origin
        return self.req('POST','/api/jobs',json.dumps({'job_id':job}),headers)

    def test_job_list_and_partial_result(self):
        status,_,data=self.req('GET','/api/state')
        self.assertEqual(status,200)
        self.assertEqual(json.loads(data)['configs'],['demo'])
        status,_,data=self.post()
        self.assertEqual(status,202)
        identifier=json.loads(data)['id']
        for _ in range(100):
            status,_,data=self.req('GET','/api/state')
            item=json.loads(data)['jobs'][0]
            if item['status'] not in ('running','queued'): break
            time.sleep(0.01)
        self.assertEqual(item['status'],'partial')
        self.assertEqual(self.invocations,['demo'])
        self.assertEqual(set(item['outputs']),{'report.html','result.json'})
        self.assertNotIn('_dir',item)
        status,headers,_=self.req('GET',f'/api/jobs/{identifier}/report.html')
        self.assertEqual(status,200)
        self.assertIn('sandbox',headers['Content-Security-Policy'])
        self.assertIn("default-src 'none'",headers['Content-Security-Policy'])

    def test_reject_csrf_host_and_invalid_job(self):
        self.assertEqual(self.post(token=False)[0],403)
        self.assertEqual(self.post(origin='http://evil.example')[0],403)
        self.assertEqual(self.post(job='../demo')[0],400)
        self.assertEqual(self.post(job='other')[0],400)
        self.assertEqual(self.req('GET','/api/state',headers={'Host':'attacker.example'})[0],403)
        self.assertEqual(self.invocations,[])

    def test_invalid_launcher_status_is_failed(self):
        self.server.state.launcher=lambda name: {'result': {'status': 'surprising'}}
        self.assertEqual(self.post()[0],202)
        for _ in range(100):
            item=json.loads(self.req('GET','/api/state')[2])['jobs'][0]
            if item['status'] not in ('queued','running'): break
            time.sleep(.01)
        self.assertEqual(item['status'],'failed')

    def test_symlinked_job_not_listed(self):
        (self.root/'linked').symlink_to(self.root/'demo', target_is_directory=True)
        state=json.loads(self.req('GET','/api/state')[2])
        self.assertEqual(state['configs'],['demo'])
        self.assertEqual(self.post(job='linked')[0],400)


if __name__ == '__main__': unittest.main()
