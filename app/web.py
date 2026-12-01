"""Loopback-only, dependency-free browser UI for the isolated job launcher.

The UI never loads models or runs arbitrary commands. The caller must provide
``launcher(job_id)`` and ensure it exclusively invokes the
project's isolated runner. Jobs are selected by a single identifier from a server-configured directory;
request data never becomes shell code.
"""
from __future__ import annotations

import html
import json
import re
import secrets
import threading
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

_JOB_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_JOB_ID = re.compile(r"[0-9a-f]{32}\Z")
_MAX_POST = 4096
Launcher = Callable[[str], object]

_PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI 模型可信评测</title><style>
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#f4f6fb;color:#17233b;margin:0;padding:32px}
main{max-width:900px;margin:auto}h1{font-size:26px;margin:0 0 8px}p{line-height:1.6;color:#50617c}
.card{background:white;border:1px solid #dde4ef;border-radius:14px;padding:24px;margin-top:20px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}select,button{border-radius:8px;font-size:15px;padding:10px 14px}
select{border:1px solid #b9c6d8;min-width:270px;background:white}button{border:0;background:#284dcc;color:white;cursor:pointer}button:disabled{opacity:.5;cursor:default}
.note{font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #e5eaf2;text-align:left}code{overflow-wrap:anywhere}.ok{color:#14734d}.bad{color:#b02d36}a{color:#284dcc}
</style></head><body><main><h1>AI 模型可信评测</h1>
<p>选择本地已准备的评测任务，启动隔离评测并查看任务状态。数据及报告保存在本地。</p>
<section class="card"><h2>新建任务</h2><p class="note">任务及 input/job.json 需由操作人员事先放入任务目录；模型接入、类别确认与隔离要求以运行检查为准。</p>
<div class="row"><label for="config">评测任务</label><select id="config"><option>读取中…</option></select><button id="run" disabled>启动评测</button><button id="refresh" type="button">刷新</button></div>
<p id="message" role="status" aria-live="polite"></p></section>
<section class="card"><h2>任务记录</h2><p class="note">failed、partial 或 not_supported 不表示通过。报告只反映本次测试条件。</p><table><thead><tr><th>任务编号</th><th>评测任务</th><th>状态</th><th>输出</th></tr></thead><tbody id="jobs"></tbody></table></section>
</main><script nonce="__NONCE__">
const token=__TOKEN__;
const msg=document.getElementById('message'), select=document.getElementById('config'), run=document.getElementById('run');
async function load(){try{const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error('状态读取失败');const d=await r.json();
const prev=select.value;select.replaceChildren();for(const name of d.configs){const o=document.createElement('option');o.value=name;o.textContent=name;select.append(o)}
if(!d.configs.length){const o=document.createElement('option');o.textContent='未发现已准备的任务';select.append(o);run.disabled=true}else{if(d.configs.includes(prev))select.value=prev;run.disabled=false}
const body=document.getElementById('jobs');body.replaceChildren();for(const j of d.jobs){const tr=document.createElement('tr');for(const value of [j.id.slice(0,12),j.config,j.status]){const td=document.createElement('td');td.textContent=value;tr.append(td)}const td=document.createElement('td');
for(const f of j.outputs){const a=document.createElement('a');a.href='/api/jobs/'+j.id+'/'+encodeURIComponent(f);a.textContent=f;a.target='_blank';a.rel='noopener noreferrer';td.append(a,document.createTextNode(' '))}tr.append(td);body.append(tr)}
}catch(e){msg.textContent='读取状态失败，请检查本地服务。';msg.className='bad'}}
run.addEventListener('click',async()=>{run.disabled=true;msg.textContent='正在提交任务…';try{const r=await fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':token},body:JSON.stringify({job_id:select.value})});const d=await r.json();if(!r.ok)throw Error(d.error||'提交失败');msg.textContent='任务已提交：'+d.id.slice(0,12);msg.className='ok'}catch(e){msg.textContent=e.message;msg.className='bad'}finally{await load()}});
document.getElementById('refresh').addEventListener('click',load);load();setInterval(load,4000);
</script></body></html>'''

@dataclass
class _State:
    job_root: Path
    launcher: Launcher
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    jobs: dict[str, dict] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def configs(self) -> list[str]:
        """Enumerate direct job directories with a regular input/job.json."""
        found = []
        for job in self.job_root.iterdir():
            inp = job / 'input'
            cfg = inp / 'job.json'
            if (not _JOB_NAME.fullmatch(job.name) or job.is_symlink() or not job.is_dir()
                or inp.is_symlink() or not inp.is_dir() or cfg.is_symlink() or not cfg.is_file()):
                continue
            if job.resolve().parent == self.job_root and inp.resolve().parent == job.resolve():
                found.append(job.name)
        return sorted(found)

    def start(self, name: str) -> str:
        if not isinstance(name, str) or not _JOB_NAME.fullmatch(name) or name not in self.configs():
            raise ValueError('无效或不存在的任务。')
        submission_id = uuid.uuid4().hex
        with self.lock:
            self.jobs[submission_id] = {'id': submission_id, 'config': name, 'status': 'queued', 'outputs': [], '_dir': None}
        def worker():
            with self.lock:
                self.jobs[submission_id]['status'] = 'running'
            status, result_dir = 'failed', None
            try:
                result = self.launcher(name)
                if isinstance(result, dict):
                    nested = result.get('result')
                    # Only a clear result from the isolated runner is accepted.
                    status = nested.get('status') if isinstance(nested, dict) else result.get('status')
                    if status not in {'completed', 'partial', 'not_supported', 'failed'}:
                        status = 'failed'
                    job = self.job_root / name
                    runs = job / 'runs'
                    candidate = Path(result.get('output_dir', ''))
                    if (candidate.is_absolute() and not job.is_symlink() and not runs.is_symlink()
                        and not candidate.is_symlink() and candidate.is_dir()
                        and runs.resolve().parent == job.resolve()
                        and candidate.resolve().parent == runs.resolve()):
                        result_dir = candidate.resolve()
            except Exception:
                status = 'failed'
            outputs = []
            if result_dir is not None:
                for fname in ('report.html', 'result.json'):
                    item = result_dir / fname
                    if item.is_file() and not item.is_symlink() and item.resolve().parent == result_dir:
                        outputs.append(fname)
            with self.lock:
                self.jobs[submission_id].update(status=status, outputs=outputs, _dir=result_dir)
        threading.Thread(target=worker, name='web-job-'+submission_id[:8], daemon=True).start()
        return submission_id

class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, address: tuple[str, int], state: _State):
        if address[0] != '127.0.0.1':
            raise ValueError('仅允许绑定 127.0.0.1。')
        super().__init__(address, _Handler)
        self.state = state

class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = 'LocalEval/1.0'
    sys_version = ''

    def log_message(self, format, *args):
        # Avoid logging local paths, config values, tokens or user data.
        return

    def _guard_host(self) -> bool:
        port = self.server.server_port
        host = self.headers.get('Host', '')
        return host in {f'127.0.0.1:{port}', f'localhost:{port}'}

    def _send(self, code: int, data: bytes, mime: str, *, sandbox_html: bool = False, nonce: str = ''):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        if sandbox_html:
            self.send_header('Content-Security-Policy', "sandbox; default-src 'none'; style-src 'unsafe-inline'")
        elif nonce:
            self.send_header('Content-Security-Policy', f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, value: object):
        self._send(code, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self):
        if not self._guard_host():
            self._json(HTTPStatus.FORBIDDEN, {'error': '请求地址无效。'}); return
        path = urlsplit(self.path).path
        if path == '/':
            nonce = secrets.token_urlsafe(18)
            page = _PAGE.replace('__NONCE__', html.escape(nonce, quote=True)).replace('__TOKEN__', json.dumps(self.server.state.token))
            self._send(HTTPStatus.OK, page.encode(), 'text/html; charset=utf-8', nonce=nonce); return
        if path == '/api/state':
            state = self.server.state
            with state.lock:
                jobs = [{k:v for k,v in x.items() if not k.startswith('_')} for x in state.jobs.values()]
            self._json(HTTPStatus.OK, {'configs': state.configs(), 'jobs': jobs}); return
        parts = path.split('/')
        if len(parts) == 5 and parts[:3] == ['', 'api', 'jobs'] and _JOB_ID.fullmatch(parts[3]) and parts[4] in {'result.json', 'report.html'}:
            state = self.server.state
            with state.lock:
                job = state.jobs.get(parts[3])
                allowed = job is not None and parts[4] in job['outputs']
                result_dir = job.get('_dir') if job else None
            item = result_dir / parts[4] if result_dir else None
            if allowed and item is not None and not item.is_symlink() and item.is_file() and item.resolve().parent == result_dir:
                try:
                    with item.open('rb') as fh:
                        data = fh.read(8 * 1024 * 1024 + 1)
                    if len(data) > 8 * 1024 * 1024:
                        self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {'error': '报告文件过大，请在本地打开。'}); return
                    is_html = parts[4] == 'report.html'
                    self._send(HTTPStatus.OK, data, 'text/html; charset=utf-8' if is_html else 'application/json; charset=utf-8', sandbox_html=is_html)
                except OSError:
                    self._json(HTTPStatus.NOT_FOUND, {'error': '文件不可用。'})
                return
        self._json(HTTPStatus.NOT_FOUND, {'error': '资源不存在。'})

    def do_POST(self):
        if not self._guard_host() or urlsplit(self.path).path != '/api/jobs':
            self._json(HTTPStatus.FORBIDDEN, {'error': '请求无效。'}); return
        port = self.server.server_port
        origin = self.headers.get('Origin')
        if origin and origin not in {f'http://127.0.0.1:{port}', f'http://localhost:{port}'}:
            self._json(HTTPStatus.FORBIDDEN, {'error': '请求来源无效。'}); return
        supplied = self.headers.get('X-Local-Token', '')
        if not secrets.compare_digest(supplied, self.server.state.token):
            self._json(HTTPStatus.FORBIDDEN, {'error': '请求令牌无效。'}); return
        if self.headers.get_content_type() != 'application/json':
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {'error': '需要 JSON 请求。'}); return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > _MAX_POST: raise ValueError('请求大小无效。')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or set(body) != {'job_id'}: raise ValueError('请求字段无效。')
            job_id = self.server.state.start(body['job_id'])
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
            self._json(HTTPStatus.BAD_REQUEST, {'error': '配置无效或不可用。'}); return
        self._json(HTTPStatus.ACCEPTED, {'id': job_id})


def create_server(launcher: Launcher, job_root: Path | str, *, port: int = 0) -> _Server:
    """Build loopback-only UI around a caller-provided isolated job runner.

    ``launcher(job_id)`` MUST launch only through the isolated execution path.
    It returns a dict whose ``result.status`` is the actual worker status and
    whose optional ``output_dir`` is a run directory under that job's runs/.
    Unknown or exceptional outcomes are shown as failed, never as successful.
    """
    if not callable(launcher):
        raise TypeError('必须提供隔离执行回调。')
    root = Path(job_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('任务目录必须存在。')
    if not isinstance(port, int) or port < 0 or port > 65535:
        raise ValueError('端口无效。')
    return _Server(('127.0.0.1', port), _State(root, launcher))


def serve(launcher: Launcher, job_root: Path | str, *, port: int = 8765) -> None:
    """Run until interrupted; this module does not open firewall ports."""
    server = create_server(launcher, job_root, port=port)
    try:
        print(f'本地界面：http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()
    finally:
        server.server_close()
