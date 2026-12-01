"""Fail-closed Docker runner for one evaluation worker.

The image must be reviewed and built locally ahead of time.  Pinning an image
ID proves identity, not trust.  This module never falls back to host execution.
The image must install ``app.worker`` into site-packages, because Python runs
in isolated mode (``-I``).  A container is not a security proof and shares the
host kernel (and any exposed GPU drivers); use a stronger boundary where needed.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import uuid
from dataclasses import dataclass, field
from typing import Any


class SandboxError(RuntimeError):
    """The safe container could not be created, verified, run, or removed."""


class SandboxUnavailable(SandboxError):
    """Docker or a mandatory kernel/daemon security capability is unavailable."""


class SandboxTimeout(SandboxError):
    """Worker exceeded its deadline; its container was forcibly removed."""


@dataclass(frozen=True)
class SandboxConfig:
    # A local image ID, not a mutable tag, registry reference or remote URL.
    image_id: str
    input_dir: Path
    output_dir: Path
    timeout_seconds: int = 600
    memory_bytes: int = 4 * 1024**3
    cpus: float = 2.0
    pids_limit: int = 128
    output_file_limit_bytes: int = 1024**3
    uid: int = field(default_factory=os.getuid)
    gid: int = field(default_factory=os.getgid)
    docker_socket: Path = Path('/var/run/docker.sock')


@dataclass(frozen=True)
class SandboxResult:
    status: str
    exit_code: int
    # These values may contain private information: do not publish by default.
    stdout: str
    stderr: str
    image_id: str
    container_id: str

    def to_dict(self) -> dict[str, Any]:
        """Execution status only; stdout/stderr are deliberately discarded."""
        return {'status': self.status, 'exit_code': self.exit_code,
                'stdout': self.stdout, 'stderr': self.stderr,
                'image_id': self.image_id, 'container_id': self.container_id}


_IMAGE_RE = re.compile(r'^sha256:[0-9a-f]{64}$')
_CONTAINER_RE = re.compile(r'^[0-9a-f]{12,64}$')
_MAX_CAPTURE = 65536


def _is_ancestor(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _bind_dir(path: Path, label: str) -> Path:
    """Resolve directories before building Docker --mount options."""
    p = Path(path)
    if not p.is_absolute():
        raise SandboxError(f'{label} must be an absolute path')
    try:
        p = p.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SandboxError(f'{label} does not exist or cannot be resolved') from exc
    if not p.is_dir():
        raise SandboxError(f'{label} must be an existing directory')
    if any(ch in str(p) for ch in (',', '\n', '\r', '\x00')):
        raise SandboxError(f'{label} contains a character invalid for Docker mounts')
    # Never expose OS configuration, devices, process info, runtime sockets, or
    # a parent directory of any of these. The user is still responsible for
    # placing only authorized files within an explicitly selected input folder.
    forbidden = tuple(Path(x) for x in ('/proc', '/sys', '/dev', '/etc', '/run', '/var/run'))
    for sensitive in forbidden:
        try:
            sensitive = sensitive.resolve(strict=False)
        except OSError:
            pass
        if _is_ancestor(p, sensitive) or _is_ancestor(sensitive, p):
            raise SandboxError(f'{label} overlaps a forbidden system path')
    return p


def _has_nested_mount(root: Path) -> bool:
    """Reject submounts: recursive read-only bind semantics vary by kernel."""
    try:
        lines = Path('/proc/self/mountinfo').read_text(encoding='utf-8').splitlines()
    except OSError as exc:
        raise SandboxUnavailable('cannot inspect host mount table') from exc
    # mountinfo escapes blanks/tab/newline/backslash as octal sequences.
    def unescape(s: str) -> str:
        return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), s)
    for line in lines:
        parts = line.split(' ')
        if len(parts) < 5:
            raise SandboxUnavailable('invalid host mount table')
        mountpoint = Path(unescape(parts[4]))
        if mountpoint != root and _is_ancestor(root, mountpoint):
            return True
    return False


def _check_config(config: SandboxConfig) -> tuple[Path, Path, Path]:
    if not _IMAGE_RE.fullmatch(config.image_id):
        raise SandboxError('image_id must be a reviewed local sha256 image ID')
    if not isinstance(config.uid, int) or not isinstance(config.gid, int) or config.uid <= 0 or config.gid <= 0:
        raise SandboxError('container uid and gid must be non-root positive integers')
    if not isinstance(config.timeout_seconds, int) or not 1 <= config.timeout_seconds <= 86400:
        raise SandboxError('timeout_seconds must be an integer in [1,86400]')
    if not isinstance(config.memory_bytes, int) or config.memory_bytes < 128 * 1024**2:
        raise SandboxError('memory limit must be at least 128 MiB')
    if not isinstance(config.pids_limit, int) or not 1 <= config.pids_limit <= 4096:
        raise SandboxError('pids_limit must be in [1,4096]')
    if not isinstance(config.output_file_limit_bytes, int) or config.output_file_limit_bytes < 1:
        raise SandboxError('output_file_limit_bytes must be a positive integer')
    if not isinstance(config.cpus, (float, int)) or not math.isfinite(config.cpus) or not 0.1 <= config.cpus <= 256:
        raise SandboxError('cpus must be finite and in [0.1,256]')
    inp, out = _bind_dir(config.input_dir, 'input_dir'), _bind_dir(config.output_dir, 'output_dir')
    if _is_ancestor(inp, out) or _is_ancestor(out, inp):
        raise SandboxError('input_dir and output_dir must not overlap')
    if _has_nested_mount(inp) or _has_nested_mount(out):
        raise SandboxError('nested mount points are not allowed in input or output')
    job = inp / 'job.json'
    if job.is_symlink() or not job.is_file() or job.stat().st_size > 1024 * 1024:
        raise SandboxError('input_dir must contain a regular non-symlink job.json at most 1 MiB')
    if not os.access(inp, os.R_OK | os.X_OK) or not os.access(job, os.R_OK):
        raise SandboxError('input directory or job.json is not readable by the launcher')
    # The requested container UID is deliberately the launcher's identity so
    # local bind output permissions are checkable. Daemon userns mappings can
    # differ: if they do, worker I/O fails and the run is not successful.
    if config.uid != os.getuid() or config.gid != os.getgid():
        raise SandboxError('uid/gid must match the non-root launcher for bind permission diagnosis')
    if not os.access(out, os.W_OK | os.X_OK):
        raise SandboxError('output_dir is not writable and searchable by the non-root launcher')
    mode = out.stat().st_mode
    if not stat.S_ISDIR(mode):
        raise SandboxError('output_dir must be a directory')
    try:
        sock = Path(config.docker_socket).resolve(strict=True)
        if not stat.S_ISSOCK(sock.stat().st_mode):
            raise SandboxUnavailable('Docker socket is not a local Unix socket')
    except OSError as exc:
        raise SandboxUnavailable('local Docker Unix socket is unavailable') from exc
    return inp, out, sock


def _command(docker: str, socket: Path, args: list[str], *, timeout: int, capture: bool = True) -> subprocess.CompletedProcess[str]:
    # An explicit unix socket prevents DOCKER_HOST/contexts from redirecting
    # model files to a remote host. Never invoke a shell or request elevation.
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': os.environ.get('HOME', '/')}
    try:
        return subprocess.run([docker, '--host', f'unix://{socket}', *args],
                              stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                              stderr=subprocess.PIPE if capture else subprocess.DEVNULL,
                              text=True, timeout=timeout, check=False, env=env)
    except FileNotFoundError as exc:
        raise SandboxUnavailable('Docker executable not found') from exc
    except subprocess.TimeoutExpired as exc:
        raise SandboxTimeout('Docker command timed out') from exc
    except OSError as exc:
        raise SandboxUnavailable(f'cannot execute Docker: {exc}') from exc


def _mandatory_daemon_checks(docker: str, sock: Path, image_id: str) -> None:
    info = _command(docker, sock, ['info', '--format', '{{json .}}'], timeout=20)
    if info.returncode:
        raise SandboxUnavailable('Docker daemon is unavailable or permission denied')
    try:
        details = json.loads(info.stdout)
    except json.JSONDecodeError as exc:
        raise SandboxUnavailable('cannot validate Docker security options') from exc
    if not isinstance(details, dict):
        raise SandboxUnavailable('invalid Docker daemon capabilities')
    opts = details.get('SecurityOptions')
    if not isinstance(opts, list) or not any(str(x) in ('name=seccomp,profile=default', 'name=seccomp,profile=builtin') for x in opts):
        raise SandboxUnavailable('Docker daemon does not report an enabled default seccomp profile')
    for capability in ('MemoryLimit', 'SwapLimit', 'CPUCfsQuota', 'PidsLimit'):
        if details.get(capability) is not True:
            raise SandboxUnavailable(f'Docker cannot confirm required resource control: {capability}')
    image = _command(docker, sock, ['image', 'inspect', '--format', '{{.Id}}', image_id], timeout=20)
    if image.returncode or image.stdout.strip() != image_id:
        raise SandboxUnavailable('reviewed pinned image is not available locally; automatic pulls are forbidden')


def _create_args(c: SandboxConfig, inp: Path, out: Path, name: str) -> list[str]:
    return [
        'create', '--pull=never', '--name', name,
        '--network=none', '--read-only', '--user', f'{c.uid}:{c.gid}',
        '--cap-drop=ALL', '--security-opt=no-new-privileges=true',
        '--pids-limit', str(c.pids_limit), '--memory', str(c.memory_bytes),
        '--memory-swap', str(c.memory_bytes), '--cpus', str(c.cpus),
        '--ulimit', 'nofile=1024:1024',
        '--ulimit', f'fsize={c.output_file_limit_bytes}:{c.output_file_limit_bytes}',
        '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=268435456',
        '--mount', f'type=bind,src={inp},dst=/work/input,readonly',
        '--mount', f'type=bind,src={out},dst=/work/output',
        '--env', 'AI_TRUST_ISOLATED_WORKER=1', '--workdir', '/',
        '--entrypoint', '/usr/local/bin/python', c.image_id,
        '-I', '-m', 'app.worker', '/work/input/job.json', '/work/output',
    ]


def _verify_container(data: Any, c: SandboxConfig, inp: Path, out: Path) -> None:
    try:
        info = data[0]
        host = info['HostConfig']
        cfg = info['Config']
        if host.get('NetworkMode') != 'none' or host.get('ReadonlyRootfs') is not True:
            raise ValueError('network or root filesystem policy not active')
        if host.get('Privileged') is not False or (host.get('CapAdd') or []):
            raise ValueError('privileged or added capabilities')
        if 'ALL' not in (host.get('CapDrop') or []):
            raise ValueError('capability dropping not active')
        if not any(str(o) in ('no-new-privileges', 'no-new-privileges=true') for o in (host.get('SecurityOpt') or [])):
            raise ValueError('no-new-privileges not active')
        if any('unconfined' in str(o) for o in (host.get('SecurityOpt') or [])):
            raise ValueError('unconfined security profile')
        if host.get('Devices') or host.get('DeviceRequests'):
            raise ValueError('unexpected device access')
        if cfg.get('User') != f'{c.uid}:{c.gid}':
            raise ValueError('container identity differs from intended non-root user')
        if cfg.get('Entrypoint') != ['/usr/local/bin/python'] or cfg.get('Cmd') != ['-I', '-m', 'app.worker', '/work/input/job.json', '/work/output']:
            raise ValueError('worker entrypoint mismatch')
        if info.get('Image') != c.image_id:
            raise ValueError('container image does not match pinned image ID')
        if host.get('Memory') != c.memory_bytes or host.get('MemorySwap') != c.memory_bytes:
            raise ValueError('memory limits not active')
        if host.get('PidsLimit') != c.pids_limit:
            raise ValueError('process limit not active')
        if host.get('NanoCpus') != int(c.cpus * 1_000_000_000):
            raise ValueError('CPU limit not active')
        mounts = info.get('Mounts') or []
        expected = {('/work/input', str(inp), False), ('/work/output', str(out), True)}
        actual = {(m.get('Destination'), m.get('Source'), m.get('RW')) for m in mounts}
        if len(mounts) != 2 or actual != expected:
            raise ValueError('unexpected, missing, or writable input mount')
        tmpfs = (host.get('Tmpfs') or {}).get('/tmp', '')
        if not isinstance(tmpfs, str) or not {'rw', 'noexec', 'nosuid', 'nodev', 'size=268435456'}.issubset(set(tmpfs.split(','))):
            raise ValueError('restricted /tmp not configured')
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise SandboxError(f'container safety inspection failed: {exc}') from exc


def run_in_sandbox(config: SandboxConfig) -> SandboxResult:
    """Run trusted installed worker in a verified, networkless Docker container.

    The Docker daemon and image are part of the trusted computing base. Any
    custom adapter code inside input is untrusted and can read the input mount
    and write the output mount: no claim is made that sensitive data is safe to
    expose to a malicious model. If any requirement is unavailable, raise;
    there is no subprocess/unsandboxed fallback. The caller should map such
    failures to a visible failed/not_supported task state.
    """
    inp, out, sock = _check_config(config)
    docker = shutil.which('docker')
    if not docker:
        raise SandboxUnavailable('Docker executable is unavailable; execution refused')
    _mandatory_daemon_checks(docker, sock, config.image_id)
    name = 'ai-trust-' + uuid.uuid4().hex
    try:
        created = _command(docker, sock, _create_args(config, inp, out, name), timeout=60)
    except SandboxTimeout:
        # Creation may have succeeded after the client timed out. Attempt to
        # remove by our random name before raising; the model was not started.
        _command(docker, sock, ['rm', '-f', '-v', name], timeout=30)
        raise
    if created.returncode:
        raise SandboxError('Docker container creation failed: ' + created.stderr[-2000:])
    cid = created.stdout.strip()
    if not _CONTAINER_RE.fullmatch(cid):
        # Use the generated name to remove an ambiguously-created container.
        _command(docker, sock, ['rm', '-f', '-v', name], timeout=30)
        raise SandboxError('Docker returned an invalid container ID')
    try:
        inspect = _command(docker, sock, ['inspect', cid], timeout=30)
        if inspect.returncode:
            raise SandboxError('could not inspect container security settings')
        try:
            _verify_container(json.loads(inspect.stdout), config, inp, out)
        except json.JSONDecodeError as exc:
            raise SandboxError('invalid Docker inspect output') from exc
        # Untrusted worker output may contain secrets or be unbounded. Discard
        # its stdout/stderr and read only explicitly permitted result files.
        run = _command(docker, sock, ['start', '-a', cid], timeout=config.timeout_seconds, capture=False)
        return SandboxResult(status='completed' if run.returncode == 0 else 'failed',
                             exit_code=run.returncode, stdout='', stderr='', image_id=config.image_id,
                             container_id=cid)
    finally:
        cleanup = _command(docker, sock, ['rm', '-f', '-v', cid], timeout=30)
        if cleanup.returncode:
            raise SandboxError('container cleanup failed; inspect the local Docker daemon')
