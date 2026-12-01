"""Host-side control: no model loading or inference outside the sandbox."""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

from app.sandbox import SandboxConfig, SandboxError, SandboxUnavailable, run_in_sandbox

_JOB_ID = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")


def _job_directory(root: Path, job_id: str) -> Path:
    if not _JOB_ID.fullmatch(job_id):
        raise ValueError("job_id 只能包含英文字母、数字、下划线和连字符，长度 1–64")
    root = root.resolve(strict=True)
    path = (root / job_id).resolve(strict=True)
    if path.parent != root or not path.is_dir():
        raise ValueError("任务目录不在指定工作目录内")
    input_path = path / "input"
    if input_path.is_symlink() or not input_path.is_dir() or not (input_path / "job.json").is_file():
        raise ValueError("需要真实 input 目录和 input/job.json")
    if (input_path / "job.json").is_symlink():
        raise ValueError("job.json 不能是符号链接")
    return path


def run_job(job_id: str, *, job_root: Path, image_id: str, timeout_seconds: int = 3600) -> dict:
    """Launch an approved local image only; missing isolation is a hard failure."""
    job = _job_directory(job_root, job_id)
    output_root = job / "runs"
    if output_root.is_symlink():
        raise ValueError("runs 目录不能是符号链接")
    output_root.mkdir(exist_ok=True, mode=0o700)
    if not output_root.is_dir():
        raise ValueError("runs 必须为目录")
    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    out = output_root / run_id
    out.mkdir(mode=0o700)
    conf = SandboxConfig(image_id=image_id, input_dir=job / "input", output_dir=out, timeout_seconds=timeout_seconds)
    result = run_in_sandbox(conf)
    # Container exit status is not equivalent to an evaluation result. The
    # worker's report may be partial, unavailable, or malformed. Do not emit
    # untrusted worker stdout/stderr, which may contain private data.
    container_status = result.status
    report_path = out / "result.json"
    state = "failed"
    reason = "worker result is missing or invalid"
    if report_path.is_file() and not report_path.is_symlink():
        try:
            if report_path.stat().st_size > 10 * 1024 * 1024:
                raise ValueError("worker report exceeds maximum size")
            with report_path.open("r", encoding="utf-8") as fh:
                report = json.load(fh)
            if not isinstance(report, dict):
                raise ValueError("worker report must be a JSON object")
            state = report.get("status", "failed")
            if state not in {"completed", "partial", "failed", "not_supported", "not_executed"}:
                state = "failed"
                reason = "worker returned an unknown status"
            else:
                reason = "see local report for details"
                if state == "completed" and container_status != "completed":
                    state = "failed"
                    reason = "worker reported completion but container exited unsuccessfully"
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            state = "failed"
    return {"job_id": job_id, "run_id": run_id, "output_dir": str(out),
            "result": {"status": state, "container_status": container_status,
                       "exit_code": result.exit_code, "reason": reason, "image_id": image_id}}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="AI 可信评测（仅通过隔离容器运行模型）")
    parser.add_argument("--jobs-root", type=Path, default=Path("./jobs"))
    parser.add_argument("--image-id", default=os.environ.get("AI_TRUST_IMAGE_ID", ""))
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("run",help="执行已有任务")
    p.add_argument("job_id")
    p.add_argument("--timeout",type=int,default=3600)
    p=sub.add_parser("web",help="启动仅限本机的界面")
    p.add_argument("--port",type=int,default=8765)
    args=parser.parse_args(argv)
    try:
        if not args.image_id:
            raise ValueError("需提供已审查本地镜像 ID（sha256:...），通过 --image-id 或 AI_TRUST_IMAGE_ID")
        if args.command=="run":
            result=run_job(args.job_id,job_root=args.jobs_root,image_id=args.image_id,timeout_seconds=args.timeout)
            print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
            return 0 if result["result"].get("status")=="completed" else 1
        from app.web import serve
        root=args.jobs_root.resolve(strict=True)
        def launch(job_id):
            return run_job(job_id,job_root=root,image_id=args.image_id)
        serve(launch,root,port=args.port)
        return 0
    except (ValueError, FileNotFoundError, SandboxUnavailable, SandboxError) as exc:
        print(json.dumps({"status":"failed","reason":str(exc)},ensure_ascii=False),file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
