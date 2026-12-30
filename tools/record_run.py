"""在本机锁定分析代码、协议和输入指纹，独立留存每次运行及其退出状态。"""

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _digest(path: Path) -> str:
    """流式计算文件摘要，不把原始数据复制到源码快照。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(paths: list[Path]) -> dict[str, str]:
    """对登记文件和整个输入目录核验文件集合，能发现增删。"""
    items = {}
    for path in paths:
        if not path.exists():
            raise ValueError(f"无法核验指纹，缺少 {path.name}")
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if file.is_file():
                items[str(file)] = _digest(file)
    return items


def _snapshot(root: Path, protocol: Path) -> None:
    """仅收录研究入口、实现、配置与公开汇总，其他数据留在明确登记的输入处。"""
    dest = root / "snapshot"
    sources = {ROOT / name for name in ("pyproject.toml", "uv.lock", ".python-version")}
    # 只纳入适配器会读取的固定技术清单，规避将原始明细一并打包。
    sources.add(ROOT / "benches/watermelon/review.json")
    sources.add(ROOT / "benches/iep/sources.json")
    for folder in ("src", "tools", "methods", "benches"):
        for path in (ROOT / folder).rglob("*"):
            rel = path.relative_to(ROOT)
            if set(rel.parts) & {"raw", "fates", ".venv", "__pycache__"}:
                continue
            if folder != "src" and "data" in rel.parts:
                continue
            if path.suffix in {".py", ".toml", ".css", ".js", ".html", ".sha256"} or (
                path.parent.name == "results" and path.suffix in {".json", ".tsv"}
            ):
                sources.add(path)
    for source in sorted(sources):
        target = dest / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        target.chmod(0o444)
    shutil.copyfile(protocol, root / "protocol.md")
    (root / "protocol.md").chmod(0o444)


def _save(path: Path, value: object) -> None:
    """先写临时文件再一次替换，避免把中断的状态写成成功。"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def _sealed(root: Path) -> dict[str, str]:
    """用快照内部相对路径保存指纹，使副本可移到另一台机器复核。"""
    files = _files([root / "snapshot", root / "protocol.md"])
    return {str(Path(p).relative_to(root)): h for p, h in files.items()}


def _utc() -> str:
    """跨时区按 UTC 比较锁定、运行和结束的时刻。"""
    return datetime.now(UTC).isoformat()


def record(runs: Path, name: str, protocol: Path, inputs: list[Path], command: list[str]) -> int:
    """以独占编号创建运行副本，执行本机命令并复核输入、输出及源码。"""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or not command:
        raise ValueError("需要有效的运行编号和命令。")
    root = runs.resolve() / name
    root.mkdir(parents=True, mode=0o700)
    out = root / "outputs"
    out.mkdir()
    _snapshot(root, protocol)
    paths = [p.resolve(strict=True) for p in inputs]
    before = _files(paths)
    src = _sealed(root)
    env = {**os.environ, **dict.fromkeys(_THREADS, "1")}
    env["PYTHONPATH"] = os.pathsep.join(map(str, [root / "snapshot/src", root / "snapshot"]))
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1")
    env["MPLCONFIGDIR"] = str(root / "matplotlib")
    args = [
        item.replace("@python", sys.executable)
        .replace("@out", str(out))
        .replace("@root", str(ROOT))
        for item in command
    ]
    manifest = {
        "utc": _utc(),
        "name": name,
        "command": command,
        "invocation": args,
        "inputs": [str(p) for p in paths],
        "data": before,
        "source": src,
        "python": sys.version,
        "platform": platform.platform(),
        "threads": {key: env[key] for key in _THREADS},
        "packages": {p.name: p.version for p in metadata.distributions()},
        "seeds": "protocol.md and locked scripts",
    }
    _save(root / "lock.json", manifest)
    (root / "lock.json").chmod(0o444)
    lock = _digest(root / "lock.json")
    status = root / "status.json"
    _save(status, {"state": "running", "pid": os.getpid(), "lock": lock})
    start = time.monotonic()
    start_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    code = 1
    error = ""
    products = {}
    try:
        with (root / "run.log").open("wb") as log:
            res = subprocess.run(
                args,
                cwd=root / "snapshot",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        code = res.returncode
        products = _files([out])
        if code == 0:
            if not products or not any(Path(p).stat().st_size for p in products):
                raise ValueError("没有可用的运行产物。")
            if (
                before != _files(paths)
                or src != _sealed(root)
                or _digest(root / "lock.json") != lock
            ):
                raise ValueError("运行期间输入或锁定文件的指纹变化。")
    except BaseException as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        error = repr(exc)
        raise
    finally:
        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        _save(
            status,
            {
                "state": "complete" if code == 0 else "failed",
                "exit": code,
                "error": error,
                "utc": _utc(),
                "elapsed_s": time.monotonic() - start,
                "cpu_s": used.ru_utime + used.ru_stime - start_cpu.ru_utime - start_cpu.ru_stime,
                "rss_mib": used.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024),
                "lock": lock,
                "outputs": {str(Path(p).relative_to(root)): h for p, h in products.items()},
            },
        )
    return code


def verify(root: Path) -> None:
    """确认运行已正常退出，现存输入、锁文件和结果与验收时完全一致。"""
    root = root.resolve()
    status = json.loads((root / "status.json").read_text())
    if status["state"] != "complete" or status["exit"] != 0:
        raise ValueError("运行未完成，禁止复用。")
    lock = root / "lock.json"
    if _digest(lock) != status["lock"]:
        raise ValueError("锁文件指纹不符。")
    manifest = json.loads(lock.read_text())
    results = {str(Path(p).relative_to(root)): h for p, h in _files([root / "outputs"]).items()}
    if (
        _sealed(root) != manifest["source"]
        or results != status["outputs"]
        or _files(list(map(Path, manifest["inputs"]))) != manifest["data"]
    ):
        raise ValueError("源码、输入或产物的指纹不符。")


def main() -> None:
    """用双横线隔开记录参数与研究命令，或只核验指定编号。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--runs", type=Path, default=ROOT / "out/persistent/runs")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--verify", action="store_true")
    command = []
    argv = sys.argv[1:]
    if "--" in argv:
        command = argv[argv.index("--") + 1 :]
        argv = argv[: argv.index("--")]
    args = parser.parse_args(argv)
    if args.verify:
        verify(args.runs / args.name)
        print(f"{args.name} 已核验。")
    elif args.protocol and command:
        sys.exit(record(args.runs, args.name, args.protocol, args.input, command))
    else:
        parser.error("需要 --protocol 和 -- 命令，或 --verify。")


if __name__ == "__main__":
    main()
