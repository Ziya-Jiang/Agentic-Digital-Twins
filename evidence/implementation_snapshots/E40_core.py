from __future__ import annotations
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


class TwinError(RuntimeError):
    pass


def read(path):
    path = Path(path)
    if path.suffix.lower() in ('.yaml', '.yml'):
        import yaml
        return yaml.safe_load(path.read_text(encoding='utf-8'))
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.part')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(pending, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hash():
    return object_hash({p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT/'scripts').rglob('*.py'))})


def resolve(base, path):
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (Path(base)/p).resolve()


def contained(base, path):
    p = resolve(base, path)
    if not p.is_relative_to(Path(base).resolve()):
        raise TwinError(f'Path escapes output root: {path}')
    return p


def config(project):
    project = Path(project).resolve()
    candidates = [project/'project.yaml', project/'project.json']
    existing = [p for p in candidates if p.exists()]
    if len(existing) != 1:
        raise TwinError('Provide exactly one project.yaml or project.json in the project directory')
    cfg = read(existing[0])
    if cfg.get('schema_version') != 1:
        raise TwinError('Unsupported project schema; expected schema_version: 1')
    return cfg


@contextlib.contextmanager
def lock(project):
    """OS releases the lock on crashes; no stale lock deletion or PID guessing."""
    path = Path(project)/'runs'/'project.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                f.write(b'0'); f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        f.close()


def stage(project, name, inputs, options, execute, resume=True):
    files = {str(Path(p).resolve()): sha(p) for p in sorted(set(map(Path, inputs))) if p.is_file()}
    key = object_hash({'inputs': files, 'options': options, 'code': source_hash()})
    receipt = Path(project)/'runs'/f'{name}.json'
    if resume and receipt.exists():
        old = read(receipt)
        if old.get('key') == key and old.get('status') == 'passed' and all(
                (Path(project)/p).is_file() and sha(Path(project)/p) == h for p,h in old.get('outputs', {}).items()):
            print(f'{name}: cached', flush=True)
            return old
    rec = {'stage': name, 'key': key, 'status': 'running', 'started': time.time()}
    write(receipt, rec)
    try:
        outputs = execute()
        rec.update(status='passed', outputs={Path(p).resolve().relative_to(Path(project).resolve()).as_posix(): sha(p) for p in outputs}, finished=time.time())
    except Exception as e:
        rec.update(status='failed', error=str(e), finished=time.time()); write(receipt, rec)
        raise
    write(receipt, rec)
    print(f'{name}: passed', flush=True)
    return rec


def executable(name, cfg=None):
    supplied = (cfg or {}).get('executables', {}).get(name)
    if supplied:
        p = Path(os.path.expandvars(supplied)).expanduser()
        if p.is_file():
            return str(p.resolve())
        raise TwinError(f'Configured {name} does not exist: {p}')
    found = shutil.which(name)
    if found:
        return found
    if name == 'ffmpeg':
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if name == 'blender' and sys.platform == 'darwin':
        p = Path('/Applications/Blender.app/Contents/MacOS/Blender')
        if p.exists():
            return str(p)
    raise TwinError(f'{name} unavailable; set executables.{name} in project configuration')


def command(args, log, cwd=None):
    log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as f:
        result = subprocess.run(list(map(str, args)), cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise TwinError(f'Command exited {result.returncode}; see {log}')


def versions():
    out = {'python': sys.version.split()[0], 'platform': sys.platform}
    for name in ['numpy','scipy','open3d','opencv-python-headless','usd-core','Pillow','PyYAML','torch','isaaclab','lerobot']:
        try: out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: out[name] = None
    return out
