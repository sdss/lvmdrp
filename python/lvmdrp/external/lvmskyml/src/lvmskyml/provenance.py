"""Identity of files and of the code."""

import hashlib
import subprocess
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def file_record(paths):
    """Identity of input files: size, and SHA-256 (16 hex) below 1 GB or the modification time above it."""
    out = {}
    for p in map(Path, paths):
        st = p.resolve().stat()
        out[p.name] = {'bytes': st.st_size} | (
            {'sha256_16': sha256(p)[:16]} if st.st_size < 1e9 else {'mtime': int(st.st_mtime)})
    return out


def code_hashes():
    """SHA-256 of every module of the package, by path inside it."""
    return {str(p.relative_to(PACKAGE)): sha256(p) for p in sorted(PACKAGE.rglob('*.py'))}


def git_revision():
    """Commit of the source checkout, or None for an installed copy."""
    git = ['git', '-C', str(PACKAGE)]
    try:
        run = lambda *a: subprocess.run([*git, *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
        if Path(run('rev-parse', '--show-toplevel')).resolve() != PACKAGE.parents[1]:
            return None  # the package lies inside another repository
        return dict(commit=run('rev-parse', 'HEAD'),
                    tracked_changes=bool(run('status', '--porcelain', '--untracked-files=no')))
    except (OSError, subprocess.CalledProcessError):
        return None
