# encoding: utf-8
#
"""Copy the lvmskyml sky-subtraction code into lvmdrp.

lvmdrp carries an unmodified copy of the lvmskyml package
(https://github.com/sdss/lvmskyml): the sky subtraction, and the steps that make
a new model, which README.md there describes.  Its tests are not copied.

The copy lives in python/lvmdrp/external/lvmskyml/ and must never be edited in
lvmdrp: fixes go into lvmskyml and are brought over by running this module again.
The files are taken from a git commit with `git archive`, so uncommitted changes
in the lvmskyml checkout are never copied.  The commit used is recorded in
python/lvmdrp/external/lvmskyml/SOURCE.

When the requirements in lvmskyml's pyproject.toml change, change setup.cfg too.
The models and data tables are not copied; they are in the calibration directory.

Usage:

    python -m lvmdrp.external.sync_lvmskyml /path/to/lvmskyml          # checked-out commit
    python -m lvmdrp.external.sync_lvmskyml /path/to/lvmskyml -r main  # a tag, branch or commit
"""

import argparse
import datetime
import io
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile


# what is copied, relative to the lvmskyml repository root
MEMBERS = ["LICENSE", "README.md", "src/lvmskyml"]

DEST = pathlib.Path(__file__).resolve().parent / "lvmskyml"


def git(repo, *args):
    """Run a git command in repo and return its stdout as text."""
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def sync(repo, ref, dest=DEST):
    """Replace dest with the lvmskyml files at ref; return the commit hash copied."""
    repo = pathlib.Path(repo).expanduser().resolve()
    commit = git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=tar", commit, *MEMBERS])

    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
            n_files = sum(1 for m in tar.getmembers() if m.isfile())
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(tmp, dest)

    (dest / "SOURCE").write_text(
        "Unmodified copy of the lvmskyml package -- DO NOT EDIT these files in lvmdrp.\n"
        "Change lvmskyml instead and run python -m lvmdrp.external.sync_lvmskyml again.\n"
        "\n"
        "repository:  https://github.com/sdss/lvmskyml\n"
        f"ref:         {ref}\n"
        f"commit:      {commit}\n"
        f"commit date: {git(repo, 'show', '-s', '--format=%ci', commit)}\n"
        f"subject:     {git(repo, 'show', '-s', '--format=%s', commit)}\n"
        f"copied:      {datetime.date.today().isoformat()}\n"
        f"files:       {', '.join(MEMBERS)}\n"
    )
    print(f"copied {n_files} files from lvmskyml {commit[:8]} ({ref}) to {dest}")
    return commit


def main():
    parser = argparse.ArgumentParser(description="Copy the lvmskyml sky-subtraction code into lvmdrp.")
    parser.add_argument("lvmskyml", help="path to a lvmskyml git checkout")
    parser.add_argument("-r", "--ref", default="HEAD", help="tag, branch or commit to copy (default: HEAD)")
    args = parser.parse_args()
    try:
        sync(args.lvmskyml, args.ref)
    except subprocess.CalledProcessError as e:
        sys.exit(f"git failed: {e}")


if __name__ == "__main__":
    main()
