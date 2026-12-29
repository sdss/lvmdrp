# encoding: utf-8
#
# calibset.py
"""Calibration sets: a new calibration directory built from an existing one, and the masters
an epoch's stage 1 needs linked into a reduction tree (sdss/lvmdrp#268, #272).

A calibration set is a directory laid out like $LVM_MASTER_DIR (``<epoch>/lvm-m*.fits``,
``pixelmasks/``, ``gaia_cache/``, ...). A new set is made of symbolic links to every file of
an existing one, with copies of the new files (masters rebuilt by a reduction, the flat-field
models) in place of their links, so that the existing set is never changed.
"""

import csv
import hashlib
import os
import shutil
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from lvmdrp import log

# the masters that stage 1 (the twilight flats) of a calibration epoch reads, per camera
STAGE1_MASTERS = ('bias', 'centroids', 'sigmas', 'model', 'wave', 'lsf')
CAMERAS = tuple(f'{c}{s}' for c in 'brz' for s in (1, 2, 3))
# the masters of an epoch that a reduction makes and a calibration set holds per epoch: the products
# that create-tag copies (run_calseq.tag_longterm_calibrations), per camera or, for the twilight
# flats, per channel. Pixel masks and pixel flats are not per epoch and are not copied.
EPOCH_MASTERS = ('bias', 'centroids', 'sigmas', 'counts', 'model', 'wave', 'lsf', 'fiberflat_twilight')
PER_CHANNEL = ('fiberflat_twilight',)
README = 'README.txt'
# the record of every file of a set (what each link points to, size, time, optional checksum),
# so that a change underneath the set (a master replaced in the source) can be found (sdss/lvmdrp#280)
MANIFEST = 'MANIFEST.csv'
MANIFEST_COLUMNS = ('path', 'type', 'target', 'size', 'mtime', 'md5')
# left out of the manifest: the set's own records, and the Gaia cache (large, only added to, shared)
MANIFEST_SKIP = (README, MANIFEST, 'gaia_cache')


def _md5(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def manifest_entries(set_dir: str, checksum: bool = False) -> Dict[str, Dict[str, str]]:
    """Describes every file of a calibration set as it is now.

    Args:
        set_dir: the calibration set.
        checksum: also compute the MD5 checksum of each file (reads every file once).

    Returns:
        {path relative to the set: {'type': 'link' or 'file', 'target': the file a link
        resolves to ('' for a file), 'size', 'mtime' (of the file itself, links followed;
        '' for a broken link), 'md5' ('' unless `checksum`)}}.
    """
    set_dir = os.path.abspath(set_dir)
    entries = {}
    for dirpath, dirnames, filenames in os.walk(set_dir):
        rel_dir = os.path.relpath(dirpath, set_dir)
        if rel_dir == os.curdir:
            dirnames[:] = [d for d in dirnames if d not in MANIFEST_SKIP]
        # linked directories are not walked: describe them as links
        names = filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]
        for name in names:
            rel = os.path.normpath(os.path.join(rel_dir, name))
            if rel in MANIFEST_SKIP:
                continue
            full = os.path.join(dirpath, name)
            is_link = os.path.islink(full)
            entry = {'type': 'link' if is_link else 'file', 'target': os.path.realpath(full) if is_link else '',
                     'size': '', 'mtime': '', 'md5': ''}
            if os.path.exists(full):
                st = os.stat(full)
                entry['size'], entry['mtime'] = str(st.st_size), f'{st.st_mtime:.3f}'
                if checksum and os.path.isfile(full):
                    entry['md5'] = _md5(full)
            entries[rel] = entry
    return entries


def unlink_records(set_dir: str) -> None:
    """Replaces links at README.txt and MANIFEST.csv of a calibration set by copies of the files.

    Sets made by earlier versions may have links there to the records of their source set,
    which would be overwritten when the records of this set are written.

    Args:
        set_dir: the calibration set.
    """
    for name in (README, MANIFEST):
        path = os.path.join(set_dir, name)
        if os.path.islink(path):
            target = os.path.realpath(path)
            os.remove(path)
            if os.path.isfile(target):
                shutil.copy2(target, path)


def write_manifest(set_dir: str, checksum: bool = False) -> int:
    """Writes MANIFEST.csv of a calibration set (see :func:`manifest_entries`); returns the number of rows."""
    entries = manifest_entries(set_dir, checksum=checksum)
    with open(os.path.join(set_dir, MANIFEST), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(MANIFEST_COLUMNS)
        for rel in sorted(entries):
            writer.writerow([rel] + [entries[rel][c] for c in MANIFEST_COLUMNS[1:]])
    return len(entries)


def read_manifest(set_dir: str) -> Optional[Dict[str, Dict[str, str]]]:
    """Reads MANIFEST.csv of a calibration set, or returns None if it has none."""
    path = os.path.join(set_dir, MANIFEST)
    if not os.path.isfile(path):
        return None
    with open(path, newline='') as f:
        return {row['path']: {c: row[c] for c in MANIFEST_COLUMNS[1:]} for row in csv.DictReader(f)}


def check_calibration_set(set_dir: str, checksum: bool = False) -> Optional[Dict[str, List[str]]]:
    """Compares a calibration set with its manifest.

    A file counts as changed if a link now points elsewhere, or its size or time
    differs, or (with `checksum`, where the manifest has one) its checksum differs.

    Args:
        set_dir: the calibration set.
        checksum: compare checksums too, where the manifest has them.

    Returns:
        None if the set has no manifest; otherwise {'changed', 'missing' (in the manifest,
        gone or a broken link now), 'added' (not in the manifest)}: lists of paths
        relative to the set, all empty if nothing changed.
    """
    recorded = read_manifest(set_dir)
    if recorded is None:
        return None
    want_md5 = checksum and any(e['md5'] for e in recorded.values())
    now = manifest_entries(set_dir, checksum=want_md5)
    result = {'changed': [], 'missing': [], 'added': sorted(set(now) - set(recorded))}
    for rel, old in sorted(recorded.items()):
        new = now.get(rel)
        if new is None or (old['size'] and not new['size']):
            result['missing'].append(rel)
            continue
        keys = ['type', 'target', 'size', 'mtime'] + (['md5'] if want_md5 and old['md5'] else [])
        if any(old[k] != new[k] for k in keys):
            result['changed'].append(rel)
    return result


def default_source_dir() -> str:
    """The standard calibration set, $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib."""
    return os.path.join(os.getenv('SAS_BASE_DIR', ''), 'sdsswork', 'lvm', 'sandbox', 'calib')


def stage1_calib_dir(drpver: str, epoch: int) -> str:
    """Where stage 1 of an epoch reads its masters and writes its twilight flats:
    ``redux/<drpver>/0011XX/11111/<epoch>/calib``."""
    from lvmdrp import path
    return os.path.dirname(path.full('lvm_master', drpver=drpver, tileid=11111, mjd=int(epoch),
                                     kind='mbias', camera='b1'))


def stage1_flat(drpver: str, epoch: int, channel: str) -> str:
    """The stage-1 master twilight flat of an epoch and channel in the `drpver` tree."""
    from lvmdrp import path
    return path.full('lvm_master', drpver=drpver, tileid=11111, mjd=int(epoch),
                     kind='mfiberflat_twilight', camera=channel)


def _link(src: str, dst: str) -> None:
    """Points `dst` at `src`, replacing an earlier link but never a real file."""
    if os.path.islink(dst):
        os.remove(dst)
    elif os.path.exists(dst):
        raise FileExistsError(f'{dst} is a file, not a link; not replaced')
    os.symlink(src, dst)


def link_epoch_masters(calib_dir: str, drpver: str, epoch: int,
                       dry_run: bool = False) -> Tuple[int, List[str]]:
    """Links the masters that stage 1 of an epoch needs from a calibration set into the reduction tree.

    Stage 1 (``create_twilight_fiberflats``) reads its masters from the tree of the
    reduction (``redux/<drpver>/0011XX/11111/<epoch>/calib``), not from the calibration
    set, so they are linked there first: bias, centroids, sigmas, model, wave and lsf of
    the 9 cameras, and the pixel masks.

    Args:
        calib_dir: the calibration set to link from.
        drpver: the version label of the reduction tree.
        epoch: the calibration epoch.
        dry_run: report what would be linked, link nothing.

    Returns:
        The number of masters linked and the list of those missing in `calib_dir`.
    """
    out = stage1_calib_dir(drpver, epoch)
    root = os.path.dirname(os.path.dirname(out))
    missing, n = [], 0
    if not dry_run:
        os.makedirs(out, exist_ok=True)
        masks = os.path.join(root, 'pixelmasks')
        if not os.path.lexists(masks):
            os.symlink(os.path.join(calib_dir, 'pixelmasks'), masks)
    for kind in STAGE1_MASTERS:
        for cam in CAMERAS:
            name = f'lvm-m{kind}-{cam}.fits'
            src = os.path.join(calib_dir, str(epoch), name)
            if not os.path.exists(src):
                missing.append(src)
                continue
            if not dry_run:
                _link(src, os.path.join(out, name))
            n += 1
    log.info(f'epoch {epoch}: {n} masters {"to link" if dry_run else "linked"} from {calib_dir} into {out}'
             + (f'; {len(missing)} missing' if missing else ''))
    return n, missing


def stage1_epochs(drpver: str) -> List[int]:
    """The epochs with all three stage-1 twilight flats in the `drpver` tree."""
    root = os.path.dirname(os.path.dirname(stage1_calib_dir(drpver, 0)))
    if not os.path.isdir(root):
        return []
    return sorted(int(d) for d in os.listdir(root)
                  if d.isdigit() and all(os.path.isfile(stage1_flat(drpver, int(d), ch)) for ch in 'brz'))


def epoch_masters(drpver: str, epoch: int, kinds: Sequence[str] = EPOCH_MASTERS) -> Dict[str, List[str]]:
    """The masters a reduction made for an epoch, by kind.

    They are the files ``lvm-m<kind>-<camera>.fits`` in ``redux/<drpver>/0011XX/11111/<epoch>/calib``
    (``drp calibrations long-term``, ``fiberflats -e``). Symbolic links there are inputs linked in
    from a calibration set (e.g. by stage 1, :func:`link_epoch_masters`), not masters the
    reduction made, so they are left out.

    Args:
        drpver: the version label of the reduction tree.
        epoch: the calibration epoch.
        kinds: the kinds of master to look for.

    Returns:
        {kind: sorted paths of its masters}, only for kinds with at least one master.
    """
    calib = stage1_calib_dir(drpver, epoch)
    found = {}
    for kind in kinds:
        units = 'brz' if kind in PER_CHANNEL else CAMERAS
        paths = [os.path.join(calib, f'lvm-m{kind}-{u}.fits') for u in units]
        paths = [p for p in paths if os.path.isfile(p) and not os.path.islink(p)]
        if paths:
            found[kind] = paths
    return found


def incomplete_masters(masters: Dict[str, List[str]]) -> Dict[str, int]:
    """The kinds in `masters` (from :func:`epoch_masters`) that lack some cameras or channels:
    {kind: number found}. A set mixing new and old masters of one kind would be inconsistent."""
    return {kind: len(paths) for kind, paths in masters.items()
            if len(paths) != (3 if kind in PER_CHANNEL else len(CAMERAS))}


def reduction_epochs(drpver: str, kinds: Sequence[str] = EPOCH_MASTERS) -> List[int]:
    """The epochs of the `drpver` tree with at least one master of `kinds` (see :func:`epoch_masters`)."""
    root = os.path.dirname(os.path.dirname(stage1_calib_dir(drpver, 0)))
    if not os.path.isdir(root):
        return []
    return sorted(int(d) for d in os.listdir(root) if d.isdigit() and epoch_masters(drpver, int(d), kinds))


class CalibrationSetChanged(RuntimeError):
    """A calibration set differs from its manifest: something changed underneath it."""

    def __init__(self, set_dir: str, diff: Dict[str, List[str]]):
        self.diff = diff
        lines = [f'{k}: {len(v)} ({", ".join(v[:5])}{", ..." if len(v) > 5 else ""})' for k, v in diff.items() if v]
        super().__init__(f'calibration set {set_dir} differs from its manifest; ' + '; '.join(lines))


def build_calibration_set(out_dir: str, source_dir: Optional[str] = None, masters_from: Optional[str] = None,
                          epochs: Optional[Sequence[int]] = None, kinds: Optional[Sequence[str]] = None,
                          dry_run: bool = False, checksum: bool = False, accept_changes: bool = False,
                          flats_from: Optional[str] = None) -> Dict:
    """Builds (or updates) a calibration set from an existing one, with the masters a reduction rebuilt.

    Every file of `source_dir` gets a symbolic link at the same place in `out_dir`, except
    for entries `out_dir` already has, which are kept (so copies made earlier stay); the
    Gaia cache is linked as one directory, so that both sets share it. With `masters_from`,
    the masters that reduction made for each epoch (:func:`epoch_masters`: bias, traces,
    wavelength and LSF, twilight flats, ... in ``redux/<masters_from>/0011XX/11111/<epoch>/calib``)
    are copied into ``out_dir/<epoch>/`` in place of their links; kinds the reduction didn't
    remake stay links to `source_dir`. `source_dir` is never changed. Each run is recorded in
    ``README.txt`` in `out_dir`, with the kinds copied for each epoch.

    Args:
        out_dir: the calibration set to build; created if needed.
        source_dir: the set to link from; default: ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib``.
        masters_from: version label of the reduction whose masters are copied in.
        epochs: the epochs whose masters are copied; default: all with masters in `masters_from`.
        kinds: the kinds of master to copy; default: all of :data:`EPOCH_MASTERS`.
        dry_run: report what would be done, change nothing.
        checksum: record the MD5 checksum of every file in the manifest (reads every file once).
        accept_changes: go ahead although the set differs from its manifest (and record the
            new state); otherwise that is an error.
        flats_from: the same as `masters_from` with `kinds` the twilight flats only (the
            stage-1 flats of ``drp calibrations fiberflats -e``).

    Returns:
        A dict with 'links' (number made), 'copied' (paths of the masters copied), 'kinds'
        ({epoch: kinds copied}), 'missing' (epochs asked for without any of the masters) and
        'check' (the comparison with the manifest before the build, None for a new set).

    Raises:
        ValueError: if `out_dir` is `source_dir` or inside it; if both `masters_from` and
            `flats_from` are given, or an unknown kind; if a kind lacks some cameras or channels
            in an epoch (nothing is changed then).
        FileNotFoundError: if `source_dir` doesn't exist.
        CalibrationSetChanged: if the set differs from its manifest and not `accept_changes`.

    Every build ends by writing ``MANIFEST.csv`` (:func:`write_manifest`): what each link
    points to, with size and time, so that :func:`check_calibration_set` (``drp calibrations
    check-calib-set``) can tell later whether anything changed underneath the set.
    """
    from lvmdrp.core.constants import get_lvmcore_version, get_lvmdrp_version
    from lvmdrp.functions.flatgradient import link_calibration_tree

    if flats_from:
        if masters_from:
            raise ValueError('give masters_from or flats_from, not both')
        masters_from, kinds = flats_from, ('fiberflat_twilight',)
    kinds = tuple(kinds) if kinds else EPOCH_MASTERS
    unknown = sorted(set(kinds) - set(EPOCH_MASTERS))
    if unknown:
        raise ValueError(f'unknown kinds of master {unknown}; known: {", ".join(EPOCH_MASTERS)}')

    source_dir = os.path.abspath(source_dir or default_source_dir())
    out_dir = os.path.abspath(out_dir)
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f'calibration set {source_dir} not found')
    real_src, real_out = os.path.realpath(source_dir), os.path.realpath(out_dir)
    if real_out == real_src or real_out.startswith(real_src + os.sep):
        raise ValueError(f'the new calibration set {out_dir} must not be {source_dir} or inside it')

    result = {'links': 0, 'copied': [], 'kinds': {}, 'missing': [], 'check': None}
    todo = {}
    if masters_from:
        wanted = sorted(int(e) for e in epochs) if epochs else reduction_epochs(masters_from, kinds)
        for e in wanted:
            found = epoch_masters(masters_from, e, kinds)
            if found:
                todo[e] = found
            else:
                result['missing'].append(e)
        bad = {e: incomplete_masters(found) for e, found in todo.items() if incomplete_masters(found)}
        if bad:
            raise ValueError('masters incomplete in ' + masters_from + ': '
                             + '; '.join(f'epoch {e}: ' + ', '.join(f'{k} {n} files' for k, n in b.items())
                                         for e, b in bad.items())
                             + ' (each kind needs all 9 cameras, or b, r, z for the twilight flats)')
    if os.path.isdir(out_dir):
        result['check'] = check_calibration_set(out_dir, checksum=checksum)
        if result['check'] and any(result['check'].values()):
            err = CalibrationSetChanged(out_dir, result['check'])
            if not accept_changes:
                raise err
            log.warning(f'{err}; going ahead (accept_changes)')
    result['kinds'] = {e: sorted(found) for e, found in todo.items()}

    log.info(f'calibration set {out_dir}: links to {source_dir}'
             + (f'; masters of {masters_from} for {len(todo)} epochs' if masters_from else ''))
    for e, ks in result['kinds'].items():
        log.info(f'epoch {e}: {"would copy" if dry_run else "copying"} {", ".join(ks)} '
                 f'from {stage1_calib_dir(masters_from, e)}')
    if result['missing']:
        log.warning(f'no masters of {", ".join(kinds)} in {masters_from} for epochs {result["missing"]}')
    if dry_run:
        return result

    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(source_dir, 'gaia_cache')
    if os.path.isdir(cache) and not os.path.lexists(os.path.join(out_dir, 'gaia_cache')):
        os.symlink(cache, os.path.join(out_dir, 'gaia_cache'))
    result['links'] = link_calibration_tree(source_dir, out_dir)
    for e, found in todo.items():
        own_epoch_dir(os.path.join(out_dir, str(e)))
        for src in (p for paths in found.values() for p in paths):
            dst = os.path.join(out_dir, str(e), os.path.basename(src))
            if os.path.islink(dst):
                os.remove(dst)
            shutil.copy2(src, dst)
            result['copied'].append(dst)
        update_problems(out_dir, e, masters_from, result['kinds'][e])
    log.info(f'{result["links"]} links made, {len(result["copied"])} masters copied into {out_dir}')

    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    unlink_records(out_dir)
    new = not os.path.exists(os.path.join(out_dir, README))
    with open(os.path.join(out_dir, README), 'a') as f:
        if new:
            f.write('Calibration set built with lvmdrp (drp calibrations build-calib-set).\n'
                    'Files are symbolic links to the source set, except those listed as copied below.\n'
                    'The source set is never changed.\n')
        f.write(f'\n{stamp}  lvmdrp {get_lvmdrp_version()}  lvmcore {get_lvmcore_version()}\n'
                f'  source: {source_dir} ({result["links"]} new links)\n')
        for e, ks in result['kinds'].items():
            f.write(f'  epoch {e}: copied from {masters_from}: {", ".join(ks)}\n')
        if result['missing']:
            f.write(f'  epochs asked for without masters in {masters_from}: '
                    f'{" ".join(map(str, result["missing"]))}\n')
        if result['check'] and any(result['check'].values()):
            f.write('  accepted changes underneath the set: '
                    + '; '.join(f'{k} {len(v)}' for k, v in result['check'].items() if v) + '\n')
    nrows = write_manifest(out_dir, checksum=checksum)
    log.info(f'{MANIFEST}: {nrows} files recorded{" with checksums" if checksum else ""}')
    return result


# the masters drp calibrations create-tag copies into the calibration set in use: those of
# drp calibrations long-term, without the flux counts and the dome flats
TAG_MASTERS = ('bias', 'centroids', 'sigmas', 'model', 'wave', 'lsf', 'fiberflat_twilight')


def is_sandbox_calib(calib_dir: str) -> bool:
    """Whether `calib_dir` is the shared ``sandbox/calib`` (:func:`default_source_dir`), links resolved."""
    return os.path.realpath(calib_dir) == os.path.realpath(default_source_dir())


def tag_target(calib_dir: str, into_sandbox_calib: bool = False) -> str:
    """Checks the calibration set that create-tag or tag-pixelflats is to write into.

    The shared ``sandbox/calib`` is refused unless `into_sandbox_calib`: development and
    tests write into a set of their own (sdss/lvmdrp#327).

    Args:
        calib_dir: the calibration set.
        into_sandbox_calib: allow ``sandbox/calib``.

    Returns:
        The absolute path of the set.

    Raises:
        FileNotFoundError: if `calib_dir` is not a directory.
        ValueError: if `calib_dir` is ``sandbox/calib`` and not `into_sandbox_calib`.
    """
    calib_dir = os.path.abspath(os.path.expanduser(calib_dir))
    if not os.path.isdir(calib_dir):
        raise FileNotFoundError(f'calibration set {calib_dir} not found')
    if is_sandbox_calib(calib_dir) and not into_sandbox_calib:
        raise ValueError(f'{calib_dir} is the shared sandbox/calib: name the set to write into '
                         '(--calib-dir, or calib_dir in lvmdrp.yaml), or give --into-sandbox-calib '
                         'to write into sandbox/calib on purpose')
    return calib_dir


def own_epoch_dir(path: str) -> None:
    """Makes sure that `path`, an epoch directory of a set, is a directory of that set and not a link.

    In a set made from a set whose epochs are links to directories, the epochs are such links
    too, and whatever is written there ends up in the other set. The link is replaced by a
    directory with a link to every file.
    """
    path = path.rstrip(os.sep)
    if not os.path.islink(path):
        os.makedirs(path, exist_ok=True)
        return
    there = os.path.realpath(path)
    new = f'{path}.{os.getpid()}.tmp'
    os.makedirs(new)
    for name in sorted(os.listdir(there)):
        os.symlink(os.path.join(there, name), os.path.join(new, name))
    os.remove(path)
    os.rename(new, path)


def copy_into_set(src: str, dst: str) -> str:
    """Copies `src` to `dst` in a calibration set and says what `dst` was.

    A symbolic link at `dst` is removed first, so that the file it points to (in another
    set) is never written; the same for a link in place of its directory (:func:`own_epoch_dir`).

    Returns:
        'link' if `dst` was a link, 'file' if a file, 'new' if it did not exist.
    """
    own_epoch_dir(os.path.dirname(dst))
    was = 'link' if os.path.islink(dst) else 'file' if os.path.exists(dst) else 'new'
    if was == 'link':
        os.remove(dst)
    shutil.copy2(src, dst)
    return was


def check_before_tagging(calib_dir: str, accept_changes: bool = False) -> Optional[Dict[str, List[str]]]:
    """Compares a set with its manifest before files are copied into it.

    Returns:
        The comparison (:func:`check_calibration_set`), None if the set has no manifest.

    Raises:
        CalibrationSetChanged: if the set differs from its manifest and not `accept_changes`.
    """
    check = check_calibration_set(calib_dir)
    if check and any(check.values()):
        err = CalibrationSetChanged(calib_dir, check)
        if not accept_changes:
            raise err
        log.warning(f'{err}; going ahead (accept_changes)')
    return check


def update_manifest(set_dir: str, copied: Sequence[str]) -> Optional[int]:
    """Brings MANIFEST.csv of a set up to date after files were copied into it.

    Only the copied files are read again for a checksum (when the manifest has checksums);
    the checksums of the other files are kept. A set without a manifest gets none.

    Args:
        set_dir: the calibration set.
        copied: the paths copied into the set.

    Returns:
        The number of rows written, None if the set has no manifest.
    """
    recorded = read_manifest(set_dir)
    if recorded is None:
        return None
    with_md5 = any(e['md5'] for e in recorded.values())
    entries = manifest_entries(set_dir)
    redo = {os.path.relpath(os.path.abspath(p), os.path.abspath(set_dir)) for p in copied}
    for rel, entry in entries.items():
        if not with_md5 or not os.path.isfile(os.path.join(set_dir, rel)):
            continue
        old = recorded.get(rel)
        if rel in redo or old is None or not old['md5'] or any(old[k] != entry[k] for k in ('type', 'target', 'size', 'mtime')):
            entry['md5'] = _md5(os.path.join(set_dir, rel))
        else:
            entry['md5'] = old['md5']
    with open(os.path.join(set_dir, MANIFEST), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(MANIFEST_COLUMNS)
        for rel in sorted(entries):
            writer.writerow([rel] + [entries[rel][c] for c in MANIFEST_COLUMNS[1:]])
    return len(entries)


def record_tagging(set_dir: str, command: str, lines: Sequence[str], copied: Sequence[str],
                   check: Optional[Dict[str, List[str]]] = None) -> None:
    """Records files copied into a set: a note in README.txt and the manifest updated, where the set has them.

    Args:
        set_dir: the calibration set.
        command: the command that copied them (e.g. ``create-tag``).
        lines: what was copied, one line each.
        copied: the paths copied.
        check: the comparison with the manifest made before copying (:func:`check_before_tagging`).
    """
    from lvmdrp.core.constants import get_lvmcore_version, get_lvmdrp_version
    unlink_records(set_dir)
    readme = os.path.join(set_dir, README)
    if os.path.isfile(readme):
        stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        with open(readme, 'a') as f:
            f.write(f'\n{stamp}  lvmdrp {get_lvmdrp_version()}  lvmcore {get_lvmcore_version()}\n'
                    f'  drp calibrations {command}\n')
            for line in lines:
                f.write(f'  {line}\n')
            if check and any(check.values()):
                f.write('  accepted changes underneath the set: '
                        + '; '.join(f'{k} {len(v)}' for k, v in check.items() if v) + '\n')
    nrows = update_manifest(set_dir, copied)
    if nrows is not None:
        log.info(f'{MANIFEST} of {set_dir} updated: {nrows} files')


def update_problems(set_dir: str, epoch: int, masters_from: Optional[str] = None,
                    kinds: Sequence[str] = ()) -> Optional[str]:
    """Writes the list of problems of an epoch of a set again, after masters were copied into it.

    See :func:`lvmdrp.qa.calib_problems.write_set_problems`. If that fails the old list is removed, since
    it is about other masters; the masters stay.

    Args:
        set_dir: the calibration set.
        epoch: the calibration epoch.
        masters_from: the version label of the reduction the masters were copied from.
        kinds: the kinds of master copied.

    Returns:
        The path of the list, None if it could not be written.
    """
    from lvmdrp.qa.calib_problems import set_problems_path, write_set_problems
    try:
        return write_set_problems(epoch, set_dir, drpver=masters_from, kinds=kinds)
    except Exception as err:
        log.error(f'epoch {epoch}: the list of problems could not be written: {err}')
        path = set_problems_path(epoch, set_dir)
        if os.path.lexists(path):
            os.remove(path)
        return None


def write_problem_lists(calib_dir: str, epochs: Optional[Sequence[int]] = None, into_sandbox_calib: bool = False,
                        accept_changes: bool = False) -> List[str]:
    """Writes the lists of problems of a calibration set that has none, or brings them up to date.

    Args:
        calib_dir: the calibration set.
        epochs: the epochs; default: all in the set.
        into_sandbox_calib: allow writing into ``sandbox/calib``.
        accept_changes: go ahead although the set differs from its manifest.

    Returns:
        The paths written.

    Raises:
        FileNotFoundError, ValueError, CalibrationSetChanged: as :func:`tag_epoch_masters`.
    """
    calib_dir = tag_target(calib_dir, into_sandbox_calib=into_sandbox_calib)
    there = sorted(int(d) for d in os.listdir(calib_dir) if d.isdigit())
    todo = [e for e in there if epochs is None or e in set(epochs)]
    check = check_before_tagging(calib_dir, accept_changes=accept_changes)
    written = [path for path in (update_problems(calib_dir, e) for e in todo) if path]
    record_tagging(calib_dir, 'qa-calib-problems --into-set', [f'lists of problems of {len(written)} epochs'], written, check)
    return written


def tag_epoch_masters(calib_dir: str, masters_from: str, epoch: int, kinds: Sequence[str] = TAG_MASTERS,
                      into_sandbox_calib: bool = False, dry_run: bool = False,
                      accept_changes: bool = False) -> Dict:
    """Copies the masters a reduction made for an epoch into a calibration set (``drp calibrations create-tag``).

    The masters (:func:`epoch_masters`, in ``redux/<masters_from>/0011XX/11111/<epoch>/calib``)
    replace the files of the same name in ``calib_dir/<epoch>/``; a symbolic link there is
    removed first, so the set it points to is never written. The shared ``sandbox/calib`` is
    refused unless `into_sandbox_calib` (:func:`tag_target`). A set with a manifest is checked
    against it first, and its manifest and README.txt are updated afterwards.

    Args:
        calib_dir: the calibration set to copy into.
        masters_from: the version label of the reduction that made the masters.
        epoch: the calibration epoch.
        kinds: the kinds of master to copy; default: :data:`TAG_MASTERS`.
        into_sandbox_calib: allow writing into ``sandbox/calib``.
        dry_run: report what would be done, change nothing.
        accept_changes: go ahead although the set differs from its manifest.

    Returns:
        A dict with 'copied' (the paths written), 'replaced' ({path: 'link', 'file' or 'new'}),
        'kinds' (the kinds found) and 'check' (the comparison with the manifest, None without one).

    Raises:
        FileNotFoundError: if the set does not exist, or the reduction has none of the masters.
        ValueError: for ``sandbox/calib`` without `into_sandbox_calib`, or if a kind lacks some
            cameras or channels (nothing is copied then).
        CalibrationSetChanged: if the set differs from its manifest and not `accept_changes`.
    """
    calib_dir = tag_target(calib_dir, into_sandbox_calib=into_sandbox_calib)
    found = epoch_masters(masters_from, epoch, kinds)
    if not found:
        raise FileNotFoundError(f'no masters of {", ".join(kinds)} in {stage1_calib_dir(masters_from, epoch)}')
    bad = incomplete_masters(found)
    if bad:
        raise ValueError(f'masters incomplete in {stage1_calib_dir(masters_from, epoch)}: '
                         + ', '.join(f'{k} {n} files' for k, n in bad.items())
                         + ' (each kind needs all 9 cameras, or b, r, z for the twilight flats)')
    check = check_before_tagging(calib_dir, accept_changes=accept_changes)
    result = {'copied': [], 'replaced': {}, 'kinds': sorted(found), 'check': check}
    log.info(f'epoch {epoch}: {"would copy" if dry_run else "copying"} {", ".join(result["kinds"])} '
             f'from {stage1_calib_dir(masters_from, epoch)} into {calib_dir}')
    for src in (p for paths in found.values() for p in paths):
        dst = os.path.join(calib_dir, str(epoch), os.path.basename(src))
        if dry_run:
            was = 'link' if os.path.islink(dst) else 'file' if os.path.exists(dst) else 'new'
            log.info(f'   {os.path.basename(src)}: would replace a {was}' if was != 'new'
                     else f'   {os.path.basename(src)}: new')
        else:
            was = copy_into_set(src, dst)
            result['copied'].append(dst)
        result['replaced'][dst] = was
    missing = sorted(set(kinds) - set(found))
    if missing:
        log.warning(f'epoch {epoch}: no masters of {", ".join(missing)} in {masters_from}; the set keeps its own')
    if dry_run:
        return result
    links = sum(1 for w in result['replaced'].values() if w == 'link')
    log.info(f'epoch {epoch}: {len(result["copied"])} masters copied into {calib_dir}'
             + (f' ({links} in place of links)' if links else ''))
    problems = update_problems(calib_dir, epoch, masters_from, result['kinds'])
    record_tagging(calib_dir, 'create-tag', [f'epoch {epoch}: copied from {masters_from}: {", ".join(result["kinds"])}'],
                   result['copied'] + ([problems] if problems else []), check)
    return result


def copy_calibration_set(out_dir: str, source_dir: Optional[str] = None, checksum: bool = False,
                         dry_run: bool = False, accept_changes: bool = False) -> Dict:
    """Copies a calibration set into a new set of real files (``drp calibrations copy-calib-set``).

    Every file of `source_dir` is copied into `out_dir`, links followed, so that the new set
    depends on no other set: a file rewritten at its source later does not change it. The
    Gaia cache is the exception: ``gaia_cache`` becomes a link to the shared cache. This makes
    a release set from the development set. The new set gets a README.txt and a MANIFEST.csv.

    Args:
        out_dir: the new set; must not exist.
        source_dir: the set to copy; default: the calibration directory in use.
        checksum: record the MD5 checksum of every file in the manifest (reads every file once).
        dry_run: report the number and size of the files, copy nothing.
        accept_changes: go ahead although `source_dir` differs from its manifest.

    Returns:
        A dict with 'files' (number of files), 'bytes' (their size), 'check' (the comparison of
        `source_dir` with its manifest, None without one).

    Raises:
        FileNotFoundError: if `source_dir` does not exist, or one of its links is broken.
        FileExistsError: if `out_dir` exists.
        ValueError: if `out_dir` is inside `source_dir`.
        CalibrationSetChanged: if `source_dir` differs from its manifest and not `accept_changes`.
    """
    from lvmdrp.core.constants import get_lvmcore_version, get_lvmdrp_version, get_masters_dir

    source_dir = os.path.abspath(os.path.expanduser(source_dir or get_masters_dir()))
    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f'calibration set {source_dir} not found')
    if os.path.lexists(out_dir):
        raise FileExistsError(f'{out_dir} exists; a copy is made into a new set only')
    real_src = os.path.realpath(source_dir)
    if os.path.realpath(os.path.dirname(out_dir)).startswith(real_src + os.sep) or \
            os.path.realpath(os.path.dirname(out_dir)) == real_src:
        raise ValueError(f'the new set {out_dir} must not be inside {source_dir}')
    check = check_before_tagging(source_dir, accept_changes=accept_changes)

    files, size, broken = [], 0, []
    for dirpath, dirnames, filenames in os.walk(source_dir, followlinks=True):
        rel_dir = os.path.relpath(dirpath, source_dir)
        if rel_dir == os.curdir:
            dirnames[:] = [d for d in dirnames if d != 'gaia_cache']
        for name in filenames:
            rel = os.path.normpath(os.path.join(rel_dir, name))
            if rel in MANIFEST_SKIP:
                continue
            full = os.path.join(dirpath, name)
            if not os.path.exists(full):
                broken.append(rel)
                continue
            files.append(rel)
            size += os.path.getsize(full)
    if broken:
        raise FileNotFoundError(f'{len(broken)} broken links in {source_dir}: {", ".join(broken[:5])}')
    result = {'files': len(files), 'bytes': size, 'check': check}
    log.info(f'{"would copy" if dry_run else "copying"} {len(files)} files ({size / 1e9:.1f} GB) '
             f'from {source_dir} into {out_dir}')
    if dry_run:
        return result

    for rel in files:
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(source_dir, rel), dst)
    cache = os.path.join(source_dir, 'gaia_cache')
    if os.path.isdir(cache):
        os.symlink(os.path.realpath(cache), os.path.join(out_dir, 'gaia_cache'))
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    with open(os.path.join(out_dir, README), 'w') as f:
        f.write('Calibration set copied with lvmdrp (drp calibrations copy-calib-set).\n'
                'Every file is a copy, except gaia_cache, a link to the shared Gaia cache.\n'
                f'\n{stamp}  lvmdrp {get_lvmdrp_version()}  lvmcore {get_lvmcore_version()}\n'
                f'  copied from: {source_dir} ({len(files)} files)\n')
        if check and any(check.values()):
            f.write('  accepted changes in the source set: '
                    + '; '.join(f'{k} {len(v)}' for k, v in check.items() if v) + '\n')
    nrows = write_manifest(out_dir, checksum=checksum)
    log.info(f'{len(files)} files copied into {out_dir}; {MANIFEST}: {nrows} files recorded'
             f'{" with checksums" if checksum else ""}')
    return result
