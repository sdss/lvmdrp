"""Sky-model versions: the directory ``sky_models/<version>/`` that lvmdrp reads (see ``lvmskyml.paths``).

    lvmskyml sky-model make VERSION --ensemble E.pt --oi-model F.pkl --oi-model-no-field N.pkl \\
        --data DIR --context DIR
    lvmskyml sky-model check VERSION

``make`` copies the files into a new directory under their standard names and writes ``MANIFEST.yaml`` (with the
SHA-256 of ``model.pt``, which lvmdrp checks) and ``SHA256SUMS`` (which ``drp get-calibs`` downloads by).  An
existing version is never changed.  ``check`` compares every file with ``SHA256SUMS``.
"""

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lvmskyml import __version__, paths
from lvmskyml.provenance import git_revision, sha256

OI_DEFAULT = 'oi6300_model_oh_o2_5577_7774_8446_field_ens5'  # the default model of the oi-model step
OI_DEFAULT_NO_FIELD = 'oi6300_model_oh_o2_5577_7774_8446_ens5'  # its variant without the night field
_NOT_COPIED = shutil.ignore_patterns('residual_pca', '__pycache__', '*.py', '.DS_Store')


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def ensemble_record(file):
    """Record of the corpus of an ensemble: ``<file>.corpus.json`` (train step), else ``<stem>.json`` (a version)."""
    record = read_json(f'{file}.corpus.json') or read_json(Path(file).with_suffix('.json'))
    return record if 'decomp_stem' in record else {}  # <stem>.json may belong to an [O I] model of the same name


def table_sums(directory):
    """``SHA256  path`` lines of ``data/`` or ``context/``: from the SHA256SUMS of its version, else computed."""
    directory = Path(directory)
    sums = directory.parent / 'SHA256SUMS'
    lines = [line for line in sums.read_text().splitlines()
             if line.split(maxsplit=1)[-1].startswith(f'{directory.name}/')] if sums.is_file() else []
    if lines:
        return sorted(lines)
    for folder, folders, names in os.walk(directory, followlinks=True):
        skip = _NOT_COPIED(folder, folders + names)  # as in a version made from the directory
        folders[:] = [name for name in folders if name not in skip]
        lines += [f'{sha256(path)}  {directory.name}/{path.relative_to(directory)}'
                  for path in (Path(folder) / name for name in names if name not in skip) if path.is_file()]
    return sorted(lines)


def _check_tables(model):
    """Refuse a ``model.pt`` of a version whose tables are not the ones in use."""
    own = Path(model).expanduser().resolve().parent / 'data/bundle_manifest.json'
    if not own.is_file():
        return
    used = paths.data_root() / own.name
    if used.is_file() and used.read_bytes() != own.read_bytes():
        raise ValueError(f'{model} belongs to a sky-model version with other tables than those in use '
                         f'({used.parent}): give --sky-model {own.parents[1]} or set LVMSKY_DATA_ROOT={own.parent}')


def default_models(ensemble=None, oi_model=None, use_oi=True, oi_no_field=None, sky_extinction=None):
    """The ensemble and the two [O I] 6300 models of a subtraction: given files, else the standard ones.

    Ensemble: ``model.pt`` of the model directory (``LVMSKY_MODELS``, default the sky-model version), else its only
    ``.pt``.  With an ensemble named ``model.pt`` the [O I] models are the files beside it (``paths.OI_FIELD``,
    ``paths.OI_NO_FIELD``).  The tables are always those of ``paths.data_root()``: a ``model.pt`` beside a ``data/``
    with another ``bundle_manifest.json`` is a ValueError.  lvmdrp gives ``--ensemble <version>/model.pt`` and sets
    ``LVMSKY_DATA_ROOT`` to the ``data/`` of the same version.
    For any other ensemble they are looked for in the model directory, among the models built on the stack of the
    ensemble in its sky-extinction convention: the default variant, else the only one.  Several candidates are an
    error.  Returns ``(ensemble, oi_model, oi_no_field)``; a missing model is None.
    """
    if ensemble is None:
        directory = paths.model_dir()
        found = [directory / paths.MODEL] if (directory / paths.MODEL).exists() else sorted(directory.glob('*.pt'))
        if len(found) > 1:
            raise ValueError(f'{len(found)} ensembles in {directory}: give one with --ml-model-file')
        ensemble = found[0] if found else None
    if ensemble is not None and Path(ensemble).name == paths.MODEL:
        _check_tables(ensemble)
    if not use_oi:
        return ensemble, None, None
    if ensemble is None or (oi_model is not None and oi_no_field is not None):
        return ensemble, oi_model, oi_no_field
    if Path(ensemble).name == paths.MODEL:
        beside = [Path(ensemble).expanduser().resolve().parent / n for n in (paths.OI_FIELD, paths.OI_NO_FIELD)]
        return ensemble, *(given or (f if f.exists() else None)
                           for given, f in zip((oi_model, oi_no_field), beside, strict=True))
    stem = ensemble_record(ensemble).get('decomp_stem')
    if sky_extinction is None:
        sky_extinction = _ensemble_convention(ensemble)
    records = {f: read_json(f.with_suffix('.json')) for f in sorted(paths.model_dir().glob('*.pkl'))}
    records = {f: r for f, r in records.items() if (stem is None or r.get('stem') == stem)
               and (sky_extinction is None or r.get('sky_extinction', 'drp') == sky_extinction)}

    def pick(given, field, default, option):
        if given is not None:
            return given
        found = [f for f, r in records.items() if (r.get('sky_field') is not False) == field]
        found = [f for f in found if f.stem == default] or found
        if len(found) > 1:
            raise ValueError(f'{len(found)} [O I] 6300 models fit the ensemble: give one with {option}, '
                             'or --no-oi-model')
        return found[0] if found else None

    oi_model = pick(oi_model, True, OI_DEFAULT, '--oi-model')
    oi_no_field = pick(oi_no_field, False, OI_DEFAULT_NO_FIELD, '--oi-model-no-field')
    if oi_model is not None and oi_no_field is not None and Path(oi_model).resolve() == Path(oi_no_field).resolve():
        oi_no_field = None
    return ensemble, oi_model, oi_no_field


def _ensemble_convention(ensemble):
    """Sky-extinction convention of a saved ensemble; None when it cannot be read (the subtraction checks it again)."""
    try:
        from lvmskyml.prediction.serialization import saved_sky_extinction
        return saved_sky_extinction(ensemble)
    except Exception:  # noqa: BLE001
        return None


def make(version, ensemble, data, context=None, oi_model=None, oi_no_field=None, note=''):
    """Write the sky-model version ``version`` into the calibration directory; returns its directory."""
    import yaml

    if paths.is_shared_calib(paths.calibration_dir()):
        raise ValueError('LVM_MASTER_DIR is the shared sandbox/calib, which production reductions read; '
                         'set it to the calibration set the version is for')
    target = paths.calibration_dir() / 'sky_models' / version
    if target.exists():
        raise FileExistsError(f'{target} exists; a sky-model version is never changed, use a new name')
    if not (Path(data) / 'bundle_manifest.json').is_file():
        raise FileNotFoundError(f'no bundle_manifest.json in {data}')
    work = target.with_name(f'.{version}.{os.getpid()}.part')
    work.mkdir(parents=True)
    try:
        models = {paths.MODEL: ensemble, paths.OI_FIELD: oi_model, paths.OI_NO_FIELD: oi_no_field}
        for name, source in models.items():
            if source:
                shutil.copy2(source, work / name)
                split = Path(f'{source}.split.csv')
                if split.exists():
                    shutil.copy2(split, work / (Path(name).stem + '_split.csv'))
                for record in (Path(f'{source}.corpus.json'), Path(source).with_suffix('.json')):
                    if record.exists():
                        shutil.copy2(record, work / (Path(name).stem + '.json'))
                        break
        for name, source in (('data', data), ('context', context)):
            if source:
                shutil.copytree(source, work / name, ignore=_NOT_COPIED)
        describe = lambda name: {'file': name, 'source': Path(models[name]).name, 'sha256': sha256(work / name)}  # noqa: E731
        manifest = {'version': version, 'created': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'model': describe(paths.MODEL)}
        oi = {key: describe(name) for key, name in (('field', paths.OI_FIELD), ('no_field', paths.OI_NO_FIELD))
              if models[name]}
        manifest |= {'oi6300_models': oi} if oi else {}
        manifest |= {'data_bundle': read_json(work / 'data/bundle_manifest.json').get('bundle_id'),
                     'context': bool(context), 'code': {'lvmskyml': __version__, 'git': git_revision()}, 'note': note}
        (work / 'MANIFEST.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        files = sorted(p for p in work.rglob('*') if p.is_file())
        (work / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(work)}\n' for p in files))
        work.rename(target)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return target


def check(directory):
    """Files of a sky-model version that are missing or differ from its ``SHA256SUMS``."""
    directory = Path(directory)
    bad = []
    for line in (directory / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = directory / name
        if not path.is_file() or sha256(path) != digest:
            bad.append(name)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(prog='lvmskyml sky-model', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='action', required=True)
    p = sub.add_parser('make', help='assemble a new version in LVM_MASTER_DIR/sky_models')
    p.add_argument('version')
    p.add_argument('--ensemble', required=True, type=Path, help='ensemble .pt of the train step')
    p.add_argument('--data', required=True, type=Path, help='tables of the decomposition (with bundle_manifest.json)')
    p.add_argument('--context', type=Path, help='context tables of the context step')
    p.add_argument('--oi-model', type=Path, help='[O I] 6300 model with the night field')
    p.add_argument('--oi-model-no-field', type=Path, help='[O I] 6300 model without the night field')
    p.add_argument('--note', default='', help='free text for MANIFEST.yaml')
    c = sub.add_parser('check', help='compare the files of a version with its SHA256SUMS')
    c.add_argument('version', nargs='?', help='version name or directory (default: the version in use)')
    a = ap.parse_args(argv)
    if a.action == 'make':
        print(make(a.version, a.ensemble, a.data, a.context, a.oi_model, a.oi_model_no_field, a.note))
        return
    directory = paths.sky_model_dir(a.version)
    bad = check(directory)
    print(f'{directory}: ' + ('all files agree with SHA256SUMS' if not bad else 'missing or changed: ' + ', '.join(bad)))
    raise SystemExit(bool(bad))
