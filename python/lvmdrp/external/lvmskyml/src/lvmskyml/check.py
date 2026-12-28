"""Check the files of every pipeline stage for one median stack: what exists, what is out of date, what to run.

    python -m lvmskyml.check --decomp-root DIR --stem STEM [--ml-model-file F.pt] [--oi-model F.pkl]

Nothing is built, downloaded or changed.  Each stage gets one status:

    ok        the files exist and match the files they were built from
    MISSING   a file is not there; the line names the command that builds it
    STALE     a file is older than, or was built from other files than, the present files of the stage before it
    note      the stage can run, with a remark

Models are looked for in the standard locations unless a file is given: the model directory ``LVMSKY_MODELS``
(default: the sky-model version in use).  A model belongs to the stack when the record beside it names the stem:
``<file>.pt.corpus.json`` or, in a sky-model version, ``<name>.json`` for an ensemble; ``<name>.json`` for an [O I] 6300
model.  The exit code is 1 when a stage is MISSING or STALE.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from lvmskyml import paths
from lvmskyml.provenance import file_record
from lvmskyml.sky_model import OI_DEFAULT, ensemble_record, read_json
from lvmskyml.context import observing
from lvmskyml.context import solar_activity

MODEL_DIR = paths.model_dir()


def changed_inputs(record, present):
    """Names of recorded input files that are missing or differ now; ``present`` maps file name to path."""
    bad = []
    for name, old in record.items():
        path = present.get(name)
        if path is None or not Path(path).exists():
            bad.append(f'{name} (missing)')
        elif file_record([path])[name] != old:
            bad.append(name)
    return bad


def _older(target, sources):
    """Names of ``sources`` modified after ``target`` was written."""
    t = Path(target).stat().st_mtime
    return [Path(s).name for s in sources if Path(s).exists() and Path(s).stat().st_mtime > t]


def _missing(files):
    return [Path(f).name for f in files if not Path(f).exists()]


def _find(given, directories, pattern, stem_of):
    """The model file: ``given``, or the files of the standard directories whose record names the stem."""
    if given:
        return [Path(given)], f'given: {given}'
    found = [f for d in directories if d.is_dir() for f in sorted(d.glob(pattern)) if stem_of(f)]
    return found, 'standard locations: ' + ', '.join(str(d) for d in directories)


def check(decomp_root, stem, ensemble=None, oi_model=None):  # noqa: C901
    """Return ``[(stage, status, lines)]`` for the stack ``decomp_root/stem``."""
    from astropy.io import fits

    from lvmskyml.context import bubbles, iono_corpus, ionosphere, thermosphere
    from lvmskyml.prediction import moon_model_cache
    from lvmskyml.context.corpus_files import DataConfig

    d = DataConfig(decomp_data_root=str(decomp_root), decomp_stem=stem)
    report = []

    def add(stage, status, *lines):
        report.append((stage, status, [x for x in lines if x]))

    # 1. median stack
    stack = [d.input_fits_flux, d.input_fits_meta, d.input_fits_for_basis]
    mjd = None
    if _missing(stack):
        add('medians', 'MISSING', f'not in {decomp_root}: {", ".join(_missing(stack))}',
            'run: lvmskyml medians')
    else:
        meta = fits.getdata(d.input_fits_meta, 'META')
        mjd = np.asarray(observing._extract_obstime_mjd(meta, {n.upper(): n for n in meta.names}), dtype=np.float64)
        add('medians', 'ok', f'{mjd.size} exposures, MJD {np.nanmin(mjd):.1f} to {np.nanmax(mjd):.1f}')

    # 2. decomposition
    coef = [d.coef_fits(a) for a in ('sci', 'sky1', 'sky2')]
    decomp = coef + [d.decomp_fits(a) for a in ('sci', 'sky1', 'sky2')]
    if _missing(decomp):
        add('decompose', 'MISSING', f'not in {decomp_root}: {", ".join(_missing(decomp))}',
            'run: lvmskyml decompose')
    elif Path(d.input_fits_flux).exists() and any(_older(f, [d.input_fits_flux]) for f in decomp):
        add('decompose', 'STALE', 'the median stack is newer than the decomposition', 'run: lvmskyml decompose')
    else:
        add('decompose', 'ok', 'coefficients and decompositions of the three telescopes')

    # 3. context
    tables = iono_corpus.paths(stem)
    solar = solar_activity.solar_activity_path()
    lines, status = [f'tables in {ionosphere.CONTEXT_TABLE_DIR}'], 'ok'
    absent = _missing([*tables.values(), solar, bubbles.CALIBRATION])
    if absent:
        status = 'MISSING'
        hwm = ('built' if (thermosphere.HWM_DIR / 'src').is_dir()
               else 'not built: python -m lvmskyml.context.thermosphere build-hwm')
        lines += [f'missing: {", ".join(absent)}',
                  'the build downloads the solar activity archive, IONEX maps and GNSS station-days into '
                  f'{ionosphere.CACHE_DIR} and needs HWM14 ({hwm})']
    else:
        built_from = {'iono': [d.input_fits_meta], 'roti': [tables['iono']], 'thermo': [tables['iono']],
                      'corpus': [tables['iono'], tables['roti'], tables['thermo'], *coef]}
        late = [f'{tables[k].name} is older than {n}' for k, src in built_from.items() for n in _older(tables[k], src)]
        corpus_mjd = np.load(tables['corpus'], allow_pickle=False)['obstime_mjd']
        end = solar_activity.load_solar_activity_table(verbose=False)['f107_mjd'][-1]
        if mjd is not None and np.nanmax(mjd) > end:
            late.append(f'the solar activity archive ends at MJD {end:.1f}, before the last exposure')
        status = 'STALE' if late else 'ok'
        n_stack = '' if mjd is None else f' of the {mjd.size} of the stack (rows without a valid pointing are left out)'
        lines += late or [f'corpus of {corpus_mjd.size} exposures{n_stack}',
                          f'solar activity to MJD {end:.1f}; nothing to download']
    add('context', status, *lines, status != 'ok' and 'run: lvmskyml context' + (' --force' * (not absent)))

    present = {Path(f).name: f for f in [*stack, *decomp, tables['corpus']]}

    # 4. [O I] 6300 model
    found, where = _find(oi_model, (MODEL_DIR,), '*.pkl',
                         lambda f: read_json(f.with_suffix('.json')).get('stem') == stem)
    found = [f for f in found if f.stem == OI_DEFAULT] or found
    if not found or not found[0].exists():
        add('oi-model', 'MISSING', f'no [O I] 6300 model of this stack ({where})', 'run: lvmskyml oi-model')
    else:
        rec = read_json(found[0].with_suffix('.json'))
        diff = changed_inputs(rec.get('input_files', {}), present) if rec.get('stem') == stem else None
        lines = [str(found[0])] + [f'also for this stack: {f.name}' for f in found[1:]]
        no_field = [f for f in _find(None, (MODEL_DIR,), '*.pkl', lambda f: read_json(f.with_suffix('.json')).get(
            'stem') == stem and read_json(f.with_suffix('.json')).get('sky_field') is False)[0]]
        lines.append(f'no-field model for exposures outside the corpus: {no_field[0].name}' if no_field else
                     'no no-field model of this stack: exposures outside its corpus keep the ML [O I] 6300 '
                     '(lvmskyml oi-model ... --no-sky-field)')
        if diff is None:
            add('oi-model', 'STALE', *lines, f'its record names the stack {rec.get("stem")!r}, not this one',
                'run: lvmskyml oi-model')
        elif diff:
            add('oi-model', 'STALE', *lines, 'built from other files: ' + ', '.join(diff),
                'run: lvmskyml oi-model')
        else:
            add('oi-model', 'ok', *lines, f'built {rec.get("created", "?")} from the present files')

    # 5. sky-transfer ensemble
    found, where = _find(ensemble, (MODEL_DIR,), '*.pt', lambda f: ensemble_record(f).get('decomp_stem') == stem)
    cache = moon_model_cache.cache_path(d.decomp_prefix)
    train_needs = [not os.environ.get('LVMCORE_DIR') and 'to train: LVMCORE_DIR is not set',
                   not Path(cache).exists() and f'to train: the Moon and zodiacal model cache is built first ({cache})']
    if not found or not found[0].exists():
        add('train', 'MISSING', f'no ensemble of this stack ({where})', 'run: lvmskyml train', *train_needs)
    else:
        rec, lines = ensemble_record(found[0]), [str(found[0])] + [f'also for this stack: {f.name}' for f in found[1:]]
        if len(found) > 1:
            lines.append('several ensembles: give one to single / batch with --ml-model-file')
        if not rec:
            add('train', 'note', *lines,
                f'no record beside it ({found[0].name}.corpus.json or {found[0].stem}.json): '
                'the stack it was trained on is unknown')
        elif rec.get('decomp_stem') != stem:
            add('train', 'STALE', *lines, f'trained on the stack {rec.get("decomp_stem")!r}, not this one',
                'run: lvmskyml train', *train_needs)
        elif 'input_files' in rec:
            diff = changed_inputs(rec['input_files'], present | {Path(f).name: f for f in tables.values()})
            add('train', 'STALE' if diff else 'ok', *lines,
                'trained on other files: ' + ', '.join(diff) if diff else f'{rec["rows"]} rows of the present files',
                diff and 'run: lvmskyml train', *(train_needs if diff else ()))
        else:  # the record has no input files: only the times can be compared
            late = _older(found[0], [*coef, *tables.values()])
            add('train', 'STALE' if late else 'ok', *lines,
                'older than ' + ', '.join(late) if late else
                f'{rec.get("rows")} rows; its record has no input files, so only the file times were compared',
                late and 'run: lvmskyml train', *(train_needs if late else ()))

    ready = all(s in ('ok', 'note') for stage, s, _ in report if stage in ('context', 'oi-model', 'train'))
    add('single, batch', 'ok' if ready else 'MISSING',
        'context tables, [O I] 6300 model and ensemble are in place' if ready else 'needs the stages above',
        ready and 'an exposure that is in no stored corpus still needs downloads for its context',
        ready and 'the plasma-bubble QA flag reads GNSS data from the download directory; --no-bubble-qa skips it')
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description='Check the files of every pipeline stage for one median stack. '
                                             'Builds, downloads and changes nothing.')
    ap.add_argument('--decomp-root', required=True, help='directory of the stack and its decomposition')
    ap.add_argument('--stem', required=True, help='file name of the stack without .fits')
    ap.add_argument('--ml-model-file', '--ensemble',
                    help=f'ensemble .pt (default: the one of this stack in {MODEL_DIR})')
    ap.add_argument('--oi-model', help='[O I] 6300 model .pkl (default: the one of this stack in '
                                       + str(MODEL_DIR) + ')')
    args = ap.parse_args(argv)
    report = check(args.decomp_root, args.stem, args.ml_model_file, args.oi_model)
    for stage, status, lines in report:
        print(f'{stage:<14} {status}')
        for line in lines:
            print(f'{"":<14}   {line}')
    raise SystemExit(any(s in ('MISSING', 'STALE') for _, s, _ in report))


if __name__ == '__main__':
    main()
