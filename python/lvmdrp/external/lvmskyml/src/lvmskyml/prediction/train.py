"""Train the sky-transfer ensemble on a decomposed median stack and save it for SkyML.

    python -m lvmskyml.prediction.train --decomp-root DIR --stem STEM --output ENSEMBLE.pt

The network is the dual-encoder group-head model with the ionospheric context as an input and three line
heads ([O I] 6300/6364, O I 7774+8446, [N I] 5199) that also read the ``iono_*`` context columns and the SkyNear /
SkyFar scores of the three line groups.  Steps: load the three decompositions, filter the rows, add the context, fit
the compressors on the Moon-phase split, train the seeds, save.

Inputs, all files of earlier steps:

* the stack and its decomposition under ``--decomp-root`` (``STEM.fits``, ``STEM_meta_only.fits``,
  ``STEM_every10.fits``, the three ``_meta_coef`` and ``_decomp`` files);
* the context tables of the stack, with the solar activity archive (``lvmskyml.context.iono_corpus``, directory
  ``LVMSKY_IONO_TABLES``).
  A row that is not in the tables stops the run: nothing is downloaded or recomputed here;
* ``$LVMCORE_DIR`` (extinction curve, sensitivity curves of the flux loss);
* the Moon / zodiacal model cache of the stack, built beside the decomposition on first use
  (``python -m lvmskyml.prediction.moon_model_cache``; a slow step for a full stack).

``ENSEMBLE.pt.corpus.json`` records the stack, the number of training rows, their hash and the identity of the
input files (read by ``lvmskyml.check``).  The standard place of the ensemble is the model directory
``LVMSKY_MODELS`` (default the sky-model version).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from lvmskyml.context import stack_rows
from lvmskyml.prediction import coef_groups
from lvmskyml.prediction import ctx_features
from lvmskyml.prediction import row_filters

LINE_HEADS = ('iono_red', 'iono_rec', 'iono_n')  # [O I] 6300/6364, O I 7774+8446, [N I] 5199
_MOON_ZODI_CTX = ('airmass', 'vanrhijn_285km', 'ecl_beta_deg', 'ecl_lon_sin', 'ecl_lon_cos', 'zodi_log10_v', 'sun_sep',
                  'moon_alt', 'moon_sep', 'moon_phase_sin', 'moon_phase_cos', 'moon_fli', 'moon_up_smooth',
                  'moon_airmass_up', 'moon_signal_proxy')
_PHYSICS_ONLY = ('zodi_po_log10', 'moon_frac_po')
# Settings that differ from trainer.default_dual_group_config.
DEPLOYED = {
    'n_epochs': 400, 'weight_decay': 2.0e-4, 'zodi_head_extra_dims': (), 'moon_group_weight': 3.0,
    'flux_mse_groups': ('moon', 'zodi', 'continuum'), 'flux_amp_lambda': {'moon': 5.0, 'zodi': 0.0},
    'blend_init_alpha': 0.85, 'alpha_lr_mult': 30.0, 'ensemble_workers': 4,
    'zodi_ctx_restriction': (*_MOON_ZODI_CTX[:7], 'sun_alt', 'alt', *_MOON_ZODI_CTX[7:], *_PHYSICS_ONLY),
    'moon_zodi_ctx_restriction': (*_MOON_ZODI_CTX, 'moon_fli_x_phase_cos', 'moon_sig_x_lon_cos', 'moon_sig_x_lon_sin',
                                  *_PHYSICS_ONLY),
}
FILTERS = {'thin_every_n': 1, 'chi2_qmax': 90.0, 'chi2_min': 0.0, 'chi2_max': 10.0,
           'hard_coef_bounds': {'feo': (0.0, 36.01), 'atom_k': (0.0, 10.01)},
           'kappa': 8.0, 'kappa_iter': 3, 'oh_kappa': 6.0, 'oh_kappa_iter': 3,
           'reversal_min_component_frac': 0.05, 'reversal_min_separation': 0.0}


def train_config():
    """The deployed training configuration with the three line heads and their direct inputs."""
    from lvmskyml.prediction import trainer

    cfg = {**trainer.default_dual_group_config, **DEPLOYED}
    floor = dict(trainer.DEFAULT_COEF_ERR_SIGMA_FLOOR_BY_GROUP)
    cfg['coef_err_sigma_floor_rel'] = floor | {g: floor['ionospheric'] for g in LINE_HEADS}
    cfg['head_dim'] = {'default': cfg['head_dim'], 'iono_red': 64, 'iono_rec': 96, 'iono_n': 32}
    cfg['group_weight_overrides'] = {'iono_red': 0.125, 'iono_n': 0.125, 'iono_rec': 0.25 * np.sqrt(2.0)}
    cfg['iono_head_groups'] = cfg['iono_head_scores'] = LINE_HEADS
    return cfg


def load_rows(paths):
    """The filtered training rows of a stack with the full context; ``paths`` is a ``corpus_files.DataConfig``."""
    from astropy.io import fits

    triplet = stack_rows.build_triplet_coef_dataset(
        input_fits_path=paths.input_fits_meta, sky_near_decomp_fits_path=paths.coef_fits('sky1'),
        sky_far_decomp_fits_path=paths.coef_fits('sky2'), sci_decomp_fits_path=paths.coef_fits('sci'),
        context_columns=list(paths.context_columns), return_chi2=True)
    wave = np.asarray(fits.getdata(paths.input_fits_for_basis, 'WAVE'), dtype=float)
    arms = {'near': 'sky1', 'far': 'sky2', 'sci': 'sci'}
    rows = row_filters.apply_triplet_filters(
        triplet, **FILTERS, exclude_field_regions=[row_filters.LMC_EXCLUSION, row_filters.SMC_EXCLUSION],
        reversal_decomp_fits={k: paths.decomp_fits(a) for k, a in arms.items()},
        reversal_wave=wave if wave.ndim == 1 else wave[0],
        colour_excess_input_fits=paths.input_fits_flux, colour_excess_max=row_filters.SCI_COLOUR_EXCESS_MAX,
        diffuse_zeroed_frac=row_filters.DIFFUSE_ZEROED_FRAC)
    ctx_features._augment_triplet_with_ecliptic(rows, force=True, meta_fits_path=paths.input_fits_meta)
    ctx_features._augment_triplet_with_physics_priors(rows, force=True)
    ctx_features._augment_triplet_with_moon_model(rows, paths.decomp_prefix, force=True)
    ctx_features._augment_triplet_with_ionosphere(rows, force=True)
    ctx_features._augment_triplet_with_thermosphere(rows, force=True, extra=True)
    computed = int(np.sum(rows['thermosphere_source'] != 'table'))
    if computed:
        raise SystemExit(f'{computed} of {len(rows["thermosphere_source"])} training rows are not in the ionospheric '
                         'context tables of this stack. Build them first (context step) and check '
                         'LVMSKY_IONO_TABLES.')
    ctx_features._augment_triplet_with_bubble_prior(rows, force=True)
    ctx_features._augment_triplet_with_sky_lines(rows, rows['coef_near'], rows['coef_far'], rows['coef_names'])
    index = np.asarray(rows['row_index'], dtype=np.int64)
    for arm, name in arms.items():  # per-row covariance of the Moon and zodiacal coefficients, where stored
        with fits.open(paths.decomp_fits(name)) as hdul:
            for block in ('moon', 'zodi'):
                hdu = f'COEF_COV_{block.upper()}'
                rows[f'coef_cov_{block}_{arm}'] = (np.asarray(hdul[hdu].data[index], dtype=np.float64)
                                                   if hdu in hdul else None)
    return rows


def corpus_id(rows, stem):
    """Stem, row count and SHA-256 of the times and the three coefficient matrices of the training rows."""
    digest = hashlib.sha256()
    for key in ('obstime_mjd', 'coef_sci', 'coef_near', 'coef_far'):
        digest.update(np.ascontiguousarray(rows[key]).tobytes())
    return {'decomp_stem': str(stem), 'rows': int(len(rows['obstime_mjd'])), 'sha256': digest.hexdigest()}


def write_split(path, rows, meta_path, parts):
    """CSV of every training row: exposure number, time and the part (train, val, test) it belongs to."""
    from astropy.io import fits

    expnum = np.asarray(fits.getdata(meta_path, 'META')['expnum'])[np.asarray(rows['row_index'], int)]
    part = np.full(expnum.size, '', dtype='U5')
    for name, index in parts.items():
        part[np.asarray(index, int)] = name
    lines = [f'{e},{t:.8f},{p}' for e, t, p in zip(expnum, rows['obstime_mjd'], part)]
    Path(path).write_text('expnum,obstime_mjd,part\n' + '\n'.join(lines) + '\n')


def train(decomp_root, stem, output, overrides=None):
    """Train the ensemble on the stack ``decomp_root/stem`` and save it to ``output``."""
    from lvmskyml.prediction import compressor, serialization, trainer, wavelengths
    from lvmskyml.context.corpus_files import DataConfig
    from lvmskyml.prediction.ml_utils import moon_phase_deg_from_ctx, split_indices_by_moon_phase

    paths = DataConfig(decomp_data_root=str(decomp_root), decomp_stem=stem)
    rows = load_rows(paths)
    print(f'{len(rows["obstime_mjd"])} training rows, {len(rows["ctx_names"])} context columns')
    ext = wavelengths.resolve_wavelengths_and_extinction(rows, input_fits_for_basis=paths.input_fits_for_basis,
                                                         use_fitted_extinction=True, verbose=True)
    groups = coef_groups.split_ionospheric_group(ext.group_indices, rows['coef_names'])
    n_moon, n_zodi = wavelengths.infer_spline_knots(rows['coef_names'])
    fit, val, test = split_indices_by_moon_phase(rows['obstime_mjd'], moon_phase_deg_from_ctx(rows), seed=42)
    compressors, geom = compressor.fit_all_group_compressors(
        rows, groups, train_idx=fit, held_idx=val, xarm_threshold=compressor.COMPRESSION_XARM_THRESHOLD, verbose=True)
    rows['compress_train_idx'], rows['compress_val_idx'], rows['compress_test_idx'] = fit, val, test
    artifacts = trainer.Trainer(cfg=train_config() | (overrides or {})).run_ensemble(
        rows, compressors, groups, geom, input_fits_for_basis=paths.input_fits_for_basis,
        input_fits_flux=paths.input_fits_flux, n_moon_knots=n_moon, n_zodi_knots=n_zodi, verbose=True)
    saved = serialization.save_ensemble(artifacts.mlp_artifacts, output)
    from lvmskyml.provenance import file_record
    from lvmskyml.context import iono_corpus

    inputs = [paths.input_fits_flux, paths.input_fits_meta, *(paths.coef_fits(a) for a in ('sci', 'sky1', 'sky2')),
              *(paths.decomp_fits(a) for a in ('sci', 'sky1', 'sky2')), *iono_corpus.paths(stem).values()]
    record = corpus_id(rows, stem) | {'input_files': file_record(inputs)}
    Path(f'{saved}.corpus.json').write_text(json.dumps(record, indent=1) + '\n')
    write_split(f'{saved}.split.csv', rows, paths.input_fits_meta, {'train': fit, 'val': val, 'test': test})
    return saved


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train the sky-transfer ensemble on a decomposed median stack. Reads the '
                                             'decomposition and the ionospheric context tables; downloads nothing.')
    ap.add_argument('--decomp-root', required=True, help='directory of the stack and its decomposition')
    ap.add_argument('--stem', required=True, help='file name of the stack without .fits')
    ap.add_argument('--output', required=True, type=Path, help='ensemble file to write (.pt)')
    ap.add_argument('--overwrite', action='store_true', help='replace an existing ensemble file')
    ap.add_argument('--workers', type=int, help='seeds trained in parallel (default 4)')
    ap.add_argument('--seeds', type=int, nargs='+', help='seeds of the ensemble (default 42 ... 51)')
    ap.add_argument('--epochs', type=int, help='epochs per seed (default 400); with --seeds, for a short test run')
    args = ap.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        ap.error(f'{args.output} exists; give --overwrite or another --output')
    if not os.environ.get('LVMCORE_DIR'):
        ap.error('LVMCORE_DIR is not set (extinction and sensitivity curves)')
    given = {'ensemble_workers': args.workers, 'ensemble_seeds': args.seeds and tuple(args.seeds),
             'n_epochs': args.epochs}
    print(f'ensemble saved: {train(args.decomp_root, args.stem, args.output, {k: v for k, v in given.items() if v})}')


if __name__ == '__main__':
    main()
