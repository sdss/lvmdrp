"""Run one CFrame without overwriting a DRP product."""

import os

os.environ.setdefault('MPLBACKEND', 'Agg')
# One native thread per numerical worker; must be set before numpy is imported.
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse  # noqa: E402
import logging  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='lvmCFrame FITS input')
    parser.add_argument('--ensemble', required=True, help='Trusted trained ensemble .pt archive')
    parser.add_argument('--gaia-dir', help='Per-fiber Gaia tables to use instead of the Gaia cache of lvmdrp')
    parser.add_argument('--lsf-calibration', help='Survey ASCII LSF directory (bundled by default)')
    parser.add_argument('--output', help='Output path; default is adjacent lvmSFrame-skyml-*.fits')
    parser.add_argument('--jobs', type=int, default=1, help='Fiber fit worker processes')
    parser.add_argument('--survey-only', action='store_true', help='Use survey R/Z for the validation baseline')
    parser.add_argument('--oi-model', help='Saved [O I] 6300 model (.pkl of lvmskyml.prediction.oi6300_build); '
                        'its value replaces the ensemble coefficient of the line')
    parser.add_argument('--oi-model-no-field', help='[O I] 6300 model without the night field, used where '
                        '--oi-model gives no value (exposure outside its corpus)')
    parser.add_argument('--no-bubble-qa', action='store_true', help='Skip the GNSS ROTI plasma-bubble QA flag')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    from lvmskyml.sky_model import default_models
    from lvmskyml.subtraction.pipeline import run

    try:
        _, args.oi_model, args.oi_model_no_field = default_models(args.ensemble, args.oi_model,
                                                                  oi_no_field=args.oi_model_no_field)
    except ValueError as error:
        parser.error(str(error))

    output = run(
        args.input,
        args.ensemble,
        gaia_dir=args.gaia_dir,
        lsf_calibration=args.lsf_calibration,
        output=args.output,
        jobs=args.jobs,
        survey_only=args.survey_only,
        bubble_qa=not args.no_bubble_qa,
        oi_model=args.oi_model,
        oi_model_no_field=args.oi_model_no_field,
    )
    logging.getLogger(__name__).info('Published %s', output)


if __name__ == '__main__':
    main()
