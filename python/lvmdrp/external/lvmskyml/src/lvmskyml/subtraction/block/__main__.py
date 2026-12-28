"""Subtract sky from one CFrame with a sky-only global block LSF."""
from __future__ import annotations

import argparse
import logging

from lvmskyml.subtraction.block.options import DEFAULTS, HELP
from lvmskyml.subtraction.block.resources import limit_environment

limit_environment()


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


class AbbreviationParser(argparse.ArgumentParser):
    def _get_option_tuples(self, option_string):
        matches = super()._get_option_tuples(option_string)
        matching = [m for m in matches if m[1] not in ("--ml-model-file", "--reuse-state")]
        # An abbreviation such as --r means --reference-prior, not --reuse-state.
        return matching if len(matching) == 1 else matches


def build_parser():
    description = __doc__ + """

Examples:
  python -m lvmskyml.subtraction.block /data/lvmCFrame-00011017.fits \\
    --ml-model-file /models/sky.pt --nproc 1 \\
    --output /results/lvmSFrame-skyml-block-00011017.fits

  python -m lvmskyml.subtraction.block /data/lvmCFrame-00011017.fits \\
    --ensemble /models/sky.pt --keep-preparation

The same as lvmskyml single. All commands: lvmskyml --help
Ordinary operation computes intermediate state in memory and writes the final
SFrame; saved-state reuse is a special optional mode.
"""
    parser = AbbreviationParser(description=description, formatter_class=HelpFormatter,
                          usage="python -m lvmskyml.subtraction.block INPUT [OPTIONS]")
    parser.add_argument("input", help="One observed-flux lvmCFrame FITS path.")
    parser.add_argument("--output", help="One final lvmSFrame-skyml-block-* FITS; default beside INPUT. Existing files are protected.")
    parser.add_argument("--ml-model-file", "--ensemble", dest="ensemble", help=HELP["ensemble"])
    parser.add_argument("--oi-model", help=HELP["oi_model"])
    parser.add_argument("--oi-model-no-field", help=HELP["oi_model_no_field"])
    parser.add_argument("--no-bubble-qa", dest="bubble_qa", action="store_false", help=HELP["no_bubble_qa"])
    parser.add_argument("--gaia-dir", help=HELP["gaia_dir"])
    parser.add_argument("--reuse-state", "--seed", dest="seed", help=HELP["seed"])
    parser.add_argument("--nproc", "--jobs", dest="jobs", type=int, default=8, help=HELP["jobs"])
    for name in ("slit_count", "offset_count", "wave_count"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=DEFAULTS[name], help=HELP[name])
    for name in ("offset_roughness", "wave_roughness", "slit_roughness", "reference_prior"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=DEFAULTS[name], help=HELP[name])
    parser.add_argument("--centered", action="store_true", help=HELP["centered"])
    parser.add_argument("--keep-preparation", action="store_true", help=HELP["keep_preparation"])
    parser.add_argument("--fit-sky-fibers", action="store_true", help=HELP["fit_sky_fibers"])
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from lvmskyml.sky_model import default_models
    try:
        args.ensemble, args.oi_model, args.oi_model_no_field = default_models(args.ensemble, args.oi_model,
                                                                              oi_no_field=args.oi_model_no_field)
    except ValueError as error:
        parser.error(str(error))
    from lvmskyml.subtraction.block.pipeline import run

    kwargs = vars(args).copy()
    input_path = kwargs.pop("input")
    print(run(input_path, **kwargs))


if __name__ == "__main__":
    main()
