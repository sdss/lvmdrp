# encoding: utf-8
"""Tests for reading cached Gaia XP spectra."""

import numpy as np
import pytest

from lvmdrp.core.fluxcal import GaiaXPSpectra, _parse_xp_array


WAVE = np.array([336.0, 338.0, 340.0])
FLUX = np.array([1.0409472193611041e-14, 9.652513140200273e-15, np.nan])


def _numpy1_form(values):
    """Return an array field as gaiaxpy writes it under NumPy 1 (or gaiaxpy >= 2.1.3)."""
    return '(' + ', '.join(repr(float(v)) for v in values) + ')'


def _numpy2_form(values):
    """Return an array field as gaiaxpy < 2.1.3 writes it under NumPy 2."""
    return '(' + ', '.join(f'np.float64({float(v)!r})' for v in values) + ')'


@pytest.mark.parametrize('form', [_numpy1_form, _numpy2_form])
def test_parse_xp_array(form):
    np.testing.assert_array_equal(_parse_xp_array(form(FLUX)), FLUX)


def test_parse_xp_array_integers():
    np.testing.assert_array_equal(_parse_xp_array('(336, 338, 340)'), WAVE)


@pytest.mark.parametrize('form', [_numpy1_form, _numpy2_form])
def test_load_cached_xp_spectrum(tmp_path, form):
    source_id = 1201944574858112512
    (tmp_path / f'gaia_spec_{source_id}_sampling.csv').write_text(f'pos\n"{form(WAVE)}"\n')
    (tmp_path / f'gaia_spec_{source_id}.csv').write_text(
        f'source_id,flux,flux_error\n{source_id},"{form(FLUX)}","{form(FLUX)}"\n')

    wave, flux = GaiaXPSpectra(cache_dir=tmp_path).load_xp_spectra(source_id, convert_to_cgs=False)

    np.testing.assert_array_equal(wave, WAVE)
    np.testing.assert_array_equal(flux, np.atleast_2d(FLUX))
