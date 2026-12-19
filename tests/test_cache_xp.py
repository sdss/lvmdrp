# encoding: utf-8
#
# The closing summary of drp cache-std-xp / cache-sci-xp covers every night

import pandas as pd
import pytest
from astropy.io import fits

import lvmdrp.main as main


class _Fits:
    def __init__(self, header):
        self.header = header

    def __enter__(self):
        return [self]

    def __exit__(self, *args):
        return False


@pytest.fixture
def two_nights(monkeypatch):
    """ night 60001: exposures 1, 2 (2 fails); night 60002: exposure 3 """
    def frames(mjd):
        expnums = {60001: [1, 2], 60002: [3]}[mjd]
        return pd.DataFrame({'mjd': mjd, 'expnum': expnums, 'camera': 'b1', 'imagetyp': 'object', 'qaqual': 'GOOD'})

    header = fits.Header({'STD1ID': 42, 'STD1ACQ': True, 'POSCIRA': 10.0, 'POSCIDE': -20.0, 'POSCIPA': 0.0})
    monkeypatch.setattr(main, 'get_frames_metadata', frames)
    monkeypatch.setattr(main.path, 'full', lambda *a, **k: f"raw_{k.get('expnum', k.get('specframe'))}")
    monkeypatch.setattr(main.fits, 'open', lambda p: _Fits(header))
    monkeypatch.setattr(main, 'load_guider_header', lambda p: None)
    messages = []
    monkeypatch.setattr(main.log, 'info', messages.append)
    return messages


def test_cache_std_xp_summary_all_nights(two_nights, monkeypatch):
    messages = two_nights
    calls = []

    def fetch(source_ids, **kwargs):
        calls.append(source_ids)
        if len(calls) == 2:
            raise RuntimeError('service down')
    monkeypatch.setattr(main.fluxcal, 'get_xp_spectra_from_ids', fetch)
    main.cache_std_xp_spectra([60001, 60002])
    assert 'standard-star' in messages[0]
    assert 'cached Gaia XP spectra for 2 exposures on 2 nights (0 skipped), with 1 fails' in messages[-1]


def test_cache_sci_xp_summary_all_nights(two_nights, monkeypatch):
    messages = two_nights

    def fetch(expnum, ra, dec, **kwargs):
        if expnum == 2:
            raise RuntimeError('service down')
    monkeypatch.setattr(main.fluxcal, 'get_xp_spectra_from_tile', fetch)
    main.cache_sci_xp_spectra([60001, 60002], min_acquired=999)
    assert 'cached Gaia XP spectra for 2 exposures on 2 nights (0 skipped), with 1 fails' in messages[-1]
    assert 'failed_expnums = [2]' in messages[-1]

    messages.clear()
    main.cache_sci_xp_spectra([60001, 60002], min_acquired=1, dry_run=True)
    assert 'would cache Gaia XP spectra for 0 exposures on 2 nights (3 skipped), with 0 fails' in messages[-1]
