"""A Gaia service that takes the connection and never answers must not stop a reduction."""
import http.client
import socket
import sys
import time
import types

import pytest

from lvmdrp.core import fluxcal


@pytest.fixture
def silent_server(monkeypatch):
    """Port of a server that accepts connections and never answers; the time limit is short."""
    monkeypatch.setattr(fluxcal, 'GAIA_JOB_TIMEOUT', 0.3)
    with socket.create_server(('127.0.0.1', 0)) as server:
        yield server.getsockname()[1]


def fake_astroquery(monkeypatch, launch_job):
    module = types.ModuleType('astroquery.gaia')
    module.Gaia = types.SimpleNamespace(launch_job=launch_job)
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', module)


def ask_like_astroquery(port):
    """As astroquery does: a connection for which no time limit is given."""
    connection = http.client.HTTPConnection('127.0.0.1', port)
    try:
        connection.request('GET', '/')
        return connection.getresponse()
    finally:
        connection.close()


def test_esa_query_gives_up(monkeypatch, silent_server):
    fake_astroquery(monkeypatch, lambda query: ask_like_astroquery(silent_server))
    before, start = socket.getdefaulttimeout(), time.monotonic()
    with pytest.raises(TimeoutError):
        fluxcal.esa_query('SELECT 1')
    assert time.monotonic() - start < 5
    assert socket.getdefaulttimeout() == before


def test_tap_job_gives_up(silent_server):
    start = time.monotonic()
    with pytest.raises(Exception, match='(?i)timed out'):
        fluxcal.tap_job(f'http://127.0.0.1:{silent_server}/tap', 'SELECT 1')
    assert time.monotonic() - start < 5


def test_field_stars_asks_the_next_service(monkeypatch, silent_server, tmp_path):
    fake_astroquery(monkeypatch, lambda query: ask_like_astroquery(silent_server))
    monkeypatch.setattr(fluxcal, 'GAIA_RETRY_WAITS', ())
    monkeypatch.setattr(fluxcal, '_gaia_down', {})
    asked = []

    def job(url, query, timeout=None, maxrec=None):
        asked.append((url, timeout))
        return fluxcal.Table({'source_id': [5], 'ra': [1.0], 'dec': [2.0], 'phot_g_mean_mag': [12.0],
                              'bp_rp': [0.8], 'has_xp_continuous': [True]})
    monkeypatch.setattr(fluxcal, 'tap_job', job)
    stars = fluxcal.GaiaXPSpectra(cache_dir=tmp_path).fetch_field_stars('1', 1.0, 2.0, 16.5)
    assert list(stars['source_id']) == [5]
    assert asked == [(fluxcal.ESA_TAP, fluxcal.ESA_JOB_TIMEOUT)]
