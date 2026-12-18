# encoding: utf-8
#
# drp gaia-cache: the options, and what is passed on to utils.gaiacache

import pytest
from click.testing import CliRunner

from lvmdrp.cli.drp import cli
from lvmdrp.utils import gaiacache


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(gaiacache, 'check_or_fetch', lambda mjds, **kw: calls.append((mjds, kw)))
    monkeypatch.setattr(gaiacache, 'nights_with_data', lambda first, last: [first, last])
    return calls


@pytest.mark.parametrize('args, mjds, fetch', [
    (['--check', '--mjd', '61389'], [61389], False),
    (['--fetch', '-m', '61389'], [61389], True),
    (['--check', '--mjd-list', '61389,61391'], [61389, 61391], False),
    (['--check', '--mjd-range', '61385-61391'], [61385, 61391], False),
])
def test_nights_and_action(calls, args, mjds, fetch):
    result = CliRunner().invoke(cli, ['gaia-cache'] + args)
    assert result.exit_code == 0, result.output
    assert calls == [(mjds, {'fetch': fetch, 'fetch_from': ['utah', 'gaia'], 'cache_dir': None,
                             'table_prefix': 'gaia_cache'})]


def test_other_options(calls):
    result = CliRunner().invoke(cli, ['gaia-cache', '--fetch', '--mjd', '61389', '--skip-utah',
                                      '--gaia-cache-dir', '/x/gaia_cache', '--table-prefix', 'n61389'])
    assert result.exit_code == 0, result.output
    assert calls == [([61389], {'fetch': True, 'fetch_from': ['gaia'], 'cache_dir': '/x/gaia_cache',
                                'table_prefix': 'n61389'})]


@pytest.mark.parametrize('args', [
    ['--mjd', '61389'],                                   # neither --check nor --fetch
    ['--check', '--fetch', '--mjd', '61389'],             # both
    ['--check'],                                          # no nights
    ['--check', '--mjd', '61389', '--mjd-range', '61385-61391'],  # two ways of giving nights
    ['--check', '--mjd-range', '61385'],                  # not a range
    ['--check', '--skip-utah', '--mjd', '61389'],         # --skip-utah without --fetch
])
def test_usage_errors(calls, args):
    result = CliRunner().invoke(cli, ['gaia-cache'] + args)
    assert result.exit_code == 2 and calls == []

