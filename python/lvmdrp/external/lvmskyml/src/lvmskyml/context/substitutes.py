"""Substitutes for outside data that are missing when one exposure is subtracted.

The ionosphere maps, the solar activity archive and the HWM14 wind model may be unavailable: not published yet, a
server that does not answer, a model that was not compiled.  Inside ``allowed()`` the functions that read them use a
substitute and record it; everywhere else (training, the stored context tables, ``prepare-context``) they raise, so a
substitute never enters a table or a cache.  ``LVMSKY_STRICT_CONTEXT=1`` turns substitutes off altogether.

================  ==============================================================================================
ionosphere map    the latest earlier map, same hour, at most ``MAX_MAP_LAG_DAYS`` old; else ``TYPICAL_TEC``
F10.7             the last value for ``F107_LAST_DAYS`` after the end of the archive, then the last 81-day mean
81-day F10.7      the last value
Kp                the last window for one day after the end of the archive, then ``TYPICAL_KP``
no archive        ``TYPICAL_F107``, ``TYPICAL_KP``
HWM14             ``TYPICAL_WIND``
================  ==============================================================================================

The rules follow the scatter between a substitute and the true value.  log10 VTEC at one hour and place: 0.13 dex
for a map one or two days old, 0.16 for 7 days, 0.19 for 14 days, 0.30 for one fixed value.  F10.7: 24 sfu for the
last value at 3 days and 40 at 7 days, 28 for the 81-day mean at either.  Kp: 1.6 or more for a value one or more days
old, 1.4 for the median.  Typical values are medians over the 1.4.0-alpha context tables (all telescopes).
"""

import logging
import os
from contextlib import contextmanager

LOG = logging.getLogger(__name__)

MAX_MAP_LAG_DAYS = 14
MAX_FAILED_DOWNLOAD_SECONDS = 60.0  # after this long in failed attempts only cached earlier maps are tried
TYPICAL_TEC = {'vtec': 26.2, 'vtec_rms': 3.25, 'dvtec_dt': -2.3, 'dlog10vtec_dt': -0.046, 'dlog10vtec_dlat': 0.020,
               'dlog10vtec_dlon': -0.0069}
F107_LAST_DAYS = 3.0
TYPICAL_F107 = 155.0
TYPICAL_KP = 2.0
TYPICAL_WIND = {'wind_mer_mag': 45.9, 'wind_w': 20.2}


class Record:
    """What was substituted: ``used`` maps a source to its substitute; the rest avoids repeated failed downloads."""

    def __init__(self):
        self.used = {}
        self.missing_days = set()
        self.failed_seconds = 0.0

    def add(self, source, substitute, reason):
        if self.used.get(source, {}).get('substitute') != substitute:
            LOG.warning('%s is missing, using %s instead: %s', source, substitute, reason)
        self.used[source] = {'substitute': substitute, 'reason': str(reason)}

    def summary(self):
        """One header value, e.g. ``ionosphere=UQRG-2d wind=typical``; ``none`` without substitutes."""
        return ' '.join(f'{k}={v["substitute"]}' for k, v in sorted(self.used.items())) or 'none'


_ACTIVE = None


def active():
    """The ``Record`` of the enclosing ``allowed()``, or None where missing data must raise."""
    return _ACTIVE


@contextmanager
def allowed():
    """Allow substitutes inside the block; yields the ``Record`` (empty and inactive in strict mode)."""
    global _ACTIVE
    previous, record = _ACTIVE, Record()
    strict = os.environ.get('LVMSKY_STRICT_CONTEXT', '').strip().lower() in ('1', 'true', 'yes', 'on')
    _ACTIVE = None if strict else record
    try:
        yield record
    finally:
        _ACTIVE = previous
