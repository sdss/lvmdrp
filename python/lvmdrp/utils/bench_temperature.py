# encoding: utf-8
#
# Temperatures of the optical bench of the science telescope

"""The temperatures of the optical bench of the science telescope, inside (``BENTEMPI``) and outside
(``BENTEMPO``), in the headers of the reduced frames.

The spectrograph frames do not have them. The guide camera of the science telescope records them, but
only from MJD 60720 and only while it guides, so not during twilights. lvmcore has the telemetry record of
the two sensors, in ``temperatures/bench_temperatures.csv.gz``. A recorded header value is never replaced:
the record is used only if neither the frame nor the guide camera has the value. How the record was made
and how to extend it: ``temperatures/README.md`` in lvmcore.
"""

import functools
import os
import pathlib

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from lvmdrp import log, path

RECORD = 'temperatures/bench_temperatures.csv.gz'
SENSORS = {'BENTEMPI': 'inside', 'BENTEMPO': 'outside'}
VALID = (-30.0, 45.0)   # deg C; missing values are -999
MAX_GAP = 900           # s between two values of the record to interpolate
MAX_DISTANCE = 300      # s to the nearest value at the edge of a gap


def _valid(value):
    """The value as a number, or None if it is missing or not a temperature."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if VALID[0] < value < VALID[1] else None


@functools.lru_cache(maxsize=1)
def read_record():
    """The record of the two sensors in lvmcore.

    Returns:
        DataFrame with ``time`` (s since 1970, UTC), ``inside`` and ``outside`` (deg C), or None if
        the file is missing or cannot be read.
    """
    filename = pathlib.Path(os.getenv('LVMCORE_DIR', '')) / RECORD
    if not filename.exists():
        log.warning(f'{filename} not found: no bench temperatures for frames without a recorded value')
        return None
    try:
        return pd.read_csv(filename, comment='#')
    except (OSError, EOFError, ValueError) as e:
        log.warning(f'cannot read {filename}: {e}')
        return None


def temperature_at(record, time, sensor):
    """The temperature of a sensor at a time, from the record.

    Args:
        record: the record (:func:`read_record`)
        time: seconds since 1970 (UTC)
        sensor: ``inside`` or ``outside``

    Returns:
        the temperature in deg C, or None in a gap of the record
    """
    times, values = record['time'].to_numpy(), record[sensor].to_numpy()
    i = int(np.searchsorted(times, time))
    if 0 < i < times.size and times[i] - times[i-1] <= MAX_GAP:
        return float(np.interp(time, times[i-1:i+1], values[i-1:i+1]))
    near = [k for k in (i - 1, i) if 0 <= k < times.size and abs(times[k] - time) <= MAX_DISTANCE]
    return float(values[near[0]]) if near else None


@functools.lru_cache(maxsize=16)
def read_guider(sjd, expnum):
    """The bench temperatures in the image of the science guide camera, {keyword: value}."""
    filename = path.full('lvm_agcam_coadd', mjd=sjd, specframe=expnum, tel='sci')
    if not os.path.isfile(filename):
        return {}
    try:
        header = fits.getheader(filename, 1)
    except (OSError, IndexError) as e:
        log.warning(f'cannot read the header of {filename}: {e}')
        return {}
    values = {key: _valid(header.get(key)) for key in SENSORS}
    return {key: value for key, value in values.items() if value is not None}


def add_bench_temperatures(header, sjd):
    """Write the bench temperatures of a frame into its header.

    For each sensor the first of these that has a value: the header itself, the image of the science
    guide camera, the record in lvmcore at the middle of the exposure. ``BENSRCI`` and ``BENSRCO`` say
    which: ``frame``, ``guider``, ``record`` or ``none``. ``BENRATEI`` and ``BENRATEO`` are the
    changes over the hour before, from the record. A value that is not known is not written.

    Args:
        header: header of a raw frame, changed in place
        sjd: the SDSS MJD of the night

    Returns:
        the header
    """
    record = read_record()
    try:
        middle = Time(header['OBSTIME'], scale='utc').unix + float(header.get('EXPTIME', 0)) / 2
    except (KeyError, TypeError, ValueError):
        middle = None

    for key, sensor in SENSORS.items():
        now = hour_ago = None
        if record is not None and middle is not None:
            now, hour_ago = (temperature_at(record, middle - back, sensor) for back in (0, 3600))

        value, source = _valid(header.get(key)), 'frame'
        if value is None:
            value, source = read_guider(sjd, header.get('EXPOSURE')).get(key), 'guider'
        if value is None:
            value, source = now, 'record'
        if value is None:
            source = 'none'
        elif source != 'frame':
            header[key] = (round(value, 2), f'[deg C] science telescope bench, {sensor}')
        header[f'BENSRC{key[-1]}'] = (source, f'source of {key}: frame, guider, record, none')
        if now is not None and hour_ago is not None:
            header[f'BENRATE{key[-1]}'] = (round(now - hour_ago, 2), f'[deg C] change of {key} over the hour before')
    return header
