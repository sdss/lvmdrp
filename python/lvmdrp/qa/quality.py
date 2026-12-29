# encoding: utf-8
"""Quality flags the pipeline sets while it reduces an exposure.

The steps of the reduction report what happened with :func:`record`, one call for each check. What
the flags mean is in :mod:`lvmdrp.utils.bitmask` (``ExposureQuality``, ``ChannelQuality`` and
``FiberQuality``); the limits that decide whether a flag is set, and how the flags of spectrographs
and channels are combined, are here and nowhere else.

In the headers:

- ``DRPQUAL``: flags of the exposure; ``DRPQUALB``, ``DRPQUALR`` and ``DRPQUALZ``: of each channel
- ``DRPCHK``, ``DRPCHKB``, ``DRPCHKR``, ``DRPCHKZ``: the same bits, set where the check was made. A
  flag that is not set says that there is no problem only if its check was made.

The column ``drpqual`` of the SLITMAP has the flags of each fiber.
"""

import numpy as np

from lvmdrp.utils.bitmask import ChannelQuality, ExposureQuality, FiberQuality


CHANNELS = 'brz'

# limits
MAX_SATURATED_FRACTION = 0.01  # of the pixels of a camera
MAX_SUBSTITUTED_BLOCKS = 3     # fiber blocks of a camera with a substitute shift
MAX_SENSITIVITY_RATIO = 5.0    # of two channels, against the reference curves, 100 ln (about %)
MIN_UNCERTAIN_MOD_ERROR = 3.0  # % expected error of MOD (MODERR) from which it counts as uncertain


def _cards(channel=None):
    """The class of the flags and the names of their two cards, for the exposure or a channel"""
    if channel is None:
        return ExposureQuality, 'DRPQUAL', 'DRPCHK'
    if channel not in CHANNELS or len(channel) != 1:
        raise ValueError(f"invalid channel '{channel}', expected one of {', '.join(CHANNELS)}")
    return ChannelQuality, f'DRPQUAL{channel.upper()}', f'DRPCHK{channel.upper()}'


def read(header, channel=None):
    """The flags and the checks made, of the exposure or of a channel

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of a frame
    channel : str, optional
        'b', 'r' or 'z'; by default None, the flags of the exposure

    Returns
    -------
    tuple
        (flags, checks), both ExposureQuality or both ChannelQuality
    """
    kind, flags, checks = _cards(channel)
    return kind(int(header.get(flags, 0))), kind(int(header.get(checks, 0)))


def _write(header, flags, checks, channel=None):
    of = 'exposure' if channel is None else f'channel {channel}'
    _, flags_card, checks_card = _cards(channel)
    header[flags_card] = (int(flags), f'quality flags of the reduction, {of}')
    header[checks_card] = (int(checks), f'quality checks made, {of}')


def start(header):
    """Starts the flags of a frame: none set, no check made. Replaces any flags in the header."""
    for channel in CHANNELS:
        for card in _cards(channel)[1:]:
            header.remove(card, ignore_missing=True)
    _write(header, 0, 0)


def record(header, name, failed, channel=None):
    """Records the outcome of one check in a header, in place

    A check repeated on the same header replaces the earlier outcome. A flag of a channel also sets
    the flag of the exposure that says that the channel has one.

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the frame
    name : str
        name of the flag, in ChannelQuality if `channel` is given and in ExposureQuality otherwise
    failed : bool
        whether the problem is there
    channel : str, optional
        'b', 'r' or 'z'; by default None, a check of the exposure
    """
    bit = int(_cards(channel)[0][name])
    flags, checks = (int(value) for value in read(header, channel))
    flags = flags | bit if failed else flags & ~bit
    _write(header, flags, checks | bit, channel)
    if channel is not None:
        record(header, f'CHANNEL{channel.upper()}', flags != 0)


def combine(header, headers, spectrographs=False):
    """Writes the flags of several frames into the header of the frame made from them, in place

    A flag is set if any of the frames has it.

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the new frame
    headers : list of astropy.io.fits.Header
        headers of the frames
    spectrographs : bool, optional
        the frames are the spectrographs of one channel: a check counts as made only if it was made in
        all of them. By default False, the frames are the channels: made in any of them.
    """
    for channel in (None, *CHANNELS):
        found = [tuple(int(value) for value in read(h, channel)) for h in headers]
        if channel is not None and not any(card in h for h in headers for card in _cards(channel)[1:]):
            continue
        flags = int(np.bitwise_or.reduce([f for f, _ in found]))
        checks = int((np.bitwise_and if spectrographs else np.bitwise_or).reduce([c for _, c in found]))
        _write(header, flags, checks, channel)


def flag_fibers(slitmap, name, fibers, channel):
    """Sets a flag of some fibers in the column ``drpqual`` of a slitmap, which is added if missing

    Parameters
    ----------
    slitmap : astropy.table.Table
        the slitmap, changed in place
    name : str
        'SHIFTSUBST', 'WAVENONE', 'NOSKY' or 'CALIBMISSING'
    fibers : array_like
        boolean mask or indices of the rows
    channel : str
        'b', 'r' or 'z'
    """
    values = fiber_flags(slitmap)
    values[fibers] |= int(FiberQuality[f'{name}{channel.upper()}'])
    slitmap['drpqual'] = values


def fiber_flags(slitmap):
    """The flags of the fibers of a slitmap (a copy), 0 if it has no column ``drpqual``"""
    if 'drpqual' in slitmap.colnames:
        return np.array(slitmap['drpqual'], dtype='int32')
    return np.zeros(len(slitmap), dtype='int32')


def record_missing_calibrations(header, missing, slitmap=None):
    """Records what a science frame of one camera lacks to be calibrated

    Added to what an earlier step recorded: the pixel mask and the gain are used before the bias and the
    pixel flat. The camera is reduced without them, and masked in the lvmFrame. Frames that are not science
    exposures are left alone: the calibrations are made from frames that don't have all of them yet.

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the camera frame; the names go into ``<camera> CALIB MISSING``
    missing : list of str
        what is missing, e.g. ``['bias']``
    slitmap : astropy.table.Table, optional
        slitmap of the frame, in which the fibers of the camera are flagged
    """
    if str(header.get('IMAGETYP')).lower() != 'object':
        return
    camera = header['CCD']
    card = f'{camera.upper()} CALIB MISSING'
    missing = [name for name in header.get(card, '').split(', ') if name] + list(missing)
    if missing:
        header[f'HIERARCH {card}'] = (', '.join(missing), 'camera masked')
        if slitmap is not None:
            flag_fibers(slitmap, 'CALIBMISSING', np.asarray(slitmap['spectrographid']) == int(camera[1]), camera[0])
    record(header, 'CALIBMISSING', bool(missing), camera[0])


def record_calibration_problems(header, errors, channel):
    """Records whether the calibrations of a channel have a known problem of level ``ERROR``

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the frame; the calibrations go into ``<channel> CALIB PROBLEM``
    errors : dict or None
        {channel: calibrations with an error} (:func:`lvmdrp.qa.calib_problems.channel_errors`); None if
        the epoch has no list of problems: the check is not made
    channel : str
        'b', 'r' or 'z'
    """
    card = f'{channel.upper()} CALIB PROBLEM'
    header.remove(card, ignore_missing=True)
    if errors is None:
        return
    if errors[channel]:
        header[f'HIERARCH {card}'] = (', '.join(errors[channel]), 'calibrations with a problem')
    record(header, 'CALIBPROBLEM', bool(errors[channel]), channel)


def uncalibrated_fibers(slitmap, channel):
    """Boolean mask of the fibers whose camera lacks a calibration, see :func:`record_missing_calibrations`"""
    return (fiber_flags(slitmap) & int(FiberQuality[f'CALIBMISSING{channel.upper()}'])) != 0


def record_block_shifts(header, slitmap, substituted, channel, spectrograph):
    """Records the fiber blocks of a camera that took the shift of the camera instead of their own

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the camera frame; the number of blocks goes into ``<camera> FIBER NSUBST``
    slitmap : astropy.table.Table or None
        slitmap of the frame, in which the fibers of the blocks are flagged
    substituted : array_like
        one boolean per block, in the order of the fibers
    channel : str
        'b', 'r' or 'z'
    spectrograph : int
        1, 2 or 3
    """
    substituted = np.asarray(substituted, dtype=bool)
    n = int(substituted.sum())
    header[f'HIERARCH {channel.upper()}{spectrograph} FIBER NSUBST'] = (n, 'fiber blocks with a substitute shift')
    record(header, 'SHIFTNONE', n == substituted.size, channel)
    record(header, 'SHIFTSUBST', n > MAX_SUBSTITUTED_BLOCKS, channel)
    if slitmap is not None:
        rows = np.flatnonzero(np.asarray(slitmap['spectrographid']) == spectrograph)
        flag_fibers(slitmap, 'SHIFTSUBST', rows[np.repeat(substituted, rows.size // substituted.size)], channel)


def record_positions(header):
    """Records where the positions of the telescopes come from (cards ``<TEL>ASRC``, ``<TEL>RA``, ``<TEL>DEC``)"""
    missing = False
    for telescope, name in (('SCI', 'SCIPOSITION'), ('SKYE', 'SKYEPOSITION'), ('SKYW', 'SKYWPOSITION')):
        record(header, name, header.get(f'{telescope}ASRC') != 'GDR coadd')
        # a missing position is written as 0, 0
        missing |= not (header.get(f'{telescope}RA', 0.0) or header.get(f'{telescope}DEC', 0.0))
    record(header, 'NOPOSITION', missing)


def record_sensitivities(header, headers):
    """Records whether the flux calibrations applied to neighboring channels agree with each other

    The level of each method against the reference curve of the night is in the header of each channel
    (:func:`lvmdrp.functions.fluxCalMethod.reference_check`, ``FR<method>L<channel>``, 100 ln). Clouds change
    all channels alike, so the levels of two channels should be the same. Compared are the methods that were
    applied, which may be different. The differences go into the cards ``SENSBR`` and ``SENSRZ``. Without a
    level (no reference, or a channel not calibrated) the check is not made.

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the frame with the channels joined
    headers : list of astropy.io.fits.Header
        headers of the flux-calibrated frames of the channels, in the order b, r, z
    """
    levels = [h.get(f"FR{h.get('FLUXCAL')}L{channel.upper()}", -999.9) for channel, h in zip(CHANNELS, headers)]
    for name, first, second in (('SENSBR', 0, 1), ('SENSRZ', 1, 2)):
        if min(levels[first], levels[second]) <= -999:
            header.remove(name, ignore_missing=True)
            continue
        difference = round(float(levels[first] - levels[second]), 2)
        header[name] = (difference, f'100 ln of the {name[-2]}/{name[-1]} sensitivity against normal'.lower())
        record(header, name, abs(difference) > MAX_SENSITIVITY_RATIO)


def record_sky(header, slitmap, wave, sky, windows):
    """Records the fibers and channels without sky

    Parameters
    ----------
    header : astropy.io.fits.Header
        header of the frame
    slitmap : astropy.table.Table
        its slitmap, in which the good fibers without sky are flagged
    wave : numpy.ndarray
        wavelengths of the columns
    sky : numpy.ndarray
        the sky subtracted, one row per fiber
    windows : dict
        {channel: (first, last wavelength)}; the parts shared by two channels are left out
    """
    good = (np.asarray(slitmap['fibstatus']) == 0 if 'fibstatus' in slitmap.colnames
            else np.ones(len(slitmap), dtype=bool))
    science = good & (np.char.strip(np.asarray(slitmap['telescope']).astype(str)) == 'Sci')
    for channel, (first, last) in windows.items():
        others = [limits for other, limits in windows.items() if other != channel]
        first = max([first, *(b for a, b in others if a < first)])
        last = min([last, *(a for a, b in others if b > last)])
        inside = (wave > first) & (wave < last)
        nosky = ~np.any(np.nan_to_num(sky[:, inside]) != 0, axis=1)
        flag_fibers(slitmap, 'NOSKY', good & nosky, channel)
        record(header, 'SKYFAIL', bool(nosky[science].all()), channel)
