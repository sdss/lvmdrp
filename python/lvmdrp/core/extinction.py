# encoding: utf-8
"""Atmospheric extinction of the rows of a flux-calibrated frame

The flux calibration corrects each row of a frame for atmospheric extinction (and, for
the 'MOD' method, telluric absorption) at the airmass of the telescope that observed
it: the Science rows at ``SCIAM``, the SkyE and SkyW rows at ``SKYEAM`` and ``SKYWAM``,
and the row of each acquired standard star at that star's own airmass (``STDnAM``).
The header card ``EXTAMCON`` records this convention.

Where a sky is subtracted from the Science fibers, the sky rows must be at the Science
airmass instead; :func:`science_airmass_factors` gives the factor that takes each row
there. Frames made before this convention (no ``EXTAMCON`` card) have every row at the
Science airmass already, and need no factor.
"""

import os

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

from lvmdrp import log
from lvmdrp.core.constants import LVM_ELEVATION, LVM_LAT, LVM_LON, SPEC_CHANNELS


# header card recording the airmass convention of the rows, and its value
CONVENTION_KEY = 'EXTAMCON'
CONVENTION_ROW = 'ROW'
CONVENTION_COMMENT = 'rows extinction-corrected at own telescope airmass'

# number of standard-star slots in the header (STD1 ... STD15)
N_STANDARDS = 15

def extinction_curve(wave):
    """Extinction curve of LCO (mag per airmass) on the given wavelengths

    Parameters
    ----------
    wave : numpy.ndarray
        wavelengths in Angstroms

    Returns
    -------
    numpy.ndarray
        extinction in magnitudes per airmass
    """
    txt = np.genfromtxt(os.path.join(os.getenv('LVMCORE_DIR'), 'etc', 'lco_extinction.txt'))
    return np.interp(wave, txt[:, 0], txt[:, 1])


def standard_airmass(header, slot):
    """Airmass of a standard star at the start of its exposure

    Computed as the standard-star flux calibration computes it, from the star's
    position (``STDnRA``, ``STDnDE``) and start time (``STDnT0``).

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        frame header
    slot : int
        standard-star slot, 1 to 15

    Returns
    -------
    float
        airmass (sec z), NaN if it cannot be computed
    """
    try:
        lco = EarthLocation(lat=LVM_LAT, lon=LVM_LON, height=LVM_ELEVATION * u.m)
        star = SkyCoord(float(header[f'STD{slot}RA']), float(header[f'STD{slot}DE']), unit='deg')
        altaz = star.transform_to(AltAz(obstime=Time(header[f'STD{slot}T0']), location=lco))
        return float(altaz.secz.value)
    except Exception as e:
        log.warning(f'cannot compute the airmass of standard STD{slot}: {e}')
        return np.nan


def _valid(airmass):
    """Whether an airmass is usable (finite and at least 1)"""
    return airmass is not None and np.isfinite(airmass) and airmass >= 1


def _labels(slitmap, column):
    return np.char.strip(np.asarray(slitmap[column]).astype(str))


def standard_airmasses(header, slitmap):
    """Airmasses of the acquired standard stars whose fiber is in the slit map

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        frame header, with the ``STDn*`` cards
    slitmap : astropy.table.Table
        the slit map, with ``orig_ifulabel``

    Returns
    -------
    dict[int, float]
        airmass for each standard-star slot with a usable airmass
    """
    labels = _labels(slitmap, 'orig_ifulabel')
    airmasses = {}
    for slot in range(1, N_STANDARDS + 1):
        if not header.get(f'STD{slot}ACQ'):
            continue
        fiber = header.get(f'STD{slot}FIB')
        if fiber is None or str(fiber).strip() not in labels:
            continue
        airmass = standard_airmass(header, slot)
        if _valid(airmass):
            airmasses[slot] = airmass
    return airmasses


def row_airmasses(header, slitmap, standards=None):
    """Airmass at which each row is corrected for extinction

    The Science airmass (``SCIAM``) for the Science rows and for any row without an
    airmass of its own; ``SKYEAM`` and ``SKYWAM`` for the SkyE and SkyW rows; for the
    row of each acquired standard star, its airmass (from ``standards``, else the
    ``STDnAM`` cards). An unusable sky-telescope airmass is replaced by the Science one,
    with a warning.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        frame header
    slitmap : astropy.table.Table
        the slit map, with ``telescope`` and ``orig_ifulabel``
    standards : dict[int, float], optional
        airmass of each standard-star slot, by default read from the ``STDnAM`` cards

    Returns
    -------
    numpy.ndarray
        airmass of each row
    """
    sci = float(header['SCIAM'])
    telescope = _labels(slitmap, 'telescope')
    secz = np.full(len(telescope), sci, dtype=float)
    for tel, key in (('SkyE', 'SKYEAM'), ('SkyW', 'SKYWAM')):
        value = header.get(key)
        value = float(value) if value is not None else None
        if _valid(value):
            secz[telescope == tel] = value
        else:
            log.warning(f'{key} = {value} is not a usable airmass, {tel} rows use the Science airmass')

    if standards is None:
        standards = {slot: float(header[f'STD{slot}AM']) for slot in range(1, N_STANDARDS + 1)
                     if header.get(f'STD{slot}AM') is not None}
    labels = _labels(slitmap, 'orig_ifulabel')
    for slot, airmass in standards.items():
        fiber = header.get(f'STD{slot}FIB')
        if fiber is not None and _valid(airmass):
            secz[labels == str(fiber).strip()] = airmass
    return secz


def telluric_transmissions(wave, lsf, header, airmasses, telluric_corrector=None):
    """Telluric transmission at each of the given airmasses

    Computed as in the flux calibration ('MOD'): with the median PWV in the header (or
    the default PWV if missing or invalid) and the given LSF.

    Parameters
    ----------
    wave : numpy.ndarray
        wavelengths in Angstroms
    lsf : numpy.ndarray
        LSF in Angstroms on the wavelength grid (one row)
    header : astropy.io.fits.Header or dict
        frame header, with ``PWV_MED``
    airmasses : iterable of float
        airmasses
    telluric_corrector : lvmdrp.core.fluxcal.TelluricCalculator, optional
        telluric model, by default the one used by the flux calibration

    Returns
    -------
    dict[float, numpy.ndarray]
        transmission for each distinct airmass
    """
    from lvmdrp.core import fluxcal
    from lvmdrp.functions.fluxCalMethod import DEFAULT_PWV

    pwv = header.get('PWV_MED', -999.9)
    if not (pwv is not None and np.isfinite(pwv) and pwv > 0):
        pwv = DEFAULT_PWV
    telluric_corrector = telluric_corrector or fluxcal.TelluricCalculator()
    return {airmass: telluric_corrector.match_to_data(wave, lsf, pwv, airmass=airmass, lsf_in_wavelength=True)
            for airmass in sorted(set(float(a) for a in airmasses))}


def has_row_convention(header):
    """Whether the rows of a frame are corrected at their own telescope's airmass"""
    return str(header.get(CONVENTION_KEY, '')).strip() == CONVENTION_ROW


def applied_methods(header):
    """The flux calibration method applied in each channel

    ``FLUXCAL`` of a frame with the channels joined is that of z; ``FLUXCALB``, ``FLUXCALR`` and
    ``FLUXCALZ`` are those of the channels.

    Returns
    -------
    dict[str, str]
        {'b': method, 'r': method, 'z': method}; ``FLUXCAL`` for all, 'NONE' if there is none, in a frame
        without the cards of the channels
    """
    method = header.get('FLUXCAL') or 'NONE'
    return {channel: header.get(f'FLUXCAL{channel.upper()}') or method for channel in SPEC_CHANNELS}


def methods_along(header, wave):
    """The flux calibration method applied at each wavelength, see :func:`applied_methods`

    Where two channels overlap, the method changes in the middle. If one of them is not calibrated it is
    masked there, and the overlap has the method of the other.
    """
    methods = applied_methods(header)
    along = np.full(np.shape(wave), methods['b'], dtype='<U4')
    for first, second in (('b', 'r'), ('r', 'z')):
        begin, end = SPEC_CHANNELS[second][0], SPEC_CHANNELS[first][1]
        limit = begin if methods[first] == 'NONE' else end if methods[second] == 'NONE' else (begin + end) / 2
        along[np.asarray(wave) > limit] = methods[second]
    return along


def without_atmosphere(method, header):
    """Whether the sensitivity curve of a method is free of telluric absorption

    The telluric transmission is then put back when a frame is calibrated. This is so for 'MOD', and for
    'SCI' if it scales the reference curve of the night (``SCIK``, ``SCIREFN``).
    """
    if method != 'SCI':
        return method == 'MOD'
    factor = header.get('SCIK')
    return factor is not None and 0 < factor < np.inf and header.get('SCIREFN') is not None


def science_airmass_factors(header, slitmap, wave, lsf=None, telluric_corrector=None):
    """Factor taking each row from its own airmass to the Science airmass

    For a frame whose rows are corrected at their own telescope's airmass, multiplying
    row ``i`` by ``factor[i]`` gives the row as it would be with the Science airmass:
    ``10**(0.4 k (X_sci - X_i))``, times ``T(X_i) / T(X_sci)`` (``T`` the telluric
    transmission) in the channels whose flux calibration has the telluric transmission
    put back (:func:`without_atmosphere`). Dividing by it goes back.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        frame header
    slitmap : astropy.table.Table
        the slit map
    wave : numpy.ndarray
        wavelengths in Angstroms
    lsf : numpy.ndarray, optional
        LSF in Angstroms, one row per fiber or one row; by default no telluric factor
        can be computed, which is an error for a frame calibrated with 'MOD', or 'SCI' from the reference
    telluric_corrector : lvmdrp.core.fluxcal.TelluricCalculator, optional
        telluric model, by default the one used by the flux calibration

    Returns
    -------
    numpy.ndarray or None
        factor per row and wavelength, or None if the rows are all at the Science
        airmass already (frames without the ``EXTAMCON`` card, or not flux calibrated)
    """
    if not has_row_convention(header) or set(applied_methods(header).values()) == {'NONE'}:
        return None

    wave = np.asarray(wave, dtype=float)
    secz = row_airmasses(header, slitmap)
    sci = float(header['SCIAM'])
    if np.all(secz == sci):
        return None
    k = extinction_curve(wave)
    factor = 10 ** (0.4 * k[None, :] * (sci - secz[:, None]))

    methods = methods_along(header, wave)
    telluric = np.isin(methods, [name for name in np.unique(methods) if without_atmosphere(name, header)])
    if telluric.any():
        if lsf is None:
            raise ValueError('the LSF is needed for the telluric factor of the flux calibration')
        lsf = np.asarray(lsf, dtype=float)
        lsf_median = lsf if lsf.ndim == 1 else np.nanmedian(lsf, axis=0)
        trans = telluric_transmissions(wave, lsf_median, header, list(secz) + [sci],
                                       telluric_corrector=telluric_corrector)
        for airmass in trans:
            if airmass == sci:
                continue
            rows = secz == airmass
            factor[rows] *= np.where(telluric, trans[airmass] / trans[sci], 1.0)
    return factor
