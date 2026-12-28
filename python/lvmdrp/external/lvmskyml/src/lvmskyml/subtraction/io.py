"""CFrame input, Gaia photometry, fiber selection and masked median spectra."""

import logging
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table

from lvmskyml.medians.stack import (
    DRP_SKY_AIRMASS_SCIENCE,
    DRP_SKY_AIRMASS_OWN,
    FLUX_UNIT,
    SkipExposure,
    gaia_ratio_clean_mask,
    sky_extinction_factors,
)

from lvmskyml.subtraction import decomp_adapter as adapter
from lvmskyml.subtraction.settings import SETTINGS

LOG = logging.getLogger(__name__)
TELESCOPES = ('Sci', 'SkyE', 'SkyW')
GAIA_RETRY_WAITS = (10, 30)  # seconds before the second and third attempt, as in lvmdrp
# Errors of the installation, the frame or the query, which another attempt cannot cure.  Everything else is tried
# again: pyvo, requests, urllib3 and the VOTable parser raise many classes when the archive or the network fails.
GAIA_PERMANENT_ERRORS = (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError, ImportError,
                         KeyError, RuntimeError, SkipExposure)


class CFrame(NamedTuple):
    header: fits.Header
    slit: Table
    wave: np.ndarray
    flux: np.ndarray  # FLUX_UNIT
    ivar: np.ndarray
    mask: np.ndarray
    lsf: np.ndarray


class Median(NamedTuple):
    flux: np.ndarray
    ivar: np.ndarray
    count: np.ndarray


class GaiaPhotometry(NamedTuple):
    fibers: Table  # one row per SLITMAP row, in SLITMAP order
    sources: Table | None  # stars matched to the fibers; None for an aggregate cache
    provenance: dict


class Selection(NamedTuple):
    indices: dict  # telescope -> selected row indices
    eligible: np.ndarray
    reasons: np.ndarray  # per row: gaia_clean, lowest_ratio_N, reduced_sample or not_selected
    diagnostics: dict

    def annotate(self, photometry):
        """Copy of the photometry table with the selection columns of the GAIA extension."""
        table = photometry.copy()
        table['eligible'] = self.eligible
        table['selected'] = self.reasons != 'not_selected'
        table['selection_reason'] = self.reasons
        return table


def flux_scale(header):
    return u.Unit(header['BUNIT']).to(FLUX_UNIT)


def sky_row_factors(header, slit, wave, sky_extinction):
    """Per-row factor that brings the SkyE/SkyW rows of a CFrame to the convention of the trained models.

    ``sky_extinction`` is the convention of the median stack the ensemble was trained on (``SKYEXT`` of the
    stack, ``sky_extinction`` of the ensemble).  ``'drp'``: the rows are used as the DRP wrote them, ``None`` is
    returned.  ``'own'``: the factor of ``lvmskyml.medians.stack.sky_extinction_factors``, the one ``build-medians``
    applied to the stack: ``10**(0.4 k (X_own - X_sci))`` on the sky rows of a DRP version that corrects
    them with the Science airmass, 1 on Science rows and for a version in ``DRP_SKY_AIRMASS_OWN``.
    """
    if sky_extinction == 'drp':
        return None
    if sky_extinction != 'own':
        raise ValueError(f"sky_extinction must be 'drp' or 'own', not {sky_extinction!r}")
    drpver = str(header.get('DRPVER', '')).strip()
    if drpver not in DRP_SKY_AIRMASS_SCIENCE | DRP_SKY_AIRMASS_OWN:
        LOG.warning('DRPVER %r is not verified for the airmass of the sky rows; SkyE/SkyW rows are corrected as '
                    'for a version that uses the Science airmass (lvmskyml.medians.stack DRP_SKY_AIRMASS_SCIENCE / '
                    'DRP_SKY_AIRMASS_OWN)', drpver)
    telescopes = np.char.strip(np.asarray(slit['telescope']).astype(str))
    try:
        return sky_extinction_factors(header, wave, telescopes).astype(float)
    except SkipExposure as error:  # the medians build skips such an exposure; here it cannot be processed
        raise ValueError(f'Sky rows cannot be brought to their own airmass: {error}') from error


def read_cframe(path, sky_extinction='drp'):
    """Read an lvmCFrame; with ``sky_extinction='own'`` its SkyE/SkyW rows are moved to their own airmass.

    The factor (``sky_row_factors``) multiplies FLUX and divides IVAR by its square.  Science rows, the
    wavelength grid, MASK and LSF are unchanged.
    """
    if not Path(path).name.startswith('lvmCFrame-'):
        raise ValueError('Input must be an lvmCFrame')
    with fits.open(path, memmap=False) as h:
        scale = flux_scale(h['FLUX'].header)
        frame = CFrame(
            header=h[0].header.copy(),
            slit=Table(h['SLITMAP'].data),
            wave=np.asarray(h['WAVE'].data, dtype=float),
            flux=np.asarray(h['FLUX'].data, dtype=float) * scale,
            ivar=np.asarray(h['IVAR'].data, dtype=float) / scale**2,
            mask=np.asarray(h['MASK'].data),
            lsf=np.asarray(h['LSF'].data, dtype=float),
        )
    wave, slit = frame.wave, frame.slit
    if wave.ndim != 1 or not np.isfinite(wave).all() or np.any(np.diff(wave) <= 0):
        raise ValueError('WAVE must be a finite increasing one-dimensional grid')
    if any(a.shape != (len(slit), len(wave)) for a in (frame.flux, frame.ivar, frame.mask, frame.lsf)):
        raise ValueError('Spectral arrays, WAVE, and SLITMAP dimensions disagree')
    if len(set(slit['fiberid'])) != len(slit):
        raise ValueError('SLITMAP physical fiber IDs must be unique')
    factors = sky_row_factors(frame.header, slit, wave, sky_extinction)
    if factors is not None:
        frame = frame._replace(flux=frame.flux * factors, ivar=frame.ivar / factors**2)
    return frame


# Alias; the result unpacks as (header, slit, wave, flux, ivar, mask, lsf).


def _cached_fibers(path, slit, expnum):
    """Aggregate cache rows in SLITMAP order, or ``(None, reason)`` when the cache does not match."""
    with fits.open(path) as h:
        cached = Table(h['FIBERS'].data)
        if h[0].header.get('EXPNUM') != expnum:
            return None, 'EXPNUM differs'
    if len(set(cached['fiberid'])) != len(cached) or set(cached['fiberid']) != set(slit['fiberid']):
        return None, 'fiber IDs differ from SLITMAP'
    by_id = {int(v): i for i, v in enumerate(cached['fiberid'])}
    cached = cached[[by_id[int(v)] for v in slit['fiberid']]]
    same_position = np.allclose(cached['fiber_ra'], slit['ra'], atol=1e-7, rtol=0, equal_nan=True) and np.allclose(
        cached['fiber_dec'], slit['dec'], atol=1e-7, rtol=0, equal_nan=True
    )
    if not same_position:
        return None, 'fiber coordinates differ from SLITMAP'
    return cached, None


def _sources(path):
    """Three attempts cover transient failures of the archive; the last error, or a permanent one, propagates."""
    for attempt, wait in enumerate((*GAIA_RETRY_WAITS, None), start=1):
        try:
            return adapter.gaia_sources(path)
        except GAIA_PERMANENT_ERRORS:
            raise
        except Exception as error:
            if wait is None:
                raise
            LOG.warning('Gaia attempt %s failed: %s', attempt, error)
            time.sleep(wait)


def resolve_gaia(path, frame, directory=None):
    """Per-fiber Gaia photometry from a matching table in ``directory``, otherwise from the Gaia cache of lvmdrp.

    Stars that are not in the cache are asked for and added to it.

    The observed (source + sky) G flux of every fiber is always recomputed from the CFrame.
    """
    expnum = int(frame.header['EXPOSURE'])
    fibers, sources, provenance, miss = None, None, None, 'no cache directory'
    candidate = None if directory is None else Path(directory) / f'lvmGAIA-fibers-{expnum:08d}.fits'
    if candidate is not None:
        miss = 'no cache file'
        if candidate.is_file():
            fibers, miss = _cached_fibers(candidate, frame.slit, expnum)
    if fibers is None:
        sources, provenance = _sources(path)
        LOG.info('Gaia stars: %s', provenance['mode'])
        fibers = adapter.gaia_fiber_table(path, sources)
        provenance['cache_miss'] = miss
    else:
        provenance = dict(mode='aggregate cache', file=str(candidate.resolve()), source_matches='aggregate only')
    observed, error, fraction = adapter.synthetic_g(frame.wave, frame.flux, frame.ivar, frame.mask)
    fibers['lvm_flux_plus_sky_g'] = observed
    fibers['lvm_flux_plus_sky_g_err'] = error
    fibers['lvm_flux_plus_sky_g_valid_fraction'] = fraction
    fibers['ratio_gaia_to_lvm_flux_plus_sky_g'] = np.divide(
        fibers['gaia_g_flux'], observed, out=np.full(len(frame.slit), np.nan), where=observed > 0
    )
    return GaiaPhotometry(fibers, sources, provenance)


def eligible_fibers(slit, photometry, settings=SETTINGS):
    """Hardware-good fibers with complete Gaia photometry and a valid observed G flux."""
    ratio = np.asarray(photometry['ratio_gaia_to_lvm_flux_plus_sky_g'], float)
    n, valid = np.asarray(photometry['n_gaia_sources']), np.asarray(photometry['gaia_g_n_valid_sources'])
    complete = (n == 0) | ((n == valid) & (valid > 0) & np.isfinite(ratio) & (ratio >= 0))
    return (
        (np.asarray(slit['fibstatus']) == 0)
        & complete
        & np.isfinite(ratio)
        & (np.asarray(photometry['lvm_flux_plus_sky_g']) > 0)
        & (np.asarray(photometry['lvm_flux_plus_sky_g_valid_fraction']) >= settings.min_valid_fraction)
    )


def select_fibers(slit, photometry, settings=SETTINGS):
    """Prefer Gaia-clean fibers; fill small samples from the least contaminated eligible fibers."""
    clean = gaia_ratio_clean_mask(photometry, settings.gaia_ratio_threshold)
    ratio = np.asarray(photometry['ratio_gaia_to_lvm_flux_plus_sky_g'], float)
    eligible = eligible_fibers(slit, photometry, settings)
    telescopes = np.char.strip(np.asarray(slit['telescope']).astype(str))
    diagnostics = {}
    selected, reasons = {}, np.full(len(slit), 'not_selected', dtype='U24')
    for label in TELESCOPES:
        candidates = np.flatnonzero(eligible & (telescopes == label))
        indices = np.flatnonzero(eligible & clean & (telescopes == label))
        minimum = settings.science_min_fibers if label == 'Sci' else settings.sky_min_fibers
        n_clean = len(indices)
        reason = 'gaia_clean'
        if len(indices) < minimum:
            order = np.lexsort((np.asarray(slit['fiberid'])[candidates], ratio[candidates]))
            indices = candidates[order[:minimum]]
            reason = f'lowest_ratio_{minimum}' if len(indices) == minimum else 'reduced_sample'
        if not len(indices):
            raise ValueError(f'{label}: no eligible fibers before the Gaia contamination cut')
        diagnostics[label] = dict(eligible=len(candidates), clean=n_clean, selected=len(indices),
                                  fallback=reason != 'gaia_clean', reason=reason)
        if reason != 'gaia_clean':
            LOG.warning('%s: Gaia selection fallback: %s clean, %s eligible, %s selected (%s)',
                        label, n_clean, len(candidates), len(indices), reason)
        selected[label] = indices
        reasons[indices] = reason
    return Selection(selected, eligible, reasons, diagnostics)


def median_spectrum(flux, ivar, mask, indices):
    """Masked median, its Gaussian-asymptote inverse variance and contributor counts.

    Approximation: independent Gaussian fibers sharing one signal. Intrinsic spatial
    variation would need resampling or a covariance model. The heteroscedastic median
    variance is n / (4 (sum_i f_i(mu))^2).
    """
    f, v = flux[indices], ivar[indices]
    good = (mask[indices] == 0) & np.isfinite(f) & np.isfinite(v) & (v > 0)
    count = good.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(np.where(good, f, np.nan), axis=0)
    density = np.sum(np.where(good, np.sqrt(np.maximum(v, 0) / (2 * np.pi)), 0), axis=0)
    inverse_variance = np.divide(4 * density**2, count, out=np.zeros_like(density), where=count > 0)
    single = count == 1
    inverse_variance[single] = np.sum(np.where(good, v, 0), axis=0)[single]
    inverse_variance[count == 0] = 0
    return Median(med, inverse_variance, count)
