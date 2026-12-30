# encoding: utf-8
"""Building a geocoronal table from the reductions of one DRP version.

The table that :mod:`lvmdrp.core.geocoronal` reads is made in three steps:

1. **Measure.** In every 900 s exposure whose SkyE or SkyW telescope points within 1 deg of
   one of the darkest WHAM fields, the Hα line is fitted in the median spectrum of that
   telescope's sky fibers in the CFrame (before any sky subtraction). The spectrum is
   taken in the convention of the products: corrected for extinction at the sky
   telescope's own airmass. Frames that hold their sky fibers at the Science airmass (no
   ``EXTAMCON`` card) are moved to the sky telescope's airmass first.
2. **Fit.** The measurements that pass the quality cuts fix the constants of model C1,
   ``f = X**alpha * (r0 * (1 + h/h0)**-n + rbg)``, for all nights at once, and then
   ``r0`` and ``rbg`` for each half-night (split at 04:30 UTC) with at least six
   measurements (flag 3). Half-nights without enough measurements take the median of
   the fitted half-nights within 2, else 5, else 50 nights (flag 2). One ``r0`` and one
   ``rbg`` for all nights are the global values (flag 1). The typical relative error of
   each flag comes from predicting every measurement without it.
3. **Write.** The table goes into the calibration directory as
   ``geocoronal/lvm-geocoronal-drp<DRPVER>-<YYMMDD>.fits``: the constants in the header,
   one row per half-night in ``HALFNIGHTS``, and the measurements used in
   ``MEASUREMENTS``, so that the table can be refitted without measuring again.
"""

import datetime
import glob
import hashlib
import os
from multiprocessing import Pool
from typing import Optional

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from lvmdrp import log
from lvmdrp.core import geocoronal

# exposures measured
EXPTIME = 900.0
FIELD_RADIUS = 1.0                    # deg, sky telescope to WHAM field
SKY_TELESCOPES = {'skye': 'SkyE', 'skyw': 'SkyW'}

# line fit
FIBER_AREA = geocoronal.FIBER_AREA    # arcsec2
LINE_WINDOW = (6559.0, 6566.0)
LINE_CENTER, LINE_SIGMA = 6562.79, 0.65
CONTINUUM_WINDOW = (6530.0, 6600.0)
BLUE_WINDOW = (6530.0, 6540.0)
PEAK_WINDOW = (6561.0, 6565.0)
CONTINUUM_MAX = 4e-14                 # erg/s/cm2/A per fiber

# measurements used in the fit
MAX_ERR = 1.0                         # R
SCATTER_FLOOR = 0.03                  # fraction of the flux added to the error in the weights

# model fit
SPLIT_HOUR = 4.5                      # UTC hour that splits the night
MIN_MEASUREMENTS = 6                  # per half-night, for its own values
MIN_SPAN = 2000.0                     # km of shadow height, else rbg at the median
NEARBY_WINDOWS = (2, 5, 50)           # nights, for flag 2
START = (2760.0, 2.1, 0.47)           # h0, n, alpha
LOWER, UPPER = (50.0, 0.2, -1.0), (50000.0, 20.0, 2.0)
ERROR_HMAX = 15000.0                  # km, measurements used for the typical errors
ERROR_BLOCK = 30                      # nights left out for the flag-1 error

# nights of the first tables: the survey up to the last night before the storm of July 2026 (no
# observations 61236-61276); later nights get the global values (flag 1)
FIRST_MJD = 60177
LAST_MJD = 61229

MEASUREMENT_COLUMNS = (
    'EXPNUM', 'SJD', 'HALF', 'OBSTIME', 'TEL', 'FIELD', 'SEP', 'RA', 'DEC', 'H', 'X', 'SCI_X',
    'MOON_ALT', 'FLUX', 'ERR', 'MEAN', 'SIGMA', 'CONT', 'CONTOK', 'LINEOK', 'NFIB', 'NOTE')


def half_night(obstime) -> int:
    """1 for the first half of the night (12:00 to 04:30 UTC), 2 for the second."""
    t = Time(obstime, scale='utc').datetime
    hour = t.hour + t.minute / 60 + t.second / 3600
    return 1 if (hour >= 12 or hour < SPLIT_HOUR) else 2


def table_file_name(drpver: str, date: Optional[datetime.date] = None) -> str:
    """``lvm-geocoronal-drp<drpver>-<YYMMDD>.fits``, by default with today's date."""
    date = date or datetime.date.today()
    return f'lvm-geocoronal-drp{drpver}-{date:%y%m%d}.fits'


def read_wham_fields(path: str) -> Table:
    """The dark WHAM fields: a csv file with the columns ``name``, ``ra[deg]`` and ``dec[deg]``."""
    t = Table.read(path, format='csv')
    t.rename_columns(t.colnames, [c.strip() for c in t.colnames])
    t['name'] = [str(n).strip() for n in t['name']]
    return t


def read_drpall(path: str) -> Table:
    """A drpall file, FITS (extension ``DRP_ALL`` or the first table) or HDF5 (key ``summary``)."""
    if path.endswith('.h5'):
        import pandas as pd
        return Table.from_pandas(pd.read_hdf(path, 'summary'))
    try:
        return Table.read(path, hdu='DRP_ALL')
    except (KeyError, ValueError):
        return Table.read(path)


def cframe_path(redux_dir: str, drpver: str, tileid: int, mjd: int, expnum: int) -> str:
    """The CFrame of an exposure, or '' if it is not on disk."""
    from lvmdrp import path
    try:
        p = path.full('lvm_frame', drpver=drpver, tileid=int(tileid), mjd=int(mjd),
                      expnum=int(expnum), kind='CFrame')
        if os.path.isfile(p):
            return p
    except Exception:
        pass
    found = glob.glob(os.path.join(redux_dir, '*', '*', str(int(mjd)), f'lvmCFrame-{int(expnum):08d}.fits'))
    return found[0] if found else ''


def select_exposures(drpall: Table, fields: Table, first_mjd: int, last_mjd: int,
                     redux_dir: str = '', drpver: str = '') -> list:
    """The measurements to make: one per exposure and sky telescope near a WHAM field.

    Args:
        drpall: the drpall table.
        fields: the WHAM fields (:func:`read_wham_fields`).
        first_mjd, last_mjd: the nights (SJD) to use, both included.
        redux_dir, drpver: where the CFrames are; without them no paths are set.

    Returns:
        a list of dicts, sorted by night, exposure and telescope.
    """
    d = drpall[(drpall['mjd'] >= first_mjd) & (drpall['mjd'] <= last_mjd)]
    d = d[np.isclose(np.asarray(d['exptime'], float), EXPTIME)]
    cw = SkyCoord(np.asarray(fields['ra[deg]'], float), np.asarray(fields['dec[deg]'], float), unit=u.deg)
    jobs = []
    for tel in SKY_TELESCOPES:
        ra, dec = np.asarray(d[f'{tel}_ra'], float), np.asarray(d[f'{tel}_dec'], float)
        # -999: not known, e.g. for an exposure whose reduction stopped
        good = np.isfinite(ra) & np.isfinite(dec) & (np.abs(dec) <= 90)
        if not good.any():
            continue
        idx, sep, _ = SkyCoord(ra[good], dec[good], unit=u.deg).match_to_catalog_sky(cw)
        near = sep.deg < FIELD_RADIUS
        for r, i, s in zip(d[good][near], idx[near], sep.deg[near]):
            obstime = str(r['obstime']).strip()
            path = ''
            if redux_dir:
                path = cframe_path(redux_dir, drpver, r['tileid'], r['mjd'], r['expnum'])
            jobs.append(dict(EXPNUM=int(r['expnum']), SJD=int(r['mjd']), HALF=half_night(obstime),
                             OBSTIME=obstime, TEL=tel, FIELD=fields['name'][i], SEP=float(s),
                             RA=float(r[f'{tel}_ra']), DEC=float(r[f'{tel}_dec']),
                             X=float(r[f'{tel}_amass']), SCI_X=float(r['sci_amass']),
                             MOON_ALT=float(r['moon_alt']), path=path))
    jobs.sort(key=lambda j: (j['SJD'], j['EXPNUM'], j['TEL']))
    return jobs


def fit_line(wave, flux, ivar):
    """Fits a Gaussian and a constant to Hα (6559-6566 Å) in a median sky-fiber spectrum.

    The flux comes from the fit weighted by ``ivar``; its error from a second fit weighted
    by ``sqrt(ivar)``, with the covariance scaled by the reduced chi-square (the ``ivar`` of
    a median spectrum is not that of the median) and propagated through amplitude and
    width.

    Args:
        wave: wavelengths (Å).
        flux: the spectrum (erg/s/cm2/Å per fiber).
        ivar: its inverse variance.

    Returns:
        (flux, err, mean, sigma): the line flux and its error in R, the centre and width in Å;
        NaN where the fit is not possible.
    """
    from astropy.modeling import fitting, models

    window = (wave > LINE_WINDOW[0]) & (wave < LINE_WINDOW[1])
    good = window & np.isfinite(flux) & np.isfinite(ivar)
    npar = 4
    if good.sum() < npar + 2:
        return np.nan, np.nan, np.nan, np.nan
    x, y, iv = wave[good], flux[good], ivar[good]

    def fit(weights):
        start = models.Gaussian1D(amplitude=np.nanmax(y), mean=LINE_CENTER, stddev=LINE_SIGMA) + models.Const1D(0)
        fitter = fitting.LevMarLSQFitter()
        g = fitter(start, x, y, weights=weights)
        cov = fitter.fit_info['param_cov']
        if cov is not None:
            cov = cov * np.sum((weights * (y - g(x))) ** 2) / (len(y) - npar)
        return g, cov

    g, _ = fit(iv)
    sigma = g.stddev_0.value
    line = g.amplitude_0.value * np.sqrt(2 * np.pi) * sigma / FIBER_AREA
    g2, cov2 = fit(np.sqrt(iv))
    err = np.nan
    if cov2 is not None:
        jac = np.array([g2.stddev_0.value, g2.amplitude_0.value]) * np.sqrt(2 * np.pi) / FIBER_AREA
        err = float(np.sqrt(jac @ cov2[np.ix_([0, 2], [0, 2])] @ jac))
    rayleigh = geocoronal.RAYLEIGH_CGS
    return line / rayleigh, err / rayleigh, g.mean_0.value, sigma


def sky_spectrum(path: str, telescope: str):
    """The median spectrum of a sky telescope's fibers in a CFrame, at its own airmass.

    Fibers with ``fibstatus`` 0 are used, masked pixels left out. A frame without the
    ``EXTAMCON`` card holds its sky fibers at the Science airmass; they are moved to the
    sky telescope's airmass (``SKYEAM``, ``SKYWAM``) with the LCO extinction curve.

    Args:
        path: the CFrame.
        telescope: 'SkyE' or 'SkyW'.

    Returns:
        (wave, spectrum, ivar, number of fibers).
    """
    from lvmdrp.core.extinction import extinction_curve, has_row_convention

    with fits.open(path, memmap=True) as hdus:
        hdr = hdus['PRIMARY'].header
        wave = np.asarray(hdus['WAVE'].data, float)
        slit = hdus['SLITMAP'].data
        sel = np.where((slit['targettype'] == 'SKY') & (slit['telescope'] == telescope)
                       & (slit['fibstatus'] == 0))[0]
        flux = np.array(hdus['FLUX'].data[sel], dtype=float)
        ivar = np.array(hdus['IVAR'].data[sel], dtype=float)
        mask = np.asarray(hdus['MASK'].data[sel])
    flux[mask != 0] = np.nan
    spec = np.nanmedian(flux, axis=0)
    spec_ivar = np.nanmedian(ivar, axis=0)
    if not has_row_convention(hdr):
        k = extinction_curve(wave)
        x_sky = float(hdr['SKYEAM' if telescope == 'SkyE' else 'SKYWAM'])
        spec = spec * 10 ** (0.4 * k * (x_sky - float(hdr['SCIAM'])))
    return wave, spec, spec_ivar, len(sel)


def _shadow_height(obstime, ra, dec, tel):
    from lvmdrp.core.sky import get_telescope_shadowheight
    key = tel.upper()
    return float(get_telescope_shadowheight({f'{key}RA': ra, f'{key}DEC': dec, 'OBSTIME': obstime}, key))


def measure_one(job: dict) -> dict:
    """One measurement: the shadow height and the Hα fit of one exposure and sky telescope."""
    row = {k: v for k, v in job.items() if k != 'path'}
    out = dict(H=np.nan, FLUX=np.nan, ERR=np.nan, MEAN=np.nan, SIGMA=np.nan, CONT=np.nan,
               CONTOK=False, LINEOK=False, NFIB=0, NOTE='')
    try:
        out['H'] = _shadow_height(row['OBSTIME'], row['RA'], row['DEC'], row['TEL'])
    except Exception as e:
        out['NOTE'] = f'shadow height: {e}'[:60]
    if not job.get('path'):
        out['NOTE'] = 'no CFrame'
        return {**row, **out}
    try:
        wave, spec, ivar, nfib = sky_spectrum(job['path'], SKY_TELESCOPES[row['TEL']])
        cont_win = (wave > CONTINUUM_WINDOW[0]) & (wave < CONTINUUM_WINDOW[1])
        cont = np.nanmedian(spec[cont_win])
        blue = np.nanmedian(spec[(wave > BLUE_WINDOW[0]) & (wave < BLUE_WINDOW[1])])
        peak = (wave > PEAK_WINDOW[0]) & (wave < PEAK_WINDOW[1])
        flux, err, mean, sigma = fit_line(wave, spec, ivar)
        out.update(FLUX=flux, ERR=err, MEAN=mean, SIGMA=sigma, CONT=cont, NFIB=nfib,
                   CONTOK=bool(0 <= cont <= CONTINUUM_MAX and blue >= 0),
                   LINEOK=bool(np.nansum(spec[peak]) > cont * peak.sum() and cont > 0))
    except Exception as e:
        out['NOTE'] = f'error: {e}'[:60]
    return {**row, **out}


def measure(jobs: list, n_jobs: int = 1) -> Table:
    """Makes the measurements (:func:`select_exposures`), with `n_jobs` processes."""
    rows = []
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            for k, r in enumerate(pool.imap(measure_one, jobs, chunksize=4)):
                rows.append(r)
                if (k + 1) % 500 == 0:
                    log.info(f'measured {k + 1} of {len(jobs)}')
    else:
        rows = [measure_one(j) for j in jobs]
    return measurement_table(rows)


def measurement_table(rows: list) -> Table:
    """The measurements as a table with the columns `MEASUREMENT_COLUMNS` and their units."""
    t = Table(rows=[[r[c] for c in MEASUREMENT_COLUMNS] for r in rows], names=MEASUREMENT_COLUMNS) if rows \
        else Table(names=MEASUREMENT_COLUMNS)
    for c, unit in (('SEP', 'deg'), ('RA', 'deg'), ('DEC', 'deg'), ('H', 'km'), ('FLUX', 'R'),
                    ('ERR', 'R'), ('MEAN', 'Angstrom'), ('SIGMA', 'Angstrom'), ('MOON_ALT', 'deg')):
        t[c].unit = unit
    return t


def usable(meas: Table) -> np.ndarray:
    """The measurements used in the fit: continuum and line checks passed, positive flux
    with an error below 1 R, Moon below the horizon, a shadow height above 0 and an airmass."""
    flux, err = np.asarray(meas['FLUX'], float), np.asarray(meas['ERR'], float)
    return (np.asarray(meas['CONTOK'], bool) & np.asarray(meas['LINEOK'], bool) & (flux > 0)
            & (np.asarray(meas['MOON_ALT'], float) < 0) & (np.asarray(meas['H'], float) > 0)
            & np.isfinite(err) & (err < MAX_ERR) & np.isfinite(np.asarray(meas['X'], float)))


class _Data:
    """The usable measurements as arrays, grouped by half-night."""

    def __init__(self, meas: Table):
        self.h = np.asarray(meas['H'], float)
        self.x = np.asarray(meas['X'], float)
        self.f = np.asarray(meas['FLUX'], float)
        self.e = np.asarray(meas['ERR'], float)
        self.sjd = np.asarray(meas['SJD'], int)
        self.half = np.asarray(meas['HALF'], int)
        self.w = 1 / np.hypot(self.e, SCATTER_FLOOR * self.f)
        keys = sorted(set(zip(self.sjd.tolist(), self.half.tolist())))
        groups = {k: np.where((self.sjd == k[0]) & (self.half == k[1]))[0] for k in keys}
        self.keys = [k for k in keys if len(groups[k]) >= MIN_MEASUREMENTS]
        self.groups = {k: groups[k] for k in self.keys}
        self.idx = np.concatenate([self.groups[k] for k in self.keys]) if self.keys else np.array([], int)
        self.gi = np.concatenate([np.full(len(self.groups[k]), j) for j, k in enumerate(self.keys)]) \
            if self.keys else np.array([], int)
        self.span = np.array([np.ptp(self.h[self.groups[k]]) for k in self.keys])

    def basis(self, q, ix):
        a2 = self.x[ix] ** q[2]
        return a2 * (1 + self.h[ix] / q[0]) ** (-q[1]), a2


def _fit_halfnights(d: _Data, q):
    """r0 and rbg of each half-night for constants q = (h0, n, alpha), and the chi-square.

    Half-nights spanning less than `MIN_SPAN` in shadow height get rbg at the median of
    the others and only r0 is fitted.
    """
    K, ix, gi = len(d.keys), d.idx, d.gi
    a1, a2 = d.basis(q, ix)
    ww, y = d.w[ix] ** 2, d.f[ix]
    s11, s12, s22 = (np.bincount(gi, v, K) for v in (a1 * a1 * ww, a1 * a2 * ww, a2 * a2 * ww))
    b1, b2 = np.bincount(gi, a1 * y * ww, K), np.bincount(gi, a2 * y * ww, K)
    det = s11 * s22 - s12 ** 2
    r0, rbg = (s22 * b1 - s12 * b2) / det, (s11 * b2 - s12 * b1) / det
    narrow = d.span < MIN_SPAN
    rbg_median = float(np.median(rbg[~narrow]))
    rbg[narrow] = rbg_median
    r0[narrow] = ((b1 - rbg_median * s12) / s11)[narrow]
    chi2 = float(np.sum((a1 * r0[gi] + a2 * rbg[gi] - y) ** 2 * ww))
    return dict(r0=r0, rbg=rbg, narrow=narrow, rbg_median=rbg_median, chi2=chi2,
                s11=s11, s12=s12, s22=s22)


def fit_constants(d: _Data):
    """h0, n and alpha of model C1, by minimizing the chi-square of the half-night fits."""
    from scipy.optimize import minimize

    def chi2(q):
        return _fit_halfnights(d, np.clip(q, LOWER, UPPER))['chi2']
    r = minimize(chi2, START, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=0.5, maxiter=1500))
    return np.clip(r.x, LOWER, UPPER)


def _global_fit(d: _Data, q, ix):
    a1, a2 = d.basis(q, ix)
    m = np.vstack([a1, a2]).T * d.w[ix, None]
    return np.linalg.lstsq(m, d.f[ix] * d.w[ix], rcond=None)[0]


def _model(d: _Data, q, i, r0, rbg):
    a1, a2 = d.basis(q, i)
    return a1 * r0 + a2 * rbg


def typical_errors(d: _Data, q, fit: dict) -> dict:
    """The typical relative error of each flag, from predicting each measurement without it.

    Flag 3: the half-night refitted without the measurement. Flag 2: the median of the
    fitted half-nights within 2, 5 or 50 nights, the measurement's own night left out.
    Flag 1: the global values fitted without the 30-night block of the measurement. The
    error is half the 16-84 % range of measured/predicted, for shadow heights below
    15,000 km.

    Raises:
        ValueError: if the measurements lie in one 30-night block, or a flag cannot be tested.
    """
    n = len(d.f)
    pred = {flag: np.full(n, np.nan) for flag in (3, 2, 1)}
    for j, k in enumerate(d.keys):
        ix = d.groups[k]
        a1, a2 = d.basis(q, ix)
        ww = d.w[ix] ** 2
        for m, i in enumerate(ix):
            keep = np.delete(np.arange(len(ix)), m)
            if np.ptp(d.h[ix[keep]]) < MIN_SPAN:
                rbg = fit['rbg_median']
                r0 = np.sum(a1[keep] * (d.f[ix[keep]] - rbg * a2[keep]) * ww[keep]) / np.sum(a1[keep] ** 2 * ww[keep])
            else:
                mat = np.vstack([a1[keep], a2[keep]]).T * d.w[ix[keep], None]
                r0, rbg = np.linalg.lstsq(mat, d.f[ix[keep]] * d.w[ix[keep]], rcond=None)[0]
            pred[3][i] = _model(d, q, i, r0, rbg)
    nights = np.array([k[0] for k in d.keys])
    for i in range(n):
        for win in NEARBY_WINDOWS:
            nb = (np.abs(nights - d.sjd[i]) <= win) & (nights != d.sjd[i])
            if nb.any():
                pred[2][i] = np.median(_model(d, q, i, fit['r0'][nb], fit['rbg'][nb]))
                break
    blocks = d.sjd // ERROR_BLOCK
    if len(np.unique(blocks)) < 2:
        raise ValueError(f'the measurements must cover more than one block of {ERROR_BLOCK} nights '
                         'to estimate the error of the global values')
    for b in np.unique(blocks):
        ix = np.where(blocks == b)[0]
        r0, rbg = _global_fit(d, q, np.where(blocks != b)[0])
        pred[1][ix] = _model(d, q, ix, r0, rbg)
    near = d.h < ERROR_HMAX
    out = {}
    for flag in (3, 2, 1):
        r = d.f[near] / pred[flag][near]
        r = r[np.isfinite(r) & (r > 0)]
        if len(r) == 0:
            raise ValueError(f'no measurement below {ERROR_HMAX:.0f} km could be predicted for flag {flag}')
        lo, hi = np.percentile(r, [16, 84])
        out[flag] = round(float(0.5 * (hi - lo)), 3)
    return out


def halfnight_rows(d: _Data, q, fit: dict, first_mjd: int, last_mjd: int, updated: str) -> Table:
    """One row for every half-night from `first_mjd` to `last_mjd` (flags 3 and 2)."""
    split = SPLIT_HOUR / 24
    own = {}
    for j, k in enumerate(d.keys):
        ix = d.groups[k]
        if fit['narrow'][j]:
            cov = np.diag([1 / fit['s11'][j], np.nan])
            dof = len(ix) - 1
        else:
            cov = np.linalg.inv(np.array([[fit['s11'][j], fit['s12'][j]], [fit['s12'][j], fit['s22'][j]]]))
            dof = len(ix) - 2
        pred = _model(d, q, ix, fit['r0'][j], fit['rbg'][j])
        chi2 = float(np.sum((d.f[ix] - pred) ** 2 * d.w[ix] ** 2))
        red = max(chi2 / dof, 1.0) if dof > 0 else 1.0
        own[k] = dict(R0=fit['r0'][j], R0_ERR=float(np.sqrt(cov[0, 0] * red)), RBG=fit['rbg'][j],
                      RBG_ERR=float(np.sqrt(cov[1, 1] * red)) if np.isfinite(cov[1, 1]) else np.nan,
                      FLAG=geocoronal.FLAG_OWN,
                      SOURCE='own, rbg median' if fit['narrow'][j] else 'own', NMEAS=len(ix),
                      H_MIN=d.h[ix].min(), H_MAX=d.h[ix].max(), X_MIN=d.x[ix].min(), X_MAX=d.x[ix].max(),
                      RMS=float(100 * np.sqrt(np.mean(((d.f[ix] - pred) / pred) ** 2))))
    nights = np.array([k[0] for k in d.keys])
    rows = []
    for sjd in range(first_mjd, last_mjd + 1):
        for half in (1, 2):
            row = dict(SJD=sjd, HALF=half, T_START=sjd - 0.5 if half == 1 else sjd + split,
                       T_END=sjd + split if half == 1 else sjd + 0.5, UPDATED=updated)
            if (sjd, half) in own:
                row.update(own[(sjd, half)])
            else:
                for win in NEARBY_WINDOWS:
                    nb = np.abs(nights - sjd) <= win
                    if nb.any():
                        break
                later = ', incl. later' if np.any(nights[nb] > sjd) else ''
                row.update(R0=float(np.median(fit['r0'][nb])), R0_ERR=np.nan,
                           RBG=float(np.median(fit['rbg'][nb])), RBG_ERR=np.nan,
                           FLAG=geocoronal.FLAG_NEARBY,
                           SOURCE=f'+-{win} nights, {int(nb.sum())} half-nights{later}', NMEAS=0,
                           H_MIN=np.nan, H_MAX=np.nan, X_MIN=np.nan, X_MAX=np.nan, RMS=np.nan)
            rows.append(row)
    cols = ['SJD', 'HALF', 'T_START', 'T_END', 'R0', 'R0_ERR', 'RBG', 'RBG_ERR', 'FLAG', 'SOURCE', 'NMEAS',
            'H_MIN', 'H_MAX', 'X_MIN', 'X_MAX', 'RMS', 'UPDATED']
    tab = Table(rows=[[r[c] for c in cols] for r in rows], names=cols)
    for c, unit in dict(T_START='d', T_END='d', R0='R', R0_ERR='R', RBG='R', RBG_ERR='R',
                        H_MIN='km', H_MAX='km', RMS='%').items():
        tab[c].unit = unit
    return tab


def fit_table(meas: Table, first_mjd: int, last_mjd: int, constants=None):
    """Fits model C1 to the usable measurements of nights `first_mjd` to `last_mjd`.

    Args:
        meas: the measurements (:func:`measure`, or the ``MEASUREMENTS`` of a table).
        first_mjd, last_mjd: the nights of the table rows; measurements outside are not used.
        constants: (h0, n, alpha) to use instead of fitting them.

    Returns:
        dict with ``constants`` (h0, n, alpha), ``r0_global``, ``rbg_global``,
        ``err_fraction`` {flag: error}, ``rows`` (the half-night table) and ``used`` (the
        measurements used).
    """
    sel = usable(meas) & (np.asarray(meas['SJD']) >= first_mjd) & (np.asarray(meas['SJD']) <= last_mjd)
    used = meas[sel]
    d = _Data(used)
    if not d.keys:
        raise ValueError(f'no half-night between {first_mjd} and {last_mjd} has '
                         f'{MIN_MEASUREMENTS} usable measurements')
    q = np.asarray(constants, float) if constants is not None else fit_constants(d)
    fit = _fit_halfnights(d, q)
    a1, a2 = d.basis(q, np.arange(len(d.f)))
    mat = np.vstack([a1, a2]).T
    w2 = d.w ** 2
    r0_global, rbg_global = np.linalg.solve(mat.T @ (mat * w2[:, None]), mat.T @ (d.f * w2))
    log.info(f'C1: h0 {q[0]:.1f} km, n {q[1]:.4f}, alpha {q[2]:.4f}; {len(d.f)} measurements, '
             f'{len(d.keys)} half-nights fitted; global r0 {r0_global:.3f} R, rbg {rbg_global:.3f} R')
    errors = typical_errors(d, q, fit)
    rows = halfnight_rows(d, q, fit, first_mjd, last_mjd, datetime.date.today().isoformat())
    return dict(constants=tuple(float(v) for v in q), r0_global=float(r0_global),
                rbg_global=float(rbg_global), err_fraction=errors, rows=rows, used=used)


def table_header(result: dict, drpver: str, first_mjd: int, last_mjd: int, built: str,
                 calib_dir: Optional[str] = None) -> fits.Header:
    """The primary header of a table: model, constants, global values, errors and provenance.

    ``CALIBDIR`` is `calib_dir`, the calibration directory the table is written into, if given;
    otherwise the calibration directory in use.
    """
    from lvmdrp.core.constants import add_provenance

    ext = os.path.join(os.getenv('LVMCORE_DIR', ''), 'etc', 'lco_extinction.txt')
    sha = hashlib.sha256(open(ext, 'rb').read()).hexdigest()[:16] if os.path.isfile(ext) else ''
    h0, n, alpha = result['constants']
    err = result['err_fraction']
    hdr = fits.Header()
    for key, value, comment in (
            ('MODEL', 'C1', 'f = X^ALPHA (R0 (1+h/H0)^-N + RBG) [R]'),
            ('H0', round(h0, 3), 'shape scale height [km]'),
            ('N', round(n, 5), 'shape exponent'),
            ('ALPHA', round(alpha, 5), 'airmass exponent'),
            ('R0GLOB', round(result['r0_global'], 4), 'global r0, flag 1 [R]'),
            ('RBGGLOB', round(result['rbg_global'], 4), 'global rbg, flag 1 [R]'),
            ('ERRF1', err[1], 'typical relative error, flag 1'),
            ('ERRF2', err[2], 'typical relative error, flag 2'),
            ('ERRF3', err[3], 'typical relative error, flag 3'),
            ('DRPVER', drpver, 'reductions measured'),
            ('SJDFIRST', first_mjd, 'first night'),
            ('SJDLAST', last_mjd, 'last night'),
            ('SPLIT', '04:30 UTC', 'half-night boundary'),
            ('FLAG2', 'median of flag-3 rows within 2, 5, 50 nights', 'flag-2 rule'),
            ('EXTCURVE', 'lvmcore etc/lco_extinction.txt', 'extinction curve of the measurements'),
            ('EXTSHA', sha, 'its SHA-256, first 16 hex'),
            ('CONVENT', 'own airmass', 'sky spectra corrected at own telescope airmass'),
            ('BUILT', built, 'date built'),
            ('CODE', 'drp geocoronal build', 'built by')):
        hdr[key] = (value, comment)
    add_provenance(hdr)
    if calib_dir:
        hdr['CALIBDIR'] = (calib_dir, 'calibration directory')
    return hdr


def write_table(path: str, result: dict, drpver: str, first_mjd: int, last_mjd: int,
                built: Optional[str] = None, calib_dir: Optional[str] = None) -> str:
    """Writes a table; an existing file of the same name is moved to ``<name>.old.fits``.

    `calib_dir` is recorded as ``CALIBDIR`` (:func:`table_header`).

    Returns:
        the path written.
    """
    built = built or datetime.date.today().isoformat()
    used = result['used']
    meas = Table({c: used[c] for c in ('EXPNUM', 'SJD', 'HALF', 'TEL', 'FIELD', 'H', 'X', 'FLUX', 'ERR')})
    hdus = fits.HDUList([fits.PrimaryHDU(header=table_header(result, drpver, first_mjd, last_mjd, built, calib_dir)),
                         fits.BinTableHDU(result['rows'], name=geocoronal.ROWS_EXTENSION),
                         fits.BinTableHDU(meas, name='MEASUREMENTS')])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        old = path[:-len('.fits')] + '.old.fits' if path.endswith('.fits') else path + '.old'
        os.replace(path, old)
        log.info(f'moved the existing {path} to {old}')
    hdus.writeto(path)
    log.info(f'wrote {path}')
    return path


def read_measurements(path: str) -> Table:
    """Measurements from a measurement file of :func:`build`, or the ``MEASUREMENTS`` of a table."""
    with fits.open(path) as hdus:
        name = 'MEASUREMENTS' if 'MEASUREMENTS' in hdus else 1
        t = Table(hdus[name].data)
    if 'CONTOK' not in t.colnames:
        # the measurements of a table were all usable; MOON_ALT is not kept there
        t['CONTOK'] = True
        t['LINEOK'] = True
        t['MOON_ALT'] = -90.0
    return t


def wham_fields_path() -> str:
    """The list of dark WHAM fields of the measurements, ``etc/darkest_WHAM_list.csv`` in lvmdrp."""
    from lvmdrp.core.constants import CONFIG_PATH
    return os.path.join(CONFIG_PATH, 'darkest_WHAM_list.csv')


def build(drpver: str, first_mjd: int = FIRST_MJD, last_mjd: int = LAST_MJD,
          drpall_file: Optional[str] = None, measurements_file: Optional[str] = None,
          fields_file: Optional[str] = None, output_name: Optional[str] = None,
          calib_dir: Optional[str] = None, n_jobs: int = 1, measurements_dir: str = '.') -> str:
    """Builds a geocoronal table from the CFrames of one DRP version.

    Args:
        drpver: the DRP version whose reductions are measured.
        first_mjd, last_mjd: the nights (SJD) measured and covered by the rows; by default
            from the start of the survey to the last night before the storm of July 2026.
        drpall_file: the drpall file; by default that of `drpver` (FITS, else HDF5).
        measurements_file: measurements made before (a measurement file written by this
            function, or a table): refit them instead of measuring the CFrames.
        fields_file: the dark WHAM fields; by default the list in lvmdrp (:func:`wham_fields_path`).
        output_name: the table's file name; by default
            ``lvm-geocoronal-drp<drpver>-<YYMMDD>.fits``.
        calib_dir: the calibration directory; by default the one in use.
        n_jobs: processes for the measurements.
        measurements_dir: where the measurement file is written.

    Returns:
        the path of the table.
    """
    from lvmdrp.utils.metadata import drpall_path

    today = datetime.date.today()
    if measurements_file:
        meas = read_measurements(measurements_file)
        log.info(f'{len(meas)} measurements from {measurements_file}')
    else:
        if drpall_file is None:
            drpall_file = drpall_path(drpver)
            if not os.path.isfile(drpall_file):
                drpall_file = os.path.splitext(drpall_file)[0] + '.h5'
        drpall = read_drpall(drpall_file)
        fields = read_wham_fields(fields_file or wham_fields_path())
        redux_dir = os.path.dirname(drpall_path(drpver))
        jobs = select_exposures(drpall, fields, first_mjd, last_mjd, redux_dir=redux_dir, drpver=drpver)
        log.info(f'drpall {drpall_file}: {len(jobs)} measurements to make '
                 f'({sum(1 for j in jobs if j["path"])} with a CFrame), nights {first_mjd}-{last_mjd}')
        meas = measure(jobs, n_jobs=n_jobs)
        mpath = os.path.join(measurements_dir, f'lvm-geocoronal-measurements-drp{drpver}-{today:%y%m%d}.fits')
        meas.write(mpath, overwrite=True)
        log.info(f'wrote the measurements to {mpath}')

    result = fit_table(meas, first_mjd, last_mjd)
    name = output_name or table_file_name(drpver, today)
    if calib_dir is None:
        from lvmdrp.core.constants import get_masters_dir
        calib_dir = get_masters_dir()
    path = geocoronal.table_path(name, calib_dir=calib_dir)
    return write_table(path, result, drpver, first_mjd, last_mjd, built=today.isoformat(), calib_dir=calib_dir)
