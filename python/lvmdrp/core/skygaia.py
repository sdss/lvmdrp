# encoding: utf-8
#
"""The Gaia stars in every fiber, for the machine-learning sky subtraction (lvmskyml).

lvmskyml finds the fibers without starlight from the G magnitudes of all the Gaia DR3 stars
in each fiber. It reads them from the Gaia cache of lvmdrp, ``lvmGAIA-sources-<expnum>.fits``,
and asks one service itself, MAST, when that file is missing. Here the DRP writes the file
beforehand, asking several routes in turn as flux calibration does
(:func:`lvmdrp.core.fluxcal.query_gaia_routes`): MAST, ESA and AIP as asynchronous jobs, and the
Gaia DR3 bulk files at ESA, which depend on no query service.

Every route is asked for all the stars in a few circles, one around the fibers of each telescope
(one around each standard star); the stars are then matched to the fibers here, so that the
result does not depend on the route.

The exact fiber positions are known only once an exposure is reduced. ``drp gaia-cache --fetch``
therefore keeps all the stars in circles somewhat larger than the fields, around the positions of
the telescopes, in ``lvmGAIA-field-<expnum>.fits``; the sky step takes the stars in the fibers
from that file and then needs no service.
"""

import os
import pathlib
import sys
import urllib.request
import warnings
import zlib

import numpy as np
import pyvo as vo
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from pyvo.dal.exceptions import DALOverflowWarning

from lvmdrp import log
from lvmdrp.core import fluxcal
from lvmdrp.core.constants import get_gaia_cache_dir

COLUMNS = ("source_id", "ra", "dec", "phot_g_mean_mag", "phot_g_mean_flux_over_error")
# the copy of lvmskyml (see external/sync_lvmskyml.py); its package is in src/
LVMSKYML_DIR = pathlib.Path(__file__).resolve().parents[1] / "external" / "lvmskyml"
# radius of a fiber, that of lvmskyml (lvmskyml.medians.gaia.APERTURE_ARCSEC)
APERTURE_ARCSEC = 35.3 / 2
# the circles asked for are wider than needed: MAST leaves out stars near the edge of a circle
CIRCLE_MARGIN = 1.05
# fibers of one telescope spread wider than this (the standard stars) get a circle each
MAX_RADIUS_DEG = 0.5

MAST_TAP = "https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3"
MAST_MAX_ROWS = 100_000  # the most MAST returns; it does not say whether an answer is complete
ESA_TAP = "https://gea.esac.esa.int/tap-server/tap"
JOB_MAX_ROWS = 3_000_000
# the Gaia DR3 source table as files at ESA, named and ordered as the XP files (fluxcal.GAIA_XP_BULK_URL)
GAIA_SOURCE_BULK_URL = "https://cdn.gea.esac.esa.int/Gaia/gdr3/gaia_source/"


def _positions(slitmap):
    """Right ascension and declination of the fibers, and which have a position."""
    ra, dec = (np.ma.filled(np.ma.asarray(slitmap[c], dtype=float), np.nan) for c in ("ra", "dec"))
    return ra, dec, np.isfinite(ra) & np.isfinite(dec) & ~((ra == 0) & (dec == 0))  # (0, 0): a fiber not used


def fiber_circles(slitmap):
    """Circles that hold all the fibers with a position.

    Returns
    -------
    list[tuple[float, float, float]]
        Right ascension, declination and radius of each circle, in degrees.
    """
    ra, dec, good = _positions(slitmap)
    telescope = np.char.strip(np.asarray(slitmap["telescope"]).astype(str))
    margin = APERTURE_ARCSEC / 3600 + 1e-3
    circles = []
    for tel in np.unique(telescope[good]):
        rows = good & (telescope == tel)
        fibers = SkyCoord(ra[rows], dec[rows], unit="deg")
        # the mean direction, so that a field across RA = 0 or at a pole is no special case
        center = SkyCoord(fibers.cartesian.mean(), frame="icrs").spherical
        center = SkyCoord(center.lon, center.lat)
        spread = center.separation(fibers).deg.max()
        if spread <= MAX_RADIUS_DEG:
            circles.append((center.ra.deg, center.dec.deg, spread + margin))
        else:
            circles += sorted({(float(r), float(d), margin) for r, d in zip(ra[rows], dec[rows])})
    return [(r, d, radius * CIRCLE_MARGIN) for r, d, radius in circles]


def _select(table, circle):
    ra, dec, radius = circle
    return (f"SELECT {', '.join(COLUMNS)} FROM {table} WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra:.10f}, {dec:.10f}, {radius:.10f}))")


def _quarter(circle):
    """Seven circles of half the radius that cover a circle."""
    ra, dec, radius = circle
    center = SkyCoord(ra, dec, unit="deg")
    around = center.directional_offset_by(np.arange(6) * 60 * u.deg, np.sqrt(3) / 2 * radius * u.deg)
    # slightly more than half, for the curvature of the sky
    return [(ra, dec, 0.505 * radius)] + [(c.ra.deg, c.dec.deg, 0.505 * radius) for c in around]


def stars_from_mast(circles):
    """The stars in the circles from MAST, which takes one circle at a time."""
    service = vo.dal.TAPService(MAST_TAP, session=_session())
    todo, tables = list(circles), []
    while todo:
        circle = todo.pop()
        with warnings.catch_warnings():
            # MAST calls every answer incomplete; the number of rows is checked instead
            warnings.simplefilter("ignore", DALOverflowWarning)
            table = service.run_sync(_select("dbo.gaia_source", circle), maxrec=MAST_MAX_ROWS).to_table()
        if len(table) >= MAST_MAX_ROWS:
            todo += _quarter(circle)
        else:
            tables.append(table)
    return _merge(tables)


def stars_from_job(url, circles):
    """The stars in the circles from ESA or AIP, with one asynchronous job for all circles."""
    query = " UNION ALL ".join(_select("gaiadr3.gaia_source_lite", c) for c in circles)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DALOverflowWarning)  # an incomplete answer is a failure
        table = fluxcal.tap_job(url, query, maxrec=JOB_MAX_ROWS)
    if len(table) >= JOB_MAX_ROWS:
        raise RuntimeError(f"answer cut at {JOB_MAX_ROWS} rows")
    return _merge([table])


def bulk_pixels(circles, step=0.002, margin=0.01):
    """The HEALPix level-8 (nested) pixels, about 0.23 degrees wide, that the circles touch.

    Found from the pixels of points ``step`` degrees apart, to ``margin`` degrees outside each
    circle: the cone search of astropy_healpix leaves out pixels of which a circle has only a part.
    """
    from astropy_healpix import HEALPix

    healpix = HEALPix(nside=2**8, order="nested")
    pixels = []
    for ra, dec, radius in circles:
        x = np.arange(-(radius + margin), radius + margin + step, step)
        dx, dy = (a.ravel() for a in np.meshgrid(x, x))
        inside = np.hypot(dx, dy) <= radius + margin + step
        points = SkyCoord(ra, dec, unit="deg").directional_offset_by(
            np.arctan2(dx[inside], dy[inside]) * u.rad, np.hypot(dx, dy)[inside] * u.deg)
        pixels.append(np.unique(healpix.lonlat_to_healpix(points.ra, points.dec)))
    return np.unique(np.concatenate(pixels)) if pixels else np.array([], dtype=int)


def stars_from_bulk(circles, url=None):
    """The stars in the circles from the Gaia DR3 source files at ESA.

    As :func:`lvmdrp.core.fluxcal.read_xp_bulk`: each file holds a range of HEALPix level-8
    pixels in source_id order, and is read only up to the last pixel wanted; nothing is written
    to disk. The result also has stars outside the circles, in the same pixels.
    """
    url = GAIA_SOURCE_BULK_URL if url is None else url
    pixels = bulk_pixels(circles)
    files = fluxcal.xp_bulk_files(url)
    rows = []
    for name, first, last in zip(files["file"], files["first_pixel"], files["last_pixel"]):
        wanted = set(pixels[(pixels >= first) & (pixels <= last)].tolist())
        if wanted:
            rows += _read_bulk_file(url + name, wanted)
    columns = list(zip(*rows)) or [()] * len(COLUMNS)
    return Table([np.array(c, dtype=np.int64 if name == "source_id" else float)
                  for name, c in zip(COLUMNS, columns)], names=COLUMNS)


def _read_bulk_file(url, wanted):
    """The COLUMNS of the stars in the wanted level-8 pixels of one bulk file."""
    decomp, rest, index, rows, end = zlib.decompressobj(31), b"", None, [], max(wanted)
    with urllib.request.urlopen(url, timeout=fluxcal.GAIA_JOB_TIMEOUT) as resp:
        while True:
            chunk = resp.read(8 << 20)
            lines = (rest + decomp.decompress(chunk)).split(b"\n")
            rest = lines.pop()
            for line in lines:
                if line.startswith(b"#") or not line:
                    continue
                if index is None:  # the column names
                    names = line.decode().strip().split(",")
                    index = [names.index(c) for c in COLUMNS]
                    continue
                # source_id is one of the first columns: the rest is only taken apart when wanted
                source_id = int(line.split(b",", index[0] + 1)[index[0]])
                pixel = source_id // 2**43
                if pixel > end:
                    return rows
                if pixel in wanted:
                    values = line.split(b",")
                    rows.append((source_id, *(float(values[i]) if values[i] not in (b"null", b"") else np.nan
                                              for i in index[1:])))
            if not chunk:
                if not decomp.eof:
                    raise RuntimeError(f"{url} ended early")
                return rows


def _session():
    """A session in which no request waits forever."""
    import requests

    class Session(requests.Session):
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", fluxcal.GAIA_JOB_TIMEOUT)
            return super().request(*args, **kwargs)
    return Session()


def _merge(tables):
    """One table of plain columns, each star once, missing values as NaN."""
    plain = [Table({c: (np.asarray(t[c], dtype=np.int64) if c == "source_id" else
                        np.ma.filled(np.ma.asarray(t[c], dtype=float), np.nan)) for c in COLUMNS})
             for t in tables]
    stars = vstack(plain, metadata_conflicts="silent")
    return stars[np.unique(stars["source_id"], return_index=True)[1]]


def match_fibers(stars, slitmap, expnum):
    """The stars in each fiber, one row for each fiber and star, as lvmskyml's own query gives them."""
    ra, dec, good = _positions(slitmap)
    good = np.flatnonzero(good)
    if len(stars) and len(good):
        i_star, i_fiber, _, _ = SkyCoord(ra[good], dec[good], unit="deg").search_around_sky(
            SkyCoord(stars["ra"], stars["dec"], unit="deg"), APERTURE_ARCSEC * u.arcsec)
    else:
        i_star = i_fiber = np.array([], dtype=int)
    matched = Table({"expnum": np.full(len(i_star), expnum, dtype=np.int64),
                     "fiberid": np.asarray(slitmap["fiberid"], dtype=np.int64)[good[i_fiber]]})
    for name in COLUMNS:
        matched[name] = np.asarray(stars[name])[i_star]
    for name in COLUMNS[3:]:
        matched[name] = matched[name].astype(np.float32)
    return matched


def fetch_circles(circles, what):
    """All the Gaia stars in the circles, from the first route that answers.

    Parameters
    ----------
    circles : list[tuple[float, float, float]]
        Right ascension, declination and radius of each circle, in degrees.
    what : str
        What the stars are for, for the messages.

    Returns
    -------
    tuple[astropy.table.Table, str]
        The stars, and the route they came from. There can be stars outside the circles.

    Raises
    ------
    lvmdrp.core.fluxcal.GaiaUnavailable
        If no route answered.
    """
    # "ESA async", "AIP": the names flux calibration uses, so that a service that is down is not asked again
    routes = [("MAST", lambda: stars_from_mast(circles)),
              ("ESA async", lambda: stars_from_job(ESA_TAP, circles)),
              ("AIP", lambda: stars_from_job(fluxcal.AIP_TAP, circles)),
              ("ESA bulk", lambda: stars_from_bulk(circles))]
    return fluxcal.query_gaia_routes(
        what, [(name, lambda name=name, query=query: (query(), name)) for name, query in routes])


def fetch_stars(slitmap, expnum):
    """The Gaia stars in every fiber, and the route they came from (see :func:`fetch_circles`)."""
    stars, route = fetch_circles(fiber_circles(slitmap), f"the stars in the fibers of {expnum}")
    return match_fibers(stars, slitmap, expnum), route


# the stars of a field, kept in advance ---------------------------------------------------------

# largest distance of a fiber center from the center of its telescope (deg), measured on 63 frames
FIBER_REACH = {"Sci": 0.2472, "SkyE": 0.0412, "SkyW": 0.0412}
# the circles kept are larger than the field by this (deg), so that a small change of the
# position, or an exposure dithered from this one, needs no new query
FIELD_MARGIN = 0.02
# and a circle is good for a field that it covers with this left over (deg)
FIELD_SPARE = 0.002


def field_circle(telescope, ra, dec):
    """The circle to keep the stars of, for a telescope pointed at a position (deg)."""
    return float(ra), float(dec), FIBER_REACH[telescope] + APERTURE_ARCSEC / 3600 + FIELD_MARGIN


def field_covered(circle, others):
    """The first of the other circles that covers the field of ``circle`` (see :func:`field_circle`), or None."""
    ra, dec, radius = circle
    need = radius - FIELD_MARGIN + FIELD_SPARE
    for other in others:
        distance = SkyCoord(ra, dec, unit="deg").separation(SkyCoord(other[0], other[1], unit="deg")).deg
        if distance + need <= other[2]:
            return other
    return None


def fibers_covered(slitmap, circles):
    """Whether every fiber with a position lies wholly in one of the circles."""
    ra, dec, good = _positions(slitmap)
    fibers = SkyCoord(ra[good], dec[good], unit="deg")
    covered = np.zeros(len(fibers), dtype=bool)
    for ra0, dec0, radius in circles:
        covered |= fibers.separation(SkyCoord(ra0, dec0, unit="deg")).deg + APERTURE_ARCSEC / 3600 <= radius
    return bool(covered.all())


def in_circle(stars, circle):
    """The stars in a circle."""
    ra, dec, radius = circle
    if not len(stars):
        return stars
    return stars[SkyCoord(stars["ra"], stars["dec"], unit="deg").separation(
        SkyCoord(ra, dec, unit="deg")).deg <= radius]


def field_file(expnum, cache_dir=None):
    """The file of the stars kept in advance for an exposure."""
    return pathlib.Path(cache_dir or get_gaia_cache_dir()) / f"lvmGAIA-field-{int(expnum):08d}.fits"


def write_field(expnum, circles, stars, route, cache_dir=None):
    """Keep all the stars of the circles, for :func:`cache_fiber_stars`; see :func:`field_file`."""
    target = field_file(expnum, cache_dir)
    header = fits.Header()
    header["EXPNUM"] = int(expnum)
    header["GAIADR"] = ("DR3", "Gaia data release")
    header["ROUTE"] = (route, "where the stars came from")
    stars = Table({c: np.asarray(stars[c], dtype=np.int64 if c == "source_id" else
                                 np.float64 if c in ("ra", "dec") else np.float32) for c in COLUMNS})
    table = Table(rows=[tuple(map(float, c)) for c in circles], names=("ra", "dec", "radius"))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        fits.HDUList([fits.PrimaryHDU(header=header), fits.BinTableHDU(table, name="CIRCLES"),
                      fits.BinTableHDU(stars, name="STARS")]).writeto(temporary, overwrite=True)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def read_field(expnum, cache_dir=None, stars=True):
    """The circles kept in advance for an exposure and, unless ``stars`` is False, their stars.

    ``(None, None)`` when there is no file, or it cannot be read.
    """
    try:
        with fits.open(field_file(expnum, cache_dir)) as hdul:
            circles = [tuple(map(float, row)) for row in hdul["CIRCLES"].data]
            return circles, (Table(hdul["STARS"].data) if stars else None)
    except FileNotFoundError:
        pass
    except Exception as e:
        log.warning(f"cannot read {field_file(expnum, cache_dir)}: {e}")
    return None, None


def lvmskyml_gaia():
    """The module of the copy of lvmskyml that names, writes and checks its Gaia files."""
    src = str(LVMSKYML_DIR / "src")
    if src not in sys.path:
        sys.path.insert(0, src)  # lvmskyml imports itself by name; nothing else is in this directory
    from lvmskyml.medians import gaia
    return gaia


def cache_fiber_stars(in_cframe):
    """Put the Gaia stars in the fibers of a CFrame into the Gaia cache, where lvmskyml reads them.

    Nothing is asked when they are there already for these fiber positions, or when the stars
    of the field were kept in advance (:func:`write_field`). lvmskyml's own
    functions name, write and check the file, so that it is in the form that version reads.

    Returns
    -------
    str
        ``cache``; ``field file``, for the stars kept in advance; or the route they came from.

    Raises
    ------
    lvmdrp.core.fluxcal.GaiaUnavailable
        If no route answered.
    """
    skyml_gaia = lvmskyml_gaia()

    in_cframe = pathlib.Path(in_cframe)
    if skyml_gaia.cached_sources(in_cframe) is not None:
        return "cache"
    header = fits.getheader(in_cframe)
    slitmap = Table.read(in_cframe, hdu="SLITMAP")
    expnum = int(header["EXPOSURE"])
    circles, stars = read_field(expnum)
    if circles is not None and fibers_covered(slitmap, circles):
        stars, route = match_fibers(stars, slitmap, expnum), "field file"
    else:
        if circles is not None:
            log.warning(f"the Gaia stars kept for {expnum} do not cover all its fibers: asked for again")
        stars, route = fetch_stars(slitmap, expnum)

    if skyml_gaia.APERTURE_ARCSEC != APERTURE_ARCSEC:
        raise RuntimeError(f"lvmskyml uses fibers of {skyml_gaia.APERTURE_ARCSEC} arcsec, not {APERTURE_ARCSEC}")
    cards = fits.Header()
    cards["CACHEVER"] = 1
    cards["EXPNUM"] = expnum
    cards["CREATED"] = skyml_gaia._now()
    cards["TAPURL"] = (route, "Gaia DR3 route, asked by lvmdrp")
    cards["APRAD"] = APERTURE_ARCSEC
    cards["POSKEY"] = (skyml_gaia._positions_key(slitmap), "hash of the fiber positions")
    target = pathlib.Path(get_gaia_cache_dir()) / skyml_gaia.source_file(expnum).name
    skyml_gaia._atomic_table(stars, target, cards, "SOURCES")
    if skyml_gaia.cached_sources(in_cframe) is None:
        raise RuntimeError(f"lvmskyml does not accept {target}")
    log.info(f"Gaia stars in the fibers of {expnum}: {len(stars)} from {route}, kept in {target}")
    return route
