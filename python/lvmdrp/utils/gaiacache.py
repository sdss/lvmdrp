"""Check the Gaia cache against what the flux calibration and sky subtraction of each night need.

The flux calibration reads Gaia XP spectra from the Gaia cache
(:func:`lvmdrp.core.constants.get_gaia_cache_dir`) and, when one is missing, asks the Gaia
services for it during the run. Without ``--fetch`` this module only reads: it lists what each
exposure needs, looks for it in the cache and reports what is missing, one row per exposure
and one per night.

What an exposure needs is taken from the same rules the run uses:

* standard stars (MOD and STD methods): the ``STD{n}ID`` of every standard star marked
  acquired (``STD{n}ACQ``) in the raw header, less the stars that the LVM standard-star
  table marks as having no XP spectrum, which the run leaves out;
* field stars (SCI method): the list of the stars in the field, ``<expnum>_field_G16.5.ecsv``,
  the list of those chosen, ``<expnum>_sci_stars.ecsv``, and the XP spectrum of every star
  chosen. A list with no stars is a valid answer (a field with no star that can be used), not
  a missing one.

* sky subtraction (lvmskyml): all the Gaia stars in the fields of the three telescopes,
  ``lvmGAIA-field-<expnum>.fits`` (:mod:`lvmdrp.core.skygaia`), or the stars in the fibers that an
  earlier reduction left, ``lvmGAIA-sources-<expnum>.fits``. The latter are valid only for the
  same fiber positions, which cannot be checked before the exposure is reduced.

An XP spectrum counts as cached when both ``gaia_spec_<id>.csv`` and
``gaia_spec_<id>_sampling.csv`` are present.

The exposures are the good science exposures of the night (``IMAGETYP == 'object'`` and
``QAQUAL == 'GOOD'``), as chosen by ``drp cache-std-xp`` and ``drp cache-sci-xp``. They are
read from the raw headers, with the same header fixes and defaults as the frames metadata,
so that the check writes no metadata files.

Run as a module, it writes ``gaia_cache_exposures.csv`` and ``gaia_cache_nights.csv``
in the current directory::

    python -m lvmdrp.utils.gaiacache 60177-61296

With ``--fetch`` it then tries to fill the gaps, from the sources given by ``--sources``,
in order (default ``utah,gaia``):

* ``utah``: the missing field lists and XP spectra are copied from Utah's cache over the
  SAS, as ``drp get-calibs`` copies the calibrations; only the files these nights need. A
  field list copied this way can name stars whose spectra are missing too, so this is done
  twice. The files go through a temporary directory, so the cache can be anywhere.
* ``gaia``: the stars whose XP spectra are still missing, over all the nights checked, are
  asked for from Gaia@AIP in batches (with retries); those of the batches AIP did not answer
  for are then read from the Gaia DR3 bulk files at ESA; what could not be fetched is listed
  in ``gaia_cache_fetch_failed.csv``. The stars for the sky subtraction are asked of MAST, the
  ESA archive, Gaia@AIP and the bulk files in turn, one exposure at a time; a field already
  fetched for another exposure of the night is not asked for again.

It then checks again, and ends with a summary, in the log and in ``gaia_cache_fetch_summary.csv``:
one row per source (how many files or spectra were asked for and obtained; ``ok``, ``partly``,
``none``, ``failed`` with the error, ``skipped`` or ``nothing to ask``) and one with what is
still missing. It shows at once whether a source answered, which a run that obtains nothing
would otherwise leave to the log.

Field-star lists are not created from Gaia: a list fixes which stars the exposure is
calibrated with, and is made by ``drp cache-sci-xp`` or by the run. At Utah
(``$SAS_BASE_DIR`` under ``/uufs/chpc.utah.edu``) the cache is Utah's, so ``utah`` is left out.

The same check and fetch are available as ``drp gaia-cache --check`` and ``drp gaia-cache --fetch``.
"""

import argparse
import contextlib
import logging
import os
import pathlib
import platform
import shutil
import tempfile
import time
import warnings

import pandas as pd
from astropy.table import Table

from lvmdrp import log, path
from lvmdrp.core import fluxcal, skygaia
from lvmdrp.core.astrometry import load_guider_header, telescope_center
from lvmdrp.core.constants import get_gaia_cache_dir, get_masters_dir
from lvmdrp.utils.convert import correct_sjd, dateobs_to_sjd
from lvmdrp.utils.hdrfix import apply_hdrfix
from lvmdrp.utils.metadata import read_primary_header

NSTD = 12


def default_cache_dir():
    """Gaia cache the run uses (:func:`lvmdrp.core.constants.get_gaia_cache_dir`).

    Returns
    -------
    pathlib.Path
        the Gaia cache directory
    """
    return pathlib.Path(get_gaia_cache_dir())


def cached_files(cache_dir):
    """Names of all files in the Gaia cache, read once.

    Parameters
    ----------
    cache_dir : str or pathlib.Path
        the Gaia cache directory

    Returns
    -------
    set[str]
        the file names (no directory)
    """
    with os.scandir(cache_dir) as entries:
        return {entry.name for entry in entries}


def spectrum_cached(source_id, files):
    """Whether the XP spectrum of a star is in the cache (spectrum and sampling files).

    Parameters
    ----------
    source_id : int or str
        Gaia DR3 source ID
    files : set[str]
        file names in the cache, from :func:`cached_files`

    Returns
    -------
    bool
        True when both files are present
    """
    name = f"gaia_spec_{source_id}"
    return f"{name}.csv" in files and f"{name}_sampling.csv" in files


def acquired_standards(header):
    """Gaia IDs of the standard stars marked acquired in a raw header.

    Parameters
    ----------
    header : astropy.io.fits.Header
        primary header of a raw frame

    Returns
    -------
    list[int]
        Gaia IDs of the acquired standard stars that have an ID
    """
    ids = []
    for i in range(1, NSTD + 1):
        if header.get(f"STD{i}ACQ") and header.get(f"STD{i}ID") is not None:
            ids.append(int(header[f"STD{i}ID"]))
    return ids


def standards_without_xp(table_path=None):
    """Gaia IDs that the LVM standard-star table marks as having no XP spectrum.

    Parameters
    ----------
    table_path : str or pathlib.Path, optional
        the standard-star table; by default the one in ``stellar_models`` of the
        calibration directory, which the run reads

    Returns
    -------
    set[int]
        the IDs with ``has_xp_continuous`` False
    """
    if table_path is None:
        table_path = pathlib.Path(get_masters_dir()) / "stellar_models" / "lvm-many_Gaia_stars_5-9_ftype_v4-all.fits"
    stars = Table.read(table_path, format="fits")
    flags = [v.decode() if isinstance(v, bytes) else str(v) for v in stars["has_xp_continuous"]]
    return {int(sid) for sid, flag in zip(stars["source_id"], flags) if flag.strip().lower() == "false"}


def field_list_ids(list_path):
    """Gaia IDs on a cached field-star list.

    Parameters
    ----------
    list_path : str or pathlib.Path
        the ``<expnum>_sci_stars.ecsv`` file

    Returns
    -------
    list[int]
        the source IDs, possibly none
    """
    table = Table.read(list_path, format="ascii.ecsv")
    column = next((c for c in table.colnames if c.lower() == "source_id"), None)
    if column is None:
        raise ValueError(f"no source_id column in {list_path}")
    return [int(sid) for sid in table[column]]


def sky_circles(mjd, expnum, header):
    """The circles whose Gaia stars the sky subtraction of an exposure needs, one for each telescope.

    The positions are those the run uses (:func:`lvmdrp.core.astrometry.telescope_center`): from
    the guider coadds when they are here and solved, else from the raw header.

    Parameters
    ----------
    mjd : int
        the night
    expnum : int
        exposure number
    header : astropy.io.fits.Header
        primary header of one of its raw frames

    Returns
    -------
    list[tuple[float, float, float]]
        right ascension, declination and radius in degrees; a telescope without a position is left out
    """
    circles = []
    for telescope in skygaia.FIBER_REACH:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # no guider coadd here, or not solved; its WCS has no image
            guider = load_guider_header(path.full("lvm_agcam_coadd", mjd=mjd, specframe=expnum, tel=telescope.lower()))
            ra, dec, _, _ = telescope_center(telescope, guider, header)
        if (ra, dec) != (0.0, 0.0):
            circles.append(skygaia.field_circle(telescope, ra, dec))
    return circles


def check_sky_stars(mjd, expnum, header, files, cache_dir):
    """Whether the cache has the Gaia stars for the sky subtraction of an exposure.

    Returns
    -------
    tuple[bool, str]
        whether they are there, and the circles to fetch: ``ra,dec,radius`` of each, separated by spaces
    """
    if f"lvmGAIA-sources-{expnum:08d}.fits" in files:
        return True, ""
    circles = sky_circles(mjd, expnum, header)
    if skygaia.field_file(expnum, cache_dir).name in files:
        kept, _ = skygaia.read_field(expnum, cache_dir, stars=False)
        if kept is not None and all(skygaia.field_covered(c, kept) for c in circles):
            return True, ""
    return False, " ".join(",".join(f"{v:.7f}" for v in c) for c in circles)


def check_exposure(expnum, header, files, cache_dir, no_xp, mjd):
    """Compare what one exposure needs with the cache.

    Parameters
    ----------
    expnum : int
        exposure number
    header : astropy.io.fits.Header
        primary header of one of its raw frames
    files : set[str]
        file names in the cache
    cache_dir : pathlib.Path
        the Gaia cache directory
    no_xp : set[int]
        standard stars with no XP spectrum
    mjd : int
        the night

    Returns
    -------
    dict
        one row of the exposure table
    """
    stds = acquired_standards(header)
    std_no_xp = [sid for sid in stds if sid in no_xp]
    std_needed = [sid for sid in stds if sid not in no_xp]
    std_missing = [sid for sid in std_needed if not spectrum_cached(sid, files)]

    list_name = fluxcal.field_star_list_name(expnum)
    field_list = list_name in files and fluxcal.field_stars_name(expnum) in files
    field_ids, field_missing, note = [], [], ""
    if field_list:
        try:
            field_ids = field_list_ids(cache_dir / list_name)
        except Exception as e:
            field_list = False
            note = f"field list unreadable: {e}"
        field_missing = [sid for sid in field_ids if not spectrum_cached(sid, files)]

    sky_stars, sky_missing = check_sky_stars(mjd, expnum, header, files, cache_dir)
    complete = not std_missing and field_list and not field_missing and sky_stars
    return {
        "expnum": expnum,
        "n_std": len(std_needed),
        "n_std_no_xp": len(std_no_xp),
        "n_std_missing": len(std_missing),
        "field_list": field_list,
        "n_field": len(field_ids),
        "n_field_missing": len(field_missing),
        "sky_stars": sky_stars,
        "complete": complete,
        "std_missing": " ".join(map(str, std_missing)),
        "field_missing": " ".join(map(str, field_missing)),
        "sky_missing": sky_missing,
        "note": note,
    }


@contextlib.contextmanager
def _quiet_log():
    """Only warnings and errors from the DRP log meanwhile (the header fixes log every frame)"""
    level = log.level
    log.setLevel(logging.WARNING)
    try:
        yield
    finally:
        log.setLevel(level)


def _read_fixed_header(frame):
    """Raw header of a frame with the header fixes applied"""
    header = read_primary_header(frame)
    sjd = correct_sjd(frame, int(dateobs_to_sjd(header.get("OBSTIME"))))
    with _quiet_log():
        return apply_hdrfix(sjd, hdr=header) or header


def night_exposures(mjd):
    """Good science exposures of a night, from the raw headers.

    One raw frame per exposure is read (the first camera in name order; if it cannot be read,
    the next). The header fixes are applied and ``QAQUAL`` defaults to GOOD, as when the frames
    metadata are made. An exposure none of whose frames can be read is returned on its own.

    Parameters
    ----------
    mjd : int
        the night

    Returns
    -------
    tuple[list[tuple[int, astropy.io.fits.Header]], list[int]]
        exposure number and fixed header of each good science exposure; the exposures with no
        readable raw frame
    """
    raw_dir = pathlib.Path(os.getenv("LVM_DATA_S", "")) / str(mjd)
    frames = {}
    for frame in sorted(raw_dir.glob("sdR-*-*-*.fits*")):
        expnum = int(frame.name.split("-")[3].split(".")[0])
        frames.setdefault(expnum, []).append(frame)

    exposures, unreadable = [], []
    for expnum, exp_frames in sorted(frames.items()):
        header = None
        for frame in exp_frames:
            try:
                header = _read_fixed_header(frame)
                break
            except Exception as e:
                log.warning(f"MJD {mjd}: cannot read {frame.name}: {e}")
        if header is None:
            unreadable.append(expnum)
        elif header.get("IMAGETYP") == "object" and header.get("QAQUAL", "GOOD") == "GOOD":
            exposures.append((expnum, header))
    return exposures, unreadable


def check_night(mjd, files, cache_dir, no_xp):
    """Check every good science exposure of one night.

    Parameters
    ----------
    mjd : int
        the night
    files : set[str]
        file names in the cache
    cache_dir : pathlib.Path
        the Gaia cache directory
    no_xp : set[int]
        standard stars with no XP spectrum

    Returns
    -------
    list[dict]
        one row per exposure, with its MJD; an exposure with no readable raw frame has a row with
        only a note (its type is not known)
    """
    exposures, unreadable = night_exposures(mjd)
    rows = [{"mjd": mjd, **check_exposure(expnum, header, files, cache_dir, no_xp, mjd)}
            for expnum, header in exposures]
    rows += [{"mjd": mjd, "expnum": expnum, "complete": False, "note": "no readable raw frame"}
             for expnum in unreadable]
    return sorted(rows, key=lambda row: row["expnum"])


def summarize_nights(exposures, mjds):
    """One row per night from the exposure table.

    Parameters
    ----------
    exposures : pandas.DataFrame
        the exposure table
    mjds : list[int]
        all nights checked, including those with no good science exposure

    Returns
    -------
    pandas.DataFrame
        per night: exposures, how many are complete, what is missing, and a status
        (``complete``, ``incomplete`` or ``no science``)
    """
    rows = []
    for mjd in mjds:
        night = exposures[exposures["mjd"] == mjd] if len(exposures) else exposures
        n = len(night)
        if n == 0:
            rows.append({"mjd": mjd, "n_exposures": 0, "n_complete": 0, "n_std_missing": 0,
                         "n_field_lists_missing": 0, "n_field_missing": 0, "n_sky_missing": 0, "n_unreadable": 0,
                         "status": "no science"})
            continue
        n_complete = int(night["complete"].sum())
        notes = night["note"] if "note" in night else pd.Series(dtype=object)
        n_unreadable = int((notes == "no readable raw frame").sum())
        rows.append({
            "mjd": mjd,
            "n_exposures": n,
            "n_complete": n_complete,
            "n_std_missing": int(night["n_std_missing"].fillna(0).sum()),
            "n_field_lists_missing": int((~night["field_list"].fillna(False).astype(bool)).sum()) - n_unreadable,
            "n_field_missing": int(night["n_field_missing"].fillna(0).sum()),
            "n_sky_missing": int((~night["sky_stars"].fillna(False).astype(bool)).sum()) - n_unreadable,
            "n_unreadable": n_unreadable,
            "status": "complete" if n_complete == n else "incomplete",
        })
    return pd.DataFrame(rows)


def check_gaia_cache(mjds, cache_dir=None, exposures_csv=None, nights_csv=None):
    """Check the Gaia cache for a list of nights.

    Parameters
    ----------
    mjds : int or list[int]
        the nights to check
    cache_dir : str or pathlib.Path, optional
        the Gaia cache; by default ``gaia_cache`` in the calibration directory in use
    exposures_csv : str, optional
        if given, write the exposure table there
    nights_csv : str, optional
        if given, write the night table there

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        the exposure table and the night table
    """
    if isinstance(mjds, int):
        mjds = [mjds]
    cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir()
    log.info(f"checking the Gaia cache {cache_dir} for {len(mjds)} nights")

    files = cached_files(cache_dir)
    log.info(f"{len(files)} files in the cache")
    no_xp = standards_without_xp()

    rows = []
    started = time.time()
    for i, mjd in enumerate(mjds, start=1):
        try:
            night_rows = check_night(mjd, files, cache_dir, no_xp)
        except Exception as e:
            log.error(f"MJD {mjd}: could not check: {e}")
            night_rows = [{"mjd": mjd, "complete": False, "note": f"night not checked: {e}"}]
        n_done = sum(bool(r.get("complete")) for r in night_rows)
        log.info(f"MJD {mjd}: {n_done} of {len(night_rows)} exposures complete")
        rows.extend(night_rows)
        if i % 50 == 0 or i == len(mjds):
            log.info(f"PROGRESS {i} of {len(mjds)} nights checked (up to MJD {mjd}), "
                     f"{len(rows)} exposures, {(time.time() - started) / 60:.0f} min")

    exposures = pd.DataFrame(rows)
    nights = summarize_nights(exposures, mjds)

    if exposures_csv:
        exposures.to_csv(exposures_csv, index=False)
        log.info(f"wrote {exposures_csv}")
    if nights_csv:
        nights.to_csv(nights_csv, index=False)
        log.info(f"wrote {nights_csv}")

    counts = nights["status"].value_counts().to_dict()
    log.info(f"nights: {counts}")
    return exposures, nights


def missing_ids(exposures):
    """Unique Gaia IDs whose XP spectra are missing, from the exposure table.

    Parameters
    ----------
    exposures : pandas.DataFrame
        the exposure table from :func:`check_gaia_cache`

    Returns
    -------
    list[int]
        the IDs, standard stars and field stars together, sorted
    """
    ids = set()
    for column in ("std_missing", "field_missing"):
        if column not in exposures:
            continue
        for value in exposures[column].dropna():
            ids.update(int(v) for v in str(value).split())
    return sorted(ids)


def fetch_missing(ids, cache_dir=None, batch_size=200, retries=3, wait=30, failed_csv=None):
    """Fetch missing XP spectra from Gaia@AIP, else from the Gaia DR3 bulk files at ESA, and cache them.

    The stars are asked of AIP in batches; a batch that fails is retried after a wait. The
    stars of the batches AIP never answered for are then read from the bulk files, one file
    at a time, each with the same retries. A star that Gaia returns no spectrum for is
    recorded as such, not retried.

    Parameters
    ----------
    ids : list[int]
        Gaia IDs to fetch, from :func:`missing_ids`
    cache_dir : str or pathlib.Path, optional
        the Gaia cache; by default :func:`default_cache_dir`
    batch_size : int, optional
        stars per query to AIP, by default 200
    retries : int, optional
        attempts per batch or bulk file, by default 3
    wait : float, optional
        seconds between attempts, by default 30
    failed_csv : str, optional
        if given, write the stars not fetched there, with the reason

    Returns
    -------
    tuple[list[int], pandas.DataFrame]
        the IDs fetched, and the stars not fetched (``source_id``, ``reason``)
    """
    cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir()
    gaia = fluxcal.GaiaXPSpectra(cache_dir=cache_dir)
    ids = gaia._not_in_cache(ids)
    log.info(f"fetching {len(ids)} missing XP spectra from Gaia@AIP in batches of {batch_size}")

    def ask(label, query):
        """the result of query, retried; or None and the last error"""
        error = None
        for attempt in range(1, retries + 1):
            try:
                return query(), None
            except Exception as e:
                error = e
                log.warning(f"{label}, attempt {attempt} of {retries} failed: {e}")
                if attempt < retries:
                    time.sleep(wait)
        return None, " ".join(str(error).split())

    fetched, failed = [], []

    def store(label, asked, coeffs):
        """cache the spectra returned; record the stars without one"""
        returned = {int(sid) for sid in coeffs["source_id"]}
        failed.extend({"source_id": sid, "reason": "no XP spectrum in Gaia"} for sid in asked if sid not in returned)
        if returned:
            try:
                gaia.cache_xp_spectra(coeffs)
            except Exception as e:
                failed.extend({"source_id": sid, "reason": f"writing the spectrum: {e}"} for sid in sorted(returned))
                return
            fetched.extend(sorted(returned))
        log.info(f"{label}: {len(returned)} of {len(asked)} spectra cached")

    no_answer = {}
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        label = f"batch {start // batch_size + 1}"
        coeffs, error = ask(label, lambda: gaia.fetch_xp_coeffs(batch))
        # as in fluxcal.GaiaXPSpectra.fetch_xp_spectra: only a batch AIP did not answer goes to the
        # bulk files; a star missing from an answer is recorded as having no XP spectrum in Gaia
        if coeffs is None:
            no_answer.update((sid, error) for sid in batch)
        else:
            store(label, batch, coeffs)

    if no_answer:
        groups = fluxcal.xp_bulk_files_of(no_answer)
        log.info(f"reading {len(no_answer)} XP spectra AIP did not give from {len(groups)} "
                 f"Gaia DR3 bulk file(s) at ESA")
        in_files = set().union(*groups.values())
        failed.extend({"source_id": sid, "reason": "no XP spectrum in Gaia"} for sid in no_answer if sid not in in_files)
        for name, group in groups.items():
            group = sorted(group)
            coeffs, error = ask(name, lambda: gaia.fetch_xp_coeffs_bulk(group))
            if coeffs is None:
                failed.extend({"source_id": sid, "reason": f"service: AIP: {no_answer[sid]}; ESA bulk: {error}"}
                              for sid in group)
            else:
                store(name, group, coeffs)

    failed = pd.DataFrame(failed, columns=["source_id", "reason"])
    log.info(f"fetched {len(fetched)} spectra, {len(failed)} not fetched")
    if len(failed):
        for reason, n in failed["reason"].value_counts().items():
            log.info(f"  not fetched, {reason}: {n}")
    if failed_csv:
        failed.to_csv(failed_csv, index=False)
        log.info(f"wrote {failed_csv}")
    return fetched, failed


def sky_missing(exposures):
    """The exposures without Gaia stars for the sky subtraction, and the circles to fetch.

    Parameters
    ----------
    exposures : pandas.DataFrame
        the exposure table from :func:`check_gaia_cache`

    Returns
    -------
    list[tuple[int, int, list[tuple[float, float, float]]]]
        night, exposure number and circles (none if the exposure has no position)
    """
    if exposures is None or "sky_stars" not in exposures:
        return []
    rows = exposures[exposures["sky_stars"].eq(False)]
    return [(int(row["mjd"]), int(row["expnum"]),
             [tuple(map(float, c.split(","))) for c in str(row["sky_missing"] or "").split()])
            for _, row in rows.iterrows()]


def fetch_sky_stars(missing, cache_dir=None, failed_csv=None):
    """Fetch the Gaia stars for the sky subtraction, one exposure at a time, and cache them.

    A field that covers one already fetched for the same night (the sky fields, and the exposures of
    one tile) is not asked for again. Each route is tried as in the run
    (:func:`lvmdrp.core.skygaia.fetch_circles`).

    Parameters
    ----------
    missing : list[tuple[int, int, list]]
        the exposures, from :func:`sky_missing`
    cache_dir : str or pathlib.Path, optional
        the Gaia cache; by default :func:`default_cache_dir`
    failed_csv : str, optional
        if given and there are any, write the exposures without stars there, with the reason

    Returns
    -------
    tuple[list[int], pandas.DataFrame]
        the exposures done, and those not (``expnum``, ``reason``)
    """
    cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir()
    log.info(f"fetching the Gaia stars for the sky subtraction of {len(missing)} exposures")
    done, failed, known, night, asked, started = [], [], {}, None, 0, time.time()
    for i, (mjd, expnum, circles) in enumerate(missing, start=1):
        if mjd != night:
            night, known = mjd, {}  # {circle: (its stars, route)}, of one night only, to limit the memory
        if not circles:
            failed.append({"expnum": expnum, "reason": "no telescope position"})
            continue
        try:
            new = [c for c in circles if skygaia.field_covered(c, known) is None]
            if new:
                stars, route = skygaia.fetch_circles(new, f"the stars in the field of {expnum}")
                asked += len(new)
                known.update({c: (skygaia.in_circle(stars, c), route) for c in new})
            used = list(dict.fromkeys(skygaia.field_covered(c, known) for c in circles))
            stars = skygaia._merge([known[c][0] for c in used])
            route = ", ".join(sorted({known[c][1] for c in used}))
            skygaia.write_field(expnum, used, stars, route, cache_dir)
        except Exception as e:
            log.warning(f"no Gaia stars for the sky subtraction of {expnum}: {e}")
            service = "service: " if isinstance(e, fluxcal.GaiaUnavailable) else ""
            failed.append({"expnum": expnum, "reason": service + " ".join(str(e).split())})
            continue
        done.append(expnum)
        log.info(f"{expnum}: {len(stars)} stars from {route} ({i} of {len(missing)}, "
                 f"{(time.time() - started) / 60:.1f} min)")
    failed = pd.DataFrame(failed, columns=["expnum", "reason"])
    log.info(f"Gaia stars for the sky subtraction: {len(done)} exposures done, {len(failed)} not; {asked} fields asked for")
    if failed_csv and len(failed):
        failed.to_csv(failed_csv, index=False)
        log.info(f"wrote {failed_csv}")
    return done, failed


UTAH_CACHE = "sdsswork/lvm/sandbox/calib/gaia_cache"


def missing_files(exposures):
    """Cache files missing for the exposures: field lists, XP spectra (two files a star) and sky stars.

    The stars for the sky subtraction can be in either of two files, so both are named.

    Parameters
    ----------
    exposures : pandas.DataFrame
        the exposure table from :func:`check_gaia_cache`

    Returns
    -------
    list[str]
        file names, field lists first
    """
    names = []
    if "field_list" in exposures:
        no_list = exposures[exposures["field_list"].eq(False) & exposures["note"].fillna("").eq("")]
        names += [name(int(e)) for e in no_list["expnum"]
                  for name in (fluxcal.field_stars_name, fluxcal.field_star_list_name)]
    for sid in missing_ids(exposures):
        names += [f"gaia_spec_{sid}.csv", f"gaia_spec_{sid}_sampling.csv"]
    for _, expnum, _ in sky_missing(exposures):
        names += [f"lvmGAIA-field-{expnum:08d}.fits", f"lvmGAIA-sources-{expnum:08d}.fits"]
    return names


def _needs(names):
    """What a set of files is for: the two files with sky stars of an exposure count as one."""
    return {name.replace("lvmGAIA-sources-", "lvmGAIA-field-") for name in names}


def transfer_error(access):
    """Why an sdss_access transfer failed, from its rsync error logs; None if it did not.

    sdss_access does not raise when rsync fails: it prints "Failed!" and leaves the reason in
    ``<stream>.err`` files. A file that Utah does not have also makes rsync end with an error
    (code 23), or warn that a stream has nothing to copy; that is not a failure here, so those
    lines are left out.

    Parameters
    ----------
    access : sdss_access.Access
        the access object, after ``commit()``

    Returns
    -------
    str or None
        the first rsync error line, or None
    """
    stream = getattr(access, "stream", None)
    codes = getattr(getattr(stream, "cli", None), "returncode", None)
    if not codes or not any(codes):
        return None
    for streamlet in getattr(stream, "streamlet", None) or []:
        err = pathlib.Path(f"{streamlet.get('path', '')}.err")
        if not err.is_file():
            continue
        for line in err.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("***") or line.startswith("rsync error: some files"):
                continue
            if "link_stat" in line and "No such file or directory" in line:
                continue
            if "receiver has empty file list" in line:  # a stream of files Utah does not have
                continue
            return line
    return None


def fetch_from_utah(names, cache_dir=None):
    """Copy cache files from Utah's Gaia cache over the SAS (as ``drp get-calibs`` does).

    Only the files named are asked for; a file that Utah does not have is reported, not an
    error. The files are copied into a temporary directory and then moved into the cache, so
    the cache can be anywhere, and reached through symbolic links: rsync 3.5 refuses to write
    through a linked directory below its destination, and sdss_access copies to the same path
    below its SAS root as at Utah.

    Parameters
    ----------
    names : list[str]
        file names, from :func:`missing_files`
    cache_dir : str or pathlib.Path, optional
        the Gaia cache; by default :func:`default_cache_dir`

    Returns
    -------
    tuple[list[str], list[str], str or None]
        the files now in the cache, those Utah did not provide, and why the copy failed
        (None if it ran: a file Utah does not have is not a failure)
    """
    cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir()
    names = [n for n in dict.fromkeys(names) if not (cache_dir / n).exists()]
    if not names:
        return [], [], None
    from sdss_access import Access

    class NamedFilesAccess(Access):
        """Access that copies named files without listing each one at Utah first (in rsync
        mode that listing is one rsync call a file, about 2 s each); a file Utah lacks is
        simply not copied."""

        def set_stream_task(self, task=None):
            if self.access_mode != "rsync":
                return super().set_stream_task(task=task)
            sas_module, location = task["sas_module"], task["location"]
            self.stream.append_task(sas_module=sas_module, location=location,
                                    source=os.path.join(self.stream.source, sas_module, location),
                                    destination=os.path.join(self.stream.destination, sas_module, location))

    log.info(f"copying {len(names)} files from Utah's Gaia cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    environ = dict(os.environ)  # Access() sets the sdss tree up again, which changes $LVM_* variables
    error = None
    copied = []
    with tempfile.TemporaryDirectory(prefix="gaia_cache_") as staging:
        staged = pathlib.Path(staging) / UTAH_CACHE
        try:
            os.environ["SAS_BASE_DIR"] = staging  # sdss_access copies to the same path below it as at Utah
            access = NamedFilesAccess()
            access.remote()
            for name in names:
                access.add_file(str(staged / name), input_type="filepath")
            access.set_stream()
            access.commit()
            error = transfer_error(access)
            if error:
                log.warning(f"copying from Utah failed: {error}")
        except Exception as e:
            error = " ".join(str(e).split()) or type(e).__name__
            log.warning(f"copying from Utah stopped: {error}")
        finally:
            os.environ.clear()
            os.environ.update(environ)
        for name in names:
            if (staged / name).is_file() and (staged / name).stat().st_size > 0:
                shutil.move(str(staged / name), str(cache_dir / name))
                copied.append(name)
    not_found = [n for n in names if n not in copied]
    log.info(f"copied {len(copied)} files from Utah, {len(not_found)} not there")
    return copied, not_found, error


def nights_with_data(first, last):
    """Nights between two MJDs (inclusive) that have a raw-data folder.

    Parameters
    ----------
    first, last : int
        the range

    Returns
    -------
    list[int]
        the MJDs with raw data
    """
    raw = pathlib.Path(os.getenv("LVM_DATA_S", ""))
    return sorted(int(p.name) for p in raw.iterdir()
                  if p.is_dir() and p.name.isdigit() and first <= int(p.name) <= last)


def at_utah():
    """Whether this runs at Utah, where the SAS root is the one the "utah" source copies from."""
    sas = os.getenv("SAS_BASE_DIR", "")
    return bool(sas) and str(pathlib.Path(sas).resolve()).startswith("/uufs/chpc.utah.edu/")


def _status(asked, got, error):
    """One word for how a source did: ok, partly, none (it had none of them), failed, or
    nothing to ask."""
    if asked == 0:
        return "nothing to ask"
    if error and got == 0:
        return "failed"
    if got == asked:
        return "ok"
    return "partly" if got else "none"


def still_missing(exposures):
    """What the exposures still lack: (spectra, field lists, exposures without stars for the sky)."""
    lists = 0
    if exposures is not None and "field_list" in exposures:
        lists = int((exposures["field_list"].eq(False) & exposures["note"].fillna("").eq("")).sum())
    return (len(missing_ids(exposures)) if exposures is not None else 0), lists, len(sky_missing(exposures))


def report_fetch(rows, mjds, summary_csv=None):
    """Log one line per source tried, and the result; write them to `summary_csv` if given.

    Parameters
    ----------
    rows : list[dict]
        one per source (``source``, ``asked``, ``got``, ``status``, ``detail``), the last one the
        result (``source`` 'still missing')
    mjds : list[int]
        the nights, recorded in the CSV
    summary_csv : str, optional
        the CSV file, with the date, time, host and nights added to each row
    """
    log.info("fetch summary:")
    for r in rows:
        if r["source"] == "still missing":
            log.info(f"  still missing: {r['detail']}")
        else:
            counts = "" if r["asked"] == "" else f"asked {r['asked']}, got {r['got']}: "
            text = f"  {r['source']}: {counts}{r['status'].upper() if r['status'] == 'failed' else r['status']}"
            log.info(text + (f" - {r['detail']}" if r["detail"] else ""))
    if summary_csv:
        table = pd.DataFrame(rows, columns=["source", "asked", "got", "status", "detail"])
        nights = f"{min(mjds)}-{max(mjds)}" if len(mjds) > 1 else " ".join(str(m) for m in mjds)
        table.insert(0, "nights", nights)
        table.insert(0, "host", platform.node())
        table.insert(0, "time", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        table.to_csv(summary_csv, index=False)
        log.info(f"wrote {summary_csv}")


def check_or_fetch(mjds, fetch=False, fetch_from=("utah", "gaia"), cache_dir=None, table_prefix="gaia_cache"):
    """Check the Gaia cache for the nights given and, with `fetch`, fill the gaps.

    Parameters
    ----------
    mjds : list[int]
        the nights
    fetch : bool, optional
        fetch what is missing, then check again; by default only check
    fetch_from : sequence of str, optional
        where to fetch from, in this order: "utah" (field lists, spectra and stars for the sky from
        Utah's cache) and "gaia" (spectra from Gaia@AIP, else the bulk files at ESA; stars for the
        sky from MAST, ESA, Gaia@AIP, else the bulk files); at Utah "utah" is left out
    cache_dir : str, optional
        the Gaia cache, by default :func:`default_cache_dir`
    table_prefix : str, optional
        prefix of the CSV tables written in the current directory

    Returns
    -------
    tuple(pandas.DataFrame, pandas.DataFrame)
        the exposure and night tables of the last check
    """
    if not fetch:
        return check_gaia_cache(mjds, cache_dir=cache_dir, exposures_csv=f"{table_prefix}_exposures.csv",
                                nights_csv=f"{table_prefix}_nights.csv")

    fetch_from = list(fetch_from)
    unknown = set(fetch_from) - {"utah", "gaia"}
    if unknown:
        raise ValueError(f"unknown source {', '.join(sorted(unknown))}: use utah, gaia")
    rows = []
    if "utah" in fetch_from and at_utah():
        log.info("at Utah: the cache here is Utah's, so nothing is copied from Utah")
        fetch_from.remove("utah")
        rows.append({"source": "utah", "asked": "", "got": "", "status": "skipped", "detail": "at Utah"})
    elif "utah" not in fetch_from:
        rows.append({"source": "utah", "asked": "", "got": "", "status": "skipped", "detail": "not asked"})

    exposures, _ = check_gaia_cache(mjds, cache_dir=cache_dir, exposures_csv=f"{table_prefix}_exposures_before.csv",
                                    nights_csv=f"{table_prefix}_nights_before.csv")
    if "utah" in fetch_from:
        # a field list copied from Utah names stars whose spectra may be missing too: a second pass
        asked, got, error = set(), 0, None
        for _ in range(2):
            names = missing_files(exposures)
            if not names:
                break
            copied, _, error = fetch_from_utah(names, cache_dir=cache_dir)
            asked |= _needs(names)
            got += len(_needs(copied))
            if not copied:
                break
            exposures, _ = check_gaia_cache(mjds, cache_dir=cache_dir)
        status = _status(len(asked), got, error)
        detail = error or ("files Utah does not have" if status in ("partly", "none") else "")
        rows.append({"source": "utah", "asked": len(asked), "got": got, "status": status, "detail": detail})

    ids = missing_ids(exposures)
    if "gaia" in fetch_from:
        fetched, failed = fetch_missing(ids, cache_dir=cache_dir, failed_csv=f"{table_prefix}_fetch_failed.csv") \
            if ids else ([], pd.DataFrame(columns=["source_id", "reason"]))
        service = failed[failed["reason"].str.startswith("service:")]["reason"] if len(failed) else pd.Series(dtype=str)
        error = service.iloc[0][len("service: "):] if len(service) else None
        status = _status(len(ids), len(fetched), error)
        no_xp = int(failed["reason"].eq("no XP spectrum in Gaia").sum()) if len(failed) else 0
        detail = error or (f"{no_xp} have no XP spectrum in Gaia" if no_xp else "")
        rows.append({"source": "gaia", "asked": len(ids), "got": len(fetched), "status": status, "detail": detail})

        no_stars = sky_missing(exposures)
        done, failed = fetch_sky_stars(no_stars, cache_dir=cache_dir, failed_csv=f"{table_prefix}_fetch_sky_failed.csv") \
            if no_stars else ([], pd.DataFrame(columns=["expnum", "reason"]))
        error = failed["reason"].iloc[0].removeprefix("service: ") if len(failed) else None
        rows.append({"source": "gaia, sky stars", "asked": len(no_stars), "got": len(done),
                     "status": _status(len(no_stars), len(done), error), "detail": error or ""})
    else:
        rows.append({"source": "gaia", "asked": "", "got": "", "status": "skipped", "detail": "not asked"})

    result = check_gaia_cache(mjds, cache_dir=cache_dir, exposures_csv=f"{table_prefix}_exposures.csv",
                              nights_csv=f"{table_prefix}_nights.csv")
    spectra, lists, sky = still_missing(result[0])
    rows.append({"source": "still missing", "asked": "", "got": "",
                 "status": "complete" if not (spectra or lists or sky) else "incomplete",
                 "detail": f"{spectra} spectra, {lists} field lists, sky stars of {sky} exposures"})
    report_fetch(rows, mjds, summary_csv=f"{table_prefix}_fetch_summary.csv")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the Gaia cache against what each night's flux calibration needs")
    parser.add_argument("mjds", help="one MJD, or a range FIRST-LAST (nights with raw data only)")
    parser.add_argument("--cache-dir", default=None,
                        help="the Gaia cache (default: $LVM_GAIA_CACHE_DIR, else $SAS_BASE_DIR/" + UTAH_CACHE + ")")
    parser.add_argument("--out", default="gaia_cache", help="prefix of the CSV tables written in the current directory")
    parser.add_argument("--fetch", action="store_true",
                        help="fetch what is missing (see --sources), then check again")
    parser.add_argument("--sources", default="utah,gaia",
                        help="with --fetch, where to fetch from, in this order: utah (field lists and spectra "
                             "from Utah's cache; left out at Utah), gaia (spectra from Gaia@AIP, "
                             "else the Gaia DR3 bulk files at ESA)")
    args = parser.parse_args(argv)

    if "-" in args.mjds:
        first, last = (int(v) for v in args.mjds.split("-"))
        mjds = nights_with_data(first, last)
    else:
        mjds = [int(args.mjds)]

    sources = [v.strip() for v in args.sources.split(",") if v.strip()]
    try:
        check_or_fetch(mjds, fetch=args.fetch, fetch_from=sources, cache_dir=args.cache_dir, table_prefix=args.out)
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
