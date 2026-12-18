"""Check the Gaia cache against what the flux calibration of each night needs.

The flux calibration reads Gaia XP spectra from the Gaia cache
(:func:`lvmdrp.core.constants.get_gaia_cache_dir`) and, when one is missing, asks the Gaia
services for it during the run. Without ``--fetch`` this module only reads: it lists what each
exposure needs, looks for it in the cache and reports what is missing, one row per exposure
and one per night.

What an exposure needs is taken from the same rules the run uses:

* standard stars (MOD and STD methods): the ``STD{n}ID`` of every standard star marked
  acquired (``STD{n}ACQ``) in the raw header, less the stars that the LVM standard-star
  table marks as having no XP spectrum, which the run leaves out;
* field stars (SCI method): the field-star list ``<expnum>_ids.ecsv`` and the XP spectrum
  of every star on it. A list with no stars is a valid answer (a field with no Gaia star
  bright enough), not a missing one.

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
  twice. The local cache must be at the same path below ``$SAS_BASE_DIR`` as Utah's.
* ``gaia``: the stars whose XP spectra are still missing, over all the nights checked, are
  asked for from Gaia@AIP in batches (with retries); what could not be fetched is listed in
  ``gaia_cache_fetch_failed.csv``.

It then checks again. Field-star lists are not created from Gaia: a list fixes which stars
the exposure is calibrated with, and is made by ``drp cache-sci-xp`` or by the run. At Utah,
use ``--sources gaia``.
"""

import argparse
import contextlib
import logging
import os
import pathlib
import time

import pandas as pd
from astropy.table import Table

from lvmdrp import log
from lvmdrp.core import fluxcal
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
        the ``<expnum>_ids.ecsv`` file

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


def check_exposure(expnum, header, files, cache_dir, no_xp):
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

    Returns
    -------
    dict
        one row of the exposure table
    """
    stds = acquired_standards(header)
    std_no_xp = [sid for sid in stds if sid in no_xp]
    std_needed = [sid for sid in stds if sid not in no_xp]
    std_missing = [sid for sid in std_needed if not spectrum_cached(sid, files)]

    list_name = f"{expnum}_ids.ecsv"
    field_list = list_name in files
    field_ids, field_missing, note = [], [], ""
    if field_list:
        try:
            field_ids = field_list_ids(cache_dir / list_name)
        except Exception as e:
            field_list = False
            note = f"field list unreadable: {e}"
        field_missing = [sid for sid in field_ids if not spectrum_cached(sid, files)]

    complete = not std_missing and field_list and not field_missing
    return {
        "expnum": expnum,
        "n_std": len(std_needed),
        "n_std_no_xp": len(std_no_xp),
        "n_std_missing": len(std_missing),
        "field_list": field_list,
        "n_field": len(field_ids),
        "n_field_missing": len(field_missing),
        "complete": complete,
        "std_missing": " ".join(map(str, std_missing)),
        "field_missing": " ".join(map(str, field_missing)),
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
    rows = [{"mjd": mjd, **check_exposure(expnum, header, files, cache_dir, no_xp)}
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
                         "n_field_lists_missing": 0, "n_field_missing": 0, "n_unreadable": 0,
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
    """Fetch missing XP spectra from Gaia@AIP and write them to the cache.

    The stars are asked for in batches; a batch that fails is retried after a wait. A star
    that Gaia returns no spectrum for is recorded as such, not retried.

    Parameters
    ----------
    ids : list[int]
        Gaia IDs to fetch, from :func:`missing_ids`
    cache_dir : str or pathlib.Path, optional
        the Gaia cache; by default :func:`default_cache_dir`
    batch_size : int, optional
        stars per query, by default 200
    retries : int, optional
        attempts per batch, by default 3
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

    fetched, failed = [], []
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        coeffs, error = None, None
        for attempt in range(1, retries + 1):
            try:
                coeffs = gaia.fetch_xp_coeffs(batch)
                break
            except Exception as e:
                error = e
                log.warning(f"batch {start // batch_size + 1}, attempt {attempt} of {retries} failed: {e}")
                if attempt < retries:
                    time.sleep(wait)
        if coeffs is None:
            reason = "service: " + " ".join(str(error).split())
            failed.extend({"source_id": sid, "reason": reason} for sid in batch)
            continue

        returned = {int(sid) for sid in coeffs["source_id"]}
        failed.extend({"source_id": sid, "reason": "no XP spectrum in Gaia"} for sid in batch if sid not in returned)
        if returned:
            try:
                gaia.cache_xp_spectra(coeffs)
            except Exception as e:
                failed.extend({"source_id": sid, "reason": f"writing the spectrum: {e}"} for sid in sorted(returned))
                continue
            fetched.extend(sorted(returned))
        log.info(f"batch {start // batch_size + 1}: {len(returned)} of {len(batch)} spectra cached")

    failed = pd.DataFrame(failed, columns=["source_id", "reason"])
    log.info(f"fetched {len(fetched)} spectra, {len(failed)} not fetched")
    if len(failed):
        for reason, n in failed["reason"].value_counts().items():
            log.info(f"  not fetched, {reason}: {n}")
    if failed_csv:
        failed.to_csv(failed_csv, index=False)
        log.info(f"wrote {failed_csv}")
    return fetched, failed


UTAH_CACHE = "sdsswork/lvm/sandbox/calib/gaia_cache"


def missing_files(exposures):
    """Cache files missing for the exposures: field lists and XP spectra (two files a star).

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
        names += [f"{int(e)}_ids.ecsv" for e in no_list["expnum"]]
    for sid in missing_ids(exposures):
        names += [f"gaia_spec_{sid}.csv", f"gaia_spec_{sid}_sampling.csv"]
    return names


def utah_cache_path(cache_dir):
    """Whether `cache_dir` sits where Utah's cache is below the SAS root, as files are copied to
    the same path below $SAS_BASE_DIR as at Utah."""
    expected = pathlib.Path(os.getenv("SAS_BASE_DIR", "")) / UTAH_CACHE
    return pathlib.Path(cache_dir).resolve() == expected.resolve()


def fetch_from_utah(names, cache_dir=None):
    """Copy cache files from Utah's Gaia cache over the SAS (as ``drp get-calibs`` does).

    Only the files named are asked for; a file that Utah does not have is reported, not an
    error. The local cache must be at the same path below $SAS_BASE_DIR as Utah's
    (``sdsswork/lvm/sandbox/calib/gaia_cache``, the default).

    Parameters
    ----------
    names : list[str]
        file names, from :func:`missing_files`
    cache_dir : str or pathlib.Path, optional
        the Gaia cache; by default :func:`default_cache_dir`

    Returns
    -------
    tuple[list[str], list[str]]
        the files now in the cache, and those Utah did not provide
    """
    cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir()
    names = [n for n in dict.fromkeys(names) if not (cache_dir / n).exists()]
    if not names:
        return [], []
    if not utah_cache_path(cache_dir):
        log.warning(f"{cache_dir} is not $SAS_BASE_DIR/{UTAH_CACHE}: not copying from Utah")
        return [], names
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
    try:
        access = NamedFilesAccess()
        access.remote()
        for name in names:
            access.add_file(str(cache_dir / name), input_type="filepath")
        access.set_stream()
        access.commit()
    except Exception as e:
        log.warning(f"copying from Utah stopped: {e}")
    finally:
        os.environ.clear()
        os.environ.update(environ)
    copied = [n for n in names if (cache_dir / n).is_file() and (cache_dir / n).stat().st_size > 0]
    for n in names:
        if n not in copied and (cache_dir / n).exists():
            (cache_dir / n).unlink()
    not_found = [n for n in names if n not in copied]
    log.info(f"copied {len(copied)} files from Utah, {len(not_found)} not there")
    return copied, not_found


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
                             "from Utah's cache), gaia (spectra from Gaia@AIP); at Utah use --sources gaia")
    args = parser.parse_args(argv)

    if "-" in args.mjds:
        first, last = (int(v) for v in args.mjds.split("-"))
        mjds = nights_with_data(first, last)
    else:
        mjds = [int(args.mjds)]

    if not args.fetch:
        check_gaia_cache(mjds, cache_dir=args.cache_dir,
                         exposures_csv=f"{args.out}_exposures.csv", nights_csv=f"{args.out}_nights.csv")
        return

    sources = [v.strip() for v in args.sources.split(",") if v.strip()]
    unknown = set(sources) - {"utah", "gaia"}
    if unknown:
        parser.error(f"unknown --sources {', '.join(sorted(unknown))}: use utah, gaia")
    exposures, _ = check_gaia_cache(mjds, cache_dir=args.cache_dir, exposures_csv=f"{args.out}_exposures_before.csv",
                                    nights_csv=f"{args.out}_nights_before.csv")
    if "utah" in sources:
        # a field list copied from Utah names stars whose spectra may be missing too: a second pass
        for _ in range(2):
            names = missing_files(exposures)
            if not names:
                break
            copied, _ = fetch_from_utah(names, cache_dir=args.cache_dir)
            if not copied:
                break
            exposures, _ = check_gaia_cache(mjds, cache_dir=args.cache_dir)
    ids = missing_ids(exposures)
    if ids and "gaia" in sources:
        fetch_missing(ids, cache_dir=args.cache_dir, failed_csv=f"{args.out}_fetch_failed.csv")
    check_gaia_cache(mjds, cache_dir=args.cache_dir,
                     exposures_csv=f"{args.out}_exposures.csv", nights_csv=f"{args.out}_nights.csv")


if __name__ == "__main__":
    main()
