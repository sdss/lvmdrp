"""Gaia stars in the fibers, kept in the Gaia cache of lvmdrp, and per-fiber photometry.

``exposure_sources`` treats the cache as lvmdrp does: what is there is read, what is missing is asked for and
added, for later runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import requests
from astropy import units as u
from astropy.io import fits
from astropy.io.votable import parse
from astropy.table import Table, vstack

from lvmskyml import paths
from lvmskyml.medians.stack import (
    SkipExposure,
    _expnum,
    _flux_scale,
    atomic_replace,
    expnum_from_path,
    read_manifest,
)

TAP_SERVICES = {
    "ari": "https://gaia.ari.uni-heidelberg.de/tap",
    "esa": "https://gea.esac.esa.int/tap-server/tap",
    "aip": "https://gaia.aip.de/tap",
    "mast": "https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3",
}
# The queries read DR3: MAST serves it, the ARI service holds only DR4.
DEFAULT_SERVICE = os.environ.get("LVMSKY_GAIA_SERVICE", "mast")
# Services without table uploads: Gaia DR3 table name for cone searches.
CONE_SERVICES = {
    "https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3": "dbo.gaia_source",
}
# A group of fibers wider than this (deg) is queried one fiber at a time.
MAX_CONE_RADIUS_DEG = 0.5
# MAST leaves out stars near the edge of a cone, from 0.978 of the radius on, so a wider cone
# is asked for; the stars are matched to the fibers here.
CONE_MARGIN = 1.05
APERTURE_ARCSEC = 35.3 / 2
QUERY = f"""
SELECT f.expnum, f.fiberid, g.source_id, g.ra, g.dec,
       g.phot_g_mean_mag, g.phot_g_mean_flux_over_error
FROM TAP_UPLOAD.fibers AS f
JOIN gaiadr3.gaia_source AS g
  ON 1=CONTAINS(
      POINT('ICRS', g.ra, g.dec),
      CIRCLE('ICRS', f.ra, f.dec, {APERTURE_ARCSEC / 3600.0:.12f}))
""".strip()
_LOCAL = threading.local()


class TimeoutSession(requests.Session):
    def __init__(self, timeout: float, token: str | None = None):
        super().__init__()
        self.timeout = timeout
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        kwargs.setdefault("timeout", self.timeout)
        return super().request(method, url, **kwargs)


def resolve_service(value: str) -> str:
    return TAP_SERVICES.get(value.lower(), value.rstrip("/"))


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_table(table: Table, path: Path, header: fits.Header, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".fits", dir=path.parent, delete=False) as fh:
        temporary = Path(fh.name)
    try:
        fits.HDUList(
            [fits.PrimaryHDU(header=header), fits.BinTableHDU(data=table, name=name)]
        ).writeto(temporary, overwrite=True, checksum=True)
        atomic_replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_table(path: Path, name: str) -> Table:
    with fits.open(path, memmap=True) as hdul:
        return Table(hdul[name if name in hdul else 1].data)


def _fiber_cache_valid(path: Path, expnum: int, fiberids: np.ndarray) -> bool:
    if not path.is_file():
        return False
    required = {
        "expnum",
        "fiberid",
        "n_gaia_sources",
        "gaia_g_flux",
        "gaia_g_n_valid_sources",
        "lvm_flux_g_err",
        "lvm_flux_g_valid_fraction",
        "lvm_flux_plus_sky_g",
        "lvm_flux_plus_sky_g_valid_fraction",
        "ratio_gaia_to_lvm_flux_plus_sky_g",
    }
    try:
        table = _load_table(path, "FIBERS")
        cached_ids = np.asarray(table["fiberid"], dtype=np.int64)
        return (
            required.issubset(table.colnames)
            and len(table) == len(fiberids)
            and np.array_equal(np.sort(cached_ids), np.sort(fiberids.astype(np.int64)))
            and np.all(np.asarray(table["expnum"], dtype=np.int64) == expnum)
        )
    except Exception:  # noqa: BLE001 - corrupt/incompatible cache is a miss
        return False


def _passband(path: Path | None) -> tuple[np.ndarray, np.ndarray, float, float]:
    source = path or Path(str(files(__package__).joinpath("data/GAIA3_G.vot")))
    resource = parse(source).get_first_table()
    params = {parameter.name: parameter.value for parameter in resource.params}
    table = resource.to_table()
    wavelength_column = table["Wavelength"]
    if getattr(wavelength_column, "unit", None) is not None:
        wavelength = wavelength_column.quantity.to_value(u.Angstrom)
    else:
        wavelength = np.asarray(wavelength_column, dtype=float)
    transmission = np.asarray(table["Transmission"], dtype=float)
    finite = np.isfinite(wavelength) & np.isfinite(transmission) & (transmission >= 0)
    wavelength = wavelength[finite]
    transmission = transmission[finite]
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    transmission = transmission[order]
    if wavelength.size < 2 or np.any(np.diff(wavelength) <= 0):
        raise ValueError("passband wavelengths must be finite, unique, and increasing")
    if str(params.get("ZeroPointUnit", "")).lower() != "jy":
        raise ValueError("passband ZeroPointUnit must be Jy")
    if int(float(params.get("DetectorType", -1))) != 1:
        raise ValueError("passband DetectorType must identify a photon counter (1)")
    return (
        wavelength,
        transmission,
        float(params["ZeroPoint"]),
        float(params.get("WavelengthPivot") or params["WavelengthRef"]),
    )


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    weights = np.empty_like(x, dtype=float)
    weights[0] = (x[1] - x[0]) / 2
    weights[-1] = (x[-1] - x[-2]) / 2
    weights[1:-1] = (x[2:] - x[:-2]) / 2
    return weights


def _synthetic(
    spectra: np.ndarray,
    variance: np.ndarray,
    weights: np.ndarray,
    pixel_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = pixel_valid & np.isfinite(spectra) & np.isfinite(variance) & (variance >= 0)
    effective = valid * weights[None, :]
    normalization = effective.sum(axis=1)
    values = np.full(len(spectra), np.nan)
    errors = np.full(len(spectra), np.nan)
    coverage = normalization / weights.sum()
    good = normalization > 0
    coverage[~good] = np.nan
    values[good] = (
        np.sum(np.where(valid, spectra, 0) * effective, axis=1)[good] / normalization[good]
    )
    normalized = np.divide(
        effective,
        normalization[:, None],
        out=np.zeros_like(effective),
        where=normalization[:, None] > 0,
    )
    errors[good] = np.sqrt(np.sum(np.where(valid, variance, 0) * normalized**2, axis=1)[good])
    return values, errors, coverage


def derive_fiber_table(
    sframe: Path,
    sources: Table,
    passband: Path | None = None,
    *, observed_total: bool = False,
) -> tuple[Table, fits.Header]:
    with fits.open(sframe, memmap=True) as hdul:
        primary = hdul[0].header
        expnum = _expnum(sframe, primary)
        wave = np.asarray(hdul["WAVE"].data, dtype=float)
        scale = _flux_scale(primary, hdul["FLUX"])
        flux = np.asarray(hdul["FLUX"].data, dtype=float) * scale
        sky = np.zeros_like(flux) if observed_total else np.asarray(hdul["SKY"].data, dtype=float) * scale
        ivar = np.asarray(hdul["IVAR"].data, dtype=float) / scale**2
        sky_ivar = np.full_like(ivar, np.inf) if observed_total else np.asarray(hdul["SKY_IVAR"].data, dtype=float) / scale**2
        mask = np.asarray(hdul["MASK"].data) if "MASK" in hdul else np.zeros_like(flux)
        slitmap = Table.read(hdul, hdu="SLITMAP")
    if len({array.shape for array in (flux, sky, ivar, sky_ivar, mask)}) != 1:
        raise ValueError("FLUX/SKY/IVAR/SKY_IVAR/MASK shapes differ")
    if flux.ndim != 2 or flux.shape[1] != wave.size or len(slitmap) != len(flux):
        raise ValueError("SLITMAP row count differs from spectral arrays")

    filter_wave, transmission, zero_point_jy, pivot = _passband(passband)
    response = np.interp(wave, filter_wave, transmission, left=0.0, right=0.0)
    weights = response * wave * _trapezoid_weights(wave)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Gaia G passband does not overlap the SFrame wavelength grid")
    filter_widths = _trapezoid_weights(filter_wave)
    in_lvm = (filter_wave >= np.nanmin(wave)) & (filter_wave <= np.nanmax(wave))
    photon_native = filter_widths * filter_wave * transmission
    energy_native = filter_widths * transmission
    photon_coverage = photon_native[in_lvm].sum() / photon_native.sum()
    energy_coverage = energy_native[in_lvm].sum() / energy_native.sum()
    variance = np.divide(1.0, ivar, out=np.full_like(ivar, np.nan), where=ivar > 0)
    sky_variance = np.divide(1.0, sky_ivar, out=np.full_like(sky_ivar, np.nan), where=sky_ivar > 0)
    lvm_flux, lvm_error, lvm_coverage = _synthetic(flux, variance, weights, mask == 0)
    total_flux, total_error, total_coverage = _synthetic(
        flux + sky, variance + sky_variance, weights, mask == 0
    )

    fiberids = np.asarray(slitmap["fiberid"], dtype=np.int64)
    position = {int(fiberid): index for index, fiberid in enumerate(fiberids)}
    n_sources = np.zeros(len(slitmap), dtype=np.int32)
    n_valid = np.zeros(len(slitmap), dtype=np.int32)
    gaia_flux = np.zeros(len(slitmap), dtype=float)
    if len(sources):
        source_fibers = np.asarray(sources["fiberid"], dtype=np.int64)
        magnitudes = np.asarray(sources["phot_g_mean_mag"], dtype=float)
        snr = np.asarray(sources["phot_g_mean_flux_over_error"], dtype=float)
        density_zero = zero_point_jy * 1e-23 * 2.99792458e18 / pivot**2
        source_flux = density_zero * 10 ** (-0.4 * magnitudes)
        for fiberid, magnitude, source_snr, value in zip(
            source_fibers, magnitudes, snr, source_flux
        ):
            index = position.get(int(fiberid))
            if index is None:
                continue
            n_sources[index] += 1
            if (
                np.isfinite(magnitude)
                and np.isfinite(source_snr)
                and source_snr > 0
                and np.isfinite(value)
            ):
                n_valid[index] += 1
                gaia_flux[index] += value
    gaia_mag = np.full(len(slitmap), np.nan)
    valid_gaia = gaia_flux > 0
    density_zero = zero_point_jy * 1e-23 * 2.99792458e18 / pivot**2
    gaia_mag[valid_gaia] = -2.5 * np.log10(gaia_flux[valid_gaia] / density_zero)

    def column(name: str, default: Any) -> np.ndarray:
        return (
            np.asarray(slitmap[name])
            if name in slitmap.colnames
            else np.full(len(slitmap), default)
        )

    output = Table(
        {
            "expnum": np.full(len(slitmap), expnum, dtype=np.int64),
            "fiberid": fiberids,
            "fiber_ra": column("ra", np.nan),
            "fiber_dec": column("dec", np.nan),
            "fibstatus": column("fibstatus", -1),
            "telescope": column("telescope", ""),
            "targettype": column("targettype", ""),
            "n_gaia_sources": n_sources,
            "gaia_g_flux": gaia_flux,
            "gaia_g_mag": gaia_mag,
            "gaia_g_n_valid_sources": n_valid,
            "svo_g_zero_point_jy": np.full(len(slitmap), zero_point_jy),
            "svo_g_pivot_angstrom": np.full(len(slitmap), pivot),
            "svo_g_photon_coverage": np.full(len(slitmap), photon_coverage),
            "svo_g_energy_coverage": np.full(len(slitmap), energy_coverage),
            "lvm_flux_g": lvm_flux,
            "lvm_flux_g_err": lvm_error,
            "lvm_flux_g_valid_fraction": lvm_coverage,
            "ratio_gaia_to_lvm_flux_g": np.divide(
                gaia_flux, lvm_flux, out=np.full(len(slitmap), np.nan), where=lvm_flux > 0
            ),
            "lvm_flux_plus_sky_g": total_flux,
            "lvm_flux_plus_sky_g_err": total_error,
            "lvm_flux_plus_sky_g_valid_fraction": total_coverage,
            "ratio_gaia_to_lvm_flux_plus_sky_g": np.divide(
                gaia_flux, total_flux, out=np.full(len(slitmap), np.nan), where=total_flux > 0
            ),
        }
    )
    header = fits.Header()
    header["CACHEVER"] = 1
    header["EXPNUM"] = expnum
    header["CREATED"] = _now()
    header["APRAD"] = APERTURE_ARCSEC
    header["PASSBAND"] = "GAIA/GAIA3.G"
    header["SFRAME"] = str(sframe)
    return output, header


def _service(url: str, timeout: float, token: str | None) -> Any:
    key = (url, timeout, token)
    if getattr(_LOCAL, "key", None) != key:
        try:
            import pyvo
        except ImportError as exc:
            raise RuntimeError(
                "pyvo is required for fetch-gaia; install the project dependencies"
            ) from exc
        _LOCAL.key = key
        _LOCAL.service = pyvo.dal.TAPService(url, session=TimeoutSession(timeout, token))
    return _LOCAL.service


def _cone_query(
    service: Any, table: str, fibers: Table, telescope: np.ndarray, maxrec: int
) -> Table:
    """Gaia sources within the fiber aperture, for services that take no uploads.

    One cone search covers each telescope's fibers (or each fiber, when they are
    spread wider than MAX_CONE_RADIUS_DEG or the cone reaches the service's row
    limit); the sources are then matched to the fibers here, giving the same rows
    and columns as QUERY.
    """
    import warnings

    from astropy.coordinates import SkyCoord
    from pyvo.dal.exceptions import DALOverflowWarning

    columns = ["source_id", "ra", "dec", "phot_g_mean_mag", "phot_g_mean_flux_over_error"]
    ra = np.asarray(fibers["ra"], dtype=float)
    dec = np.asarray(fibers["dec"], dtype=float)
    good = np.isfinite(ra) & np.isfinite(dec)
    aperture = APERTURE_ARCSEC / 3600.0
    limit = min(maxrec, getattr(service, "hardlimit", None) or maxrec)

    def cone(ra0: float, dec0: float, radius: float) -> Table:
        query = (
            f"SELECT {', '.join(columns)} FROM {table} WHERE 1=CONTAINS("
            f"POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.10f}, {dec0:.10f}, {radius * CONE_MARGIN:.10f}))"
        )
        # MAST flags every result as truncated; the row count is checked instead
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DALOverflowWarning)
            return service.run_sync(query, maxrec=limit).to_table()

    found = []
    for name in np.unique(telescope[good]):
        group = good & (telescope == name)
        ra_group = ra[group]
        if np.ptp(ra_group) > 180:  # the field crosses RA 0
            ra_group = np.where(ra_group > 180, ra_group - 360, ra_group)
        ra0, dec0 = np.median(ra_group), np.median(dec[group])
        sep = np.hypot((ra_group - ra0) * np.cos(np.radians(dec0)), dec[group] - dec0)
        stars = None
        if sep.max() <= MAX_CONE_RADIUS_DEG:
            stars = cone(ra0 % 360, dec0, sep.max() + aperture + 1e-3)
        if stars is not None and len(stars) < limit:
            found.append(stars)
        else:
            for r, d in zip(ra[group], dec[group]):
                stars = cone(r, d, aperture + 1e-3)
                if len(stars) >= limit:
                    raise RuntimeError(f"Gaia cone at ({r}, {d}) reached the {limit}-row limit")
                found.append(stars)
    found = [t for t in found if len(t)]
    if not found:
        dtypes = [np.int64, np.int64, np.int64] + [float] * 4
        return Table(names=["expnum", "fiberid", *columns], dtype=dtypes)
    stars = vstack(found)
    stars = stars[np.unique(np.asarray(stars["source_id"]), return_index=True)[1]]
    star_coords = SkyCoord(
        np.asarray(stars["ra"], float) * u.deg, np.asarray(stars["dec"], float) * u.deg
    )
    fiber_coords = SkyCoord(ra[good] * u.deg, dec[good] * u.deg)
    i_star, i_fiber, _, _ = fiber_coords.search_around_sky(star_coords, APERTURE_ARCSEC * u.arcsec)
    result = Table(
        {
            "expnum": np.asarray(fibers["expnum"])[good][i_fiber],
            "fiberid": np.asarray(fibers["fiberid"])[good][i_fiber],
        }
    )
    for column in columns:
        result[column] = np.asarray(stars[column])[i_star]
    return result


def source_file(expnum: int) -> Path:
    return paths.gaia_cache_dir() / f"lvmGAIA-sources-{expnum:08d}.fits"


def _positions_key(slitmap: Table) -> str:
    """Hash of the fiber positions (to 1e-7 deg): the stars of an exposure are valid for these only."""
    key = hashlib.sha256(np.asarray(slitmap["fiberid"], dtype="<i8").tobytes())
    for name in ("ra", "dec"):
        key.update(np.rint(np.nan_to_num(np.asarray(slitmap[name], float), nan=999) * 1e7).astype("<i8").tobytes())
    return key.hexdigest()[:16]


def cached_sources(frame: Path) -> Table | None:
    """Stars of a CFrame or SFrame from the Gaia cache; None when they are missing or for other positions."""
    with fits.open(frame, memmap=True) as hdul:
        expnum = _expnum(frame, hdul[0].header)
        key = _positions_key(Table.read(hdul, hdu="SLITMAP"))
    try:
        header = fits.getheader(source_file(expnum))
        if (header.get("EXPNUM"), header.get("POSKEY"), header.get("APRAD")) == (expnum, key, APERTURE_ARCSEC):
            return _load_table(source_file(expnum), "SOURCES")
    except (OSError, KeyError):  # missing or damaged: ask Gaia again
        pass
    return None


def exposure_sources(
    frame: Path,
    service_url: str,
    timeout: float = 120,
    token: str | None = None,
    maxrec: int = 1_000_000,
) -> tuple[Table, bool]:
    """Gaia stars in the fibers of a frame, and whether they came from the cache."""
    table = cached_sources(frame)
    if table is not None:
        return table, True
    return _download(frame, service_url, timeout, token, maxrec), False


def _download(
    sframe: Path,
    service_url: str,
    timeout: float,
    token: str | None,
    maxrec: int,
) -> Table:
    with fits.open(sframe, memmap=True) as hdul:
        header = hdul[0].header
        expnum = _expnum(sframe, header)
        slitmap = Table.read(hdul, hdu="SLITMAP")
    upload = Table(
        {
            "expnum": np.full(len(slitmap), expnum, dtype=np.int64),
            "fiberid": np.asarray(slitmap["fiberid"], dtype=np.int64),
            "ra": np.asarray(slitmap["ra"], dtype=float),
            "dec": np.asarray(slitmap["dec"], dtype=float),
        }
    )
    if service_url in CONE_SERVICES:
        telescope = np.char.strip(np.asarray(slitmap["telescope"]).astype(str))
        result = _cone_query(
            _service(service_url, timeout, token),
            CONE_SERVICES[service_url],
            upload,
            telescope,
            maxrec,
        )
        query_id = f"cones {CONE_SERVICES[service_url]} {APERTURE_ARCSEC} {CONE_MARGIN}"
    else:
        result = (
            _service(service_url, timeout, token)
            .run_async(QUERY, uploads={"fibers": upload}, maxrec=maxrec)
            .to_table()
        )
        query_id = QUERY
    query_hash = hashlib.sha256(query_id.encode()).hexdigest()[:16]
    cache_header = fits.Header()
    cache_header["CACHEVER"] = 1
    cache_header["EXPNUM"] = expnum
    cache_header["CREATED"] = _now()
    cache_header["TAPURL"] = service_url
    cache_header["QUERYID"] = query_hash
    cache_header["APRAD"] = APERTURE_ARCSEC
    cache_header["POSKEY"] = (_positions_key(slitmap), "hash of the fiber positions")
    _atomic_table(result, source_file(expnum), cache_header, "SOURCES")
    return result


def _load_failures(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    failures: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            failures[int(row["expnum"])] = row
    return failures


def _write_failures(path: Path, failures: dict[int, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(failures[key], sort_keys=True) + "\n" for key in sorted(failures))
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
        fh.write(text)
        temporary = Path(fh.name)
    atomic_replace(temporary, path)


def failed_sframes(
    sframe_list: Path,
    cache_root: Path,
    every_nth: int = 1,
    limit: int | None = None,
) -> list[tuple[int, Path]]:
    """Return only SFrames recorded in the persistent failure ledger."""
    failures = _load_failures(cache_root / "gaia-failures.jsonl")
    return [
        item
        for item in read_manifest(sframe_list, every_nth, limit)
        if expnum_from_path(item[1]) in failures
    ]


def fetch_gaia(
    manifest: Path,
    cache_root: Path,
    *,
    service: str = DEFAULT_SERVICE,
    workers: int = 5,
    retries: int = 3,
    timeout: float = 120,
    maxrec: int = 1_000_000,
    token: str | None = None,
    passband: Path | None = None,
    every_nth: int = 1,
    limit: int | None = None,
    retry_failed: bool = False,
    progress: Callable[[dict[str, int]], None] | None = None,
) -> dict[str, int]:
    if workers < 1 or retries < 0 or timeout <= 0 or maxrec < 1:
        raise ValueError("workers/timeout/maxrec must be positive and retries non-negative")
    indexed = (
        failed_sframes(manifest, cache_root, every_nth, limit)
        if retry_failed
        else read_manifest(manifest, every_nth, limit)
    )
    fibers_dir = cache_root / "fibers"
    fibers_dir.mkdir(parents=True, exist_ok=True)
    failures_path = cache_root / "gaia-failures.jsonl"
    skipped_path = cache_root / "gaia-skipped.jsonl"
    failures = _load_failures(failures_path)
    skipped = _load_failures(skipped_path)
    known_skips = skipped.copy()
    service_url = resolve_service(service)
    counts = {
        "total": len(indexed),
        "completed": 0,
        "cached": 0,
        "downloaded": 0,
        "skipped": 0,
        "failed": 0,
    }
    if not indexed:
        return counts

    def one(item: tuple[int, Path]) -> tuple[int, str, str]:
        _, sframe = item
        with fits.open(sframe, memmap=True) as hdul:
            expnum = _expnum(sframe, hdul[0].header)
            fiberids = np.asarray(Table.read(hdul, hdu="SLITMAP")["fiberid"], dtype=np.int64)
        fiber_path = fibers_dir / f"lvmGAIA-fibers-{expnum:08d}.fits"
        if _fiber_cache_valid(fiber_path, expnum, fiberids):
            return expnum, "cached", ""
        if expnum in known_skips:
            return expnum, "skipped", str(known_skips[expnum].get("error", ""))
        last_error = ""
        for attempt in range(retries + 1):
            try:
                source_table, _ = exposure_sources(sframe, service_url, timeout, token, maxrec)
                break
            except Exception as exc:  # noqa: BLE001 - retry only TAP/source-cache failures
                last_error = f"{type(exc).__name__}: {exc}"
                logging.getLogger("lvmskyml.medians").warning(
                    "Gaia expnum=%s attempt=%s/%s error=%s",
                    expnum,
                    attempt + 1,
                    retries + 1,
                    last_error,
                )
                if attempt < retries:
                    time.sleep(min(30.0, 2**attempt + random.random()))
        else:
            return expnum, "failed", last_error
        try:
            table, header = derive_fiber_table(sframe, source_table, passband)
            header["TAPURL"] = service_url
            _atomic_table(table, fiber_path, header, "FIBERS")
            return expnum, "downloaded", ""
        except SkipExposure as exc:
            error = f"{type(exc).__name__}: {exc}"
            logging.getLogger("lvmskyml.medians").warning(
                "Gaia expnum=%s skipped error=%s", expnum, error
            )
            return expnum, "skipped", error

    iterator = iter(indexed)
    with ThreadPoolExecutor(max_workers=min(workers, len(indexed))) as pool:
        pending = set()

        def submit() -> bool:
            try:
                item = next(iterator)
            except StopIteration:
                return False
            pending.add(pool.submit(one, item))
            return True

        for _ in range(min(len(indexed), workers * 2)):
            submit()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                expnum, status, error = future.result()
                counts[status] += 1
                counts["completed"] += 1
                ledger_changed = False
                if status == "failed":
                    previous = failures.get(expnum, {})
                    failures[expnum] = {
                        "expnum": expnum,
                        "attempts": int(previous.get("attempts", 0)) + retries + 1,
                        "error": error,
                        "updated": _now(),
                    }
                    ledger_changed = True
                elif status == "skipped":
                    skipped[expnum] = {
                        "expnum": expnum,
                        "error": error,
                        "updated": _now(),
                    }
                    ledger_changed = True
                else:
                    ledger_changed = skipped.pop(expnum, None) is not None
                if status != "failed" and failures.pop(expnum, None) is not None:
                    ledger_changed = True
                if ledger_changed or not failures_path.exists():
                    _write_failures(failures_path, failures)
                    _write_failures(skipped_path, skipped)
                if progress:
                    progress(counts.copy())
                submit()
    return counts


def combine_gaia_tables(
    manifest: Path,
    cache_root: Path,
    output: Path,
    *,
    table_kind: str = "fibers",
    every_nth: int = 1,
    limit: int | None = None,
    overwrite: bool = False,
    progress: Callable[[dict[str, int]], None] | None = None,
) -> dict[str, Any]:
    output = output.expanduser().resolve()
    if table_kind not in {"fibers", "sources"}:
        raise ValueError("--table must be fibers or sources")
    if output.suffix.lower() not in {".fit", ".fits", ".parquet"}:
        raise ValueError("--output must end in .fit, .fits, or .parquet")
    if output.exists() and not overwrite:
        raise FileExistsError(f"output exists; pass --overwrite: {output}")

    indexed = read_manifest(manifest, every_nth, limit)
    expnums = [expnum_from_path(path) for _, path in indexed]
    if any(expnum < 0 for expnum in expnums):
        raise ValueError("every SFrame-list path must contain an exposure number")

    extension = table_kind.upper()
    prefix = f"lvmGAIA-{table_kind}-"
    counts = {
        "total": len(expnums),
        "completed": 0,
        "combined": 0,
        "skipped": 0,
        "failed": 0,
        "rows": 0,
    }
    skipped = set(_load_failures(cache_root / "gaia-skipped.jsonl"))
    tables: list[Table] = []
    logger = logging.getLogger("lvmskyml.medians")
    for expnum in expnums:
        path = (
            source_file(expnum) if table_kind == "sources" else cache_root / "fibers" / f"{prefix}{expnum:08d}.fits"
        )
        if table_kind == "fibers" and expnum in skipped and not path.is_file():
            counts["skipped"] += 1
            counts["completed"] += 1
            if progress:
                progress(counts.copy())
            continue
        try:
            table = _load_table(path, extension)
            if len(table) and (
                "expnum" not in table.colnames
                or not np.all(np.asarray(table["expnum"], dtype=np.int64) == expnum)
            ):
                raise ValueError(f"expnum column does not match {expnum}")
        except Exception as exc:  # noqa: BLE001 - report corrupt/missing cache and continue
            counts["failed"] += 1
            logger.error("cannot combine Gaia cache %s: %s: %s", path, type(exc).__name__, exc)
        else:
            tables.append(table)
            counts["combined"] += 1
            counts["rows"] += len(table)
        counts["completed"] += 1
        if progress:
            progress(counts.copy())

    if not tables:
        raise RuntimeError(f"no readable Gaia {table_kind} cache files")
    combined = vstack(tables, metadata_conflicts="silent")
    complete = counts["failed"] == 0
    created = _now()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() in {".fit", ".fits"}:
        header = fits.Header()
        header["CREATED"] = created
        header["TABKIND"] = table_kind
        header["NEXP"] = counts["combined"]
        header["NMISSING"] = counts["failed"]
        header["NSKIP"] = counts["skipped"]
        header["NROWS"] = len(combined)
        header["COMPLETE"] = complete
        header["INLIST"] = str(manifest.resolve())
        _atomic_table(combined, output, header, extension)
    else:
        try:
            import pyarrow  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Parquet output requires: python -m pip install '.[parquet]'"
            ) from exc
        combined.meta.update(
            {
                "created": created,
                "table_kind": table_kind,
                "sframe_list": str(manifest.resolve()),
                "exposures": counts["combined"],
                "missing": counts["failed"],
                "skipped": counts["skipped"],
                "complete": complete,
            }
        )
        with tempfile.NamedTemporaryFile(
            suffix=".parquet", dir=output.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            combined.write(temporary, format="parquet", overwrite=True)
            atomic_replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)

    return {
        **counts,
        "complete": complete,
        "table": table_kind,
        "output": str(output),
    }


def cache_status(manifest: Path, cache_root: Path) -> dict[str, int]:
    indexed = read_manifest(manifest)
    expected = {expnum_from_path(path) for _, path in indexed}
    cached = {
        expnum_from_name(path) for path in (cache_root / "fibers").glob("lvmGAIA-fibers-*.fits")
    }
    failures = _load_failures(cache_root / "gaia-failures.jsonl")
    skipped = _load_failures(cache_root / "gaia-skipped.jsonl")
    return {
        "sframes": len(expected),
        "ready": len(expected & cached),
        "skipped": len(expected & set(skipped)),
        "awaiting_download": len(expected - cached - set(skipped)),
        "failures": len(expected & set(failures)),
    }


def expnum_from_name(path: Path) -> int:
    digits = path.stem.rsplit("-", 1)[-1]
    return int(digits) if digits.isdigit() else -1
