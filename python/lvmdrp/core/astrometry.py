# encoding: utf-8
#
# @Author: Guillermo Blanc, Niv Drory, Alfredo Mejía-Narváez
# @Date: Dec 1, 2025
# @Filename: astrometry.py
# @License: BSD 3-Clause
# @Copyright: SDSS-V LVM


import os
from astropy.io import fits
from astropy import wcs
from astropy import units as u
from astropy.coordinates import EarthLocation, AltAz, SkyCoord
from astropy.time import Time
from warnings import warn
import numpy as np

from lvmdrp.core.constants import FIDUCIAL_PLATESCALE, LVM_LAT, LVM_LON, LVM_ELEVATION


GUIDER_IMG_KEYWORDS = [
            'FRAME0  ', 'FRAMEN  ', 'NFRAMES ', 'STACK0  ', 'STACKN  ', 'NSTACKED',
            'COESTIM ', 'SIGCLIP ', 'SIGMA   ', 'OBSTIME0', 'OBSTIMEN',
            'FWHM0   ', 'FWHMN   ', 'FWHMMED ', 'COFWHM  ', 'COFWHMST',
            'PACOEFFA', 'PACOEFFB', 'PAMIN   ', 'PAMAX   ', 'PADRIFT ',
            'ZEROPT  ', 'SOLVED  ', 'WARNPADR', 'WARNTRAN', 'WARNMATC', 'WARNFWHM'
        ]


def copy_guider_keyword(gdrhdr, keyword, img):
    """Copy a keyword from a guider coadd header to an Image object Header

    NOTE: this function modifies the input Image object in place.

    Parameters
    ----------
    gdrhdr : fits.Header
        Guider image header
    keyword : str
        Header keyword to copy
    img : lvmdrp.core.image.Image
        Image object to copy header keywords to
    """
    inhdr = keyword in gdrhdr
    comment = gdrhdr.comments[keyword] if inhdr else ''
    img.setHdrValue(f'HIERARCH GDRCOADD {keyword}', gdrhdr.get(keyword), comment)


def load_guider_header(in_guider_path):
    """Loads in memory coadded guider image

    Parameters
    ----------
    in_guider_path : str
        File path to coadded guider image

    Returns
    -------
    fits.Header
        Header object from second coadded guider image HDU
    """
    if not os.path.isfile(in_guider_path):
        warn(f"coadded guider image not found {in_guider_path}")
        return
    mfheader = fits.getheader(in_guider_path, ext=1)
    if not mfheader.get("SOLVED", False):
        warn("astrometric solution not found")
        return
    return mfheader


def _valid_position(ra, dec):
    """True if a header RA/Dec pair holds a position (not missing, -999 or 0, 0)"""
    try:
        ra, dec = float(ra), float(dec)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(ra) and np.isfinite(dec) and -999.0 not in (ra, dec) and (ra, dec) != (0.0, 0.0))


def telescope_center(telescope, guider_header, header):
    """Returns the sky position of a telescope's IFU centre (xpmm = ypmm = 0)

    The position comes from the WCS of the telescope's guider coadd when it has an
    astrometric solution. Otherwise, for the sky telescopes (SkyE, SkyW), it comes from the
    position the telescope reported (``TE<TEL>RA``, ``TE<TEL>DE``) if that is present, and
    then from the commanded position in the frame header (``PO<TEL>RA``, ``PO<TEL>DE``);
    for the Sci telescope, from the commanded position. The reported position has no
    position angle, so the PA then comes from ``PO<TEL>PA``. For the Sci telescope the IFU
    centre is fibre 975. The run (:func:`set_telescope_astrometry`) and ``drp cache-sci-xp``
    both use this function, so that the field stars are selected around the same position.

    Parameters
    ----------
    telescope : str
        Telescope identifier: 'Sci', 'SkyE' or 'SkyW'
    guider_header : fits.Header or None
        Coadded guider image header, as returned by :func:`load_guider_header`
        (None if there is no coadd or it has no astrometric solution)
    header : fits.Header
        Header of the raw or reduced frame, for the commanded position

    Returns
    -------
    tuple
        (ra, dec, pa, source) in degrees; source is 'GDR coadd', 'TES position' or
        'CMD position'. A missing commanded position is returned as 0.0.
    """
    if guider_header is None:
        label = telescope.upper()
        if telescope in ("SkyE", "SkyW"):
            ra_tel, dec_tel = header.get(f'TE{label}RA'), header.get(f'TE{label}DE')
            if _valid_position(ra_tel, dec_tel):
                pa_obs = header.get(f'PO{label}PA', 0.0) or 0.0
                return float(ra_tel), float(dec_tel), pa_obs, 'TES position'
        ra_obs = header.get(f'PO{label}RA', 0.0) or 0.0
        dec_obs = header.get(f'PO{label}DE', 0.0) or 0.0
        pa_obs = header.get(f'PO{label}PA', 0.0) or 0.0
        if -999.0 in [ra_obs, dec_obs]:
            ra_obs, dec_obs, pa_obs = 0.0, 0.0, 0.0
        return ra_obs, dec_obs, pa_obs, 'CMD position'

    outw = wcs.WCS(guider_header)
    CDmatrix = outw.pixel_scale_matrix
    posangrad = -1 * np.arctan(CDmatrix[1, 0] / CDmatrix[0, 0])
    IFUcencoords = outw.pixel_to_world(2500, 1000)

    ra_obs = IFUcencoords.ra.value
    dec_obs = IFUcencoords.dec.value
    pa_obs = posangrad * 180 / np.pi
    return ra_obs, dec_obs, pa_obs, 'GDR coadd'


ADOPTED_SOURCES = {'GDR coadd': 'guider', 'TES position': 'reported position', 'CMD position': 'commanded position'}


def set_telescope_astrometry(telescope, guider_header, img):
    """Sets observed RA, DEC, PA for a given telescope from guider coadd, reported or commanded position

    The position is the one :func:`telescope_center` returns, and its source is recorded in
    ``<TEL>ASRC``.

    NOTE: this function will add the astrometric information to `img` in place

    Parameters
    ----------
    telescope : str
        Telescope identifier
    guider_header : fits.Header
        Coadded guider image header
    img : lvmdrp.core.image.Image
        Image object to copy header keywords to

    Returns
    -------
    tuple
        (ra_obs, dec_obs, pa_obs) observed coordinates and position angle for the given telescope
    """
    if telescope == "Spec" or telescope not in {"Sci", "SkyE", "SkyW"}:
        raise ValueError(f"Invalid value for `tel`: {telescope}. Expected either 'Sci', 'SkyE', 'SkyW'")

    slitmap = img.getSlitmap()
    if slitmap is None:
        warn(f"no slitmap information available, skipping fibers astrometry for telescope '{telescope}'")
        return

    hdr = img.getHeader()
    if hdr is None:
        warn(f"no header information available, skipping fibers astrometry for telescope '{telescope}'")
        return

    label = telescope.upper()
    ra_obs, dec_obs, pa_obs, source = telescope_center(telescope, guider_header, hdr)
    if source == 'CMD position' and np.any([ra_obs, dec_obs, pa_obs]) == 0.0:
        warn(f"some astrometry keywords for telescope '{telescope}' are missing: {ra_obs = }, {dec_obs = }, {pa_obs = }")
        img.add_header_comment(f"no astromentry keywords '{telescope}': {ra_obs = }, {dec_obs = }, {pa_obs = }, using commanded")

    # the adopted position: the best knowledge of the IFU center for telescope `telescope`
    img.setHdrValue(f"{label}RA", ra_obs, f"{telescope} adopted RA [deg]")
    img.setHdrValue(f"{label}DEC", dec_obs, f"{telescope} adopted Dec [deg]")
    img.setHdrValue(f"{label}PA", pa_obs, f"{telescope} adopted PA [deg]")
    img.setHdrValue(f'{label}ASRC', source, comment=f'{telescope} adopted source: {ADOPTED_SOURCES[source]}')
    if source == 'GDR coadd':
        for kw in GUIDER_IMG_KEYWORDS:
            copy_guider_keyword(guider_header, kw, img)
    return ra_obs, dec_obs, pa_obs


POSITION_COMMENTS = {
    'POSCIRA': 'Sci commanded RA [deg]',
    'POSCIDE': 'Sci commanded Dec [deg]',
    'POSCIPA': 'Sci commanded PA [deg]',
    'TESCIRA': 'Sci reported RA [deg], by the telescope',
    'TESCIDE': 'Sci reported Dec [deg], by the telescope',
    'POSKYERA': 'SkyE commanded RA [deg]',
    'POSKYEDE': 'SkyE commanded Dec [deg]',
    'POSKYEPA': 'SkyE commanded PA [deg]',
    'TESKYERA': 'SkyE reported RA [deg], by the telescope',
    'TESKYEDE': 'SkyE reported Dec [deg], by the telescope',
    'POSKYWRA': 'SkyW commanded RA [deg]',
    'POSKYWDE': 'SkyW commanded Dec [deg]',
    'POSKYWPA': 'SkyW commanded PA [deg]',
    'TESKYWRA': 'SkyW reported RA [deg], by the telescope',
    'TESKYWDE': 'SkyW reported Dec [deg], by the telescope',
}


def label_position_keywords(img):
    """Gives the commanded and reported positions of each telescope a header comment

    The commanded position (``PO<TEL>RA``, ``PO<TEL>DE``, ``PO<TEL>PA``) is where the telescope
    was sent: for Sci the tile centre plus the dither offset, for SkyE and SkyW the position of
    the sky field. It is written at the telescope without a comment, and is easily mistaken for
    a measured position. The reported position (``TE<TEL>RA``, ``TE<TEL>DE``) is the one the
    telescope gave. The comments say which is which, in the same words as the adopted position
    (``<TEL>RA``, ``<TEL>DEC``, ``<TEL>PA``). Only the comments change; the values are kept.
    Keywords not in the header are skipped.

    NOTE: this function changes the header of `img` in place.

    Parameters
    ----------
    img : lvmdrp.core.image.Image
        Frame whose header holds the positions
    """
    hdr = img.getHeader()
    if hdr is None:
        return
    for keyword, comment in POSITION_COMMENTS.items():
        if keyword in hdr:
            hdr.comments[keyword] = comment


SKY_NAME_TOLERANCE = 0.25  # deg; the closest two sky fields are 0.6 deg apart


def sky_fields_path():
    """Path of the list of sky fields with their positions, in lvmcore (``etc/sky_fields.txt``)"""
    return os.path.join(os.getenv("LVMCORE_DIR", ""), "etc", "sky_fields.txt")


def read_sky_fields(path=None):
    """Reads the list of sky fields: name, RA and Dec in degrees

    Parameters
    ----------
    path : str, optional
        File to read, by default :func:`sky_fields_path`

    Returns
    -------
    tuple or None
        (names, SkyCoord of the positions), or None if the file does not exist
    """
    path = path or sky_fields_path()
    if not os.path.isfile(path):
        return None
    fields = np.genfromtxt(path, dtype=None, encoding="utf-8", names=["name", "ra", "dec"], comments="#")
    fields = np.atleast_1d(fields)
    return fields["name"].astype(str), SkyCoord(fields["ra"], fields["dec"], unit="deg")


def name_sky_fields(img, sky_fields=None, tolerance=SKY_NAME_TOLERANCE):
    """Names each sky field (SkyE, SkyW) from the position the telescope observed

    A sky telescope positioned by its guider (``GDR coadd``) or by its reported position
    (``TES position``) gets the name of the sky field nearest that position, within
    ``tolerance``. A sky telescope on its commanded position (``CMD position``) keeps its
    name, which agrees with that position by construction. ``SKY<E|W>NAME`` holds the
    result; the commanded name (the one it had before) is kept in ``SKY<E|W>CNAM``, and the outcome in
    ``SKY<E|W>NCHK``: 'confirmed' (the same name), 'corrected' (another name),
    'unmatched' (no field within ``tolerance``; the name is kept) or 'unchecked' (commanded
    position, or no list of sky fields; the name is kept).

    NOTE: this function changes the header of `img` in place. It needs the adopted
    positions, so it runs after :func:`set_telescope_astrometry`.

    Parameters
    ----------
    img : lvmdrp.core.image.Image
        Frame whose header holds ``SKY<E|W>RA``, ``SKY<E|W>DEC``, ``SKY<E|W>ASRC`` and ``SKY<E|W>NAME``
    sky_fields : tuple, optional
        (names, SkyCoord) as returned by :func:`read_sky_fields`; by default read from lvmcore
    tolerance : float, optional
        Largest distance in degrees between the position and a field's position, by default 0.25

    Returns
    -------
    dict
        For 'SkyE' and 'SkyW': the outcome
    """
    if sky_fields is None:
        sky_fields = read_sky_fields()
        if sky_fields is None:
            warn(f"no list of sky fields at '{sky_fields_path()}': sky field names not checked")
    hdr = img.getHeader()
    outcomes = {}
    for telescope in ("SkyE", "SkyW"):
        label = telescope.upper()
        before = hdr.get(f"{label}NAME")
        before = "" if before is None else str(before).strip()
        name, outcome = before, None
        source = str(hdr.get(f"{label}ASRC", "")).strip()
        if source not in ("GDR coadd", "TES position"):
            outcome = "unchecked"
        elif sky_fields is None:
            outcome = "unchecked"
        else:
            names, positions = sky_fields
            ra, dec = hdr.get(f"{label}RA"), hdr.get(f"{label}DEC")
            if not _valid_position(ra, dec):
                outcome = "unmatched"
            else:
                separation = SkyCoord(float(ra), float(dec), unit="deg").separation(positions).deg
                nearest = int(np.argmin(separation))
                if separation[nearest] > tolerance:
                    outcome = "unmatched"
                else:
                    name = names[nearest]
                    outcome = "confirmed" if name == before else "corrected"
        img.setHdrValue(f"{label}CNAM", before, f"{telescope} commanded field name")
        img.setHdrValue(f"{label}NAME", name, f"{telescope} adopted field name")
        img.setHdrValue(f"{label}NCHK", outcome, f"{telescope} adopted vs commanded name")
        if outcome == "corrected":
            img.add_header_comment(f"{telescope} field name corrected from '{before}' to '{name}' ({source})")
        outcomes[telescope] = outcome
    return outcomes


def _position_keywords(telescope):
    """The position keywords of a telescope, in header order: commanded, reported, adopted"""
    label = telescope.upper()
    keywords = [f'PO{label}RA', f'PO{label}DE', f'PO{label}PA']
    if telescope != 'Sci':
        keywords.append(f'{label}CNAM')
    keywords += [f'TE{label}RA', f'TE{label}DE', f'{label}RA', f'{label}DEC', f'{label}PA', f'{label}ASRC']
    if telescope != 'Sci':
        keywords += [f'{label}NAME', f'{label}NCHK']
    return keywords


def group_position_keywords(img):
    """Puts each telescope's position keywords together: commanded, reported, adopted

    For Sci, SkyE and SkyW the header gets, in this order, the commanded position
    (``PO<TEL>RA/DE/PA``, and for the sky telescopes the commanded field name
    ``SKY<E|W>CNAM``), the reported position (``TE<TEL>RA/DE``), the adopted position
    (``<TEL>RA/DEC/PA`` with its source ``<TEL>ASRC``) and, for the sky telescopes, the field
    name and its check (``SKY<E|W>NAME``, ``SKY<E|W>NCHK``). The group takes the place of its
    first keyword in the header. Values and comments are not changed; missing keywords are
    skipped.

    NOTE: this function changes the header of `img` in place.

    Parameters
    ----------
    img : lvmdrp.core.image.Image
        Frame whose header holds the position keywords
    """
    hdr = img.getHeader()
    if hdr is None:
        return
    for telescope in ('Sci', 'SkyE', 'SkyW'):
        keywords = [kw for kw in _position_keywords(telescope) if kw in hdr]
        if not keywords:
            continue
        cards = [hdr.cards[kw] for kw in keywords]
        cards = [fits.Card(card.keyword, card.value, card.comment) for card in cards]
        start = min(hdr.index(kw) for kw in keywords)
        for kw in keywords:
            del hdr[kw]
        for offset, card in enumerate(cards):
            hdr.insert(start + offset, card)


def set_altaz_params(telescope, img):
    """Sets Alt-Az parameters to `img` header

    NOTE: this function will add information about the observing conditions to `img` in place

    Parameters
    ----------
    telescope : str
        Telescope name
    img : lvmdrp.core.image.Image
        Image object to add observing conditions to

    Raises
    ------
    ValueError
        If the value of `telescope` is not one of 'Sci', 'SkyE', 'SkyW'
    """
    if telescope == "Spec" or telescope not in {"Sci", "SkyE", "SkyW"}:
        raise ValueError(f"Invalid value for `tel`: {telescope}. Expected either 'Sci', 'SkyE', 'SkyW'")

    hdr = img.getHeader()
    if hdr is None:
        warn(f"no header information available, skipping fibers astrometry for telescope '{telescope}'")
        return

    # define LVMi location
    lvm_location = EarthLocation(lat=LVM_LAT, lon=LVM_LON, height=LVM_ELEVATION * u.m)

    # find alt-az frame/coordinates for observation
    altaz_frame = AltAz(obstime=Time(img._header["OBSTIME"]), location=lvm_location)

    # use astropy SkyCoord class
    label = telescope.upper()
    coords = SkyCoord(img._header[f"{label}RA"], img._header[f"{label}DEC"], unit='deg')

    # altitude of objects above the horizon (alt, 0 -- 90)
    alt = coords.transform_to(altaz_frame).alt.value

    # define airmasses based on the final astrometric solution
    airmass = 1 / np.cos((90 - alt) * np.pi / 180)

    img.setHdrValue(f'{label}ALT', alt, f'{telescope} center Alt [deg]')
    img.setHdrValue(f'{label}AM', airmass, f'{telescope} center Airmass')


def set_fibers_astrometry(img, tel, platescale):
    """Calculate and set RA,DEC for each fiber in slitmap for a given telescope

    NOTE: this function modifies the input slitmap Table in place.

    Parameters
    ----------
    slitmap : astropy.table.Table
        Slitmap table with fiber positions
    tel_coords : dict
        Dictionary with observed (RA, DEC, PA) for each telescope
    tel : str
        Telescope identifier
    platescale : float
        Telescope plate scale in arcsec/mm
    """
    if tel not in {"Sci", "SkyE", "SkyW", "Spec"}:
        raise ValueError(f"Invalid value for `tel`: {tel}. Expected either 'Sci', 'SkyE', 'SkyW', 'Spec'")

    slitmap = img.getSlitmap()
    if slitmap is None:
        warn(f"no slitmap information available, skipping fibers astrometry for telescope '{tel}'")
        return

    hdr = img.getHeader()
    if hdr is None:
        warn(f"no header information available, skipping fibers astrometry for telescope '{tel}'")
        return

    # Add RA,DEC columns to slitmap if they do not exist
    if "ra" not in slitmap.colnames or "dec" not in slitmap.colnames:
        slitmap['ra'] = np.zeros(len(slitmap)) * u.deg
        slitmap['dec'] = np.zeros(len(slitmap)) * u.deg

    # add astrometry for standard fibers (special case)
    if tel == "Spec":
        for ifiber in range(15):
            fiberid = img._header.get(f"STD{ifiber+1}FIB")
            ra = img._header.get(f"STD{ifiber+1}RA", 0.0) or 0.0
            dec = img._header.get(f"STD{ifiber+1}DE", 0.0) or 0.0

            std_selection = slitmap["orig_ifulabel"] == fiberid
            slitmap["ra"][std_selection] = ra * u.deg
            slitmap["dec"][std_selection] = dec * u.deg
        return

    # add fibers astrometry for the rest of the telescopes: Sci, SkyE, SkyW
    selection = slitmap['telescope'].data == tel
    x = slitmap['xpmm'].data[selection]
    y = slitmap['ypmm'].data[selection]

    # update slitmap with fiber RA,DEC
    ra, dec = fiber_positions(x, y, hdr[f"{tel.upper()}RA"], hdr[f"{tel.upper()}DEC"], hdr[f"{tel.upper()}PA"], platescale)
    slitmap["ra"][selection] = ra * u.deg
    slitmap["dec"][selection] = dec * u.deg


def fiber_positions(x, y, ra, dec, pa, platescale=FIDUCIAL_PLATESCALE):
    """Sky positions of the fibers of a telescope.

    Parameters
    ----------
    x, y : array-like
        Positions of the fibers in the focal plane (``xpmm``, ``ypmm`` of the slitmap), in mm
    ra, dec, pa : float
        Position and position angle of the center of the IFU, in degrees
    platescale : float, optional
        Telescope plate scale in arcsec/mm

    Returns
    -------
    tuple
        right ascensions and declinations, in degrees
    """
    # Create fake IFU image WCS object for the telescope focal plane and use it to calculate RA,DEC of each fiber
    pscale = 0.01  # IFU image pixel scale in mm/pix
    skypscale = pscale * platescale / 3600  # IFU image pixel scale in deg/pix
    npix = 1800  # size of fake IFU image
    w = wcs.WCS(naxis=2)  # IFU image wcs object
    w.wcs.crpix = [int(npix / 2) + 1, int(npix / 2) + 1]
    posangrad = pa * np.pi / 180
    w.wcs.cd = np.array([[skypscale * np.cos(posangrad), -1 * skypscale * np.sin(posangrad)], [-1 * skypscale * np.sin(posangrad), -1 * skypscale * np.cos(posangrad)]])
    w.wcs.crval = [ra, dec]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    # Calculate RA,DEC of each individual fiber
    xfib = x / pscale + int(npix / 2)  # pixel x coordinates of fibers
    yfib = y / pscale + int(npix / 2)  # pixel y coordinates of fibers
    fibcoords = w.pixel_to_world(xfib, yfib).to_table()

    return fibcoords['ra'].degree, fibcoords['dec'].degree
