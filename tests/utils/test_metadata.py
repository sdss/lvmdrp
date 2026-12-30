# encoding: utf-8
#

import importlib
import pandas as pd
import pytest
from astropy.io import fits

from lvmdrp import path
import lvmdrp.utils.metadata
from lvmdrp.utils.metadata import (get_frames_metadata, extract_from_filename, _collect_header_data,
                                   update_summary_file, GRADE_REASON_WIDTH)


@pytest.fixture(autouse=True)
def mock_meta():
    """ fixture to reload the metadata module

    This is so the global METADATA_PATH variable
    is using the correct test paths
    """
    importlib.reload(lvmdrp.utils.metadata)


def test_get_frames_metadata(make_fits):
    """ test we can extract metadata from a fits file """
    make_fits(mjd=61234, cameras=['b1', 'b2', 'b3'], expnum=6817)
    meta = get_frames_metadata(61234)
    meta = meta.sort_values('camera')
    assert len(meta) == 3
    assert 61234 in meta['mjd'].unique()
    assert 11111 in meta['tileid'].unique()
    assert '0011XX' in meta['tilegrp'].unique()
    assert 6817 in meta['expnum'].unique()
    assert meta.iloc[0]['name'] == 'sdR-s-b1-00006817.fits'
    assert set(meta['camera']) == {'b1', 'b2', 'b3'}


def test_extract_from_filename():
    """ test we can extract correct info from a sframe file """
    path = 'sas/sdsswork/lvm/spectro/redux/1.0.2/1054XX/1054755/60297/lvmSFrame-00009532.fits'
    meta = extract_from_filename(path)
    assert meta == ('1054755', '60297', '9532')


def test_collect_header_data(make_framefits):
    """ test we can extract the correct header data from the frame file """
    sframe = make_framefits(tileid=1054755, mjd=60297, expnum=9532)
    hdr_data = _collect_header_data(sframe)


    expdata = {'drpver': '0.1.1', 'drpqual': 0, 'drpchk': None, **{f'{c}_{ch}': None for c in ('drpqual', 'drpchk') for ch in 'brz'},
               'qaqual': None, 'qaflag': None, 'dpos': 0, 'object': 'tile_id=1054755',
               'obstime': '2023-12-19T00:47:39.095', 'sci_ra': 65.949555, 'sci_dec': 15.348684,
               'sci_pa': 66.7, 'sci_amass': 1.857, 'sci_astsrc': 'GDR coadd', 'sci_kmpos': -87.5,
               'sci_focpos': 36.58, 'sci_alt': 32.5605,
               'sci_sh_hght': 165.52885,'sci_moon_sep': 29.8097, 'skye_ra': 21.008216, 'skye_dec': -22.933382,
               'skye_pa': 0.0, 'skye_amass': 1.013, 'skye_astsrc': 'GDR coadd', 'skye_kmpos': -37.5,
               'skye_focpos': 36.19, 'skye_name': 'WHAM_south_02', 'skye_alt': 80.9755, 'sci_skye_sep': 58.2987,
               'skye_sh_hght': 164.79533, 'skye_moon_sep': 18.4705,
               'skyw_ra': 58.011871, 'skyw_dec': 11.817184, 'skyw_pa': 0.0, 'skyw_amass': 1.555,
               'skyw_astsrc': 'GDR coadd', 'skyw_kmpos': -54.51, 'skyw_focpos': 37.11, 'skyw_name': 'grid087',
               'skyw_alt': 40.0142, 'sci_skyw_sep': 8.4839, 'skyw_sh_hght': 165.41738,
               'skyw_moon_sep': 27.7977, 'moon_ra': 348.42157, 'moon_dec': -7.55955,
               'moon_phase': 79.91, 'moon_fli': 0.4136, 'sun_alt': -13.3779, 'moon_alt': 46.8744,
               'std_mean_senb': 2.0e-14, 'std_mean_senr': 2.0e-14, 'std_mean_senz': 2.0e-14,
               'sci_mean_senb': 2.0e-14, 'sci_mean_senr': 2.0e-14, 'sci_mean_senz': 2.0e-14,
               'mod_mean_senb': 2.0e-14, 'mod_mean_senr': 2.0e-14, 'mod_mean_senz': 2.0e-14,
               'std_rms_senb': 2.0e-14, 'std_rms_senr': 2.0e-14, 'std_rms_senz': 2.0e-14,
               'sci_rms_senb': 2.0e-14, 'sci_rms_senr': 2.0e-14, 'sci_rms_senz': 2.0e-14,
               'mod_rms_senb': 2.0e-14, 'mod_rms_senr': 2.0e-14, 'mod_rms_senz': 2.0e-14,
               'fluxcal': "MOD", 'fluxcal_b': None, 'fluxcal_r': None, 'fluxcal_z': None,
               'sens_br': None, 'sens_rz': None, 'sens_fac_b': None, 'sens_fac_r': None, 'sens_fac_z': None,
               'drpgrade': None, 'drpgrade_b': None, 'drpgrade_r': None, 'drpgrade_z': None, 'drpgrade_why': None,
               'mod_nstar_b': None, 'mod_nstar_r': None, 'mod_nstar_z': None,
               'mod_err_b': None, 'mod_err_r': None, 'mod_err_z': None,
               'sci_nstar_b': None, 'sci_nstar_r': None, 'sci_nstar_z': None,
               'sci_err_b': None, 'sci_err_r': None, 'sci_err_z': None,
               'sci_flag_b': None, 'sci_flag_r': None, 'sci_flag_z': None,
               'light_flag': None, 'light_time': None,
               'ffcorr_reason': None}

    assert {k: hdr_data[k] for k in expdata} == expdata
    # the sky-line plane columns are there, empty for a frame without the keywords
    skyplane = {k: v for k, v in hdr_data.items() if k.startswith('skyplane_')}
    assert len(skyplane) == 59 and all(v is None for v in skyplane.values())
    # and the other flat-field correction columns, empty too
    corr = {k: v for k, v in hdr_data.items() if k.startswith(('ffcorr_', 'flatgrad_')) and k not in expdata}
    assert len(corr) == 60 and all(v is None for v in corr.values())
    # and the geocoronal estimate, empty for a frame reduced without a geocoronal table
    geo = {k: v for k, v in hdr_data.items() if '_geo_' in k or k.startswith('geo_')}
    assert len(geo) == 14 and all(v is None for v in geo.values())
    assert set(hdr_data) == set(expdata) | set(skyplane) | set(corr) | set(geo)


def test_collect_header_data_skyplane(make_framefits):
    """ test the sky-line plane keywords are collected when present """
    sframe = make_framefits(tileid=1054755, mjd=60297, expnum=9533)
    with fits.open(sframe, mode='update') as hdulist:
        hdulist[0].header['HIERARCH SKYPLANE Z GX'] = 6.25
        hdulist[0].header['HIERARCH SKYPLANE SKYE B F1'] = 1.02
        hdulist[0].header['HIERARCH SKYPLANE ZOH N'] = 1400
    hdr_data = _collect_header_data(sframe)
    assert hdr_data['skyplane_z_gx'] == 6.25
    assert hdr_data['skyplane_skye_b_f1'] == 1.02
    assert hdr_data['skyplane_zoh_n'] == 1400
    assert hdr_data['skyplane_z_gy'] is None


def test_collect_header_data_fluxcal_channels(make_framefits):
    """ test the flux-calibration method of each channel is collected when present """
    sframe = make_framefits(tileid=1054755, mjd=60297, expnum=9533)
    with fits.open(sframe, mode='update') as hdulist:
        hdulist[0].header['FLUXCALB'] = 'SCI'
        hdulist[0].header['FLUXCALR'] = 'SCI'
        hdulist[0].header['FLUXCALZ'] = 'NONE'
    hdr_data = _collect_header_data(sframe)
    assert [hdr_data[f'fluxcal_{c}'] for c in 'brz'] == ['SCI', 'SCI', 'NONE']


def test_collect_header_data_corrections(make_framefits):
    """ test the flat-field correction keywords are collected when present """
    sframe = make_framefits(tileid=1054755, mjd=60297, expnum=9533)
    with fits.open(sframe, mode='update') as hdulist:
        hdulist[0].header['HIERARCH FFCORR APPLIED'] = True
        hdulist[0].header['HIERARCH FFCORR SOURCE'] = 'direct'
        hdulist[0].header['HIERARCH FFCORR Z GX'] = 6.13
        hdulist[0].header['HIERARCH FLATGRAD DB GY'] = 0.25
    hdr_data = _collect_header_data(sframe)
    assert hdr_data['ffcorr_applied'] is True
    assert hdr_data['ffcorr_source'] == 'direct'
    assert hdr_data['ffcorr_z_gx'] == 6.13
    assert hdr_data['flatgrad_db_gy'] == 0.25
    assert hdr_data['ffcorr_b_gx'] is None



def _longest_reason():
    """ all the flags that can decide a grade together, for the grade with the longest text """
    from lvmdrp.qa import quality
    flags = {**quality.EXPOSURE_GRADES, **quality.CHANNEL_GRADES, 'NOTCHECKED': 'ACCEPTABLE'}
    return max((','.join(name for name, level in flags.items() if level == grade) for grade in quality.GRADES), key=len)


def test_longest_reason_fits_into_the_summary_file():
    assert len(_longest_reason()) <= GRADE_REASON_WIDTH


def test_update_summary_file(make_fits, make_framefits):
    """ test we can update the summary file """

    data = [dict(tileid=1054755, mjd=60297, expnum=9532),
            dict(tileid=1022456, mjd=60300, expnum=9540),
            dict(tileid=1022456, mjd=60301, expnum=9541)]
    for item in data:
        # setup
        make_fits(tileid=item['tileid'], mjd=item['mjd'], cameras=['b1', 'b2', 'b3'], expnum=item['expnum'])
        get_frames_metadata(item['mjd'])

        sframe = make_framefits(**item)
        if item['expnum'] == 9541:
            # a frame corrected with a model, written after frames without: the file name must fit
            with fits.open(sframe, mode='update') as hdulist:
                hdulist[0].header['HIERARCH FFCORR APPLIED'] = True
                hdulist[0].header['HIERARCH FFCORR Z FILE'] = 'lvm-mfiberflat_gradient-z.fits'
                hdulist[0].header['HIERARCH FFCORR Z MODELID'] = '0123456789ab'
                hdulist[0].header['QAQUAL'] = 'GOOD'
                hdulist[0].header['QAFLAG'] = '00010'
                hdulist[0].header['DRPQUAL'] = 2**11 + 1
                hdulist[0].header['DRPQUALB'] = 2**12 + 2
                hdulist[0].header['DRPGRADE'] = 'ACCEPTABLE'
                hdulist[0].header['DRPGRWHY'] = _longest_reason()
                hdulist[0].header['SENSFACB'] = 1.021
        update_summary_file(sframe, tileid=item['tileid'], mjd=item['mjd'],
                            expnum=item['expnum'], master_mjd=60255)

    drpall = path.full('lvm_drpall', drpver='test')
    drpall = drpall.replace('.fits', '.h5')

    assert path.exists('', full=drpall)
    # the sky-line plane columns are written as floats, with -999 where missing
    summary = pd.read_hdf(drpall, key='summary')
    assert summary['skyplane_z_gx'].dtype == 'float64'
    assert (summary['skyplane_z_gx'] == -999).all()
    # and the flat-field correction columns: floats with -999, strings with 'None'
    assert summary['ffcorr_z_gx'].dtype == 'float64' and (summary['ffcorr_z_gx'] == -999).all()
    assert (summary['ffcorr_source'] == 'None').all()
    # and the model file and identifier of the corrected frame
    row = summary[summary['expnum'] == 9541].iloc[0]
    assert row['ffcorr_z_file'] == 'lvm-mfiberflat_gradient-z.fits' and row['ffcorr_z_modelid'] == '0123456789ab'
    assert (summary[summary['expnum'] != 9541]['ffcorr_z_file'] == 'None').all()
    # the raw data quality keeps its leading zeros, and the flags of a channel are -999 if not in the header
    assert (row['qaqual'], row['qaflag'], row['drpqual']) == ('GOOD', '00010', 2**11 + 1)
    assert row['drpqual_b'] == 2**12 + 2 and row['drpqual_r'] == -999
    assert (summary[summary['expnum'] != 9541]['drpqual_b'] == -999).all()
    # the overall quality is text, 'None' for frames without it
    assert row['drpgrade_why'] == _longest_reason()
    assert row['drpgrade'] == 'ACCEPTABLE' and row['sens_fac_b'] == 1.021 and row['sens_fac_r'] == -999
    assert (summary[summary['expnum'] != 9541]['drpgrade'] == 'None').all()
    assert (summary[summary['expnum'] != 9541]['qaflag'] == 'None').all()


def _write_frame(path, ncards=0, gz=True):
    import numpy as np
    from astropy.io import fits
    header = fits.Header()
    header['IMAGETYP'] = 'bias'
    header['EXPOSURE'] = 6817
    for i in range(ncards):
        header[f'KEY{i}'] = (i, f'card number {i}')
    fits.PrimaryHDU(data=np.arange(4096, dtype='int16').reshape(64, 64), header=header).writeto(path)
    return path


@pytest.mark.parametrize('ncards', [0, 40, 200])
def test_read_primary_header_gzip(tmp_path, ncards):
    """ the header read from the start of a .gz stream equals the one from fits.getheader """
    from astropy.io import fits
    from lvmdrp.utils.metadata import read_primary_header
    path = _write_frame(str(tmp_path / 'sdR-s-b1-00006817.fits.gz'), ncards=ncards)
    expected = fits.getheader(path, ext=0)
    header = read_primary_header(path)
    assert list(header.items()) == list(expected.items())
    assert header.comments['KEY0' if ncards else 'EXPOSURE'] == expected.comments['KEY0' if ncards else 'EXPOSURE']


def test_read_primary_header_uncompressed_and_bad(tmp_path):
    """ uncompressed files go to fits.getheader; an unreadable .gz raises OSError """
    from astropy.io import fits
    from lvmdrp.utils.metadata import read_primary_header
    path = _write_frame(str(tmp_path / 'sdR-s-b1-00006817.fits'))
    assert list(read_primary_header(path).items()) == list(fits.getheader(path).items())
    bad = tmp_path / 'sdR-s-b1-00006818.fits.gz'
    bad.write_bytes(b'not a gzip file')
    with pytest.raises(OSError):
        read_primary_header(str(bad))


def test_get_frames_metadata_looks_only_in_the_night(make_fits):
    """ frames are found in <raw root>/<mjd>/ only, not in a folder of that name deeper down """
    import os
    import shutil
    paths = make_fits(mjd=61299, cameras=['b1'], expnum=6899)
    deeper = os.path.join(os.getenv('LVM_DATA_S'), 'elsewhere', '61299')
    os.makedirs(deeper, exist_ok=True)
    shutil.copy(paths['b1'], os.path.join(deeper, 'sdR-s-b2-00006899.fits.gz'))
    meta = get_frames_metadata(61299, overwrite=True)
    assert list(meta['camera']) == ['b1']
    shutil.rmtree(os.path.join(os.getenv('LVM_DATA_S'), 'elsewhere'))



def _read_drpall(cframe=False, output_dir=None):
    import pandas as pd
    from lvmdrp.utils.metadata import drpall_path
    return pd.read_hdf(drpall_path('test', cframe=cframe, output_dir=output_dir).replace('.fits', '.h5'), key='summary')


def test_drpall_path():
    """ the summary of the lvmCFrames has its own name beside the summary of the lvmSFrames """
    import os
    from lvmdrp.utils.metadata import drpall_path
    sframes, cframes = drpall_path('2.0.0dev'), drpall_path('2.0.0dev', cframe=True)
    assert os.path.basename(sframes) == 'drpall-2.0.0dev.fits'
    assert os.path.basename(cframes) == 'drpall-cframe-2.0.0dev.fits'
    assert os.path.dirname(sframes) == os.path.dirname(cframes)
    assert drpall_path('2.0.0dev', cframe=True, output_dir='/x') == '/x/drpall-cframe-2.0.0dev.fits'


def test_update_summary_file_from_cframe(make_fits, make_framefits, tmp_path):
    """ an lvmCFrame row goes into drpall-cframe, never into the summary of the lvmSFrames """
    import os
    from lvmdrp.utils.metadata import drpall_path
    item = dict(tileid=1054755, mjd=60310, expnum=9600)
    make_fits(tileid=item['tileid'], mjd=item['mjd'], cameras=['b1'], expnum=item['expnum'])
    get_frames_metadata(item['mjd'])
    cframe = make_framefits(kind='C', **item)
    sframe = make_framefits(kind='S', **item)

    # the header gives the same row
    assert _collect_header_data(cframe) == _collect_header_data(sframe)
    update_summary_file(cframe, master_mjd=60255, output_dir=str(tmp_path), **item)

    assert not os.path.isfile(drpall_path('test', output_dir=str(tmp_path)).replace('.fits', '.h5'))
    row = _read_drpall(cframe=True, output_dir=str(tmp_path)).set_index('expnum').loc[9600]
    assert row['filename'] == 'lvmCFrame-00009600.fits'
    assert row['location'].endswith('lvmCFrame-00009600.fits')
    assert row['sci_ra'] == 65.949555

    update_summary_file(sframe, master_mjd=60255, output_dir=str(tmp_path), **item)
    assert _read_drpall(output_dir=str(tmp_path)).set_index('expnum').loc[9600, 'filename'] == 'lvmSFrame-00009600.fits'


@pytest.mark.parametrize('cframe', [False, True])
def test_create_drpall_cframe_switch(make_fits, make_framefits, monkeypatch, tmp_path, cframe):
    """ drp summary reads the lvmSFrames, or with the switch all lvmCFrames into drpall-cframe """
    import os
    import lvmdrp.main as main
    from lvmdrp.utils.metadata import drpall_path
    monkeypatch.setattr(main, 'get_master_mjd', lambda mjd: 60255)
    mjd, e1, e2 = (60312, 9612, 9613) if cframe else (60311, 9610, 9611)
    for expnum in (e1, e2):
        make_fits(tileid=1054755, mjd=mjd, cameras=['b1'], expnum=expnum)
    get_frames_metadata(mjd)
    make_framefits(kind='C', tileid=1054755, mjd=mjd, expnum=e1)
    make_framefits(kind='S', tileid=1054755, mjd=mjd, expnum=e1)
    make_framefits(kind='C', tileid=1054755, mjd=mjd, expnum=e2)   # reduced with -sk

    main.create_drpall(drp_version='test', overwrite=True, output_dir=str(tmp_path), cframe=cframe)

    drpall = _read_drpall(cframe=cframe, output_dir=str(tmp_path)).set_index('expnum')
    kind = 'C' if cframe else 'S'
    assert {e1, e2} <= set(drpall.index) if cframe else e1 in drpall.index and e2 not in drpall.index
    assert all(name.startswith(f'lvm{kind}Frame') for name in drpall['filename'])
    assert os.path.isfile(drpall_path('test', cframe=cframe, output_dir=str(tmp_path)))
    assert not os.path.isfile(drpall_path('test', cframe=not cframe, output_dir=str(tmp_path)).replace('.fits', '.h5'))
