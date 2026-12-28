"""Median/ML preparation (in memory or from a seed); infer a sky-only LSF for every block."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import logging
import multiprocessing as mp
import time
import ctypes
import numpy as np
from astropy.io import fits
from astropy.table import Table
from lvmskyml.subtraction import decomp_adapter as adapter
from lvmskyml.subtraction import pipeline as common
from lvmskyml.prediction.sky_arm_correction import protection_velocities
from lvmskyml.subtraction.settings import SETTINGS
from lvmskyml.decomposition.reliability import misfit
import re
from lvmskyml.subtraction.io import eligible_fibers, read_cframe
from lvmskyml.subtraction.fiber_lsf import unfitted_qa
from lvmskyml.subtraction.product import (
    file_identity,
    lsf_hdus,
    lvmsframe_layout,
    publish,
    publish_product,
    set_prediction_reliability,
)
from lvmskyml.decomposition import reliability as rel
from lvmskyml.subtraction.reconstruction import SkyMLReconstructor
from lvmskyml.subtraction.rendering import arm_sky, exposure_line_masks, fwhm_grid
from lvmskyml.subtraction.block.lsf import (
    FIT_CHANNELS,
    component_matrices,
    contaminated_coefficients,
    individual_coefficients,
    channel_tensors,
    evaluate_block,
    fit_supported_block,
    resize_state,
    star_spline,
    survey_references,
)
from lvmskyml.subtraction.block.science import block_fwhm, evaluate_science

LOG=logging.getLogger(__name__)
_WORK=None
# Sky fibers for the block LSF, by Gaia G flux / observed G flux of the fiber.
SKY_CLEAN_RATIO=0.01  # at or below (or no Gaia source): telescope-median coefficients
SKY_EXCLUDE_RATIO=0.2  # above: not used; between: own fit with a nonnegative star spline
STAR_KNOT_SPACING=500.  # Angstrom between the cubic B-spline knots of the star term
EDGE_FIBERS=3  # a used fiber among the 3 outermost Sky fibers at each slit end
MAX_BLOCK_FITS=4  # contaminated fibers are refitted with the block LSF until the Sky FWHM settles
FWHM_TOLERANCE=0.01  # relative FWHM change that ends the iteration
FWHM_GUARD=0.5  # block FWHM / telescope-median FWHM beyond 1 +- this at any fiber and pixel: reference fallback
FWHM_TYPES=(('Sci','SCI'),('SkyE','SKE'),('SkyW','SKW'))  # telescope type and its header code


def sky_categories(slit,photometry,arms):
    """Per fiber: 'clean', 'contaminated' or 'excluded' for eligible Sky fibers of the usable ``arms``, else ''."""
    telescope=np.char.strip(np.asarray(slit['telescope']).astype(str))
    ratio=np.nan_to_num(np.asarray(photometry['ratio_gaia_to_lvm_flux_plus_sky_g'],float),nan=np.inf)
    clean=(np.asarray(photometry['n_gaia_sources'])==0)|(ratio<=SKY_CLEAN_RATIO)
    category=np.where(ratio>SKY_EXCLUDE_RATIO,'excluded',np.where(clean,'clean','contaminated'))
    return np.where(np.isin(telescope,arms)&eligible_fibers(slit,photometry),category,'')


def _fit_sky(index):
    w=_WORK; r=w['renderer']; label=str(w['slit']['telescope'][index]).strip()
    identity=dict(input_row=int(index),fiberid=int(w['slit']['fiberid'][index]),spectrograph=int(w['slit']['spectrographid'][index]),
        telescope=label,category=str(w['category'][index]),gaia_ratio=float(w['gaia_ratio'][index]))
    median=np.array(r.h['MED_COEF'].data[r.labels.index(label)],float,copy=True)
    star=np.zeros(len(w['spline'])); chi2=np.nan; contaminated=identity['category']=='contaminated'
    if not contaminated and not w['fit_sky_fibers']:
        return dict(identity,coef=median,star_coef=star,status='MedianCoefficients',reduced_chi2=chi2,usable=True,reason='')
    model=r.model(label); state=w['templates'][label]
    flux=w['flux'][index]*common.FACTOR; ivar=w['ivar'][index]/common.FACTOR**2
    mask=w['mask'][index].copy()
    mask[r.h['MED_FIT_MASK'].data.astype(bool)] |= 1
    try:
        if contaminated:  # median LSF on the first pass, then the block LSF at the fiber
            matrices=w['matrices'][label] if w.get('blocks') is None else component_matrices(
                model,evaluate_block(state,w['blocks'],identity['spectrograph'],identity['fiberid']))
            coef,star,status,chi2=contaminated_coefficients(model,median,flux,ivar,mask,matrices,w['spline'])
        else:
            coef,status=individual_coefficients(model,state,flux,ivar,mask,w['matrices'][label])
        usable=True;reason=''
    except (ValueError,RuntimeError) as error:
        coef=np.full(len(model.design_names),np.nan);status='FiberFitUnavailable';usable=False;reason=str(error)
        LOG.warning('Sky fiber %s: %s',w['slit']['fiberid'][index],reason)
    return dict(identity,coef=coef,star_coef=star,status=status,reduced_chi2=chi2,usable=usable,reason=reason)


def fwhm_ratios(blocks,templates,slit,rows,wave):
    """``{channel: FWHM of the block LSF / FWHM of the median LSF of the fiber's telescope type}``, rows x pixels."""
    telescope=np.char.strip(np.asarray(slit['telescope']).astype(str))[rows]; out={}
    for ch in FIT_CHANNELS:
        take,width=block_fwhm(blocks,templates['Sci'],slit,rows,wave,ch,SETTINGS.fwhm_probes)
        median={label:fwhm_grid(templates[label],wave)[take] for label in set(telescope)}
        out[ch]=width/np.stack([median[label] for label in telescope])
    return out


def apply_fwhm_guard(blocks,templates,reference,slit,rows,wave,slit_count):
    """Record per block and telescope type the median FWHM ratio and its largest deviation from 1; a fitted block
    deviating by more than ``FWHM_GUARD`` at any fiber and pixel adopts the reference (Science-median) LSF."""
    spectrograph=np.asarray(slit['spectrographid'])[rows]
    telescope=np.char.strip(np.asarray(slit['telescope']).astype(str))[rows]
    for _ in range(2):  # the second pass records the metrics of a block replaced in the first
        ratios=fwhm_ratios(blocks,templates,slit,rows,wave); replaced=False
        for (sp,ch),block in blocks.items():
            qa=block['qa']; deviation=float(np.abs(ratios[ch][spectrograph==sp]-1).max())
            qa['fwhm_guard_max_deviation']=deviation
            for label,_ in FWHM_TYPES:
                values=ratios[ch][(spectrograph==sp)&(telescope==label)]
                qa[f'fwhm_ratio_median_{label}']=float(np.median(values)) if values.size else np.nan
                qa[f'fwhm_ratio_max_deviation_{label}']=float(np.abs(values-1).max()) if values.size else np.nan
            if qa['adopted'] and deviation>FWHM_GUARD:
                LOG.warning('SP%s %s: FWHM deviates %.0f%% from the telescope median; reference LSF adopted',sp,ch,100*deviation)
                block['coef']=np.repeat(reference.coefficients[ch][:,:,None],slit_count,axis=2)
                qa.update(adopted=False,status='ReferenceFallback',fallback_reason='fwhm_guard',chi2=np.nan,chi2_per_pixel=np.nan)
                replaced=True
        if not replaced:break


def _render_arm(index):
    w=_WORK; r=w['renderer']; label=str(w['slit']['telescope'][index]).strip()
    state=evaluate_block(w['arm_references'][int(w['slit']['fiberid'][index])],w['blocks'],w['slit']['spectrographid'][index],w['slit']['fiberid'][index])
    return state,arm_sky(r.model(label),r.h['MED_COEF'].data[r.labels.index(label)],state).astype('f4')


def failed_arms(provenance,medians=None):
    """Unusable sky telescopes: the recorded flag, or without it the misfit and Moon-glare tests.

    ``medians`` is ``(wave, {label: median flux}, stack META row)`` for the glare test.
    """
    out=[]
    for label in common.SKY_ARMS:
        record=provenance['median_fits'][label]
        if 'failed' in record:
            failed=bool(record['failed'])
        else:  # a preparation without the flag
            match=re.search(r'R2=([-+0-9.eE]+|nan)',record.get('summary',''))
            failed=misfit(float(match.group(1))) if match else False
            if not failed and medians is not None:
                wave,flux,meta=medians
                other,=[l for l in common.SKY_ARMS if l!=label]
                excess=rel.arm_colour_excess(flux[label],flux[other],wave)
                failed=rel.moon_glare(excess,meta[label.lower()+'_moon_sep'],meta['moon_alt'],meta['moon_fli'])
        if failed:out.append(label)
    if len(out)==len(common.SKY_ARMS):raise ValueError('Both sky arms are unusable')
    return tuple(out)


def _keep_freed_memory():
    # glibc returns every large temporary to the kernel; faulting the pages back in takes about 45% of a
    # single-thread run.
    try:
        libc=ctypes.CDLL('libc.so.6')
        libc.mallopt(-4,0);libc.mallopt(-1,2**31-1);libc.mallopt(-2,256<<20)  # M_MMAP_MAX, M_TRIM_THRESHOLD, M_TOP_PAD
    except OSError:
        pass


def _mapped(function,indices,jobs):
    if jobs==1:
        yield from map(function,indices)
    else:
        with ProcessPoolExecutor(jobs,mp_context=mp.get_context('fork')) as pool:
            yield from pool.map(function,indices,chunksize=4)


def run(input_path, *, output=None, seed=None, ensemble=None, gaia_dir=None, jobs=8, slit_count=4, centered=False, keep_preparation=False,
        offset_count=11, wave_count=4, offset_roughness=0., wave_roughness=0., slit_roughness=0., reference_prior=0., fit_sky_fibers=False, execution_metadata=None, overwrite=False, oi_model=None, oi_model_no_field=None, bubble_qa=True):
    global _WORK
    _keep_freed_memory()
    started=time.perf_counter(); input_path=Path(input_path).resolve()
    output=Path(output).resolve() if output else input_path.with_name(input_path.name.replace('lvmCFrame-','lvmSFrame-skyml-block-').removesuffix('.gz'))
    if jobs<1 or slit_count<4 or wave_count<4 or offset_count<5 or offset_count%2!=1:
        raise ValueError('jobs must be positive; slit/wave counts >= 4; offset count odd and >= 5')
    penalties = (offset_roughness, wave_roughness, slit_roughness, reference_prior)
    if not all(np.isfinite(x) and x>=0 for x in penalties):
        raise ValueError('Regularization strengths must be finite and nonnegative')
    if output==input_path:
        raise ValueError('Output must not be the input')
    if output.exists() and not overwrite:raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    prepared=None; seed_path=Path(seed).resolve() if seed else None
    if seed_path==output:raise ValueError('Seed and output must differ')
    if seed_path is None:
        default=output.parent/('lvmSFrame-skyml-preparation-'+input_path.name.removeprefix('lvmCFrame-').removesuffix('.gz'))
        if ensemble is None:raise ValueError('Supply an ensemble for median/ML preparation or an existing --seed product')
        # Median/ML/correction stage of the common pipeline, kept in memory; per-fiber LSF fits are off.
        prepared=common.run(input_path,ensemble,gaia_dir=gaia_dir,output=default,jobs=jobs,survey_only=True,render_sky=False,return_hdus=True,hash_input=False,oi_model=oi_model,oi_model_no_field=oi_model_no_field,bubble_qa=bubble_qa)
        if keep_preparation:publish_product(prepared,default,input_path);seed_path=default.resolve()
    # Sky rows in the extinction convention of the preparation (its ensemble); see io.sky_row_factors.
    sky_extinction=str((prepared[0].header if prepared is not None else fits.getheader(seed_path)).get('SKYEXT','DRP')).strip().lower()
    header,slit,wave,flux,ivar,mask,_=read_cframe(input_path,sky_extinction)
    with SkyMLReconstructor(prepared if prepared is not None else seed_path,cframe=input_path) as r:
        if prepared is None:
            if r.provenance.get('input_stat') is not None:
                matches = file_identity(input_path) == r.provenance['input_stat']
            else:
                # A snapshot without file size and time is identified by the hash of its input.
                matches = common.sha256(input_path) == r.provenance['input_sha256']
            if not matches:
                raise ValueError('Preparation belongs to a different input CFrame')
        np.testing.assert_array_equal(slit['fiberid'],r.h['SLITMAP'].data['fiberid'])
        np.testing.assert_array_equal(wave,r.wave)
        templates={label:r.state('MED_',r.labels.index(label)) for label in r.labels}
        # The residual transfer follows the current settings, whatever the preparation recorded.
        r.settings=replace(r.settings,residual_max_angstrom=SETTINGS.residual_max_angstrom,
            residual_line_protection=SETTINGS.residual_line_protection)
        velocities=list(protection_velocities(*adapter.telescope_coords(header,'Sci')))
        r.lines=exposure_line_masks(wave,templates['Sci'],velocities,r.settings)
        for label in r.labels:
            for ch in 'BRZ':
                np.testing.assert_array_equal(templates[label].knot_vectors[ch],templates['Sci'].knot_vectors[ch])
        # A misfit sky arm describes neither the sky nor the LSF: its fibers stay out of the block fit.
        failed=failed_arms(r.provenance,(r.wave,{l:np.asarray(r.h['MED_FLUX'].data[r.labels.index(l)],float) for l in common.SKY_ARMS},r.h['MED_META'].data[0]))
        stale=bool(failed) and not any('failed' in r.provenance['median_fits'][l] for l in common.SKY_ARMS)
        if stale:
            LOG.warning('Preparation has no failed-arm flag: its ML prediction used the unusable arm %s',', '.join(failed))
        if failed:
            LOG.warning('Sky arm %s is unusable (misfit or Moon glare); excluded from the block LSF and the residual transfer',', '.join(failed))
            r.arms=[a for a,label in zip(r.arms,r.arm_labels) if label not in failed]
            r.arm_labels=[label for label in r.arm_labels if label not in failed]
        # Sky fibers by Gaia contamination; contaminated ones get their own star term (see sky_categories).
        arms=[label for label in common.SKY_ARMS if label not in failed]
        photometry=r.h['GAIA'].data
        if not np.array_equal(photometry['fiberid'],slit['fiberid']):raise ValueError('Preparation GAIA rows differ from SLITMAP')
        category=sky_categories(slit,photometry,arms)
        clean_rows,contaminated_rows=np.flatnonzero(category=='clean'),np.flatnonzero(category=='contaminated')
        counts={c:int(np.sum(category==c)) for c in ('clean','contaminated','excluded')}
        telescope=np.char.strip(np.asarray(slit['telescope']).astype(str))
        matrices={label:component_matrices(r.model(label),templates[label]) for label in arms}
        spline=star_spline(wave,STAR_KNOT_SPACING)
        _WORK=dict(renderer=r,slit=slit,flux=flux,ivar=ivar,mask=mask,templates=templates,matrices=matrices,fit_sky_fibers=fit_sky_fibers,
            category=category,gaia_ratio=np.asarray(photometry['ratio_gaia_to_lvm_flux_plus_sky_g'],float),spline=spline,blocks=None)
        LOG.info('Sky fibers: %s clean (%s), %s contaminated (own fit with a star term), %s excluded',counts['clean'],
            'individual component fits' if fit_sky_fibers else 'telescope-median coefficients',counts['contaminated'],counts['excluded'])
        block_started=time.perf_counter()
        clean_fits=list(_mapped(_fit_sky,clean_rows,jobs if fit_sky_fibers else 1))
        coefficient_seconds=time.perf_counter()-block_started
        block_templates={label:resize_state(state,offset_count,wave_count) for label,state in templates.items()}
        fit_mask=r.h['MED_FIT_MASK'].data.astype(bool)

        def samples_of(rows):
            out=[]
            for row in rows:
                if not row['usable']:continue
                i=row['input_row'];label=row['telescope'];fm=mask[i].copy();fm[fit_mask] |= 1
                out.append(dict(position=float(slit['fiberid'][i]),spectrograph=row['spectrograph'],wave=wave,
                    flux=flux[i]*common.FACTOR-row['star_coef']@spline,ivar=ivar[i]/common.FACTOR**2,mask=fm,
                    designs=channel_tensors(r.model(label),row['coef'],block_templates[label],matrices[label])))
            return out

        def fit_blocks(samples):
            blocks={}
            for spectrograph in sorted(set(slit['spectrographid'])):
                mine=[s for s in samples if s['spectrograph']==spectrograph]
                domain=np.asarray(slit['fiberid'])[slit['spectrographid']==spectrograph]
                # Coverage refers to the Sky fibers of the usable arms only.
                expected=np.asarray(slit['fiberid'])[(slit['spectrographid']==spectrograph)&np.isin(telescope,arms)]
                for ch in FIT_CHANNELS:
                    coefficient,knots,qa=fit_supported_block(mine,block_templates['Sci'],ch,float(domain.min()),float(domain.max()),slit_count,centered,
                        offset_roughness,wave_roughness,slit_roughness,reference_prior,expected_positions=expected,edge_count=EDGE_FIBERS)
                    # Coefficients belong to the template wavelength basis; Science renders must use it too.
                    blocks[(int(spectrograph),ch)]=dict(coef=coefficient,slit_knots=knots,qa=qa,
                        wave_knots=np.array(block_templates['Sci'].knot_vectors[ch],float),wave_degree=int(block_templates['Sci'].degrees[ch]))
            return blocks

        tensor_started=time.perf_counter()
        clean_samples=samples_of(clean_fits)
        tensor_seconds=time.perf_counter()-tensor_started
        sky_fiber_rows=np.flatnonzero(np.isin(telescope,arms)&(slit['fibstatus']==0))
        history=[];previous=None;contaminated_fits=[]
        for iteration in range(MAX_BLOCK_FITS if len(contaminated_rows) else 1):
            started_fit=time.perf_counter()
            contaminated_fits=list(_mapped(_fit_sky,contaminated_rows,jobs))
            coefficient_seconds+=time.perf_counter()-started_fit
            tensor_started=time.perf_counter()
            samples=clean_samples+samples_of(contaminated_fits)
            tensor_seconds+=time.perf_counter()-tensor_started
            blocks=fit_blocks(samples);_WORK['blocks']=blocks
            width=np.concatenate([block_fwhm(blocks,templates['Sci'],slit,sky_fiber_rows,wave,ch,SETTINGS.fwhm_probes)[1] for ch in FIT_CHANNELS],axis=1)
            change=np.nan if previous is None else float(np.nanmax(np.abs(width/previous-1)))
            history.append(dict(block_fit=iteration+1,fibers=len(samples),max_relative_fwhm_change=change,
                adopted=[f'SP{sp}{ch}' for (sp,ch),b in blocks.items() if b['qa']['adopted']]))
            LOG.info('Block fit %s: %s fibers; Sky FWHM change %.4f',iteration+1,len(samples),change)
            if not len(contaminated_rows) or (previous is not None and change<FWHM_TOLERANCE):break
            previous=width
        converged=not len(contaminated_rows) or (len(history)>1 and history[-1]['max_relative_fwhm_change']<FWHM_TOLERANCE)
        if not converged:LOG.warning('Block LSF did not settle within %s block fits',MAX_BLOCK_FITS)
        fiber_rows=clean_fits+contaminated_fits
        guard_rows=np.flatnonzero(np.isin(telescope,['Sci',*arms])&(slit['fibstatus']==0))
        apply_fwhm_guard(blocks,templates,block_templates['Sci'],slit,guard_rows,wave,slit_count)
        for (spectrograph,ch),block in blocks.items():
            qa=block['qa']
            LOG.info('SP%s %s: %s fibers; chi2/pixel %.3f; FWHM/median: Sci %.3f, largest deviation %.3f',spectrograph,ch,qa['n_fibers'],
                qa['chi2_per_pixel'],qa['fwhm_ratio_median_Sci'],qa['fwhm_guard_max_deviation'])
            if not qa['adopted']:LOG.warning('SP%s %s: reference LSF adopted: %s',spectrograph,ch,qa['fallback_reason'])
        block_timing=dict(total_seconds=time.perf_counter()-block_started,coefficient_seconds=coefficient_seconds,
            tensor_seconds=tensor_seconds,normal_seconds=sum(b['qa']['normal_seconds'] for b in blocks.values()),
            solve_seconds=sum(b['qa']['solve_seconds'] for b in blocks.values()),df_seconds=sum(b['qa']['df_seconds'] for b in blocks.values()))
        LOG.info('Block LSF timing (seconds): %s',block_timing)
        science=np.flatnonzero((np.char.strip(np.asarray(slit['telescope']).astype(str))=='Sci')&(slit['fibstatus']==0))
        lsf_row={int(v):j for j,v in enumerate(r.h['LSF_FIBERS'].data['input_row'])}
        if not set(map(int,science))<=set(lsf_row):raise ValueError('Preparation lacks adopted B survey LSFs for some Science fibers')
        LOG.info('Evaluating %s Science fibers from the global blocks',len(science))
        method='sky_block_centered' if centered else 'sky_block'
        sky,states,widths=evaluate_science(r,blocks,slit,science,lsf_row)
        # Sky fibers: telescope median model with the block R/Z surface at the fiber and the fiber's own survey B LSF.
        arm_rows=np.flatnonzero(np.isin(np.char.strip(np.asarray(slit['telescope']).astype(str)),[l for l in common.SKY_ARMS if l not in failed])&(slit['fibstatus']==0))
        _WORK['blocks']=blocks
        _WORK['arm_references']=survey_references(r.provenance,np.asarray(slit['fiberid'])[arm_rows],wave)
        arm=list(_mapped(_render_arm,arm_rows,jobs))
        for row,(state,spectrum) in zip(arm_rows,arm,strict=True):sky[row]=spectrum
        applied=np.concatenate([science,arm_rows])
        # Preserve the common compact schema and its coefficient-based diagnostic renderer.
        # A block product used as the seed brings its own block extensions; they are replaced too.
        remove={'FLUX','IVAR','MASK','LSF','SKY','LSF_FIBERS','LSF_COEF','LSF_KNOTS','LSF_META',
            'CAND_LSF_COEF','CAND_LSF_KNOTS','CAND_LSF_META','LSF_QA','FIT_LSF_HISTORY','SKYML_META',
            'BLOCK_LSF_META','BLOCK_LSF_COEF','BLOCK_SLIT_KNOTS','BLOCK_WAVE_KNOTS','SKY_FIBER_COEF'}
        product=fits.HDUList([x.copy() for x in r.h if x.name not in remove])
        for name,values in [('FLUX',flux.astype('f4')),('IVAR',ivar.astype('f4')),('MASK',mask.copy())]:
            image=fits.ImageHDU(values,name=name)
            image.header.update(r.h[name].header)
            product.append(image)
        product['FLUX'].data[applied]-=sky[applied]
        product['SLITMAP'].data['skyml_applied'][applied]=True
        lsf=np.array(r.h['LSF'].data,copy=True);lsf[science]=np.asarray(widths)
        for row,(state,_) in zip(arm_rows,arm,strict=True):lsf[row]=fwhm_grid(state,wave)
        product.append(fits.ImageHDU(lsf,header=r.h['LSF'].header,name='LSF'))
        product.append(fits.ImageHDU(sky,header=r.h['SKY'].header,name='SKY'))
        product.append(fits.BinTableHDU(Table(dict(input_row=science,fiberid=np.asarray(slit['fiberid'])[science])),name='LSF_FIBERS'))
        # Every block profile is the adopted one, so the candidate extensions repeat it.
        for prefix in ('','CAND_'):product.extend(lsf_hdus(prefix,states))
        qa=[]
        for i in science:
            for ch in FIT_CHANNELS:
                block=blocks[(int(slit['spectrographid'][i]),ch)]['qa']
                row=dict(unfitted_qa(ch,method),fiberid=int(slit['fiberid'][i]),input_row=int(i))
                row.update(accepted=bool(block['adopted']),converged=bool(block['adopted']),
                    reason=method if block['adopted'] else 'reference_fallback:'+block['fallback_reason'])
                qa.append(row)
        product.append(fits.BinTableHDU(Table(rows=qa),name='LSF_QA'))
        block_rows=[]
        for (sp,ch),block in blocks.items():
            block_rows.append(dict(spectrograph=sp,channel=ch,wave_degree=block['wave_degree'],
                slit_degree=3,offset_half_width=templates['Sci'].config['offset_half_width_angstrom'],**block['qa']))
        product.append(fits.BinTableHDU(Table(rows=block_rows),name='BLOCK_LSF_META'))
        product.append(fits.ImageHDU(np.stack([v['coef'] for v in blocks.values()]),name='BLOCK_LSF_COEF'))
        product.append(fits.ImageHDU(np.stack([v['slit_knots'] for v in blocks.values()]),name='BLOCK_SLIT_KNOTS'))
        product.append(fits.ImageHDU(np.stack([v['wave_knots'] for v in blocks.values()]),name='BLOCK_WAVE_KNOTS'))
        fiber_table=Table(rows=fiber_rows) if fiber_rows else Table(names=['input_row','fiberid','spectrograph','telescope','category','gaia_ratio',
            'coef','star_coef','status','reduced_chi2','usable','reason'],dtype=['i8','i8','i8','U8','U12','f8',('f8',(len(r.model('Sci').design_names),)),
            ('f8',(len(spline),)),'U24','f8','bool','U128'])
        product.append(fits.BinTableHDU(fiber_table,name='SKY_FIBER_COEF'))
        provenance=deepcopy(r.provenance)
        for label in common.SKY_ARMS:provenance['median_fits'][label]['failed']=label in failed
        if stale:  # the preparation's prediction used the misfit arm: no fallback took place
            diag=provenance.setdefault('prediction_diagnostics',{})
            bits=np.asarray(diag.get('reliability',[0]),np.int32)
            diag['reliability']=np.where(bits<0,bits,bits|rel.RELIABILITY_ARM_MISFIT).astype(np.int32)
        provenance['settings'].update(residual_max_angstrom=r.settings.residual_max_angstrom,
            residual_line_protection=r.settings.residual_line_protection)
        provenance.setdefault('residual_correction',{})['line_protection_velocities_km_s']=velocities
        provenance.update(block_timing=block_timing,input=str(input_path),method=method,preparation=str(seed_path) if seed_path else 'in-memory',preparation_stat=file_identity(seed_path) if seed_path else None,
            block_settings=dict(fitted_channels='RZ',blue_lsf='each Science fiber keeps its survey LSF from the preparation; B is not fitted',
                sky_fiber_blue_lsf='survey',offset_basis=offset_count,wave_basis=wave_count,slit_basis=slit_count,slit_degree=3,coordinate='SLITMAP.fiberid within spectrograph',
                wavelength_solution='input, unchanged',constraints='nonnegative, unit integral'+(', zero first moment' if centered else '; no centroid constraint')+' at all wavelength/slit control pairs',
                regularization=dict(offset_roughness=offset_roughness,wave_roughness=wave_roughness,slit_roughness=slit_roughness,reference_prior=reference_prior,
                    scaling='mean diagonal of native-IVAR data Hessian; coefficient second differences; prior target: projected Science median LSF'),
                fit_sky_fibers=fit_sky_fibers,
                sky_fiber_selection=dict(eligibility='io.eligible_fibers of the usable arms',clean_max_gaia_ratio=SKY_CLEAN_RATIO,
                    exclude_above_gaia_ratio=SKY_EXCLUDE_RATIO,gaia_ratio='Gaia G flux / observed G flux (GAIA extension of the preparation)',counts=counts),
                fiber_coefficients='clean: '+('individual full-component QP, fixed telescope-median LSF and O2 temperature' if fit_sky_fibers else 'fixed telescope-median component coefficients')
                +'; contaminated: Moon, Zodi and diffuse fixed at the telescope median, line families refitted, plus a nonnegative star spline that enters the block fit as a fixed term',
                star_spline=dict(knot_spacing_angstrom=STAR_KNOT_SPACING,basis_functions=len(spline),degree=3,sign='nonnegative',units='internal 1e14 scaling'),
                iteration=dict(max_block_fits=MAX_BLOCK_FITS,fwhm_tolerance=FWHM_TOLERANCE,
                    rule='contaminated fibers refitted with the block LSF at the fiber until the Sky-fiber FWHM changes by less than the tolerance'),
                fwhm_guard=dict(max_relative_deviation=FWHM_GUARD,
                    rule='block FWHM / median FWHM of the fiber telescope type (Sci, SkyE, SkyW) at every fiber and R/Z pixel of the spectrograph; beyond: reference fallback'),
                fit_weights='native observed IVAR and input/protected-line masks; 5 A trimmed channel edges',
                science_lsf='R/Z from supported SkyE/SkyW blocks; unsupported entire blocks use the projected Science-median reference',
                coverage_policy='channel-valid fibers only; >=2*slit_basis distinct positions; full slit rank and condition <=1000; '
                f'a used fiber among the {EDGE_FIBERS} outermost Sky fibers of the usable arms at each slit end; maximum gap <=2*maximum physical Sky-fiber gap of the usable arms; '
                'otherwise entire-block Science-median reference fallback; solver failures and the FWHM guard also use reference fallback',
                sky_fiber_model='SkyE/SkyW rows: telescope median decomposition rendered with the block R/Z surface at the fiber and the survey B LSF of the fiber; '
                'FLUX is a residual of the fibers that build the LSF and the median, not an independent test'),
            block_iterations=dict(history=history,converged=converged),
            block_code_sha256={p.name:common.sha256(p) for p in Path(__file__).parent.glob('*.py')},
            elapsed_seconds=time.perf_counter()-started)
        if execution_metadata is not None:provenance['cli_run']=deepcopy(execution_metadata)
        product.append(fits.ImageHDU(np.frombuffer(json.dumps(provenance,default=common._json).encode(),dtype='u1'),name='SKYML_META'))
        if 'reliability' in provenance.get('prediction_diagnostics',{}):
            set_prediction_reliability(product[0].header,int(np.asarray(provenance['prediction_diagnostics']['reliability']).ravel()[0]))
        product[0].header['SKYMETH']='skyml-block'; product[0].header['LSFCENT']=centered; product[0].header['BLOCKCH']='RZ'
        header=product[0].header
        for key,c in (('SKYNCLN','clean'),('SKYNCON','contaminated'),('SKYNEXC','excluded')):
            header[key]=(counts[c],f'block LSF Sky fibers: {c} (Gaia ratio)')
        header['BLKFITS']=(len(history),'block LSF fits (iterations)');header['BLKCONV']=(bool(converged),'block LSF settled')
        for (sp,ch),block in blocks.items():
            for label,code in FWHM_TYPES:
                for prefix,name,text in (('FWM','median','median'),('FWX','max_deviation','max |x-1| of')):
                    value=block['qa'][f'fwhm_ratio_{name}_{label}']
                    if np.isfinite(value):header[f'{prefix}{sp}{ch}{code}']=(round(value,5),f'SP{sp} {ch} {label}: {text} FWHM block/median')
        try:
            publish(lvmsframe_layout(product,output,input_path),output,0o644,overwrite=overwrite)
        finally:
            product.close();_WORK=None
    return output
