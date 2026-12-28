"""Reconstruct block LSFs and individual Sky-fiber spectral fits in memory."""
import numpy as np
from lvmskyml.subtraction.reconstruction import SkyMLReconstructor
from lvmskyml.subtraction.pipeline import render, FACTOR
from lvmskyml.subtraction.block.lsf import evaluate_block, star_spline, survey_references


def load_lsf_blocks(hdus):
    """Read recorded blocks and support decisions without loading spectral models."""
    blocks={}
    for i,row in enumerate(hdus['BLOCK_LSF_META'].data):
            blocks[(int(row['spectrograph']),str(row['channel']))]=dict(
                coef=np.asarray(hdus['BLOCK_LSF_COEF'].data[i],float),
                slit_knots=np.asarray(hdus['BLOCK_SLIT_KNOTS'].data[i],float),
                wave_knots=np.asarray(hdus['BLOCK_WAVE_KNOTS'].data[i],float),
                wave_degree=int(row['wave_degree']),qa=dict(status=str(row['status']),centered=bool(row['centered']) if 'centered' in row.array.names else True,
                    adopted=bool(row['adopted']) if 'adopted' in row.array.names else True,
                    fallback_reason=str(row['fallback_reason']) if 'fallback_reason' in row.array.names else ''))
    return blocks


class SkyBlockReconstructor(SkyMLReconstructor):
    def __init__(self,path,cframe=None):
        super().__init__(path,cframe)
        self.blocks=load_lsf_blocks(self.h)

    def global_state(self,fiberid):
        """R/Z block surfaces at this physical fiber; B is the survey LSF of the fiber.

        A Sky fiber of a product without ``block_settings.sky_fiber_blue_lsf`` has its telescope's median B LSF.
        """
        data=self.h['SLITMAP'].data
        row=np.flatnonzero(data['fiberid']==fiberid)
        if len(row)!=1:raise ValueError('Unknown physical fiber ID')
        row=int(row[0]);science=np.flatnonzero(self.h['LSF_FIBERS'].data['input_row']==row)
        if len(science):base=self.state('',int(science[0]))
        else:
            label=str(data['telescope'][row]).strip()
            if label not in self.labels or label=='Sci':raise ValueError('Fiber has no stored B LSF')
            base=self.state('MED_',self.labels.index(label))
            if 'sky_fiber_blue_lsf' in self.provenance.get('block_settings',{}):
                base=survey_references(self.provenance,[fiberid],self.wave)[int(fiberid)]
        return evaluate_block(base,self.blocks,data['spectrographid'][row],fiberid)

    def arm_state(self,fiberid,label):
        """The LSF used for this Sky fiber's SKY row (see ``global_state``)."""
        return self.global_state(fiberid)

    def sky_fiber(self,fiberid):
        rows=self.h['SKY_FIBER_COEF'].data
        rows=rows[rows['fiberid']==fiberid]
        if len(rows)!=1:raise ValueError('Fiber was not selected for the Sky-only fit')
        row=rows[0];i=int(row['input_row']);label=str(row['telescope'])
        if 'usable' in rows.dtype.names and not row['usable']:
            raise ValueError('Sky-fiber component fit is unavailable: '+str(row['reason']))
        total,components,_=render(self.model(label),row['coef'],self.global_state(fiberid))
        if 'star_coef' in rows.dtype.names and np.any(row['star_coef']):  # contaminated fiber: its Gaia star term
            spacing=self.provenance['block_settings']['star_spline']['knot_spacing_angstrom']
            components=dict(components,star=np.asarray(row['star_coef'],float)@star_spline(self.wave,spacing))
            total=total+components['star']
        valid=(self.mask[i]==0)&(self.ivar[i]>0)&np.isfinite(self.observed[i])&~self.h['MED_FIT_MASK'].data.astype(bool)
        sigma=np.divide(1,np.sqrt(np.maximum(self.ivar[i],0)),out=np.full(len(self.wave),np.nan),where=self.ivar[i]>0)
        return dict(observed=self.observed[i],model=total/FACTOR,components={k:v/FACTOR for k,v in components.items()},
            sigma=sigma,valid=valid,input_row=i,telescope=label)
