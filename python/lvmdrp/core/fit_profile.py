# -*- coding: utf-8 -*-
from copy import deepcopy as copy
import warnings
import inspect
import itertools
import numpy
import bottleneck as bn
from functools import wraps
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

from astropy.modeling.functional_models import Voigt1D, Lorentz1D, Moffat1D
from scipy import integrate, optimize, special
from scipy.signal import fftconvolve

from lvmdrp.core.plot import plt, create_subplots, plot_gradient_fit


fact = numpy.sqrt(2.0 * numpy.pi)

amp_fwhm = 2*numpy.sqrt(2*numpy.log(2))
skew_factor = numpy.sqrt(2 / numpy.pi)


def gaussians(pars, x, alpha=2, collapse=True):
    """Gaussian models for multiple components"""
    y = pars[0][:, None] * numpy.exp(-0.5 * numpy.abs((x[None, :] - pars[1][:, None]) / pars[2][:, None]) ** alpha) / (pars[2][:, None] * fact)
    if not collapse:
        return y
    return bn.nansum(y, axis=0)


def mexhat(radius, x, normalize_area=True):
    def _model(radius, x):
        return 2 * numpy.abs(numpy.sqrt(radius**2 - x**2))
    def _integral(radius, x):
        return 0.5 * (x * _model(radius, x) + radius**2*numpy.arcsin(x/radius))

    model = _model(radius, x)
    model = numpy.nan_to_num(model, nan=0.0)
    if normalize_area:
        return model / (2*_integral(radius, radius))
    return model

def fiber_profile(centroids, radii, x):
    '''
    semicircular profile: tophat over the unit circle collapsed along one dimension
    '''
    c = numpy.atleast_2d(centroids).T
    r = numpy.atleast_2d(radii).T
    x_ = numpy.atleast_2d(x)
    models = 2 * numpy.sqrt(r**2 - (x_ - c)**2)
    models = numpy.nan_to_num(models, nan=0.0)

    integrals = r**2*numpy.arcsin(1.0)
    models = models / (2*integrals)
    return models

def oversample(x, oversampling_factor):
    x = numpy.asarray(x)
    is_1d = x.ndim == 1

    if is_1d:
        x = x[:, None]  # shape: (nsamples, 1)

    nsamples, nfuncs = x.shape
    dx = numpy.gradient(x, axis=0) / 2.0  # shape: (nsamples, nfuncs)

    # Oversampling offsets
    sub_idx = numpy.arange(oversampling_factor)  # shape: (os,)
    offsets = (sub_idx + 0.5) / oversampling_factor - 0.5  # centered in each subinterval

    # Broadcast for oversampled grid
    x = x[:, :, None]  # shape: (nsamples, nfuncs, 1)
    dx = dx[:, :, None]  # same shape
    oversampled = x + offsets * dx * 2  # shape: (nsamples, nfuncs, os)

    # Reshape: stack oversampling axis next to sample axis
    oversampled = oversampled.transpose(0, 2, 1).reshape(-1, nfuncs)  # (nsamples * os, nfuncs)

    if is_1d:
        return oversampled.ravel()
    return oversampled

def pixelate(x, models, oversampling_factor):
    models_bins = models.reshape((models.shape[0], models.shape[1]//oversampling_factor, oversampling_factor))
    models_pixelated = bn.nanmean(models_bins, axis=2)
    return models_pixelated

def update_params(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        self._pars = self.pack_params(args[0])
        return func(self, *args, **kwargs)
    return wrapper


class IFUGradient(object):

    @classmethod
    def ifu_factors(cls, factors, fiber_groups, normalize=True):
        iid, fid = min(fiber_groups), max(fiber_groups)
        ifu = numpy.ones_like(fiber_groups, dtype="float")
        for spid in range(iid, fid+1):
            ifu[fiber_groups == spid] *= factors[spid-1]
        return ifu / bn.nanmean(ifu) if normalize else ifu

    @classmethod
    def ifu_gradient(cls, coeffs, x, y, normalize=True):
        ncoeffs = len(coeffs)
        order = int(numpy.sqrt(ncoeffs))

        G = numpy.zeros((x.size, ncoeffs))
        ij = itertools.product(range(order), repeat=2)
        for k, (i, j) in enumerate(ij):
            G[:, k] = x**i * y**j
        ifu = bn.nansum(G * numpy.asarray(coeffs)[None, :], axis=1)
        return ifu / bn.nanmean(ifu) if normalize else ifu

    @classmethod
    def ifu_joint_model(cls, coeffs, factors, x, y, fiber_groups, normalize=True, return_components=False):
        gradient_model = cls.ifu_gradient(coeffs=coeffs, x=x, y=y, normalize=normalize)
        factors_model = cls.ifu_factors(factors=factors, fiber_groups=fiber_groups, normalize=normalize)
        model = gradient_model * factors_model
        if normalize:
            model /= bn.nanmean(model)
        if return_components:
            return model, gradient_model, factors_model
        return model

    def _get_fixed_selection(self, coeffs_idx, factors_idx):
        fixed_coeffs = numpy.zeros_like(self._guess_coeffs, dtype="bool")
        fixed_factors = numpy.zeros_like(self._guess_factors, dtype="bool")
        fixed_coeffs[coeffs_idx] = True
        fixed_factors[factors_idx] = True
        return fixed_coeffs, fixed_factors

    def _pack_pars(self, coeffs=None, factors=None):
        _coeffs = numpy.where(self._fixed_coeffs, self._guess_coeffs, copy(coeffs or self._coeffs))
        _factors = numpy.where(self._fixed_factors, self._guess_factors, copy(factors or self._factors))
        return _coeffs.tolist(), _factors.tolist()

    def _unpack_pars(self, pars):
        _coeffs = numpy.where(self._fixed_coeffs, self._guess_coeffs, pars[:self._ncoeffs])
        _factors = numpy.where(self._fixed_factors, self._guess_factors, pars[self._ncoeffs:])
        return _coeffs, _factors

    def __init__(self, guess_coeffs, guess_factors, fixed_coeffs=None, fixed_factors=None):
        self._guess_coeffs = list(guess_coeffs)
        self._guess_factors = list(guess_factors)
        self._ncoeffs = len(self._guess_coeffs)
        self._nfactors = len(self._guess_factors)

        # this attributes should remain constant for each instance
        self._fixed_coeffs, self._fixed_factors = self._get_fixed_selection(coeffs_idx=fixed_coeffs or [], factors_idx=fixed_factors or [])

        # initialize parameters
        self._coeffs, self._factors = copy(self._guess_coeffs), copy(self._guess_factors)

    def __call__(self, x, y, fiber_groups, coeffs=None, factors=None):
        _coeffs, _factors = self._pack_pars(coeffs, factors)
        return self.ifu_joint_model(_coeffs, _factors, x, y, fiber_groups)

    def residuals(self, pars, x, y, z, fiber_groups, sigma=None):
        self._coeffs, self._factors = self._unpack_pars(pars)
        model = self(x, y, fiber_groups)
        return (model - z) / (1.0 if sigma is None else sigma)

    def fit(self, x, y, z, fiber_groups, sigma=None):
        guess = self._guess_coeffs + self._guess_factors
        bound_lower = len(self._guess_coeffs) * [-numpy.inf] + len(self._guess_factors) * [0.1]
        bound_upper = len(self._guess_coeffs) * [+numpy.inf] + len(self._guess_factors) * [1.0]
        results = optimize.least_squares(self.residuals, x0=guess, args=(x, y, z, fiber_groups), bounds=(bound_lower, bound_upper))
        self._coeffs, self._factors = self._unpack_pars(results.x)
        return results

    def plot(self, x, y, z, fiber_groups, slitmap, axs=None):
        if axs is None:
            _, axs = plt.subplots(1, 5, figsize=(14,3), sharex=True, sharey=True, layout="constrained")
        gradient_model = self.ifu_gradient(self._coeffs, x, y)
        factors_model = self.ifu_factors(self._factors, fiber_groups)
        plot_gradient_fit(slitmap, z, gradient_model=gradient_model, factors_model=factors_model, telescope="Sci", axs=axs)


class Profile1D:
    PARNAMES = ...

    def __call__(self, x):
        ...

    @classmethod
    def eval(cls, x, pars):
        instance = cls(pars, fixed={}, bounds={})
        return instance._pixelate(x)

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50):
        self._pars = pars
        self._fixed = fixed

        self._nprofiles = self._check_sizes()
        self._npars = len(self._pars)
        self._nfixed = len(self._fixed)
        self._ignore_nans = ignore_nans
        self._oversampling_factor = oversampling_factor

        # get guess and boundaries as requested by Scipy
        self._bounds = self._parse_boundaries(self._pars, bounds)
        self._guess = self._parse_guess(self._pars)
        self._guess = numpy.clip(self._guess, *self._bounds)
        self._valid_pars = self._check_valid(self._guess, self._bounds)
        self._nfitted = self._valid_pars.sum()


    def _oversample_x(self, x, oversampling_factor=None):
        return oversample(x, oversampling_factor or self._oversampling_factor)

    def _pixelate(self, x, models, oversampling_factor=None):
        return pixelate(x, models, oversampling_factor or self._oversampling_factor)

    def _to_list(self, x):
        return [x[name] for name in self.PARNAMES if name in x]

    def _check_sizes(self):
        pars_all = {}
        pars_all.update(self._pars)
        pars_all.update(self._fixed)

        pars_list = self._to_list(pars_all)
        par_sizes = numpy.asarray([par.size for par in pars_list], dtype="int")
        if (par_sizes[0] != par_sizes[1:]).any():
            raise ValueError(f"Incompatible free parameter sizes: {par_sizes}")
        return par_sizes[0]

    def _check_valid(self, guess, bounds):
        bounds_valid = ~numpy.isnan(bounds)
        lower_valid = bounds_valid[0].reshape((-1, self._nprofiles))
        upper_valid = bounds_valid[1].reshape((-1, self._nprofiles))
        if not lower_valid.all() and not self._ignore_nans:
            raise ValueError(f"Invalid values in lower bounds:\n  {bounds[0]}")
        if not upper_valid.all() and not self._ignore_nans:
            raise ValueError(f"Invalid values in upper bounds:\n  {bounds[1]}")

        guess_valid = numpy.isfinite(guess).reshape((-1, self._nprofiles))
        if not guess_valid.all() and not self._ignore_nans:
            raise ValueError(f"Invalid values in guess parameters:\n  {guess}")

        fixed_valid = numpy.ones_like(guess_valid, dtype="bool")
        if len(self._fixed) != 0:
            fixed_list = self._to_list(self._fixed)
            fixed_valid = numpy.isfinite(numpy.concatenate(fixed_list)).reshape((-1, self._nprofiles))
            if not fixed_valid.all() and not self._ignore_nans:
                raise ValueError(f"Invalid values in fixed parameters:\n  {self._fixed}")

        valid_pars = guess_valid.all(0) & lower_valid.all(0) & upper_valid.all(0) & fixed_valid.all(0)
        return valid_pars

    def _parse_guess(self, guess):
        guess_list = self._to_list(guess)
        guess = numpy.concatenate(guess_list)
        return guess

    def _parse_boundaries(self, pars, bounds):

        bounds_lower, bounds_upper = [], []
        _ = numpy.ones(self._nprofiles)
        def _set_boundaries(x, x_bound):
            kind, x_range = x_bound.get("kind"), x_bound.get("range")
            if kind == "relative":
                lower = x + x_range[0]
                upper = x + x_range[1]
            elif kind == "absolute":
                lower = _ * x_range[0]
                upper = _ * x_range[1]
            else:
                lower = _ * -numpy.inf
                upper = _ * +numpy.inf

            bounds_lower.append(lower)
            bounds_upper.append(upper)

        for name in pars:
            _set_boundaries(pars.get(name), bounds.get(name, {}))

        bounds_lower = numpy.concatenate(bounds_lower)
        bounds_upper = numpy.concatenate(bounds_upper)
        bounds = numpy.asarray([bounds_lower, bounds_upper])
        return bounds

    def _validate_uncertainties(self, sigma):
        sigma = sigma if sigma is not None else 1.0
        if numpy.isnan(sigma).any():
            raise ValueError(f"Errors have non-valid values: {sigma}")
        return sigma

    def _validate_pars_scales(self, scales):
        if scales is not None and not numpy.isfinite(scales).all():
            raise ValueError(f"Invalid values in `pars_scales`: {scales}. Expected finite values")
        if scales is None:
            scales = numpy.abs(numpy.concatenate([numpy.full_like(par, numpy.nanmean(par)) for _, par in self._pars.items()]))
            scales[(scales==0)|~numpy.isfinite(scales)] = 1.0
        return scales

    def _select_fitting_mode(self, mode, x, y, sigma, pars_scales, *args, **kwargs):
        selection = numpy.tile(self._valid_pars, self._npars)
        if mode == "lsq":
            result = optimize.least_squares(self.residuals, x0=self._guess[selection], bounds=self._bounds[:, selection], x_scale=pars_scales[selection], args=(x, y, sigma), **kwargs)
        elif mode == "custom_cost":
            args_ = (x, y, sigma) + args
            fun = getattr(self, "cost_function", None)
            if fun is None:
                raise ValueError(f"Invalid value for `fun`: {fun}. Expected a callable with signature '{inspect.signature(self.residuals)}'")
            result = optimize.minimize(fun, x0=self._guess[selection], bounds=self._bounds[:, selection].T, args=args_, **kwargs)
        return result

    def _calc_covariance(self, result):

        _ = numpy.full((self._nfitted,self._nfitted), numpy.nan)

        # TODO: there are some cases where the Jacobian is a dense matrix object when mode="custom_cost"
        J = result.jac
        H_inv = getattr(result, "hess_inv", None)
        if J.ndim == 1 and H_inv is None:
            return _
        elif J.ndim == 1:
            cov = H_inv.todense()
            return cov

        try:
            cov = numpy.linalg.inv(J.T @ J)
        except numpy.linalg.LinAlgError:
            try:
                cov = numpy.linalg.pinv(J.T @ J)
            except Exception as e:
                warnings.warn(f"while calculating variance with numpy.linalg.pinv: {e}")
                cov = numpy.full((self._nfitted,self._nfitted), numpy.nan)
        return cov

    def _parse_result(self, result=None):
        if result is None:
            mask = self.pack_params(numpy.ones(self._nfitted, dtype="bool"))
            pars = self.pack_params(numpy.full(self._nfitted, numpy.nan))
            errs = self.pack_params(numpy.full(self._nfitted, numpy.nan))
            cov = numpy.full((self._nfitted,self._nfitted), numpy.nan)
            return mask, pars, errs, cov

        cov = self._calc_covariance(result)
        pars = result.x
        errs = numpy.sqrt(numpy.diag(cov))
        mask = getattr(result, "active_mask", numpy.zeros_like(pars)) != 0
        selection = numpy.tile(self._valid_pars, self._npars)
        mask |= pars <= self._bounds[0, selection]
        mask |= pars >= self._bounds[1, selection]
        # mask |= pars == self._guess[selection]
        pars[mask] = numpy.nan
        errs[mask] = numpy.nan

        mask = self.pack_params(mask)
        pars = self.pack_params(pars)
        errs = self.pack_params(errs)
        return mask, pars, errs, cov

    def unpack_params(self):
        params = [self._pars.get(name, self._fixed.get(name, None)) for name in self.PARNAMES]
        return params

    def pack_params(self, pars):
        params = {name: numpy.full(self._nprofiles, numpy.nan) for name in self._pars}
        for i, name in enumerate(self._pars.keys()):
            params[name][self._valid_pars] = pars[i*self._nfitted:(i+1)*self._nfitted]
        return params

    @update_params
    def residuals(self, pars, x, y, sigma, *args, **kwargs):
        model = self(x)
        return (model - y) / sigma

    @update_params
    def cost_function(self, pars, x, y, sigma, readnoise, collapse=True):
        rn_sq = readnoise ** 2
        model = self(x)
        loglik = (y + rn_sq) * numpy.log(model + rn_sq) - model
        if collapse:
            # print(f"{readnoise = }")
            # print(f"{y = }")
            # print(f"{sigma = }")
            # print(f"{model = }")
            # print(f"{loglik = }")
            return numpy.nansum(loglik)
        return loglik


    def fit(self, x, y, sigma, *args, pars_scales=None, mode="lsq", **kwargs):

        sigma_ = self._validate_uncertainties(sigma)
        pars_scales_ = self._validate_pars_scales(pars_scales)

        try:
            result = self._select_fitting_mode(mode, x, y, sigma_, pars_scales_, *args, **kwargs)
        except Exception as e:
            warnings.warn(f"{e}")
            warnings.warn("data points:")
            warnings.warn(f"  {x       = }")
            warnings.warn(f"  {y       = }")
            warnings.warn(f"  {sigma_  = }")
            warnings.warn(f"  {self(x) = }")
            warnings.warn("current parameters:")
            warnings.warn(f"  guess       = {self._guess}")
            warnings.warn(f"  lower bound = {self._bounds[0]}")
            warnings.warn(f"  upper bound = {self._bounds[1]}")
            self._mask, self._pars, self._errs, self._cov = self._parse_result()
            return

        self._mask, self._pars, self._errs, self._cov = self._parse_result(result)

    def plot_residuals(self, x, y=None, sigma=None, mask=None, axs=None):
        residuals = None
        model = self(x)
        if y is not None and sigma is not None:
            residuals = (model - y) / sigma
        elif y is not None:
            residuals = model - y
        if residuals is None:
            return

        if axs is None:
            _, ax = create_subplots(to_display=True, figsize=(15,5), layout="constrained")
            axs = {"res": ax}
        elif isinstance(axs, plt.Axes):
            axs = {"res": axs}
        elif isinstance(axs, dict) and "mod" in axs and "res" not in axs:
            axs["mod"].tick_params(labelbottom=False)

            ax_divider = make_axes_locatable(axs["mod"])
            ax_res = ax_divider.append_axes("bottom", size="30%", pad="5%")
            ax_res.sharex(axs["mod"])
            axs["res"] = ax_res
        elif isinstance(axs, dict) and "res" in axs:
            pass

        axs["res"].axhline(ls="--", lw=1, color="0.2")
        axs["res"].axhline(-1.0, ls=":", lw=1, color="0.2")
        axs["res"].axhline(+1.0, ls=":", lw=1, color="0.2")
        if mask is not None:
            axs["res"].vlines(x[mask], *axs["res"].get_ylim(), lw=1, color="0.7", alpha=0.5, zorder=-1)
        axs["res"].step(x, residuals, lw=1, color="tab:blue", where="mid")
        return axs

    def plot(self, x, y=None, sigma=None, mask=None, axs=None):
        if axs is None:
            _, axs = create_subplots(to_display=True, figsize=(15,7), layout="constrained")
        if not isinstance(axs, dict) or "mod" not in axs:
            axs = {"mod": axs}

        model, model_os, x_os = self(x, return_all=True)

        if y is not None and sigma is not None:
            axs["mod"].errorbar(x, y, yerr=sigma, fmt=".-", ms=7, mew=0, lw=1, elinewidth=1, mfc="tab:red", color="0.2", ecolor="0.2")
        elif y is not None:
            axs["mod"].step(x, y, lw=1, color="0.2", where="mid")

        if any(axs["mod"].get_lines()):
            ylims = axs["mod"].get_ylim()
        else:
            ylims = None

        if mask is not None:
            axs["mod"].vlines(x[mask], *ylims, lw=1, color="0.7", alpha=0.5, zorder=-1)

        axs["mod"].step(x, model, lw=1, color="tab:blue", where="mid")
        axs["mod"].plot(x_os, model_os, "--", lw=1, color="tab:blue", alpha=0.5)

        if ylims is not None:
            axs["mod"].set_ylim(*ylims)

        self.plot_residuals(x, y, sigma, mask, axs=axs)
        return axs


class MexHatGaussians(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas",
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50, fiber_radius=1.4):
        super().__init__(pars, fixed, bounds, ignore_nans=ignore_nans, oversampling_factor=oversampling_factor)

        self._fiber_radius = fiber_radius

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas = self.unpack_params()

        of = self._oversampling_factor
        x_os = self._oversample_x(x, oversampling_factor=of)
        dx_os = x_os[1] - x_os[0]

        # since the fiber profile has a fixed projected radius, I'm using this as the convolution kernel
        x_kernel = numpy.arange(0, 2*self._fiber_radius + dx_os, dx_os)
        kernel = fiber_profile(centroids=self._fiber_radius, radii=self._fiber_radius, x=x_kernel)
        psfs = gaussians((counts, centroids, sigmas), x_os, alpha=2.0, collapse=False)

        models_os = fftconvolve(psfs, kernel, mode="same", axes=1)
        models_os /= integrate.trapezoid(models_os, x_os, axis=1)[:, None]
        models_os *= counts[:, None]

        # pixelate models
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models


class TopHatGaussians(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas"
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50, fiber_radius=1.2):
        super().__init__(pars, fixed, bounds, ignore_nans=ignore_nans, oversampling_factor=oversampling_factor)

        self._fiber_radius = fiber_radius

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas = self.unpack_params()

        x_os = self._oversample_x(x)

        width = int(2 * self._fiber_radius * self._oversampling_factor)
        gaussians_ = gaussians((counts, centroids, sigmas), x_os, collapse=False)
        tophats = numpy.ones((counts.size, width)) / width
        models_os = fftconvolve(gaussians_, tophats, mode="same", axes=1)

        # pixelate models
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models


class NormalGaussians(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas"
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50, alpha=2.3):
        super().__init__(pars, fixed, bounds, ignore_nans=ignore_nans, oversampling_factor=oversampling_factor)

        self._alpha = alpha

    def __call__(self, x, collapse=True, return_all=False):
        pars = self.unpack_params()

        x_os = self._oversample_x(x)
        models_os = gaussians(pars, x_os, alpha=self._alpha, collapse=False)
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models


class SkewedGaussians(Profile1D):

    PARNAMES = (
        "counts",    # Integral of the gaussian
        "centroids", # Mode
        "sigmas",    # Standard deviation
        "alphas"     # Shape parameter (not to be confused with skewness)
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50):
        super().__init__(pars, fixed, bounds, ignore_nans=ignore_nans, oversampling_factor=oversampling_factor)

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas, alphas = self.unpack_params()
        # convert to PDF parameters
        deltas = self._deltas(alphas)
        scales = self._sigma_to_scale(sigmas, deltas)
        locations = self._centroid_to_location(centroids, scales, alphas, deltas)

        # evaluate PDF shape
        x_os = self._oversample_x(x)
        shape = self._skewed_gaussian_shapes(x_os, locations, scales, alphas)
        # calculate normalization
        norms = numpy.trapezoid(shape, x_os, axis=1)

        models_os = counts[:, numpy.newaxis] * shape / norms[:, numpy.newaxis]
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models

    def _deltas(self, alphas):
        return alphas / numpy.sqrt(1 + alphas**2)

    def _m0(self, alphas, deltas):
        return skew_factor * deltas - (1-numpy.pi*0.25)*(skew_factor*deltas)**3/(1-2/numpy.pi*deltas**2) - numpy.sign(alphas)*0.5*numpy.exp(-2*numpy.pi/numpy.abs(alphas))


    def _centroid_to_location(self, centroids, scales, alphas, deltas):
        m0 = self._m0(alphas, deltas)
        return centroids - m0*scales


    def _sigma_to_scale(self, sigmas, deltas):
        denom = numpy.sqrt(1 - (2 * deltas**2) / numpy.pi)
        return sigmas / denom

    def _skewed_gaussian_shapes(self, x, locations, scales, alphas):
        z = (x[numpy.newaxis, :] - locations[:, numpy.newaxis]) / scales[:, numpy.newaxis]
        return numpy.exp(-0.5 * z**2) * (1 + special.erf(alphas[:, numpy.newaxis] * z / numpy.sqrt(2)))


class PolyGaussians(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas",
        "a",
        "b",
        "c",
        "d"
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50):
        super().__init__(pars, fixed, bounds, ignore_nans, oversampling_factor=oversampling_factor)

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas, a, b, c, d = self.unpack_params()

        x_os = self._oversample_x(x)
        gauss = gaussians((counts, centroids, sigmas), x_os, collapse=False)
        poly = a[:,None] + b[:,None]*x_os[None,:] + c[:,None]*x_os[None,:]**2 + d[:,None]*x_os[None,:]**3
        models_os = gauss + poly
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models


class Moffats(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas",
        "betas"
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50):
        super().__init__(pars, fixed, bounds, ignore_nans, oversampling_factor=oversampling_factor)

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas, betas = self.unpack_params()

        x_os = self._oversample_x(x)
        moffats_ = numpy.asarray([Moffat1D(1.0, centroid, sigma, beta)(x_os) for centroid, sigma, beta in zip(centroids, sigmas, betas)])
        norms = integrate.trapezoid(moffats_, x_os, axis=1)

        models_os = counts[:, None] * moffats_ / norms[:, None]
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models

class Lorentzs(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas"
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50):
        super().__init__(pars, fixed, bounds, ignore_nans=ignore_nans, oversampling_factor=oversampling_factor)

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas = self.unpack_params()
        fwhms = sigmas * 2.354

        x_os = self._oversample_x(x)
        models_os = [count * Lorentz1D(2/(numpy.pi*fwhm), centroid, fwhm)(x_os) for count, centroid, fwhm in zip(counts, centroids, fwhms)]
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models

class Voigts(Profile1D):

    PARNAMES = (
        "counts",
        "centroids",
        "sigmas_l",
        "sigmas_g"
    )

    def __init__(self, pars, fixed, bounds, ignore_nans=True, oversampling_factor=50):
        super().__init__(pars, fixed, bounds, ignore_nans, oversampling_factor=oversampling_factor)

    def __call__(self, x, collapse=True, return_all=False):
        counts, centroids, sigmas_l, sigmas_g = self.unpack_params()
        fwhms_l = sigmas_l * 2.354
        fwhms_g = sigmas_g * 2.354

        x_os = self._oversample_x(x)
        models_os = [count * Voigt1D(centroid, 2/(numpy.pi*fwhm_l), fwhm_l, fwhm_g, method="Scipy")(x) for count, centroid, fwhm_l, fwhm_g in zip(counts, centroids, fwhms_l, fwhms_g)]
        models = self._pixelate(x_os, models_os)

        if return_all:
            if collapse:
                return bn.nansum(models, 0), bn.nansum(models_os, 0), x_os
            return models, models_os, x_os
        if collapse:
            return bn.nansum(models, 0)
        return models


PROFILES = {
    "mexhat": MexHatGaussians,
    "tophat": TopHatGaussians,
    "normal": NormalGaussians,
    "skewed": SkewedGaussians,
    "poly": PolyGaussians,
    "moffat": Moffats,
    "lorentz": Lorentzs,
    "voigt": Voigts}


class fit_profile1D(object):
    def __init__(self, par, func, guess_par=None, args=None):
        self._par = par
        self._func = func
        self._guess_par = guess_par
        self._args = args

    def __call__(self, x):
        return self._func(x)

    def fix_guess(self, bounds):
        guess = numpy.asarray(self._par)
        bounds = numpy.asarray(bounds)

        guess = numpy.clip(guess, *bounds)
        return guess

    def getPar(self):
        return self._par

    def res(self, par, x, y, sigma=1.0):
        self._par = par
        return (y - self(x)) / sigma


    def fit(
        self,
        x,
        y,
        sigma=1.0,
        p0=None,
        bounds=(-numpy.inf, numpy.inf),
        ftol=1e-8,
        xtol=1e-8,
        maxfev=9999,
        solver="trf",
        loss="linear"
    ):
        if numpy.isnan(sigma).any():
            raise ValueError(f"Errors have non-valid values: {sigma}")
        if p0 is None and p0 is not False and self._guess_par is not None:
            self._guess_par(x, y)

        p0 = self.fix_guess(bounds)
        n = len(p0)

        # if numpy.any(numpy.isnan(p0)):
        #     raise ValueError(f"Invalid values in guess parameters:\n  {p0}")
        if numpy.any(numpy.isnan(bounds[0])):
            raise ValueError(f"Invalid values in lower bounds:\n  {bounds[0]}")
        if numpy.any(numpy.isnan(bounds[1])):
            raise ValueError(f"Invalid values in lower bounds:\n  {bounds[1]}")

        try:
            model = optimize.least_squares(
                self.res, x0=p0, bounds=bounds, args=(x, y, sigma), max_nfev=maxfev, ftol=ftol, xtol=xtol,
                method=solver, loss=loss)
        except Exception as e:
            warnings.warn(f"{e}")
            warnings.warn("data points:")
            warnings.warn(f"  {x       = }")
            warnings.warn(f"  {y       = }")
            warnings.warn(f"  {sigma   = }")
            warnings.warn(f"  {self(x) = }")
            warnings.warn("current parameters:")
            warnings.warn(f"  guess       = {p0}")
            warnings.warn(f"  lower bound = {bounds[0]}")
            warnings.warn(f"  upper bound = {bounds[1]}")
            self._par = numpy.full(n, numpy.nan)
            self._cov = numpy.full((n,n), numpy.nan)
            self._err = numpy.full(n, numpy.nan)
            self._mask = numpy.ones(self._par.size, dtype="bool")
            return

        self._par = model.x
        try:
            self._cov = numpy.linalg.inv(model.jac.T @ model.jac)
        except numpy.linalg.LinAlgError:# as e:
            # warnings.warn(f"while calculating covariance matrix: {e}. Trying numpy.linalg.pinv")
            try:
                self._cov = numpy.linalg.pinv(model.jac.T @ model.jac)
            except Exception as e:
                warnings.warn(f"while calculating variance with numpy.linalg.pinv: {e}")
                self._cov = numpy.full((n,n), numpy.nan)

        self._err = numpy.sqrt(numpy.diag(self._cov))

        self._mask = model.active_mask!=0
        self._par[self._mask] = numpy.nan
        self._err[self._mask] = numpy.nan

    def plot_residuals(self, x, y=None, sigma=None, mask=None, axs=None):
        residuals = None
        if y is not None and sigma is not None:
            residuals = (self(x) - y) / sigma
        elif y is not None:
            residuals = self(x) - y
        if residuals is None:
            return

        if axs is None:
            _, ax = create_subplots(to_display=True, figsize=(15,5), layout="constrained")
            axs = {"res": ax}
        elif isinstance(axs, plt.Axes):
            axs = {"res": axs}
        elif isinstance(axs, dict) and "mod" in axs and "res" not in axs:
            axs["mod"].tick_params(labelbottom=False)

            ax_divider = make_axes_locatable(axs["mod"])
            ax_res = ax_divider.append_axes("bottom", size="20%", pad="5%")
            ax_res.sharex(axs["mod"])
            axs["res"] = ax_res
        elif isinstance(axs, dict) and "res" in axs:
            pass

        axs["res"].axhline(ls="--", lw=1, color="0.2")
        axs["res"].axhline(-1.0, ls=":", lw=1, color="0.2")
        axs["res"].axhline(+1.0, ls=":", lw=1, color="0.2")
        axs["res"].step(x, residuals, lw=1, color="tab:blue", where="mid")
        axs["res"].vlines(x[mask], *axs["res"].get_ylim(), lw=1, color="0.7", alpha=0.5, zorder=-1)
        return axs

    def plot(self, x, y=None, sigma=None, mask=None, axs=None):
        if axs is None:
            _, axs = create_subplots(to_display=True, figsize=(15,7), layout="constrained")
        if not isinstance(axs, dict) or "mod" not in axs:
            axs = {"mod": axs}

        model = self(x)

        if y is not None and sigma is not None:
            axs["mod"].errorbar(x, y, yerr=sigma, fmt=".-", ms=7, mew=0, lw=1, elinewidth=1, mfc="tab:red", color="0.2", ecolor="0.2")
        elif y is not None:
            axs["mod"].step(x, y, lw=1, color="0.2", where="mid")

        if any(axs["mod"].get_lines()):
            ylims = axs["mod"].get_ylim()
        else:
            ylims = None

        if mask is not None:
            axs["mod"].vlines(x[mask], *ylims, lw=1, color="0.7", alpha=0.5, zorder=-1)

        axs["mod"].step(x, model, lw=1, color="tab:blue", where="mid")
        if ylims is not None:
            axs["mod"].set_ylim(*ylims)

        self.plot_residuals(x, y, sigma, mask, axs=axs)
        return axs


class Gaussian(fit_profile1D):
    def _profile(self, x):
        x_os = oversample(x, oversampling_factor=100)
        self._par[2] = abs(self._par[2])
        model = numpy.exp(-0.5 * ((x_os - self._par[1]) / abs(self._par[2])) ** 2) / (fact * abs(self._par[2]))
        model = pixelate(x_os, models=self._par[0] * model[None, :], oversampling_factor=100)[0]
        return model

    def _guess_par(self, x, y):
        sel = numpy.isfinite(y)
        dx = bn.nanmedian(x[1:] - x[:-1])
        self._par[0] = bn.nansum(y[sel])
        self._par[1] = bn.nansum(x[sel] * y[sel]) / self._par[0]
        self._par[2] = numpy.sqrt(
            bn.nansum((y[sel] * (x[sel] - self._par[1]) ** 2)) / self._par[0]
        )
        self._par[0] *= dx

    def __init__(self, par):
        fit_profile1D.__init__(self, par, self._profile, self._guess_par)


class Gaussian_const(fit_profile1D):
    def _profile(self, x):

        counts = numpy.atleast_1d(self._par[0])
        centroids = numpy.atleast_1d(self._par[1])
        sigmas = numpy.atleast_1d(self._par[2])

        x_os = oversample(x, oversampling_factor=self._oversampling_factor)
        dx_os = x_os[1] - x_os[0]

        x_kernel = numpy.arange(0, 2*self._fiber_radius + dx_os, dx_os)
        kernel = fiber_profile(centroids=self._fiber_radius, radii=self._fiber_radius, x=x_kernel)
        psfs = gaussians((counts, centroids, sigmas), x_os, alpha=2.0, collapse=False)

        model_os = fftconvolve(psfs, kernel, mode="same", axes=1)
        model_os /= integrate.trapezoid(model_os, x_os, axis=1)[:, None]
        model_os *= counts
        model_os += self._par[3]

        model = pixelate(x_os, models=model_os, oversampling_factor=self._oversampling_factor)[0]
        return model

    def _guess_par(self, x, y):
        sel = numpy.isfinite(y)
        dx = bn.nanmedian(x[1:] - x[:-1])
        ymin = bn.nanmin(y[sel])
        self._par[0] = bn.nansum(y[sel] - ymin)
        self._par[1] = bn.nansum(x[sel] * (y[sel] - ymin)) / self._par[0]
        self._par[2] = numpy.sqrt(
            bn.nansum(((y[sel] - ymin) * (x[sel] - self._par[1]) ** 2)) / (self._par[0])
        )
        self._par[3] = ymin
        self._par[0] *= dx

    def __init__(self, par, oversampling_factor=100, fiber_radius=0.01):
        fit_profile1D.__init__(self, par, self._profile, self._guess_par)

        self._oversampling_factor = oversampling_factor
        self._fiber_radius = fiber_radius if fiber_radius >= (1 / oversampling_factor) else (1 / oversampling_factor)


class Gaussians(fit_profile1D):
    def _profile(self, x):
        pars = numpy.split(self._par, 3)
        return gaussians(pars, x)

    def __init__(self, par):
        fit_profile1D.__init__(self, par, self._profile)


class Gaussians_width(fit_profile1D):
    def _profile(self, x):
        args = numpy.split(self._args, 2)
        pars = [args[0], args[1], self._par]
        return gaussians(pars, x)

    def __init__(self, par, args):
        fit_profile1D.__init__(self, par, self._profile, args=args)


def gaussian(p, x):
    return (
        abs(p[0]) * numpy.exp(-0.5 * ((x - p[1]) / abs(p[2])) ** 2) / (fact * abs(p[2]))
    )


