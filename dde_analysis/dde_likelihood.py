"""
dde_likelihood.py

Subclass of LikelihoodClass that injects the Union3 DDE spectral
tilt template from Garza et al. 2026 (arXiv:2601.00767) into the
emulator prediction before the likelihood is evaluated.

The injection happens on the native Mpc/h k-grid, before rebinning
to km/s units, as recommended by Simeon Bird.
"""

import numpy as np
from lyaemu.likelihood import LikelihoodClass
from lyaemu import flux_power
from .template import make_template_interpolator


class DDELikelihood(LikelihoodClass):
    """
    Identical to LikelihoodClass except get_predicted multiplies
    the emulator flux power by the Union3 DDE template T(k, z, epsilon)
    before rebinning to km/s units.

    Parameters
    ----------
    epsilon : float
        Template amplitude. 0 = LCDM, 1 = full Union3 DDE prediction.
    garza_cov_boost : float or None
        If set, inflate covariance for eBOSS k bins below the Garza template
        k_min by this factor on the diagonal (via C' = D C D).
    All other arguments passed directly to LikelihoodClass.
    """

    def __init__(self, *args, epsilon=1.0, garza_cov_boost=None, **kwargs):
        self.epsilon = epsilon
        self.garza_cov_boost = garza_cov_boost
        self._boosted_full_cov = None
        self.template_fn = make_template_interpolator()
        super().__init__(*args, **kwargs)
        if garza_cov_boost is not None:
            from .boss_cov_garza_boost import (
                boost_garza_noverlap_covariance,
                load_boss_dr14_full_covariance,
            )
            cov, kf, _z, nz, _nk = load_boss_dr14_full_covariance()
            boosted, _ = boost_garza_noverlap_covariance(
                cov, kf, nz, boost_factor=garza_cov_boost
            )
            self._boosted_full_cov = boosted
            self.precompute_inverse_cov()

    def get_BOSS_error(self, zbin):
        """Optionally use Garza no-overlap covariance inflation."""
        if self._boosted_full_cov is None:
            return super().get_BOSS_error(zbin)
        sdssz = self.sdss.get_redshifts()
        sdssz = sdssz[(sdssz <= self.max_z) * (sdssz >= self.min_z)]
        np.testing.assert_allclose(sdssz, self.zout, atol=1.0e-16)
        if zbin < 0:
            nuse = sdssz.shape[0]
            nk = self.kf.shape[0]
            return self._boosted_full_cov[: nuse * nk, : nuse * nk]
        ii = np.where(
            (self.sdss.redshifts < sdssz[zbin] + 0.01)
            * (self.sdss.redshifts > sdssz[zbin] - 0.01)
        )
        rr = (np.min(ii), np.max(ii) + 1)
        return self._boosted_full_cov[rr[0] : rr[1], rr[0] : rr[1]]

    def get_predicted(self, params):
        """
        Override get_predicted to inject the DDE template on the
        native Mpc/h k-grid before rebinning to km/s.
        """
        # ── Step 1: replicate parent mean flux logic ──────────────────────
        nparams = params
        if self.mf_slope:
            from lyaemu import mean_flux as mflux
            tau0_fac = mflux.mean_flux_slope_to_factor(
                self.zout, params[0]
            )
            nparams = params[1:]
        else:
            tau0_fac = None

        # Keep only parameters used by the GP emulator:
        #   [tau0, ns, Ap, herei, heref, alphaq, hub, omegamh2, hireionz, bhfeedback]
        # If full likelihood parameters are passed (including nuisance terms),
        # drop trailing nuisance values before calling gpemu.predict.
        n_gp = len(self.emulator.mf.dense_param_names) + len(self.emulator.param_names)
        if np.size(nparams) > n_gp:
            nparams = np.asarray(nparams)[:n_gp]

        # ── Step 2: get raw GP prediction in Mpc/h units ─────────────────
        predicted_nat, std_nat = self.gpemu.predict(
            np.array(nparams).reshape(1, -1),
            tau0_factors=tau0_fac
        )

        # ── Step 3: get h and omega_m from parameter vector ───────────────
        ndense = len(self.emulator.mf.dense_param_names)
        hindex = ndense + self.emulator.param_names["hub"]
        omindex = ndense + self.emulator.param_names["omegamh2"]
        h = nparams[hindex]
        omega_m = nparams[omindex] / h**2

        # ── Step 4: inject DDE template on native Mpc/h k-grid ───────────
        n_z = len(self.zout)
        n_k = len(self.gpemu.kf)

        pred = predicted_nat[0].reshape(n_z, n_k).copy()
        std  = std_nat[0].reshape(n_z, n_k).copy()

        for i, z in enumerate(self.zout):
            # Convert k from h/Mpc to s/km:
            # k [s/km] = k [h/Mpc] * h / (H(z)/(1+z) [km/s/Mpc])
            Hz_over_H0 = np.sqrt(omega_m * (1+z)**3 + (1 - omega_m))
            Hz_kms_mpc = h * 100.0 * Hz_over_H0
            k_kms = self.gpemu.kf * h / (Hz_kms_mpc / (1+z))

            T = self.template_fn(k_kms, z, epsilon=self.epsilon)
            pred[i] *= T
            std[i]  *= T

        # ── Step 5: rebin to km/s units (same as parent) ─────────────────
        okf, predicted_kms = flux_power.rebin_power_to_kms(
            kfkms=self.kf,
            kfmpc=self.gpemu.kf,
            flux_powers=pred.reshape(1, -1)[0],
            zbins=self.zout,
            omega_m=omega_m
        )
        _, std_kms = flux_power.rebin_power_to_kms(
            kfkms=self.kf,
            kfmpc=self.gpemu.kf,
            flux_powers=std.reshape(1, -1)[0],
            zbins=self.zout,
            omega_m=omega_m
        )

        return okf, predicted_kms, std_kms
