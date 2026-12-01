"""CAPPIBARAS adapters for the FIREFLY stellar-age CAP stacks."""
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.io import fits

from Models.OldModules.SHMRs import Kravtsov2018
from Models.Papers.Coulton2024 import MapData as ACTDR6MapData
from Models.Papers.RiedGuachalla2025 import TargetData as CatalogDistributions
from Models.Papers.Popik2026 import CAP as PopikCAP


AGE_WEIGHTS = ("lightW", "massW")
POPULATIONS = ("young", "old")


def sample_prefix(mass_bin, age_weight, population):
    # Zero-based run index; one-based NPZ index.
    if mass_bin not in range(3) or age_weight not in AGE_WEIGHTS or population not in POPULATIONS:
        raise ValueError(f"Invalid sample: {mass_bin}, {age_weight}, {population}")
    return f"{age_weight}_{population}_bin{int(mass_bin)+1}"


class Measurement:
    def __init__(self, profile_file, mass_bin, age_weight, population, **kwargs):
        prefix = sample_prefix(mass_bin, age_weight, population)
        with np.load(Path(profile_file).expanduser(), allow_pickle=False) as d:
            if d["cap_unit"].item() != "y arcmin^2":
                raise ValueError("Expected integrated Compton-y in arcmin^2")
            R = np.asarray(d["radii_arcmin"], dtype=float)
            y = np.asarray(d[f"{prefix}_mean"], dtype=float)
            cov = np.asarray(d[f"{prefix}_cov"], dtype=float)
        if (R.ndim != 1 or R.size == 0 or not np.all(np.isfinite(R))
                or np.any(R <= 0) or np.any(np.diff(R) <= 0)):
            raise ValueError("Invalid CAP radii")
        if y.shape != R.shape or cov.shape != (R.size, R.size):
            raise ValueError(f"{prefix}: inconsistent profile/covariance shapes")
        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(cov)):
            raise ValueError(f"{prefix}: nonfinite profile/covariance")
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=0):
            raise ValueError(f"{prefix}: asymmetric covariance")
        np.linalg.cholesky(cov)  # Fail rather than silently regularize the measured covariance.
        self.R = R * u.arcmin
        self.y_data = y * u.arcmin**2
        self.y_cov = cov * u.arcmin**4
        self.y_err = np.sqrt(np.diag(cov)) * u.arcmin**2


class TargetData(CatalogDistributions):
    # Do not inherit Ried Guachalla's sample-specific metadata.
    area = None
    v_rms = None

    def __init__(self, profile_file, catalog_file, mass_bin, age_weight, population, **kwargs):
        prefix = sample_prefix(mass_bin, age_weight, population)
        with np.load(Path(profile_file).expanduser(), allow_pickle=False) as d:
            idx = np.asarray(d[f"{prefix}_fits_idx"])
            n = int(d[f"{prefix}_n"].item())
            self.mass_lo, self.mass_hi = map(float, d["mass_bins"][int(mass_bin)])
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or idx.size != n
                or n == 0 or np.unique(idx).size != n or np.any(idx < 0)):
            raise ValueError(f"{prefix}: invalid original FITS row indices")

        # Age_stacking.py uses HDU 1 and stores original, unfiltered FITS row indices.
        # Do not reapply selection or redo the age split here.
        with fits.open(Path(catalog_file).expanduser(), memmap=True) as hdu:
            data = hdu[1].data
            if np.any(idx >= len(data)):
                raise IndexError(f"{prefix}: indices exceed catalog length; check original catalog")
            self.cat_zs = np.asarray(data["Z"][idx], dtype=float)
            mstar = np.asarray(data["Chabrier_MILES_stellar_mass"][idx], dtype=float)
        if not np.all(np.isfinite(mstar) & (mstar > 0)) or not np.all(np.isfinite(self.cat_zs) & (self.cat_zs > 0)):
            raise ValueError(f"{prefix}: invalid redshift or stellar mass in catalog")
        self.cat_logMs = np.log10(mstar)
        if not np.all((self.cat_logMs > self.mass_lo) & (self.cat_logMs <= self.mass_hi)):
            raise ValueError(f"{prefix}: stellar masses outside saved bin; check original FITS row ordering")

        # Preserve the original project's stellar-to-halo mass relation.
        shmr = Kravtsov2018(model="B13", mdef="200c", scatter="S")
        self.cat_logMh = np.asarray(shmr.HSMR(self.cat_logMs)(), dtype=float)
        if self.cat_logMh.shape != self.cat_logMs.shape or not np.all(np.isfinite(self.cat_logMh)):
            raise ValueError(f"{prefix}: invalid halo masses returned by SHMR")

        for name, catalog in (("z", self.cat_zs),
                              ("logMs", self.cat_logMs),
                              ("logMh", self.cat_logMh)):
            setattr(self, f"{name}Min", float(np.min(catalog)))
            setattr(self, f"{name}Max", float(np.max(catalog)))
            setattr(self, f"{name}Mean", float(np.mean(catalog)))


class MapData(ACTDR6MapData):
    def __init__(self, beam_file, **kwargs):
        self.path = Path(beam_file).expanduser().parent
        super().__init__(**kwargs)


class CAP(PopikCAP):
    def __init__(self, Rs, inner_radius_arcmin=1.0, N_RCAP=10000,
                 f_ring=np.sqrt(2), **kwargs):
        Rs = u.Quantity(Rs, u.arcmin).to_value(u.arcmin)
        R0 = float(inner_radius_arcmin)
        super().__init__(Rs=Rs, f_ring=f_ring, R_0=R0, N_RCAP=N_RCAP, **kwargs)

        Rout = np.sqrt((f_ring * Rs)**2 - R0**2)
        self.intfac_disk = 2 * np.pi * (Rs - R0)[:, None] / N_RCAP * self.Rs_disk
        self.intfac_ring = 2 * np.pi * (Rout - R0)[:, None] / N_RCAP * self.Rs_ring
