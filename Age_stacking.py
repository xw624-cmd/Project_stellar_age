#!/usr/bin/env python3

"""Unoriented ACT-Planck Compton-y stacking by FIREFLY stellar age."""

import os
import hashlib
import json
import time
import h5py

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from astropy.io import fits
from pixell import enmap, utils, reproject
from scipy import spatial

os.environ['PATH'] = '/Library/TeX/texbin:' + os.environ.get('PATH', '')
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'axes.unicode_minus': False,
    'text.latex.preamble': '\n'.join([
        r'\usepackage[T1]{fontenc}',
        r'\usepackage{textcomp}',
        r'\usepackage{amsmath}',
    ]),
})


# Configuration

FIREFLY_PATH = '/Users/jerrywang/Documents/Battaglia_research/Project1/Catalogs/sdss_firefly-26.fits'
TSZ_MAP_PATH = '/Users/jerrywang/Documents/Battaglia_research/Project1/Catalogs/act-planck_dr6.02_nilc_ComptonY_deproj_cib_cibdBeta_1.2_24.0.fits'      #act-planck_dr6.02_nilc_ComptonY_deproj_cib_1.2_24.0.fits'
FIRST_PATH = '/Users/jerrywang/Documents/Battaglia_research/Project1/Catalogs/first_14dec17.fits'

FIREFLY_CLASS_FIELD = 'CLASS'
FIREFLY_GALAXY_CLASS = 'GALAXY'

MASS_BINS = [(11.0, 11.4), (11.4, 11.7), (11.7, 12.0)]

USE_REDSHIFT_CUT = True
Z_MIN = 0.2
Z_MAX = 0.6

EXCLUDE_RADIO = True
FIRST_MATCH_ARCSEC = 60.0
SAFETY = 1

USE_MAP_CUT = True
STAMP_RADIUS_ARCMIN = 15.0

AGE_LIGHT_FIELD = 'Chabrier_MILES_age_lightW'
AGE_MASS_FIELD = 'Chabrier_MILES_age_massW'

# 'auto' uses FITS units when available, or clearly year-valued data.
# If units are missing and ambiguous, inspect the printed raw quantiles
# and set the appropriate encoding explicitly: 'yr', 'Gyr', 'log_yr', 'log_Gyr'.
AGE_INPUT_UNIT = 'auto'
# CAP settings: same full circular ring-ring estimator as original script.
CAP_N_AP = 6
CAP_RADII_ARCMIN = np.linspace(1.0, 6.0, CAP_N_AP)
CAP_INNER_CUT_ARCMIN = 0.0
N_BOOT = 10000
SEED = 42

CACHE_DIR = './age_stack_cache'
SUMMARY_DIR = './run_output'
SAVEFIG_DPI = 220
EXTRACTION_BATCH_LOG_EVERY = 2000
STACK_BATCH_SIZE = 128
DISPLAY_Y_SCALE = 1e6

AGE_DEFS = [('lightW', 'Light-weighted', '#5b7fa6'),
            ('massW', 'Mass-weighted', '#771704')]
AGE_GROUPS = ['Young', 'Old']
MASS_BIN_LABEL_TEMPLATE = r'${mass_lo:.1f} < \log_{{10}}\!\left(\frac{{M_\ast}}{{M_\odot}}\right) \leq {mass_hi:.1f}$'
CAP_X_LABEL = r'$\theta_{\rm d}\ [{\rm arcmin}]$'
CAP_Y_LABEL = r'$y_{\rm CAP}\ [10^{-6}\,\mathrm{arcmin}^{2}]$'


# Analysis functions

def _normalize_fits_text(values):
    values = np.asarray(values)
    if values.dtype.kind == 'S':
        text = np.char.decode(values, 'utf-8', errors='ignore')
    else:
        text = values.astype(str)
    return np.char.upper(np.char.strip(text))


def _mass_bin_mask(logm, mass_lo, mass_hi):
    return np.isfinite(logm) & (logm > mass_lo) & (logm <= mass_hi)


def load_firefly(filepath):
    with fits.open(filepath, memmap=True) as hdu:
        data = hdu[1].data
        is_galaxy = _normalize_fits_text(data[FIREFLY_CLASS_FIELD]) == FIREFLY_GALAXY_CLASS
        ra = data['PLUG_RA'].astype(np.float64)
        dec = data['PLUG_DEC'].astype(np.float64)
        mstar = data['Chabrier_MILES_stellar_mass'].astype(np.float64)
        z = data['Z'].astype(np.float64)
        age_light = data[AGE_LIGHT_FIELD].astype(np.float64)
        age_mass = data[AGE_MASS_FIELD].astype(np.float64)
        age_units = (hdu[1].columns[AGE_LIGHT_FIELD].unit,
                     hdu[1].columns[AGE_MASS_FIELD].unit)

    with np.errstate(divide='ignore', invalid='ignore'):
        logm = np.log10(mstar)

    print(f'Firefly rows read: {len(ra):,}')
    return ra, dec, logm, z, is_galaxy, age_light, age_mass, age_units


def full_stamp_inside_map(ra_deg, dec_deg, emap, radius_arcmin):
    """Retain the original eight-point geometric footprint test."""
    dec_rad = np.deg2rad(dec_deg)
    ra_rad = np.deg2rad(ra_deg)
    r_rad = np.deg2rad(radius_arcmin / 60.0)
    keep = np.ones(len(ra_deg), dtype=bool)
    offsets_dec = [-1, -1, -1, 0, 0, 1, 1, 1]
    offsets_ra = [-1, 0, 1, -1, 1, -1, 0, 1]
    for dy, dx in zip(offsets_dec, offsets_ra):
        test_dec = dec_rad + dy * r_rad
        test_ra = ra_rad + dx * r_rad
        keep &= emap.contains(np.vstack([test_dec, test_ra]))
    return keep


def crossmatch_to_first(ra, dec, first_path, match_arcsec, safety=1):
    """Preserve the original FIRST matching and galaxy-class selection."""
    with fits.open(first_path, memmap=True) as hdu:
        f = hdu[1].data
        ra_first = f['RA'].astype(np.float64)
        dec_first = f['DEC'].astype(np.float64)
        sdss_cls = np.char.strip(f['SDSS_CLASS'].astype(str))

    is_gal = (sdss_cls == 'g') & np.isfinite(ra_first) & np.isfinite(dec_first)
    ra_first = ra_first[is_gal]
    dec_first = dec_first[is_gal]
    tol = np.deg2rad(match_arcsec / 3600.0)
    pos1 = np.deg2rad(np.column_stack([ra, dec]))
    pos2 = np.deg2rad(np.column_stack([ra_first, dec_first]))
    tree1 = spatial.KDTree(pos1)
    tree2 = spatial.KDTree(pos2)
    groups = tree1.query_ball_tree(tree2, tol * safety)
    has_radio = np.zeros(len(ra), dtype=bool)
    for gi, group in enumerate(groups):
        if len(group) == 0:
            continue
        group = np.array(group)
        dists = utils.angdist(pos1[gi, :, None], pos2[group, :].T)
        has_radio[gi] = np.min(dists) <= tol
    return has_radio


def print_selection(label, mask, logm):
    counts = [np.sum(mask & _mass_bin_mask(logm, lo, hi)) for lo, hi in MASS_BINS]
    print(f'{label:35s} {mask.sum():>10,}' + ''.join(f'{n:>13,}' for n in counts))


def build_selection(ra, dec, logm, z, is_galaxy, comptony):
    print(f'\n{"Selection":35s} {"Total":>10s}' + ''.join(
        f'{f"({lo:.1f},{hi:.1f}]":>13s}' for lo, hi in MASS_BINS))
    mask = is_galaxy.copy()
    print_selection('FIREFLY galaxies', mask, logm)

    mass_mask = np.zeros(len(logm), dtype=bool)
    for lo, hi in MASS_BINS:
        mass_mask |= _mass_bin_mask(logm, lo, hi)
    mask &= mass_mask & np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z)
    print_selection('Mass cut and finite data', mask, logm)

    if USE_REDSHIFT_CUT:
        mask &= (z >= Z_MIN) & (z <= Z_MAX)
        print_selection('Redshift cut', mask, logm)

    if EXCLUDE_RADIO and np.any(mask):
        indices = np.flatnonzero(mask)
        has_radio = crossmatch_to_first(ra[indices], dec[indices], FIRST_PATH,
                                        FIRST_MATCH_ARCSEC, SAFETY)
        mask[indices[has_radio]] = False
        print_selection('FIRST radio exclusion', mask, logm)

    if USE_MAP_CUT and np.any(mask):
        indices = np.flatnonzero(mask)
        inside = full_stamp_inside_map(ra[indices], dec[indices], comptony,
                                       STAMP_RADIUS_ARCMIN)
        mask[indices[~inside]] = False
        print_selection(f'Map footprint ({STAMP_RADIUS_ARCMIN:g} arcmin)', mask, logm)

    print_selection('Final selected sample', mask, logm)
    return mask


def age_to_years(raw, fits_unit, field):
    """Convert ages to years without guessing ambiguous catalog encodings."""
    raw = np.asarray(raw, dtype=np.float64)
    finite = raw[np.isfinite(raw) & (raw > -90)]
    if len(finite) == 0:
        return np.full(raw.shape, np.nan)

    quantiles = np.percentile(finite, [1, 50, 99])
    print(f'\n{field}: FITS unit={fits_unit!r}, raw P1/P50/P99={quantiles}')
    mode = AGE_INPUT_UNIT.lower()
    if mode == 'auto':
        unit = str(fits_unit or '').lower().replace(' ', '')
        aliases = {
            'yr': 'yr', 'year': 'yr', 'years': 'yr', 'a': 'yr',
            'gyr': 'gyr', 'ga': 'gyr',
            'log(yr)': 'log_yr', 'log10(yr)': 'log_yr', 'dex(yr)': 'log_yr',
            'log(age/yr)': 'log_yr', 'log10(age/yr)': 'log_yr',
            'log(gyr)': 'log_gyr', 'log10(gyr)': 'log_gyr', 'dex(gyr)': 'log_gyr',
            'log(age/gyr)': 'log_gyr', 'log10(age/gyr)': 'log_gyr',
        }
        if unit in aliases:
            mode = aliases[unit]
        elif 1e6 <= quantiles[1] <= 2e10 and quantiles[2] <= 2e10:
            mode = 'yr'
            print('  Inferring linear years from the raw magnitude; verify catalog units.')
        else:
            raise ValueError(f'Unresolved units for {field}. Set AGE_INPUT_UNIT to '
                             "'yr', 'Gyr', 'log_yr', or 'log_Gyr' after checking the catalog.")

    age = np.full(raw.shape, np.nan)
    valid = np.isfinite(raw) & (raw > -90)
    with np.errstate(over='ignore', invalid='ignore'):
        if mode == 'yr':
            age[valid] = raw[valid]
        elif mode == 'gyr':
            age[valid] = raw[valid] * 1e9
        elif mode == 'log_yr':
            age[valid] = 10.0 ** raw[valid]
        elif mode == 'log_gyr':
            age[valid] = 10.0 ** (raw[valid] + 9.0)
        else:
            raise ValueError(f'Unknown AGE_INPUT_UNIT: {AGE_INPUT_UNIT}')
    age[~np.isfinite(age) | (age <= 0)] = np.nan
    print(f'  Input encoding: {mode}; output: years')
    return age


def _mass_bin_label(lo, hi):
    return MASS_BIN_LABEL_TEMPLATE.format(mass_lo=lo, mass_hi=hi)


def _savefig(fig, filename):
    path = os.path.join(SUMMARY_DIR, filename)
    fig.savefig(path, dpi=SAVEFIG_DPI, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f'Saved: {path}')


def make_cap_weights(shape, pixscale):
    """Original ring-ring estimator, with discrete area compensation."""
    ny, nx = shape
    y, x = np.ogrid[:ny, :nx]
    theta = np.sqrt(((x - (nx - 1) / 2) * pixscale[1])**2
                    + ((y - (ny - 1) / 2) * pixscale[0])**2)
    pixel_area = float(np.prod(pixscale))
    weights = np.zeros((CAP_N_AP, ny, nx), dtype=np.float64)
    for i, r_ap in enumerate(CAP_RADII_ARCMIN):
        r_outer = np.sqrt(2 * r_ap**2 - CAP_INNER_CUT_ARCMIN**2)
        disc = (theta > CAP_INNER_CUT_ARCMIN) & (theta < r_ap)
        ring = (theta > r_ap) & (theta < r_outer)
        n_disc, n_ring = disc.sum(), ring.sum()
        if n_disc == 0 or n_ring == 0:
            raise ValueError(f'Empty CAP disc or ring at {r_ap:g} arcmin')
        weights[i, disc] = pixel_area
        weights[i, ring] = -pixel_area * n_disc / n_ring
    return weights.reshape(CAP_N_AP, -1)


def extract_stamp(comptony, ra, dec):
    """Extract one directly projected 15 arcmin thumbnail, without rotation."""
    stamp = reproject.thumbnails(comptony, coords=np.deg2rad([dec, ra]),
                                 r=np.deg2rad(STAMP_RADIUS_ARCMIN / 60.0))
    if stamp is None:
        return None, None
    values = np.asarray(stamp, dtype=np.float64)
    if (values.ndim != 2 or not np.all(np.isfinite(values))
            or not np.any(values != 0)):
        return None, None
    # Actual projected pixel spacing, rather than inferring it from radius.
    pixscale = np.abs(np.asarray(stamp.wcs.wcs.cdelt)[::-1]) * 60.0
    if (not np.all(np.isfinite(pixscale))) or np.any(pixscale <= 0):
        raise ValueError('Invalid thumbnail pixel scale')
    return values, pixscale


def cache_path_for(fits_idx):
    """Keep different selections/configurations separate, without deleting old caches."""
    sources = {}
    for path in [FIREFLY_PATH, TSZ_MAP_PATH] + ([FIRST_PATH] if EXCLUDE_RADIO else []):
        stat = os.stat(path)
        sources[os.path.realpath(path)] = [stat.st_size, stat.st_mtime_ns]
    config = {
        'version': 'age_unoriented_v1', 'sources': sources,
        'radius_arcmin': STAMP_RADIUS_ARCMIN,
        'cap_radii_arcmin': CAP_RADII_ARCMIN.tolist(),
        'cap_inner_cut_arcmin': CAP_INNER_CUT_ARCMIN,
        'row_hash': hashlib.sha256(np.asarray(fits_idx, dtype='<i8').tobytes()).hexdigest(),
    }
    config_json = json.dumps(config, sort_keys=True)
    key = hashlib.sha256(config_json.encode()).hexdigest()[:16]
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f'stamps_{key}.h5'), config_json


def extract_to_cache(comptony, ra, dec, fits_idx):
    """Cache valid thumbnail and its six CAP measurements once per catalog row."""
    path, config_json = cache_path_for(fits_idx)
    n = len(fits_idx)
    with h5py.File(path, 'a') as h5f:
        if 'fits_idx' not in h5f:
            h5f.attrs['config_json'] = config_json
            h5f.create_dataset('fits_idx', data=fits_idx)
        if h5f.attrs['config_json'] != config_json or not np.array_equal(h5f['fits_idx'][:], fits_idx):
            raise ValueError(f'Cache mismatch: {path}')
        if 'status' not in h5f:
            # 0 = pending, 1 = valid, 2 = rejected.
            h5f.create_dataset('status', shape=(n,), dtype='u1', fillvalue=0)
        status = h5f['status'][:]
        pending = np.flatnonzero(status == 0)
        print(f'Cache: {path}\n  Pending extractions: {len(pending):,} / {n:,}')
        weights = None
        if 'stamps' in h5f:
            shape = h5f['stamps'].shape[1:]
            pixscale = np.asarray(h5f.attrs['pixscale_arcmin'])
            weights = make_cap_weights(shape, pixscale)
        t0 = time.time()
        for j, i in enumerate(pending, start=1):
            stamp, scale = extract_stamp(comptony, ra[i], dec[i])
            if stamp is None:
                h5f['status'][i] = 2
                continue
            if weights is None:
                shape, pixscale = stamp.shape, scale
                weights = make_cap_weights(shape, pixscale)
                h5f.attrs['pixscale_arcmin'] = pixscale
                h5f.create_dataset('stamps', shape=(n, *shape), dtype='f8',
                                    chunks=(1, *shape), compression='gzip', compression_opts=4)
                h5f.create_dataset('cap', shape=(n, CAP_N_AP), dtype='f8')
            if stamp.shape != shape or not np.allclose(scale, pixscale, rtol=1e-6, atol=0):
                raise ValueError('Thumbnail geometry differs from cache geometry')
            h5f['stamps'][i] = stamp
            h5f['cap'][i] = weights @ stamp.ravel()
            h5f['status'][i] = 1
            if j % EXTRACTION_BATCH_LOG_EVERY == 0:
                h5f.flush()
                print(f'  Extracted {j:,}/{len(pending):,} in {time.time()-t0:.1f} s')
        h5f.flush()
        status = h5f['status'][:]
        print(f'  Valid stamps: {(status == 1).sum():,}; rejected: {(status == 2).sum():,}')
    return path


def split_by_age(age, candidate_mask, fits_idx):
    """Equal-size rank split; ties broken by FIREFLY row index."""
    indices = np.flatnonzero(candidate_mask & np.isfinite(age) & (age > 0))
    order = np.lexsort((fits_idx[indices], age[indices]))
    ranked = indices[order]
    n_half = len(ranked) // 2
    young = ranked[:n_half]
    old = ranked[len(ranked) - n_half:]
    median = np.median(age[ranked]) if len(ranked) else np.nan
    middle = ranked[n_half] if len(ranked) % 2 else None
    return np.sort(young), np.sort(old), median, middle


def mean_profile_and_covariance(profiles, rng):
    """Galaxy-level bootstrap: resample entire six-aperture vectors together."""
    n, n_ap = profiles.shape
    mean = profiles.mean(axis=0)
    if n < 2:
        return mean, np.full(n_ap, np.nan), np.full((n_ap, n_ap), np.nan)
    boot = np.empty((N_BOOT, n_ap), dtype=np.float64)
    for b in range(N_BOOT):
        draw = rng.integers(0, n, size=n)
        boot[b] = profiles[draw].mean(axis=0)
    cov = np.cov(boot, rowvar=False, ddof=1)
    return mean, np.sqrt(np.clip(np.diag(cov), 0, None)), cov


def stack_from_cache(h5f, indices, rng):
    if len(indices) == 0:
        return None
    stack_sum = np.zeros(h5f['stamps'].shape[1:], dtype=np.float64)
    for start in range(0, len(indices), STACK_BATCH_SIZE):
        batch = indices[start:start + STACK_BATCH_SIZE]
        stack_sum += h5f['stamps'][batch].sum(axis=0, dtype=np.float64)
    mean, std, cov = mean_profile_and_covariance(h5f['cap'][indices], rng)
    return {'stack': stack_sum / len(indices), 'mean': mean, 'std': std,
            'cov': cov, 'n': len(indices), 'fits_idx': h5f['fits_idx'][indices]}


def analyze_samples(h5f, logm, ages):
    fits_idx = h5f['fits_idx'][:]
    valid = h5f['status'][:] == 1
    print_selection('Valid stamps', valid, logm)
    results = {}
    rng = np.random.default_rng(SEED)
    for key, label, _ in AGE_DEFS:
        age = ages[key]
        results[key] = [[None for _ in MASS_BINS] for _ in AGE_GROUPS]
        for c, (lo, hi) in enumerate(MASS_BINS):
            in_bin = valid & _mass_bin_mask(logm, lo, hi)
            young, old, median, middle = split_by_age(age, in_bin, fits_idx)
            n_age_valid = 2 * len(young) + int(middle is not None)
            print(f'{label}, ({lo:.1f}, {hi:.1f}]: '
                  f'N valid stamps={in_bin.sum():,}, N valid ages={n_age_valid:,}, '
                  f'N young={len(young):,}, N old={len(old):,}, '
                  f'median={median/1e9:.4g} Gyr, '
                  f'middle FITS row={fits_idx[middle] if middle is not None else "none"}')
            for r, indices in enumerate([young, old]):
                result = stack_from_cache(h5f, indices, rng)
                if result is not None:
                    result['median_age_yr'] = median
                results[key][r][c] = result
    return results


def _no_data(ax):
    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)


def plot_stack_maps(results, pixscale):
    # One common symmetric color scale for all twelve maps, across both definitions.
    maxima = [np.max(np.abs(res['stack'])) for panels in results.values()
              for row in panels for res in row if res is not None]
    vmax = max(maxima + [1e-30]) * DISPLAY_Y_SCALE
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    for key, label, _ in AGE_DEFS:
        fig, axes = plt.subplots(2, len(MASS_BINS), figsize=(13, 8.5),
                                 sharex=True, sharey=True, layout='constrained')
        for r, group in enumerate(AGE_GROUPS):
            for c, (lo, hi) in enumerate(MASS_BINS):
                ax = axes[r, c]
                res = results[key][r][c]
                if res is None:
                    _no_data(ax)
                else:
                    ny, nx = res['stack'].shape
                    dy, dx = pixscale
                    ax.imshow(res['stack'] * DISPLAY_Y_SCALE, origin='lower', cmap='RdBu_r',
                              norm=norm, extent=[-nx*dx/2, nx*dx/2, -ny*dy/2, ny*dy/2])
                    ax.text(0.04, 0.95, rf'$N_{{\rm stacked}}={res["n"]:,}$',
                            transform=ax.transAxes, va='top', fontsize=12,
                            bbox=dict(facecolor='white', alpha=0.75, edgecolor='none'))
                ax.set_aspect('equal')
                ax.set_xlim(-STAMP_RADIUS_ARCMIN, STAMP_RADIUS_ARCMIN)
                ax.set_ylim(-STAMP_RADIUS_ARCMIN, STAMP_RADIUS_ARCMIN)
                ax.set_xticks([-12, -8, -4, 0, 4, 8, 12])
                ax.set_yticks([-12, -8, -4, 0, 4, 8, 12])
                ax.tick_params(labelsize=11)
                if r == 0:
                    ax.set_title(_mass_bin_label(lo, hi), fontsize=14)
                if r == 1:
                    ax.set_xlabel(r'$x\ [{\rm arcmin}]$', fontsize=13)
                if c == 0:
                    ax.set_ylabel(group + '\n' + r'$y\ [{\rm arcmin}]$', fontsize=13)
        sm = plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r')
        fig.colorbar(sm, ax=axes, shrink=0.85, label=r'$y\ [10^{-6}]$')
        fig.suptitle(label + ' stellar age', fontsize=17)
        _savefig(fig, f'summary_age_{key}_stack_2x3.pdf')


def plot_cap_profiles(results):
    fig, axes = plt.subplots(2, len(MASS_BINS), figsize=(19, 10),
                             sharex=True, sharey=True, layout='constrained')
    for r, (key, label, color) in enumerate(AGE_DEFS):
        for c, (lo, hi) in enumerate(MASS_BINS):
            ax = axes[r, c]
            for j, group in enumerate(AGE_GROUPS):
                res = results[key][j][c]
                if res is None:
                    continue
                x = CAP_RADII_ARCMIN + (-0.04 if j == 0 else 0.04)
                ax.errorbar(x, res['mean'] * DISPLAY_Y_SCALE,
                            yerr=res['std'] * DISPLAY_Y_SCALE if res['n'] > 1 else None,
                            color=color, marker='o' if j == 0 else 's',
                            markerfacecolor=color if j == 0 else 'white',
                            linestyle='-' if j == 0 else '--',
                            lw=1.3, ms=5, capsize=3, label=f'{group} ($N={res["n"]:,}$)')
            ax.axhline(0, color='0.5', lw=0.6, ls='--')
            ax.set_xticks(CAP_RADII_ARCMIN)
            ax.set_xlim(0.7, 6.3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
            ax.tick_params(labelsize=14)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc='best', fontsize=13)
            else:
                _no_data(ax)
            if r == 0:
                ax.set_title(_mass_bin_label(lo, hi), fontsize=17)
            if r == 1:
                ax.set_xlabel(CAP_X_LABEL, fontsize=17)
            if c == 0:
                ax.set_ylabel(label + '\n' + CAP_Y_LABEL, fontsize=17)
    _savefig(fig, 'summary_age_cap_profiles_2x3.pdf')


def cov_to_correlation(cov):
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    denom = np.outer(std, std)
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = np.where(denom > 0, cov / denom, np.nan)
    return np.clip(corr, -1, 1)


def plot_cap_correlations(results):
    # Show negative correlations too; undefined coefficients remain blank.
    for key, label, _ in AGE_DEFS:
        fig, axes = plt.subplots(2, len(MASS_BINS), figsize=(14, 9),
                                 sharex=True, sharey=True, layout='constrained')
        cmap = plt.get_cmap('coolwarm').copy()
        cmap.set_bad('0.9')
        for r, group in enumerate(AGE_GROUPS):
            for c, (lo, hi) in enumerate(MASS_BINS):
                ax = axes[r, c]
                res = results[key][r][c]
                corr = cov_to_correlation(res['cov']) if res is not None else None
                if corr is None or not np.any(np.isfinite(corr)):
                    _no_data(ax)
                    ax.set_xlim(-0.5, CAP_N_AP - 0.5)
                    ax.set_ylim(-0.5, CAP_N_AP - 0.5)
                else:
                    ax.imshow(corr, origin='lower', cmap=cmap, vmin=-1, vmax=1)
                ax.set_aspect('equal')
                ticks = np.arange(CAP_N_AP)
                ticklabels = [f'{v:g}' for v in CAP_RADII_ARCMIN]
                ax.set_xticks(ticks, ticklabels)
                ax.set_yticks(ticks, ticklabels)
                if r == 0:
                    ax.set_title(_mass_bin_label(lo, hi), fontsize=15)
                if r == 1:
                    ax.set_xlabel(CAP_X_LABEL, fontsize=14)
                if c == 0:
                    ax.set_ylabel(group + '\n' + CAP_X_LABEL, fontsize=14)
        sm = plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1), cmap=cmap)
        fig.colorbar(sm, ax=axes, shrink=0.85, label='Correlation')
        fig.suptitle(label + ' stellar age', fontsize=17)
        _savefig(fig, f'summary_age_{key}_cap_correlation_2x3.pdf')


def export_cap_results(results):
    """Save the numerical profiles, covariances and actual galaxy membership."""
    out = {'radii_arcmin': CAP_RADII_ARCMIN, 'mass_bins': np.array(MASS_BINS),
           'n_boot': N_BOOT, 'seed': SEED, 'cap_unit': 'y arcmin^2'}
    for key, panels in results.items():
        for r, group in enumerate(AGE_GROUPS):
            for c, res in enumerate(panels[r]):
                if res is None:
                    continue
                prefix = f'{key}_{group.lower()}_bin{c+1}'
                for field in ['mean', 'std', 'cov', 'n', 'fits_idx', 'median_age_yr']:
                    out[f'{prefix}_{field}'] = res[field]
    path = os.path.join(SUMMARY_DIR, 'stellar_age_cap_results.npz')
    np.savez_compressed(path, **out)
    print(f'Saved: {path}')


def main():
    if N_BOOT < 2:
        raise ValueError('N_BOOT must be >= 2 for bootstrap covariance')
    if not 0 <= CAP_INNER_CUT_ARCMIN < CAP_RADII_ARCMIN.min():
        raise ValueError('Invalid CAP inner radius')
    if np.sqrt(2 * CAP_RADII_ARCMIN.max()**2 - CAP_INNER_CUT_ARCMIN**2) >= STAMP_RADIUS_ARCMIN:
        raise ValueError('CAP outer radius must fit within stamp')
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    print('STELLAR AGE UNORIENTED STACKING')
    ra, dec, logm, z, is_galaxy, age_light, age_mass, units = load_firefly(FIREFLY_PATH)
    comptony = enmap.read_map(TSZ_MAP_PATH)
    mask = build_selection(ra, dec, logm, z, is_galaxy, comptony)
    fits_idx = np.flatnonzero(mask)
    if len(fits_idx) == 0:
        raise RuntimeError('No galaxies pass the selection cuts')
    # No age histogram range cut: all valid positive ages enter the rank split.
    ages = {'lightW': age_to_years(age_light[mask], units[0], AGE_LIGHT_FIELD),
            'massW': age_to_years(age_mass[mask], units[1], AGE_MASS_FIELD)}
    cache_path = extract_to_cache(comptony, ra[mask], dec[mask], fits_idx)
    del comptony
    with h5py.File(cache_path, 'r') as h5f:
        if not np.any(h5f['status'][:] == 1):
            raise RuntimeError('No valid thumbnails extracted')
        results = analyze_samples(h5f, logm[mask], ages)
        pixscale = h5f.attrs['pixscale_arcmin']
    plot_stack_maps(results, pixscale)
    plot_cap_profiles(results)
    plot_cap_correlations(results)
    export_cap_results(results)


if __name__ == '__main__':
    main()
