#!/usr/bin/env python3

"""Stellar age, mass and E(B-V) distributions of SDSS FIREFLY galaxies."""

import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext
from astropy.io import fits
from pixell import enmap, utils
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
TSZ_MAP_PATH = '/Users/jerrywang/Documents/Battaglia_research/Project1/Catalogs/act-planck_dr6.02_nilc_ComptonY_deproj_cib_cibdBeta_1.2_24.0.fits'
FIRST_PATH = '/Users/jerrywang/Documents/Battaglia_research/Project1/Catalogs/first_14dec17.fits'

FIREFLY_CLASS_FIELD = 'CLASS'
FIREFLY_GALAXY_CLASS = 'GALAXY'

MASS_BINS = [(11.0, 11.4), (11.4, 11.7), (11.7, 12.0)]

USE_REDSHIFT_CUT = True
Z_MIN = 0.2
Z_MAX = 0.6

EXCLUDE_RADIO = True
FIRST_MATCH_ARCSEC = 60.0

STAMP_RADIUS_ARCMIN = 15.0

AGE_LIGHT_FIELD = 'Chabrier_MILES_age_lightW'
AGE_MASS_FIELD = 'Chabrier_MILES_age_massW'
EBV_FIELD = 'Chabrier_MILES_spm_EBV'

# 'auto' uses FITS units when available, or clearly year-valued data.
# If units are missing and ambiguous, inspect the printed raw quantiles
# and set the appropriate encoding explicitly: 'yr', 'Gyr', 'log_yr', 'log_Gyr'.
AGE_INPUT_UNIT = 'auto'
AGE_MIN = 1e9
AGE_MAX = 2e10
HIST_N_BINS = 30
MASS_HIST_N_BINS = 20
EBV_HIST_N_BINS = 20
EBV_MIN = 0.0
EBV_MAX = 0.8
LIGHT_COLOR = '#5b7fa6'
MASS_COLOR = '#771704'

HIST_FIG_WIDTH_PER_COL = 6.35
HIST_FIG_HEIGHT_PER_ROW = 5.25
HIST_PANEL_TITLE_SIZE = 17
HIST_AXIS_LABEL_SIZE = 20
HIST_TICK_LABEL_SIZE = 15
HIST_LINEWIDTH = 1.8
HIST_MEDIAN_LINEWIDTH = 1.8
HIST_MEDIAN_LABEL_SIZE = 14

SUMMARY_DIR = './histograms'
SAVEFIG_DPI = 220

MASS_BIN_LABEL_TEMPLATE = r'${mass_lo:.1f} < \log_{{10}}\!\left(\frac{{M_\ast}}{{M_\odot}}\right) \leq {mass_hi:.1f}$'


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
        ebv = data[EBV_FIELD].astype(np.float64)
        age_units = (hdu[1].columns[AGE_LIGHT_FIELD].unit,
                     hdu[1].columns[AGE_MASS_FIELD].unit)

    with np.errstate(divide='ignore', invalid='ignore'):
        logm = np.log10(mstar)

    print(f'Firefly rows read: {len(ra):,}')
    return ra, dec, logm, z, is_galaxy, age_light, age_mass, age_units, ebv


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


def crossmatch_to_first(ra, dec, first_path, match_arcsec):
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
    groups = tree1.query_ball_tree(tree2, tol)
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


def build_selection(ra, dec, logm, z, is_galaxy):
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
                                        FIRST_MATCH_ARCSEC)
        mask[indices[has_radio]] = False
        print_selection('FIRST radio exclusion', mask, logm)

    if np.any(mask):
        comptony = enmap.read_map(TSZ_MAP_PATH)
        indices = np.flatnonzero(mask)
        inside = full_stamp_inside_map(ra[indices], dec[indices], comptony,
                                       STAMP_RADIUS_ARCMIN)
        mask[indices[~inside]] = False
        del comptony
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


def plot_age_histograms(logm, mask, age_light, age_mass):
    bins = np.logspace(np.log10(AGE_MIN), np.log10(AGE_MAX), HIST_N_BINS + 1)
    fig, axes = plt.subplots(2, len(MASS_BINS),
                             figsize=(HIST_FIG_WIDTH_PER_COL * len(MASS_BINS),
                                      2 * HIST_FIG_HEIGHT_PER_ROW),
                             squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.10, top=0.91,
                        wspace=0.0, hspace=0.07)

    row_defs = [(age_light, 'Light-weighted age'), (age_mass, 'Mass-weighted age')]
    ymax = 0.0
    for r, (age, row_label) in enumerate(row_defs):
        for c, (mass_lo, mass_hi) in enumerate(MASS_BINS):
            ax = axes[r, c]
            in_bin = mask & _mass_bin_mask(logm, mass_lo, mass_hi)
            x = age[in_bin]
            x = x[np.isfinite(x) & (x > 0)]
            n_valid = len(x)
            x = x[(x >= AGE_MIN) & (x <= AGE_MAX)]

            print(f'{row_label}, ({mass_lo:.1f}, {mass_hi:.1f}]: '
                  f'N selected={in_bin.sum():,}, N valid={n_valid:,}, '
                  f'N plotted={len(x):,}, N outside={n_valid-len(x):,}')

            if len(x) > 0:
                weights = np.ones_like(x) / len(x)
                counts, _, _ = ax.hist(x, bins=bins, weights=weights, histtype='step',
                                       linewidth=HIST_LINEWIDTH)
                ymax = max(ymax, float(np.max(counts)))
                median = np.median(x)
                ax.axvline(median, color='black', linestyle='--',
                           linewidth=HIST_MEDIAN_LINEWIDTH,
                           label=rf'$\mathrm{{Median}} = {median/1e9:.2f}\ \mathrm{{Gyr}}$')
                ax.legend(loc='upper left', fontsize=HIST_MEDIAN_LABEL_SIZE)
                ax.text(0.04, 0.81, rf'$N = {len(x):,}$', transform=ax.transAxes,
                        fontsize=HIST_MEDIAN_LABEL_SIZE)
            else:
                ax.text(0.5, 0.5, 'No data in range', transform=ax.transAxes,
                        ha='center', va='center')

            ax.set_xscale('log')
            ax.set_xlim(AGE_MIN, AGE_MAX)
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.tick_params(labelsize=HIST_TICK_LABEL_SIZE)
            if r == 0:
                ax.set_title(MASS_BIN_LABEL_TEMPLATE.format(mass_lo=mass_lo, mass_hi=mass_hi),
                             fontsize=HIST_PANEL_TITLE_SIZE, pad=14)
            if r == 1:
                ax.set_xlabel(r'$\mathrm{Stellar\ age\ [yr]}$', fontsize=HIST_AXIS_LABEL_SIZE)
            if c == 0:
                ax.set_ylabel('Fraction per bin', fontsize=HIST_AXIS_LABEL_SIZE)
                ax.text(-0.31, 0.5, row_label, transform=ax.transAxes,
                        rotation=90, va='center', ha='center', fontsize=HIST_AXIS_LABEL_SIZE)

    axes[0, 0].set_ylim(0, 1.1 * ymax if ymax > 0 else 1.0)
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    path = os.path.join(SUMMARY_DIR, 'summary_stellar_age_histograms_2x3.pdf')
    fig.savefig(path, dpi=SAVEFIG_DPI, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f'\nSaved: {path}')



def split_by_age(age, candidate_mask):
    """Rank split as in the stacking script; FITS row index breaks ties."""
    indices = np.flatnonzero(candidate_mask & np.isfinite(age) & (age > 0))
    order = np.lexsort((indices, age[indices]))
    ranked = indices[order]
    n_half = len(ranked) // 2
    young = ranked[:n_half]
    old = ranked[len(ranked) - n_half:]
    return young, old


def build_age_subsamples(logm, mask, age_light, age_mass):
    """Build the same six splits once for both diagnostic figures."""
    subsamples = {}
    for r, age in enumerate((age_light, age_mass)):
        for c, (mass_lo, mass_hi) in enumerate(MASS_BINS):
            in_bin = mask & _mass_bin_mask(logm, mass_lo, mass_hi)
            subsamples[r, c] = split_by_age(age, in_bin)
    return subsamples


def print_median_stellar_ages(age_light, age_mass, subsamples):
    """Print the median age of each existing young/old subsample in Gyr."""
    print('\nMedian stellar ages [Gyr]')
    print(f'{"Age definition":<22s} {"Mass bin":>13s} '
          f'{"N young":>10s} {"Young":>10s} {"N old":>10s} {"Old":>10s}')
    print('-' * 80)
    for r, (age, label) in enumerate([(age_light, 'Light-weighted'),
                                      (age_mass, 'Mass-weighted')]):
        for c, (mass_lo, mass_hi) in enumerate(MASS_BINS):
            young, old = subsamples[r, c]
            median_young = np.median(age[young]) / 1e9 if len(young) else np.nan
            median_old = np.median(age[old]) / 1e9 if len(old) else np.nan
            mass_bin = f'({mass_lo:.1f}, {mass_hi:.1f}]'
            print(f'{label:<22s} {mass_bin:>13s} '
                  f'{len(young):>10,d} {median_young:>10.3f} '
                  f'{len(old):>10,d} {median_old:>10.3f}')


def plot_subsample_histograms(values, subsamples, quantity):
    """Compare young and old populations without changing their membership."""
    if quantity == 'mass':
        n_bins = MASS_HIST_N_BINS
        xlabel = r'$\log_{10}(M_\ast/M_\odot)$'
        filename = 'summary_stellar_mass_histograms_2x3.pdf'
    elif quantity == 'ebv':
        n_bins = EBV_HIST_N_BINS
        xlabel = r'$E(B-V)$'
        filename = 'summary_stellar_ebv_histograms_2x3.pdf'
    else:
        raise ValueError(f'Unknown quantity: {quantity}')

    fig, axes = plt.subplots(2, len(MASS_BINS),
                             figsize=(HIST_FIG_WIDTH_PER_COL * len(MASS_BINS),
                                      2 * HIST_FIG_HEIGHT_PER_ROW),
                             squeeze=False, sharex='col', sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.10, top=0.91,
                        wspace=0.06, hspace=0.07)
    row_defs = [('Light-weighted age', LIGHT_COLOR),
                ('Mass-weighted age', MASS_COLOR)]
    ymax = 0.0
    for r, (row_label, color) in enumerate(row_defs):
        for c, (mass_lo, mass_hi) in enumerate(MASS_BINS):
            ax = axes[r, c]
            lo, hi = (mass_lo, mass_hi) if quantity == 'mass' else (EBV_MIN, EBV_MAX)
            bins = np.linspace(lo, hi, n_bins + 1)
            young, old = subsamples[r, c]
            has_data = False
            for label, indices, linestyle in [('Young', young, '-'), ('Old', old, '--')]:
                x = values[indices]
                finite = np.isfinite(x)
                in_range = finite & (x >= lo) & (x <= hi)
                plotted = x[in_range]
                print(f'{quantity}, {row_label}, ({mass_lo:.1f}, {mass_hi:.1f}], {label}: '
                      f'N split={len(x):,}, N plotted={len(plotted):,}, '
                      f'N nonfinite={(~finite).sum():,}, N outside={(finite & ~in_range).sum():,}')
                if len(plotted):
                    has_data = True
                    counts, _, _ = ax.hist(plotted, bins=bins,
                                           weights=np.ones(len(plotted)) / len(plotted),
                                           histtype='step', color=color, linestyle=linestyle,
                                           linewidth=HIST_LINEWIDTH,
                                           label=rf'{label} ($N={len(plotted):,}$)')
                    ymax = max(ymax, float(np.max(counts)))
                else:
                    ax.plot([], [], color=color, linestyle=linestyle,
                            linewidth=HIST_LINEWIDTH, label=rf'{label} ($N=0$)')
            if not has_data:
                ax.text(0.5, 0.5, 'No data in range', transform=ax.transAxes,
                        ha='center', va='center')
            ax.legend(loc='upper right', fontsize=HIST_MEDIAN_LABEL_SIZE)
            ax.set_xlim(lo, hi)
            ax.tick_params(labelsize=HIST_TICK_LABEL_SIZE)
            if quantity == 'mass':
                ticks = np.linspace(lo, hi, 4 if hi-lo < 0.35 else 5)
                ax.set_xticks(ticks if c == 0 else ticks[1:])
            else:
                ax.set_xticks(np.linspace(lo, hi, 4))
            if r == 0:
                ax.set_title(MASS_BIN_LABEL_TEMPLATE.format(mass_lo=mass_lo, mass_hi=mass_hi),
                             fontsize=HIST_PANEL_TITLE_SIZE, pad=14)
            if r == 1:
                ax.set_xlabel(xlabel, fontsize=HIST_AXIS_LABEL_SIZE)
            if c == 0:
                ax.set_ylabel('Fraction per bin', fontsize=HIST_AXIS_LABEL_SIZE)
                ax.text(-0.31, 0.5, row_label, transform=ax.transAxes,
                        rotation=90, va='center', ha='center', fontsize=HIST_AXIS_LABEL_SIZE)

    axes[0, 0].set_ylim(0, 1.1 * ymax if ymax > 0 else 1.0)
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    path = os.path.join(SUMMARY_DIR, filename)
    fig.savefig(path, dpi=SAVEFIG_DPI, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f'\nSaved: {path}')


def main():
    ra, dec, logm, z, is_galaxy, age_light, age_mass, age_units, ebv = load_firefly(FIREFLY_PATH)
    mask = build_selection(ra, dec, logm, z, is_galaxy)
    age_light = age_to_years(np.where(mask, age_light, np.nan), age_units[0], AGE_LIGHT_FIELD)
    age_mass = age_to_years(np.where(mask, age_mass, np.nan), age_units[1], AGE_MASS_FIELD)
    plot_age_histograms(logm, mask, age_light, age_mass)
    subsamples = build_age_subsamples(logm, mask, age_light, age_mass)
    print_median_stellar_ages(age_light, age_mass, subsamples)
    plot_subsample_histograms(logm, subsamples, 'mass')
    plot_subsample_histograms(ebv, subsamples, 'ebv')


if __name__ == '__main__':
    main()
