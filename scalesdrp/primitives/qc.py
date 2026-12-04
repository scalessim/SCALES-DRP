"""Quality-control indicators for SCALES DRP products.

See QC_indicators_proposal.md (DRP_testing) for the indicator definitions.
"""
import numpy as np
import astropy.io.fits as pyfits
from pathlib import Path
import os

def _robust_rms(v, nsig=5.0):
    """RMS after clipping |v - median| > nsig * 1.4826 MAD. Returns (rms, outlier fraction)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    keep = np.abs(v - med) <= nsig * mad if mad > 0 else np.ones(v.size, bool)
    return float(np.sqrt(np.mean(v[keep] ** 2))), float(1.0 - keep.mean())


def wavelength_loo_residuals(lams, fitarr, deg=3, cov_frac=0.9, drop_ends=True):
    """Leave-one-wavelength-out test of the per-lenslet wavelength interpolation (QWAVRMS).

    Mirrors ProcessMonochrom.interp_gauss_spots(method='poly'): each lenslet with fits at
    more than cov_frac of the wavelengths has its spot x and y positions fit by a
    degree-`deg` polynomial in wavelength. Here each fitted wavelength is predicted from
    a fit to all the others, and the prediction error is split into the components along
    and across the local trace direction.

    The leave-one-out residuals are exact and computed without refitting, from the
    least-squares hat matrix: e_i = r_i / (1 - h_ii).

    Parameters
    ----------
    lams : (nlam,) monochromator wavelengths [um]
    fitarr : (nlam, ny, nx, >=3) Gaussian spot parameters [amp, x, y, ...]
    drop_ends : exclude the shortest and longest fitted wavelength of each lenslet from
        the summary. Leaving those out tests extrapolation, which the interpolated
        products never do.

    Returns
    -------
    dict with per-spot arrays 'along', 'cross' [px] and 'dlam' [um] (nlam, ny, nx; NaN
    where not tested), per-lenslet RMS maps 'rms_along_map', 'rms_cross_map' (ny, nx),
    and the summary 'cards': {key: (value, comment)} for the QC header.
    """
    lams = np.asarray(lams, float)
    fitarr = np.asarray(fitarr, float)
    nlam, ny, nx = fitarr.shape[:3]
    along = np.full((nlam, ny, nx), np.nan)
    cross = np.full((nlam, ny, nx), np.nan)
    dlam = np.full((nlam, ny, nx), np.nan)
    l0 = 0.5 * (lams.min() + lams.max())
    ls = 0.5 * (lams.max() - lams.min()) or 1.0
    nlens = 0
    for iy in range(ny):
        for ix in range(nx):
            amp = fitarr[:, iy, ix, 0]
            pos = fitarr[:, iy, ix, 1:3]
            if np.count_nonzero(np.isfinite(amp)) <= cov_frac * nlam:
                continue
            ok = np.isfinite(pos).all(axis=1)
            idx = np.where(ok)[0]
            if idx.size < deg + 3:
                continue
            t = (lams[idx] - l0) / ls
            V = np.vander(t, deg + 1)
            try:
                G = np.linalg.inv(V.T @ V)
            except np.linalg.LinAlgError:
                continue
            beta = G @ (V.T @ pos[idx])
            r = pos[idx] - V @ beta
            h = np.einsum('ij,jk,ik->i', V, G, V)
            e = r / (1.0 - h)[:, None]
            # local trace direction from the full fit: d(x, y)/d(lambda)
            dV = np.vander(t, deg + 1)[:, 1:] * np.arange(deg, 0, -1)
            dpos = (dV @ beta[:-1]) / ls  # px per um
            speed = np.hypot(dpos[:, 0], dpos[:, 1])
            with np.errstate(invalid='ignore', divide='ignore'):
                tx, tyy = dpos[:, 0] / speed, dpos[:, 1] / speed
            a = e[:, 0] * tx + e[:, 1] * tyy
            c = -e[:, 0] * tyy + e[:, 1] * tx
            sel = np.ones(idx.size, bool)
            if drop_ends:
                sel[[0, -1]] = False
            along[idx[sel], iy, ix] = a[sel]
            cross[idx[sel], iy, ix] = c[sel]
            with np.errstate(invalid='ignore', divide='ignore'):
                dlam[idx[sel], iy, ix] = a[sel] / speed[sel]
            nlens += 1

    with np.errstate(invalid='ignore'), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        rms_along_map = np.sqrt(np.nanmean(along ** 2, axis=0))
        rms_cross_map = np.sqrt(np.nanmean(cross ** 2, axis=0))

    rms_a, out_a = _robust_rms(along)
    rms_c, _ = _robust_rms(cross)
    rms_l, _ = _robust_rms(dlam)
    fa = np.abs(along[np.isfinite(along)])
    p90 = float(np.percentile(fa, 90)) if fa.size else np.nan
    cards = {
        'QWAVRMS': (rms_a, 'LOO wavelength interp resid, along trace [px]'),
        'QWAVP90': (p90, 'LOO |resid| along trace, 90th pct [px]'),
        'QWAVXRM': (rms_c, 'LOO wavelength interp resid, across trace [px]'),
        'QWAVNM': (rms_l * 1e3 if np.isfinite(rms_l) else np.nan,
                   'LOO wavelength interp resid [nm]'),
        'QWAVOUT': (out_a, 'Fraction of LOO resid clipped as >5 sigma'),
        'QWAVNLN': (int(nlens), 'Lenslets in the LOO wavelength test'),
        'QWAVDEG': (int(deg), 'Polynomial degree of wavelength interp'),
    }
    return dict(along=along, cross=cross, dlam=dlam, rms_along_map=rms_along_map,
                rms_cross_map=rms_cross_map, cards=cards)


def shift_residual_improvement(ref_im, new_im, xy, offsets, half, ref_noise=None,
                               new_noise=None):
    """Image-based test of a rectmat shift (RSIMPRV).

    For each spot, the stamp of new_im around its shifted position is modelled by the
    reference image (what the scan's rectmat was built from) in two ways: unshifted,
    i.e. what the scan's rectmat assumes, and moved by the fitted offsets, i.e. what the
    shifted rectmat assumes. Each model gets its own per-spot scale and offset, so lamp
    flux changes between the frames don't count. The pixels are the same for both.

    This uses every pixel of each stamp, not the spot fits the shift came from, so it
    is an independent check that the shift lines the reference spots up with the data.

    Parameters
    ----------
    ref_im, new_im : 2-D background-subtracted reference (scan) and new images
    xy : (N, 2) spot positions in the reference image [px]
    offsets : (N, 2) fitted offsets (new - reference) at those spots [px]
    half : stamp half-size [px]; the stamp is (2*half+1)^2
    ref_noise, new_noise : per-pixel noise of the two images, for the normalised residual

    Returns
    -------
    dict with per-spot 'rms_before', 'rms_after' and the QC 'cards'.
    """
    from scipy.ndimage import map_coordinates, spline_filter
    ref = np.nan_to_num(np.asarray(ref_im, float))
    new = np.nan_to_num(np.asarray(new_im, float))
    ny, nx = new.shape
    coeffs = spline_filter(ref, order=3)
    g = np.arange(-half, half + 1)
    gy, gx = np.meshgrid(g, g, indexing='ij')
    before, after, scales = [], [], []
    for (x0, y0), (ox, oy) in zip(np.asarray(xy, float), np.asarray(offsets, float)):
        cx, cy = int(round(x0 + ox)), int(round(y0 + oy))
        if cx - half < 0 or cy - half < 0 or cx + half >= nx or cy + half >= ny:
            continue
        yy, xx = gy + cy, gx + cx
        d = new[yy, xx].ravel()
        res = []
        for sx, sy in ((0.0, 0.0), (ox, oy)):
            m = map_coordinates(coeffs, [(yy - sy).ravel(), (xx - sx).ravel()],
                                order=3, prefilter=False, mode='nearest')
            A = np.column_stack([m, np.ones_like(m)])
            coef = np.linalg.lstsq(A, d, rcond=None)[0]
            res.append(np.sqrt(np.mean((d - A @ coef) ** 2)))
        before.append(res[0])
        after.append(res[1])
        scales.append(coef[0])
    before, after = np.array(before), np.array(after)
    n = before.size
    if n:
        b_med, a_med = float(np.median(before)), float(np.median(after))
        improve = a_med / b_med if b_med > 0 else np.nan
        frac_worse = float(np.mean(after > before))
    else:
        b_med = a_med = improve = frac_worse = np.nan
    noise = np.nan
    if ref_noise is not None and new_noise is not None and n:
        s = float(np.median(scales))
        noise = float(np.hypot(new_noise, s * ref_noise))
    cards = {
        'RSIMPRV': (improve, 'Median spot resid RMS, shifted / unshifted'),
        'RSRESB': (b_med, 'Median spot resid RMS, unshifted model'),
        'RSRESA': (a_med, 'Median spot resid RMS, shifted model'),
        'RSRESAN': (a_med / noise if np.isfinite(noise) and noise > 0 else np.nan,
                    'Shifted-model resid RMS / pixel noise'),
        'RSWORSE': (frac_worse, 'Fraction of spots worse after the shift'),
        'RSNIMPR': (int(n), 'Spots in the RSIMPRV test'),
    }
    return dict(rms_before=before, rms_after=after, cards=cards)


QC_VERSION = '1.0'

# rmat_shift thresholds (see QC_indicators_proposal.md, section B)
RS_SCAT_MAX = 0.75       # px, per-spot scatter about the model (hard)
RS_IMPRV_MAX = 1.05      # shifted / unshifted residual RMS (hard)
RS_ERR_WARN = 0.05       # px, shift uncertainty
RS_PCDIF_WARN = 0.25     # px, Gaussian-fit vs cross-correlation shift
RS_CENDF_WARN = 0.10     # px, Gaussian-fit vs centroid shift
RS_OUTFR_WARN = 0.10     # fraction of spots clipped
RS_GRAD_WARN = 0.10      # px per 1000 px, shift-only model
RS_SCALE_WARN = 1e-3     # |affine scale - 1|
RS_ROT_WARN = 0.02       # deg, affine rotation
RS_SHMAG_WARN = 0.40     # |shift| / lenslet pitch (largest expected carousel shift ~0.32)
# Hard: a shift of more than half the pitch cannot come from the carousel (<= ~6 px,
# ~0.32 pitch) and the default search box cannot reach it, so the match is to the wrong
# lenslet (e.g. a starting guess one pitch off).
RS_SHMAG_MAX = 0.50
RS_RESAN_WARN = 2.0      # shifted-model residual / pixel noise

RS_HARD = ['RSMETHOD', 'RSEDGE', 'RSSCAT', 'RSNSPOT', 'RSBKGOK', 'RSWAVDF', 'RSMCLK',
           'RSNKIND', 'RSIMPRV', 'QCPAR', 'RSSHMAG']
RS_WARN = ['RSDXERR', 'RSPCDIF', 'RSCENDF', 'RSOUTFR', 'RSGRAD', 'RSAFFIN', 'RSSHMAG',
           'RSRESAN']


def _f(v):
    """float, or nan for None / non-numeric."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def rmat_shift_qc(v):
    """QC cards and pass/fail bits for one rmat_shift result.

    v is a dict of the measured values (keys below; missing ones count as missing):
      method, xcorr_on_edge, scatter, n_spots, min_spots, neg_frac, neg_frac_max,
      ref_wave, monowave, tol_nm, mclock_frame, mclock_scan, bkg_mismatch (list of str),
      n_written, n_requested (None when no rectmats were requested, e.g. measure only),
      dx, dy, dx_err, dy_err, dx_pc, dy_pc, dx_centroid, dy_centroid, outlier_frac,
      dx_grad, dy_grad (each (gx, gy) or None), affine (dict or None), pitch ((px, py)
      or None), rs_cards (from shift_residual_improvement), parent_flag ('GOOD', 'BAD'
      or None).

    Rule: a check whose value is missing fails; a check that does not apply (the step
    was not run) is N/A and is not counted.

    Returns (cards, failed, warned): cards is {key: (value, comment)} in header order,
    failed and warned the lists of failed hard checks and raised warnings.
    """
    nan = np.nan
    fail, warn = {}, {}
    vals = {}

    def hard(key, value, bad, comment, na=False):
        vals[key] = (value, comment)
        if not na:
            fail[key] = bool(bad)

    def soft(key, bad):
        warn[key] = bool(bad)

    method = v.get('method')
    hard('RSMETHOD', str(method), method != 'gauss_fit',
         'Shift method (gauss_fit; xcorr = fallback)')
    edge = v.get('xcorr_on_edge')
    hard('RSEDGE', bool(edge) if edge is not None else 'N/A', edge is None or bool(edge),
         'Xcorr peak on search-box edge')
    scat = _f(v.get('scatter'))
    hard('RSSCAT', scat, not scat <= RS_SCAT_MAX, f'Per-spot scatter about model [px], max {RS_SCAT_MAX}')
    ns, nmin = v.get('n_spots'), v.get('min_spots', 20)
    hard('RSNSPOT', int(ns) if ns is not None else 'N/A', ns is None or ns < nmin,
         f'Spots passing S/N cut, min {nmin}')
    nf = v.get('neg_frac')
    nfmax = v.get('neg_frac_max', 0.1)
    vals['RSBKGNF'] = (_f(nf), 'Spots with a negative bkg spot nearby, frac')
    hard('RSBKGOK', (not nf > nfmax) if nf is not None else 'N/A', nf is not None and nf > nfmax,
         f'Background spot-free (RSBKGNF <= {nfmax})', na=nf is None)
    wdf = abs(_f(v.get('ref_wave')) - _f(v.get('monowave')))
    tol = v.get('tol_nm', 0.5)
    hard('RSWAVDF', wdf, not wdf <= tol, f'|scan - frame MONOWAVE| [nm], max {tol}')
    mf, ms = v.get('mclock_frame'), v.get('mclock_scan')
    mism = list(v.get('bkg_mismatch') or [])
    if mf is None or ms is None:
        mc_na, mc_bad = not mism, bool(mism)
    else:
        mc_na, mc_bad = False, str(mf).strip() != str(ms).strip() or bool(mism)
    hard('RSMCLK', ('N/A' if mc_na else (not mc_bad)), mc_bad,
         'MCLOCK/EXPTIME/mode match scan and bkg', na=mc_na)
    if mism:
        vals['RSMCLKX'] = (','.join(mism)[:68], 'Mismatched keys')
    nw, nr = v.get('n_written'), v.get('n_requested')
    if nr:
        fr = nw / nr
        hard('RSNKIND', fr, fr < 1, 'Rectmat kinds written / requested')
    else:
        hard('RSNKIND', 'N/A', False, 'Rectmat kinds written / requested', na=True)
    rs = v.get('rs_cards') or {}
    imp = _f(rs.get('RSIMPRV', (nan,))[0])
    hard('RSIMPRV', imp, not imp <= RS_IMPRV_MAX,
         f'Spot resid RMS shifted/unshifted, max {RS_IMPRV_MAX}')
    pf = v.get('parent_flag')
    hard('QCPAR', pf if pf else 'N/A', pf == 'BAD', 'QCFLAG of the parent scan calibration',
         na=not pf)

    # ---- values and warnings
    aff = v.get('affine')
    vals['RSMODEL'] = ('affine' if aff else 'shift', 'Shift model applied')
    if aff and aff.get('coef') is not None:
        sx, sy = _f(aff['coef'][0][0]), _f(aff['coef'][1][0])
    else:
        sx, sy = _f(v.get('dx')), _f(v.get('dy'))
    vals['RSDX'] = (sx, 'Applied x shift [px] (at det. center if affine)')
    vals['RSDY'] = (sy, 'Applied y shift [px] (at det. center if affine)')
    ex, ey = _f(v.get('dx_err')), _f(v.get('dy_err'))
    vals['RSDXERR'] = (ex, 'x shift uncertainty [px]')
    vals['RSDYERR'] = (ey, 'y shift uncertainty [px]')
    soft('RSDXERR', max(ex, ey) > RS_ERR_WARN)
    pc = max(abs(_f(v.get('dx')) - _f(v.get('dx_pc'))), abs(_f(v.get('dy')) - _f(v.get('dy_pc'))))
    vals['RSPCDIF'] = (pc, '|fit - xcorr shift| [px]')
    soft('RSPCDIF', pc > RS_PCDIF_WARN)
    cd = max(abs(_f(v.get('dx')) - _f(v.get('dx_centroid'))),
             abs(_f(v.get('dy')) - _f(v.get('dy_centroid'))))
    vals['RSCENDF'] = (cd, '|fit - centroid shift| [px]')
    soft('RSCENDF', cd > RS_CENDF_WARN)
    of = _f(v.get('outlier_frac'))
    vals['RSOUTFR'] = (of, 'Fraction of spots clipped as outliers')
    soft('RSOUTFR', of > RS_OUTFR_WARN)
    gx, gy = v.get('dx_grad'), v.get('dy_grad')
    if gx is not None and gy is not None:
        vals['RSGRADX'] = (float(np.hypot(*gx)), '|d(dx)/d(x,y)| [px per 1000 px]')
        vals['RSGRADY'] = (float(np.hypot(*gy)), '|d(dy)/d(x,y)| [px per 1000 px]')
        # a gradient only matters when the shift-only model was applied
        soft('RSGRAD', not aff and max(np.abs(gx).max(), np.abs(gy).max()) > RS_GRAD_WARN)
    if aff:
        vals['RSSCLX'] = (_f(aff.get('scale_x')), 'Affine x scale')
        vals['RSSCLY'] = (_f(aff.get('scale_y')), 'Affine y scale')
        vals['RSROT'] = (_f(aff.get('rotation_deg')), 'Affine rotation [deg]')
        vals['RSSHEAR'] = (_f(aff.get('shear')), 'Affine shear')
        soft('RSAFFIN', max(abs(_f(aff.get('scale_x')) - 1), abs(_f(aff.get('scale_y')) - 1))
             > RS_SCALE_WARN or abs(_f(aff.get('rotation_deg'))) > RS_ROT_WARN)
    pitch = v.get('pitch')
    if pitch:
        sm = max(abs(_f(v.get('dx'))) / pitch[0], abs(_f(v.get('dy'))) / pitch[1])
        hard('RSSHMAG', sm, not sm <= RS_SHMAG_MAX,
             f'|shift| / lenslet pitch, max {RS_SHMAG_MAX}')
        soft('RSSHMAG', sm > RS_SHMAG_WARN)
    else:
        hard('RSSHMAG', 'N/A', False, f'|shift| / lenslet pitch, max {RS_SHMAG_MAX}', na=True)
    for k in ('RSRESAN', 'RSRESB', 'RSRESA', 'RSWORSE', 'RSNIMPR'):
        if k in rs:
            vals[k] = rs[k]
    soft('RSRESAN', _f(rs.get('RSRESAN', (nan,))[0]) > RS_RESAN_WARN)

    # ---- combined flag
    fbits = sum(1 << i for i, k in enumerate(RS_HARD) if fail.get(k))
    wbits = sum(1 << i for i, k in enumerate(RS_WARN) if warn.get(k))
    failed = [k for k in RS_HARD if fail.get(k)]
    warned = [k for k in RS_WARN if warn.get(k)]
    cards = {
        'QCFLAG': ('BAD' if fbits else 'GOOD', 'Overall QC: BAD if any hard check failed'),
        'QCVER': (QC_VERSION, 'QC scheme version'),
        'QCBITS': (int(fbits), 'Failed hard checks (bit n = QCBn)'),
        'QCWBITS': (int(wbits), 'Raised warnings (bit n = QCWn)'),
        'QCNWARN': (len(warned), 'Number of warnings'),
        'QCNNA': (len([k for k in RS_HARD if k not in fail]), 'Hard checks not applicable'),
    }
    for i, k in enumerate(RS_HARD):
        cards[f'QCB{i}'] = (k, 'Hard check for bit %d' % i)
    for i, k in enumerate(RS_WARN):
        cards[f'QCW{i}'] = (k, 'Warning for bit %d' % i)
    cards.update(vals)
    return cards, failed, warned


def cards_to_header(cards):
    hdr = pyfits.Header()
    set_cards(hdr, cards)
    return hdr


def set_cards(hdr, cards):
    """Write {key: (value, comment)} to a FITS header; non-finite floats become 'N/A'."""
    for k, (v, c) in cards.items():
        if isinstance(v, np.generic):
            v = v.item()
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            v = 'N/A'
        if isinstance(v, float):
            v = float(f'{v:.6g}')
        hdr[k] = (v, c)
    return hdr


def update_qc_file(path, cards, images=None, ifsmode=None):
    """Create or update a QC summary file (e.g. {scmode}_calib_qc.fits).

    Cards are merged into the primary header, so steps can add their own indicators
    one at a time. images: {EXTNAME: 2-D array} written (replaced) as image extensions.
    """
    import os
    if os.path.exists(path):
        with pyfits.open(path) as hl:
            hdus = [h.copy() for h in hl]
    else:
        hdus = [pyfits.PrimaryHDU()]
        if ifsmode is not None:
            hdus[0].header['IFSMODE'] = ifsmode
    set_cards(hdus[0].header, cards)
    for name, arr in (images or {}).items():
        hdus = [h for h in hdus if h.name != name.upper()]
        hdus.append(pyfits.ImageHDU(np.asarray(arr, np.float32), name=name.upper()))
    pyfits.HDUList(hdus).writeto(path, overwrite=True)
    return path


# =====================================================================================
# Shared: combined flag cards for a product
# =====================================================================================

def _flag_cards(prefix, hard_keys, warn_keys, fail, warn):
    """QCFLAG etc. for one product, plus prefixed copies ({prefix}FLAG, {prefix}BITS,
    {prefix}WBITS) and bit-name cards {prefix}B{n} / {prefix}W{n}.

    The prefixed cards survive when a later step (e.g. the cube) writes its own
    QCFLAG/QCBITS on a header that inherited them.
    """
    fbits = sum(1 << i for i, k in enumerate(hard_keys) if fail.get(k))
    wbits = sum(1 << i for i, k in enumerate(warn_keys) if warn.get(k))
    failed = [k for k in hard_keys if fail.get(k)]
    warned = [k for k in warn_keys if warn.get(k)]
    flag = 'BAD' if fbits else 'GOOD'
    cards = {
        'QCFLAG': (flag, 'Overall QC: BAD if any hard check failed'),
        'QCVER': (QC_VERSION, 'QC scheme version'),
        'QCBITS': (int(fbits), f'Failed hard checks (bit n = {prefix}Bn)'),
        'QCWBITS': (int(wbits), f'Raised warnings (bit n = {prefix}Wn)'),
        'QCNWARN': (len(warned), 'Number of warnings'),
        f'{prefix}FLAG': (flag, f'{prefix} QC flag'),
        f'{prefix}BITS': (int(fbits), f'{prefix} failed hard checks'),
        f'{prefix}WBITS': (int(wbits), f'{prefix} raised warnings'),
        f'{prefix}NNA': (len([k for k in hard_keys if k not in fail]),
                         'Hard checks not applicable'),
    }
    for i, k in enumerate(hard_keys):
        cards[f'{prefix}B{i}'] = (k, 'Hard check for bit %d' % i)
    for i, k in enumerate(warn_keys):
        cards[f'{prefix}W{i}'] = (k, 'Warning for bit %d' % i)
    return cards, failed, warned


class _Checks:
    """Collects values, hard-check failures and warnings.

    hard(): a missing (non-finite) value fails; na=True skips the check.
    """

    def __init__(self):
        self.vals, self.fail, self.warn = {}, {}, {}

    def value(self, key, value, comment):
        self.vals[key] = (value, comment)

    def hard(self, key, value, bad, comment, na=False):
        self.vals[key] = ('N/A' if na else value, comment)
        if not na:
            v = _f(value) if not isinstance(value, (bool, np.bool_, str)) else 0.0
            self.fail[key] = bool(bad) or not np.isfinite(v)

    def soft(self, key, value, bad, comment, na=False):
        self.vals[key] = ('N/A' if na else value, comment)
        if not na:
            self.warn[key] = bool(bad)


# =====================================================================================
# D. Ramp fitting (L1)
# =====================================================================================

# Thresholds (QC_indicators_proposal.md, section D). ⚑ = starting values to tune.
RQ_NANFR_MAX = 0.01      # non-finite fraction of the final slope (hard)
RQ_SATE_MAX = 0.01       # fraction with < 2 usable reads (hard)
RQ_CHI2_MAX = 3.0        # median reduced ramp chi^2 (hard)
RQ_CHI2P99_WARN = 10.0   # 99th percentile reduced ramp chi^2
RQ_SATFR_WARN = 0.05     # DQ SATURATED fraction
RQ_NBRFR_WARN = 0.05     # DQ SAT_NEIGHBOR fraction
RQ_BADSAT_WARN = 0.01    # DQ INVALID_SAT_MAP fraction
RQ_MSKIGN_WARN = 0.001   # saturation mask ignored (no differences left)
RQ_JUMPF_WARN = 0.01     # jump-flagged fraction of read differences
RQ_OLSFR_WARN = 0.01     # OLS-fallback fraction
RQ_BPMFR_WARN = 0.02     # BPM fraction
RQ_BORDER = 4            # reference-pixel border excluded from all fractions

RQ_HARD = ['RQNREAD', 'RQNANFR', 'RQSATE', 'RQCHI2']
RQ_WARN = ['RQCHI2P9', 'RQSATFR', 'RQNBRFR', 'RQBADSAT', 'RQMSKIGN', 'RQJUMPF',
           'RQOLSFR', 'RQBPMFR', 'RQEXC']

# saturation_correct.RAMP_DQ bits
_DQ_BPM, _DQ_SAT, _DQ_NBR, _DQ_BADSAT = 1, 2, 4, 8


def _active(shape, border=RQ_BORDER):
    m = np.zeros(shape, bool)
    m[border:shape[0] - border, border:shape[1] - border] = True
    return m


def ramp_qc(slope, *, n_reads, chisq=None, info=None, dq=None, n_good_reads=None,
            pedestal=None, sat_applied=False, bpm_applied=False, lin_applied=None,
            bpm=None):
    """QC cards for one L1 ramp fit (section D of QC_indicators_proposal.md).

    slope : final L1 slope image (after BPM correction), DN/s
    n_reads : number of reads in the ramp (1 for a single-read frame)
    chisq : raw ramp chi^2 from ramp_fit (None for single reads)
    info : scales_basic.RAMP_FIT_LAST_INFO from the same ramp_fit call (dof,
           jump_count, ols_mask, n_exceptions, n_satmask_ignored)
    dq : L1 DQ map (saturation_correct bits) or None if the saturation mask was off
    n_good_reads : per-pixel reads kept by the saturation mask (good_read_mask.sum(0))
    pedestal : ramp_fit pedestal [DN], for RQPEDMED
    sat_applied, bpm_applied, lin_applied : whether each step ran (None = unknown)
    bpm : bad-pixel mask (bool) when dq is None, for RQBPMFR

    Returns (cards, failed, warned).
    """
    c = _Checks()
    slope = np.asarray(slope)
    act = _active(slope.shape)
    npix = int(act.sum())
    single = n_reads is None or int(n_reads) < 2
    na_ramp = single

    c.hard('RQNREAD', int(n_reads) if n_reads is not None else 'N/A',
           single, 'Reads in the ramp, min 2')
    nanfr = float(np.mean(~np.isfinite(slope[act])))
    c.hard('RQNANFR', nanfr, nanfr > RQ_NANFR_MAX,
           f'Non-finite L1 pixel fraction, max {RQ_NANFR_MAX}')

    # < 2 usable reads: saturated too early for a slope
    na_sat = na_ramp or not sat_applied or n_good_reads is None
    sate = np.nan if na_sat else float(np.mean(np.asarray(n_good_reads)[act] < 2))
    c.hard('RQSATE', sate, sate > RQ_SATE_MAX,
           f'Frac. with < 2 usable reads, max {RQ_SATE_MAX}', na=na_sat)

    # reduced ramp chi^2
    info = info or {}
    dof = info.get('dof')
    if not na_ramp and chisq is not None and dof is not None:
        d = np.asarray(dof, float)
        x = np.asarray(chisq, float)
        ok = act & (d > 0) & np.isfinite(x)
        rc = x[ok] / d[ok]
        chi2 = float(np.median(rc)) if rc.size else np.nan
        chi2p = float(np.percentile(rc, 99)) if rc.size else np.nan
        na_chi = False
    else:
        chi2 = chi2p = np.nan
        na_chi = True
    c.hard('RQCHI2', chi2, chi2 > RQ_CHI2_MAX,
           f'Median reduced ramp chi2, max {RQ_CHI2_MAX}', na=na_chi)
    c.soft('RQCHI2P9', chi2p, chi2p > RQ_CHI2P99_WARN,
           f'99th pct reduced ramp chi2, warn > {RQ_CHI2P99_WARN:g}', na=na_chi)

    if n_good_reads is not None and not na_ramp:
        c.value('RQRDMED', float(np.median(np.asarray(n_good_reads)[act])),
                'Median usable reads per pixel')

    # DQ fractions
    if dq is not None and not na_ramp:
        q = np.asarray(dq).astype(np.uint32)[act]
        for key, bit, lim, txt in (('RQSATFR', _DQ_SAT, RQ_SATFR_WARN, 'DQ SATURATED'),
                                   ('RQNBRFR', _DQ_NBR, RQ_NBRFR_WARN, 'DQ SAT_NEIGHBOR'),
                                   ('RQBADSAT', _DQ_BADSAT, RQ_BADSAT_WARN, 'DQ INVALID_SAT_MAP')):
            fr = float(np.mean((q & bit) != 0))
            c.soft(key, fr, fr > lim, f'{txt} fraction, warn > {lim:g}')
        bpmfr = float(np.mean((q & _DQ_BPM) != 0))
    else:
        for key in ('RQSATFR', 'RQNBRFR', 'RQBADSAT'):
            c.soft(key, None, False, 'DQ fraction (saturation mask off)', na=True)
        bpmfr = float(np.mean(np.asarray(bpm, bool)[act])) if bpm is not None else np.nan
    c.soft('RQBPMFR', bpmfr, bpmfr > RQ_BPMFR_WARN,
           f'BPM fraction, warn > {RQ_BPMFR_WARN:g}', na=not np.isfinite(bpmfr))

    # ramp_fit diagnostics
    if not na_ramp and info:
        ign = info.get('n_satmask_ignored')
        fr = ign / slope.size if ign is not None else np.nan
        c.soft('RQMSKIGN', fr, fr > RQ_MSKIGN_WARN,
               f'Sat. mask ignored (no diffs left), warn > {RQ_MSKIGN_WARN:g}')
        jc = info.get('jump_count')
        jf = (float(np.asarray(jc)[act].sum()) / (npix * (int(n_reads) - 1))
              if jc is not None else np.nan)
        c.soft('RQJUMPF', jf, jf > RQ_JUMPF_WARN,
               f'Jump-flagged frac. of read diffs, warn > {RQ_JUMPF_WARN:g}')
        om = info.get('ols_mask')
        of = float(np.mean(np.asarray(om)[act])) if om is not None else np.nan
        c.soft('RQOLSFR', of, of > RQ_OLSFR_WARN,
               f'OLS-fallback pixel fraction, warn > {RQ_OLSFR_WARN:g}')
        nexc = sum((info.get('n_exceptions') or {}).values())
        c.soft('RQEXC', int(nexc), nexc > 0, 'fitramp calls that raised (rows)')
        if info.get('gain_median') is not None:
            c.value('RQGAIN', float(info['gain_median']), 'Median gain used [e-/DN]')
    else:
        for key in ('RQMSKIGN', 'RQJUMPF', 'RQOLSFR', 'RQEXC'):
            c.soft(key, None, False, 'ramp_fit diagnostic', na=True)

    if pedestal is not None and not na_ramp:
        p = np.asarray(pedestal, float)[act]
        c.value('RQPEDMED', float(np.nanmedian(p)) if np.isfinite(p).any() else np.nan,
                'Median ramp pedestal [DN]')

    for key, v, txt in (('RQSATAPP', sat_applied, 'Saturation mask applied'),
                        ('RQBPMAPP', bpm_applied, 'BPM correction applied'),
                        ('RQLINAPP', lin_applied, 'Linearity correction applied')):
        c.value(key, 'N/A' if v is None else bool(v), txt)

    cards, failed, warned = _flag_cards('RQ', RQ_HARD, RQ_WARN, c.fail, c.warn)
    cards.update(c.vals)
    return cards, failed, warned


# =====================================================================================
# C. Extracted cubes (L2)
# =====================================================================================

CQ_NANFR_MAX = 0.02      # NaN voxel fraction inside the FOV (hard)
CQ_XCHI2_MAX = 5.0       # median reduced chi^2 of R @ cube vs L1 on trace pixels (hard)
CQ_LSFAIL_MAX = 0.01     # failed per-lenslet lsmr fraction (hard, chi^2 path)
CQ_XRES_WARN = 0.10      # residual / data RMS on trace pixels
CQ_NEGFR_WARN = 0.01     # voxels < -3 sigma
CQ_ERRINF_WARN = 0.01    # non-finite error voxels inside the FOV
CQ_LSCHI_WARN = 5.0      # median per-lenslet chi^2/dof (chi^2 path)
CQ_TRACE_FRAC = 0.05     # trace pixel: profile weight >= 5% of the median
CQ_BRIGHT_NSIG = 5.0     # CQXCHI2S pixels: |model| > 5 sigma
# CQXCHI2S warning limits per mode family ⚑: above the PSF-model floor (LowRes ~2-3,
# MedRes 13-70); LowRes-L point source: ~26 unshifted rectmat, ~9 shifted.
CQ_XCHI2S_WARN = {'LowRes': 15.0, 'MedRes': 100.0}
CQ_XCHI2S_DEFAULT = 15.0


def cq_xchi2s_limit(ifsmode):
    if ifsmode:
        for k, v in CQ_XCHI2S_WARN.items():
            if str(ifsmode).startswith(k):
                return v
    return CQ_XCHI2S_DEFAULT

CQ_HARD = ['CQRMPAR', 'CQWCS', 'CQL1QC', 'CQNANFR', 'CQXCHI2', 'CQLSFAIL']
CQ_WARN = ['CQXCHI2S', 'CQXRES', 'CQNEGFR', 'CQERRINF', 'CQLSCHI']


def cube_qc(*, R_det, cube, cube_err, data, sigma, path, ifsmode=None,
            wave_modes=None, l1_header=None, rmat_flag=None, rmat_name=None,
            rmat_path=None, lsq_diag=None, shifted=None):
    """QC cards for one extracted cube (section C of QC_indicators_proposal.md).

    R_det : rectmat oriented (N_det_pixels, N_voxels), the forward model R_det @ cube
    cube, cube_err : extracted cube and its 1-sigma error, BEFORE the lenslet flat
                     (the flat is not part of the forward model)
    data, sigma : the L1 slope image and its 1-sigma uncertainty
    path : 'opt' or 'chi'
    wave_modes : IFS modes with a wavelength table (scales_basic.SCALES_WAVE_CONFIG_UM)
    l1_header : header carrying the L1's RQ cards (its RQFLAG feeds CQL1QC)
    rmat_flag : the rectmat's QCFLAG if known ('GOOD'/'BAD'), else None (N/A)
    rmat_path : rectmat .npz; its embedded header (shifted rectmats from
                start_scales_rmat_shift) supplies rmat_flag and shifted when not given
    lsq_diag : solve_weighted_lsq_per_lenslet diagnostics (chi^2 path)
    shifted : whether the rectmat was shift-corrected (None = unknown)

    Returns (cards, failed, warned).
    """
    import scipy.sparse as sp
    c = _Checks()
    R = sp.csr_matrix(R_det)
    A = np.asarray(cube, float).ravel()
    E = np.asarray(cube_err, float).ravel()
    d = np.asarray(data, float).ravel()
    s = np.asarray(getattr(sigma, 'array', sigma), float).ravel()

    if rmat_path is not None and (rmat_flag is None or shifted is None):
        try:
            from scalesdrp.primitives.scales_basic import read_rectmat_header
            rh = read_rectmat_header(rmat_path)
        except Exception:
            rh = None
        if rmat_flag is None and rh is not None:
            rmat_flag = rh.get('QCFLAG')
        if shifted is None:
            shifted = rh is not None and 'RSDX' in rh
    c.value('CQPATH', path, 'Extraction path (opt / chi)')
    if rmat_name:
        c.value('CQRMAT', str(rmat_name)[-68:], 'Rectmat used')
    if shifted is not None:
        c.value('CQRMSH', bool(shifted), 'Rectmat was shift-corrected')

    c.hard('CQRMPAR', rmat_flag if rmat_flag else 'N/A', rmat_flag == 'BAD',
           'QCFLAG of the rectmat', na=not rmat_flag)
    if wave_modes is not None and ifsmode is not None:
        ok = ifsmode in wave_modes
        c.hard('CQWCS', ok, not ok, 'Wavelength axis from the mode table')
    else:
        c.hard('CQWCS', None, False, 'Wavelength axis from the mode table', na=True)
    l1f = l1_header.get('RQFLAG') if l1_header is not None else None
    c.hard('CQL1QC', l1f if l1f else 'N/A', l1f == 'BAD', 'QCFLAG of the L1 ramp fit',
           na=not l1f)

    # voxels inside the FOV: rectmat column has any weight
    fov = np.diff(R.tocsc().indptr) > 0
    nan_fr = float(np.mean(~np.isfinite(A[fov]))) if fov.any() else np.nan
    c.hard('CQNANFR', nan_fr, nan_fr > CQ_NANFR_MAX,
           f'NaN voxel fraction in FOV, max {CQ_NANFR_MAX}')

    # Forward model vs L1 on trace pixels (rectmat rows with total weight >= 5% of the
    # median nonzero weight): chi^2 path only, R_C2 @ cube before the lenslet flat. On
    # the optimal path the channels overlap along the trace, so R_OPT^T @ cube
    # double-counts light and is not a model of the image (EXT-01).
    #   CQXCHI2  (hard): median per-pixel chi^2. Background-dominated pixels set it, so
    #            it catches a globally wrong noise model or a badly wrong rectmat.
    #   CQXCHI2S (warn): mean chi^2 over bright trace pixels (|model| > 5 sigma), which
    #            responds to misregistration. Its limit is per mode because of the PSF-
    #            model floor (bright-pixel chi^2 ~2-3 for LowRes spots, 13-70 MedRes).
    if path == 'chi':
        w = np.asarray(abs(R).sum(axis=1)).ravel()
        wpos = w[w > 0]
        trace = ((w >= CQ_TRACE_FRAC * np.median(wpos)) if wpos.size
                 else np.zeros_like(w, bool))
        good = trace & np.isfinite(d) & np.isfinite(s) & (s > 0)
        model = R @ np.nan_to_num(A)
        r = d[good] - model[good]
        z2 = (r / s[good]) ** 2
        xchi2 = float(np.median(z2)) if z2.size else np.nan
        c.hard('CQXCHI2', xchi2, xchi2 > CQ_XCHI2_MAX,
               f'Median chi2/px, R@cube vs L1 on traces, max {CQ_XCHI2_MAX:g}')
        c.value('CQNTRACE', int(good.sum()), 'Trace pixels used for CQXCHI2')
        bright = np.abs(model[good]) > CQ_BRIGHT_NSIG * s[good]
        xs = float(np.mean(z2[bright])) if bright.any() else np.nan
        lim = cq_xchi2s_limit(ifsmode)
        c.soft('CQXCHI2S', xs, xs > lim,
               f'Mean chi2/px, |model|>{CQ_BRIGHT_NSIG:g} sigma, warn > {lim:g}',
               na=not bright.any())
        c.value('CQNBRITE', int(bright.sum()), 'Bright trace pixels used for CQXCHI2S')
        xres = (float(np.sqrt(np.sum(r ** 2) / np.sum(d[good] ** 2)))
                if z2.size and np.sum(d[good] ** 2) > 0 else np.nan)
        c.soft('CQXRES', xres, xres > CQ_XRES_WARN,
               f'Resid/data RMS on traces, warn > {CQ_XRES_WARN:g}')
    else:
        for key, txt in (('CQXCHI2', 'Median chi2/px R@cube vs L1 (chi2 path only)'),):
            c.hard(key, None, False, txt, na=True)
        for key, txt in (('CQXCHI2S', 'Bright-pixel chi2/px (chi2 path only)'),
                         ('CQXRES', 'Resid/data RMS on traces (chi2 path only)')):
            c.soft(key, None, False, txt, na=True)

    ok = fov & np.isfinite(A) & np.isfinite(E) & (E > 0)
    neg = float(np.mean(A[ok] < -3 * E[ok])) if ok.any() else np.nan
    c.soft('CQNEGFR', neg, neg > CQ_NEGFR_WARN,
           f'Voxels < -3 sigma, warn > {CQ_NEGFR_WARN:g}')
    einf = float(np.mean(~np.isfinite(E[fov]))) if fov.any() else np.nan
    c.soft('CQERRINF', einf, einf > CQ_ERRINF_WARN,
           f'Non-finite error voxels in FOV, warn > {CQ_ERRINF_WARN:g}')

    if lsq_diag is not None:
        failed_l = np.asarray(lsq_diag['failed'], bool)
        touched = failed_l | (np.asarray(lsq_diag['n_dof']) != 0)
        lf = float(failed_l[touched].mean()) if touched.any() else np.nan
        c.hard('CQLSFAIL', lf, lf > CQ_LSFAIL_MAX,
               f'Failed per-lenslet lsmr fraction, max {CQ_LSFAIL_MAX}')
        lc = np.asarray(lsq_diag['chi2_per_dof'], float)
        lcm = float(np.nanmedian(lc)) if np.isfinite(lc).any() else np.nan
        c.soft('CQLSCHI', lcm, lcm > CQ_LSCHI_WARN,
               f'Median lenslet chi2/dof, warn > {CQ_LSCHI_WARN:g}')
    else:
        c.hard('CQLSFAIL', None, False, 'Failed per-lenslet lsmr fraction', na=True)
        c.soft('CQLSCHI', None, False, 'Median lenslet chi2/dof', na=True)

    cards, failed, warned = _flag_cards('CQ', CQ_HARD, CQ_WARN, c.fail, c.warn)
    cards.update(c.vals)
    return cards, failed, warned


# =====================================================================================
# A. Monochromator calibration (start_scales_calib_sa, per IFS mode)
# =====================================================================================

MQ_NLAM_MIN = 7          # monochromator wavelengths used (hard)
MQ_LAM_TOL = 0.05        # um: lams must reach the mode band edges to within this (hard) ⚑
MQ_LENSFR_MIN = 0.95     # lenslets with >= 90% wavelength coverage / lenslets with any fit (hard) ⚑
MQ_GFAIL_MAX = 0.05      # Gaussian spot-fit failure fraction (hard) ⚑
MQ_RMEMPTY_MAX = 0.02    # empty rectmat voxels for covered lenslets (hard) ⚑
MQ_WAVRMS_WARN = 0.1     # px, leave-one-wavelength-out residual ⚑
MQ_FILLFR_WARN = 0.05    # filled / all grid spots ⚑
MQ_OFFGRD_WARN = 0.15    # off-grid distance, pitch units
MQ_RSPREAD_WARN = 0.3    # (R_P84 - R_P16) / R_med ⚑

MQ_HARD = ['QNLAM', 'QLAMCOV', 'QLENSFR', 'QGFAILF', 'QRMEMPTY', 'QSTEPERR']
MQ_WARN = ['QWAVRMS', 'QFILLFR', 'QNCOLL', 'QOFFGRD', 'QRSPRD', 'QRESANK']


def mono_qc(*, lams, fitarr, posarr=None, band=None, n_gfail=None, res=None, sres=None,
            wloo_cards=None, sinfo=None, filled_set=None, rmat=None, rmat_name=None,
            steps_failed=(), cov_frac=0.9):
    """QC cards for one monochromator calibration (section A of QC_indicators_proposal.md).

    lams : monochromator wavelengths used [um]
    fitarr : Gaussian spot fits (nlam, ny, nx, npar), NaN where no spot
    posarr : spot boxes (nlam, ny, nx, 7); with n_gfail gives the fit-failure fraction
    band : (lmin, lmax) of the mode [um]
    res : estimate_spectral_resolution result (R_pct)
    sres : spot_residuals result (rms_gauss, rms_ank)
    wloo_cards : wavelength_loo_residuals cards (QWAVRMS ...)
    sinfo : assign_spots_to_grid diagnostics (LowRes); filled_set : fill_missing_spots
    rmat : the default rectmat, OPT orientation (N_voxels, N_det), voxel = x + nx*(y + ny*lam)
    steps_failed : names of diagnostic steps that raised

    Returns (cards, failed, warned).
    """
    import scipy.sparse as sp
    c = _Checks()
    lams = np.asarray(lams, float).ravel()
    fa = np.asarray(fitarr, float)
    nl, ny, nx = fa.shape[:3]

    c.hard('QNLAM', int(lams.size), lams.size < MQ_NLAM_MIN,
           f'Monochromator wavelengths used, min {MQ_NLAM_MIN}')
    c.value('QLAMMIN', float(lams.min()) if lams.size else np.nan, 'Shortest wavelength used [um]')
    c.value('QLAMMAX', float(lams.max()) if lams.size else np.nan, 'Longest wavelength used [um]')
    if band is not None and lams.size:
        cov = bool(lams.min() <= band[0] + MQ_LAM_TOL and lams.max() >= band[1] - MQ_LAM_TOL)
        c.hard('QLAMCOV', cov, not cov,
               f'Lams cover {band[0]:g}-{band[1]:g} um to {MQ_LAM_TOL:g} um')
    else:
        c.hard('QLAMCOV', None, False, 'Lams cover the mode band', na=True)

    ok = np.isfinite(fa[..., 0])
    covl = ok.mean(axis=0)
    covered = covl >= cov_frac
    nany = int((covl > 0).sum())
    lensfr = float(covered.sum() / nany) if nany else np.nan
    c.hard('QLENSFR', lensfr, lensfr < MQ_LENSFR_MIN,
           f'Lenslets >= {cov_frac:.0%} wavelength coverage, min {MQ_LENSFR_MIN}')
    c.value('QNLENS', int(covered.sum()), f'Lenslets with >= {cov_frac:.0%} coverage')

    if n_gfail is not None and posarr is not None:
        pa = np.asarray(posarr, float)
        natt = int(np.isfinite(pa[..., [1, 2, 4, 5]]).all(axis=-1).sum())
        gf = n_gfail / natt if natt else np.nan
        c.hard('QGFAILF', gf, gf > MQ_GFAIL_MAX, f'Gaussian spot-fit failures, max {MQ_GFAIL_MAX}')
    else:
        c.hard('QGFAILF', None, False, 'Gaussian spot-fit failures', na=True)

    if rmat is not None:
        R = sp.csr_matrix(rmat)
        nnz = np.diff(R.indptr)
        if nnz.size % (ny * nx) == 0:
            nnz = nnz.reshape(-1, ny, nx)
            empty = float(np.mean(nnz[:, covered] == 0)) if covered.any() else np.nan
        else:
            empty = np.nan
        c.hard('QRMEMPTY', empty, empty > MQ_RMEMPTY_MAX,
               f'Empty rectmat voxels, covered lenslets, max {MQ_RMEMPTY_MAX}')
        if rmat_name:
            c.value('QRMAT', str(rmat_name)[-68:], 'Rectmat used for QRMEMPTY')
    else:
        c.hard('QRMEMPTY', None, False, 'Empty rectmat voxels', na=True)

    steps = [s for s in steps_failed if s]
    c.hard('QSTEPERR', len(steps), len(steps) > 0, 'Diagnostic steps that raised')
    if steps:
        c.value('QSTEPS', ','.join(steps)[:68], 'Steps that raised')

    # ---- warnings and values
    if wloo_cards:
        v = _f(wloo_cards.get('QWAVRMS', (np.nan,))[0])
        c.soft('QWAVRMS', v, v > MQ_WAVRMS_WARN, f'LOO wavelength resid [px], warn > {MQ_WAVRMS_WARN:g}')
    else:
        c.soft('QWAVRMS', None, False, 'LOO wavelength resid [px]', na=True)
    if filled_set is not None:
        nfill = len(filled_set)
        tot = int(ok.sum())
        ff = nfill / tot if tot else np.nan
        c.soft('QFILLFR', ff, ff > MQ_FILLFR_WARN, f'Filled / all grid spots, warn > {MQ_FILLFR_WARN:g}')
    else:
        c.soft('QFILLFR', None, False, 'Filled / all grid spots', na=True)
    if sinfo is not None:
        nc = int(sinfo.get('ncollide', 0))
        c.soft('QNCOLL', nc, nc > 0, 'Grid-assignment cell collisions')
        f = np.asarray(sinfo.get('f', np.nan), float)
        og = float(np.nanmedian(f)) if np.isfinite(f).any() else np.nan
        c.soft('QOFFGRD', og, og > MQ_OFFGRD_WARN, f'Median off-grid distance [pitch], warn > {MQ_OFFGRD_WARN:g}')
    else:
        c.soft('QNCOLL', None, False, 'Grid-assignment cell collisions', na=True)
        c.soft('QOFFGRD', None, False, 'Median off-grid distance [pitch]', na=True)
    if res is not None and res.get('R_pct') is not None:
        rp = np.asarray(res['R_pct'], float)
        rmed = float(np.nanmedian(rp[:, 1]))
        spread = float(np.nanmedian((rp[:, 2] - rp[:, 0]) / rp[:, 1]))
        c.value('QRMED', rmed, 'Median spectral resolving power (Gaussian)')
        c.soft('QRSPRD', spread, spread > MQ_RSPREAD_WARN,
               f'(R_P84-R_P16)/R_med, warn > {MQ_RSPREAD_WARN:g}')
    else:
        c.soft('QRSPRD', None, False, 'Resolving-power spread', na=True)
    if sres is not None:
        rg = np.asarray(sres.get('rms_gauss'), float) if sres.get('rms_gauss') is not None else None
        ra = np.asarray(sres.get('rms_ank'), float) if sres.get('rms_ank') is not None else None
        g = float(np.nanmedian(rg)) if rg is not None and np.isfinite(rg).any() else np.nan
        a = float(np.nanmedian(ra)) if ra is not None and np.isfinite(ra).any() else np.nan
        c.value('QRESGAU', g, 'Median spot resid RMS, Gaussian [% of peak]')
        c.soft('QRESANK', a, a > g, 'Median spot resid RMS, A&K [%]; warn > Gaussian',
               na=not np.isfinite(a))
    else:
        c.soft('QRESANK', None, False, 'Median spot resid RMS, A&K [%]', na=True)

    cards, failed, warned = _flag_cards('MQ', MQ_HARD, MQ_WARN, c.fail, c.warn)
    cards.update(c.vals)
    return cards, failed, warned

def update_linearity_improvement_header(
    header,
    raw_cube,
    corrected_cube,
    fullwell_fraction,
    *,
    good_read_mask=None,
    bpm=None,
    linearity_file=None,
    reference_range=(0.10, 0.30),
    assessment_range=(0.60, 0.90),
    min_pairs=3,
    tolerance=0.01,
    min_reference_rate=0.0,
    min_assessed_pixels=100,
    border=4,
    block_rows=32,
    print_summary=True,
):
    """
    Estimate linearity improvement using consecutive
    read differences without additional ramp fitting.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header updated in place.

    raw_cube : ndarray, 3D
        Detector cube before linearity correction.

    corrected_cube : ndarray, 3D
        Detector cube after linearity correction.

    fullwell_fraction : ndarray, 3D
        Full-well fraction calculated from the original
        detector cube.

    good_read_mask : ndarray, 3D, optional
        True for usable reads. Saturated and otherwise
        rejected reads should be False.

    bpm : ndarray, 2D, optional
        Master bad pixel map.

    linearity_file : linearity calibration file name.

    reference_range : tuple
        Low-signal reference full-well interval.

    assessment_range : tuple
        High-signal assessment full-well interval.

    min_pairs : int
        Minimum valid read differences in each interval.

    tolerance : float
        Relative rate deviation tolerance.

    min_reference_rate : float
        Minimum positive reference signal in DN/read.

    min_assessed_pixels : int
        Minimum number of pixels required for assessment.

    border : int
        Reference pixel border width.

    block_rows : int
        Number of detector rows processed at a time.

    Returns
    -------
    dict
        Linearity improvement statistics.

    Notes
    -----
    Assumes uniform read spacing and approximately
    constant illumination during the exposure.

    This is a read-difference-based linearity diagnostic,
    not the formal RF-03 ramp-fitting verification.
    """

    import numpy as np
    import warnings

    keys = (
        "LINDEVBF",
        "LINDEVAF",
        "LINIMP",
        "LINIMFR",
        "LIN1PBF",
        "LIN1PAF",
        "LINQCN",
    )

    # Initialize keywords so that unavailable QC
    # cannot be confused with a successful assessment.

    for key in keys:
        header[key] = "N/A"

    header["LINQCST"] = "N/A"

    def unavailable(reason):

        if print_summary:
            print(f"Linearity improvement QC: {reason}")

        return {
            "available": False,
            "reason": reason,
        }

    raw = np.asarray(raw_cube)
    corrected = np.asarray(corrected_cube)
    fraction = np.asarray(fullwell_fraction)

    if (
        raw.ndim != 3
        or corrected.shape != raw.shape
        or fraction.shape != raw.shape
    ):
        return unavailable("Invalid input cube shapes")

    nreads, ny, nx = raw.shape

    if (
        min_pairs < 1
        or block_rows < 1
        or border < 0
        or 2 * border >= min(ny, nx)
    ):
        return unavailable("Invalid QC parameters")

    if nreads < 2 * min_pairs + 1:
        return unavailable("Insufficient reads")

    # --------------------------------------------------
    # 1. Eligible detector pixels
    # --------------------------------------------------

    eligible = np.zeros((ny, nx), dtype=bool)

    eligible[
        border:ny-border,
        border:nx-border
    ] = True

    if bpm is not None:

        bpm = np.asarray(bpm)

        if bpm.shape != (ny, nx):
            return unavailable("Invalid BPM shape")

        eligible &= (bpm == 0)

    coefficient_file = Path(linearity_file)
    
    with pyfits.open(linearity_file, memmap=False) as hdul:
        lin_suc = hdul["SUCCESS"].data.copy()
    
    success = np.asarray(lin_suc, dtype=bool)
    if success.shape != (ny, nx):
        return unavailable("Invalid SUCCESS shape")

        eligible &= np.isfinite(success) & (success != 0)

    if good_read_mask is not None:

        good_read_mask = np.asarray(
            good_read_mask, dtype=bool
        )

        if good_read_mask.shape != raw.shape:
            return unavailable("Invalid good-read mask")

    # Output maps.

    deviation_before = np.full(
        (ny, nx), np.nan, dtype=np.float32
    )

    deviation_after = np.full(
        (ny, nx), np.nan, dtype=np.float32
    )

    # --------------------------------------------------
    # 2. Process detector in row blocks
    # --------------------------------------------------

    for y0 in range(border, ny-border, block_rows):

        y1 = min(y0 + block_rows, ny-border)

        raw_block = raw[:, y0:y1, :].astype(
            np.float64
        )

        corrected_block = corrected[
            :, y0:y1, :
        ].astype(np.float64)

        frac_block = fraction[:, y0:y1, :]

        # Consecutive read differences in DN/read.

        d_before = np.diff(raw_block, axis=0)

        d_after = np.diff(corrected_block, axis=0)

        valid = (
            np.isfinite(d_before)
            & np.isfinite(d_after)
            & np.isfinite(frac_block[:-1])
            & np.isfinite(frac_block[1:])
        )

        if good_read_mask is not None:

            good = good_read_mask[:, y0:y1, :]

            valid &= good[:-1] & good[1:]

        valid &= eligible[y0:y1, :][None, :, :]

        # Require both reads of a pair to lie inside
        # the selected full-well interval.

        ref_mask = (
            valid
            & (frac_block[:-1] >= reference_range[0])
            & (frac_block[:-1] <= reference_range[1])
            & (frac_block[1:] >= reference_range[0])
            & (frac_block[1:] <= reference_range[1])
        )

        high_mask = (
            valid
            & (frac_block[:-1] >= assessment_range[0])
            & (frac_block[:-1] <= assessment_range[1])
            & (frac_block[1:] >= assessment_range[0])
            & (frac_block[1:] <= assessment_range[1])
        )

        n_ref = np.sum(ref_mask, axis=0)
        n_high = np.sum(high_mask, axis=0)

        # --------------------------------------------------
        # 3. Reference and high-signal rates
        # --------------------------------------------------

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore", category=RuntimeWarning
            )

            ref_before = np.nanmedian(
                np.where(ref_mask, d_before, np.nan),
                axis=0,
            )

            ref_after = np.nanmedian(
                np.where(ref_mask, d_after, np.nan),
                axis=0,
            )

            high_before = np.nanmedian(
                np.where(high_mask, d_before, np.nan),
                axis=0,
            )

            high_after = np.nanmedian(
                np.where(high_mask, d_after, np.nan),
                axis=0,
            )

        assess = (
            eligible[y0:y1, :]
            & (n_ref >= min_pairs)
            & (n_high >= min_pairs)
            & np.isfinite(ref_before)
            & np.isfinite(ref_after)
            & np.isfinite(high_before)
            & np.isfinite(high_after)
            & (ref_before > max(min_reference_rate, 0))
            & (ref_after > max(min_reference_rate, 0))
        )

        with np.errstate(
            divide="ignore", invalid="ignore"
        ):

            dev_before = np.abs(
                high_before / ref_before - 1.0
            )

            dev_after = np.abs(
                high_after / ref_after - 1.0
            )

        assess &= (
            np.isfinite(dev_before)
            & np.isfinite(dev_after)
        )

        deviation_before[y0:y1, :] = np.where(
            assess, dev_before, np.nan
        )

        deviation_after[y0:y1, :] = np.where(
            assess, dev_after, np.nan
        )

    # --------------------------------------------------
    # 4. Detector-level statistics
    # --------------------------------------------------

    valid_pixels = (
        np.isfinite(deviation_before)
        & np.isfinite(deviation_after)
    )

    n_assessed = int(np.count_nonzero(valid_pixels))

    header["LINQCN"] = (
        n_assessed,
        "Pixels assessed for linearity improvement",
    )

    if n_assessed < min_assessed_pixels:

        header["LINQCST"] = "INSUFF"

        return unavailable(
            "Insufficient pixels reaching signal ranges"
        )

    before = deviation_before[valid_pixels]
    after = deviation_after[valid_pixels]

    median_before = float(np.median(before))
    median_after = float(np.median(after))

    improvement = (
        1.0 - median_after / median_before
        if median_before > 0
        else "N/A"
    )

    improved_fraction = float(
        np.mean(after < before)
    )

    within_before = float(
        np.mean(before <= tolerance)
    )

    within_after = float(
        np.mean(after <= tolerance)
    )

    # --------------------------------------------------
    # 5. Update FITS header
    # --------------------------------------------------

    header["LINDEVBF"] = (
        median_before,
        "Median rate deviation before correction",
    )

    header["LINDEVAF"] = (
        median_after,
        "Median rate deviation after correction",
    )

    header["LINIMP"] = (
        improvement,
        "Fractional reduction in median rate deviation",
    )

    header["LINIMFR"] = (
        improved_fraction,
        "Fraction of pixels with reduced deviation",
    )

    header["LIN1PBF"] = (
        within_before,
        "Fraction within tolerance before correction",
    )

    header["LIN1PAF"] = (
        within_after,
        "Fraction within tolerance after correction",
    )

    header["LINQCST"] = (
        "COMPLETE",
        "Read-difference linearity QC status",
    )

    # Record the assessment configuration.

    header["LINRFLO"] = float(reference_range[0])
    header["LINRFHI"] = float(reference_range[1])
    header["LINASLO"] = float(assessment_range[0])
    header["LINASHI"] = float(assessment_range[1])
    header["LINQTOL"] = float(tolerance)

    # --------------------------------------------------
    # 6. Print summary
    # --------------------------------------------------

    if print_summary:

        print("\n" + "=" * 65)
        print("LINEARITY CORRECTION IMPROVEMENT")
        print("=" * 65)

        print(f"Assessed pixels      : {n_assessed:,}")

        print(
            f"Deviation before     : "
            f"{100 * median_before:.6f}%"
        )

        print(
            f"Deviation after      : "
            f"{100 * median_after:.6f}%"
        )

        if isinstance(improvement, float):

            print(
                f"Overall improvement  : "
                f"{100 * improvement:.6f}%"
            )

        print(
            f"Pixels improved      : "
            f"{100 * improved_fraction:.6f}%"
        )

        print(
            f"Within tolerance BF  : "
            f"{100 * within_before:.6f}%"
        )

        print(
            f"Within tolerance AF  : "
            f"{100 * within_after:.6f}%"
        )

    return {
        "available": True,
        "n_assessed": n_assessed,
        "median_before": median_before,
        "median_after": median_after,
        "improvement_fraction": improvement,
        "improved_pixel_fraction": improved_fraction,
        "within_before": within_before,
        "within_after": within_after,
        "deviation_before": deviation_before,
        "deviation_after": deviation_after,
        "valid_mask": valid_pixels,
    }

def calculate_fullwell_fraction(
    raw_cube,
    sat_map,
    pedestal=None,
    n_pedestal_reads=2
):
    """
    Calculate the fraction of the saturation signal
    reached by each read of each pixel.

    Parameters
    ----------
    raw_cube : ndarray
        3D ramp before linearity correction.

    sat_map : ndarray
        Existing 2D saturation threshold map in DN.

    pedestal : ndarray, optional
        Pedestal image in the same DN reference system.

    Returns
    -------
    fraction : ndarray
        3D saturation signal fraction cube.
    """

    cube = np.asarray(raw_cube, dtype=np.float32)
    sat_map = np.asarray(sat_map, dtype=np.float32)

    if cube.ndim != 3:
        raise ValueError("Expected a 3D ramp cube.")

    if sat_map.shape != cube.shape[1:]:
        raise ValueError("Saturation map shape mismatch.")

    if pedestal is None:
        pedestal = np.nanmedian(
            cube[:n_pedestal_reads],
            axis=0
        )

    pedestal = np.asarray(
        pedestal, dtype=np.float32
    )

    if pedestal.shape != sat_map.shape:
        raise ValueError("Pedestal shape mismatch.")

    capacity = sat_map - pedestal

    valid = (
        np.isfinite(capacity)
        & (capacity > 0)
    )

    fraction = np.empty_like(
        cube, dtype=np.float32
    )

    np.subtract(
        cube,
        pedestal[None, :, :],
        out=fraction
    )

    with np.errstate(divide="ignore", invalid="ignore"):

        np.divide(
            fraction,
            capacity[None, :, :],
            out=fraction,
            where=valid[None, :, :]
        )

    fraction[:, ~valid] = np.nan

    return fraction



def plot_pixel_ramp_verification(
    raw_cube,
    corrected_cube,
    sat_map,
    fullwell_fraction,
    good_read_mask,
    selected_pixels,
    *,
    total_exptime,
    rf03_file30,
    rf03_file50,
    output_dir="RF03_pixel_diagnostics",
    show=False
):
    """
    Examine individual detector pixel responses for RF-03
    ramp-linearity verification.

    Parameters
    ----------
    raw_cube : ndarray
        Reference-corrected ramp before linearity correction.

    corrected_cube : ndarray
        Ramp after linearity correction.

    sat_map : ndarray
        Existing 2D saturation threshold map in DN.

    fullwell_fraction : ndarray
        Estimated signal fraction for each read and pixel.

    good_read_mask : ndarray
        Boolean mask of usable reads before jump detection.

    selected_pixels : dict
        Dictionary of pixel populations containing (x, y)
        coordinates.

    total_exptime : float
        Total ramp exposure time in seconds.

    rf03_file30 : str
        RF-03 verification FITS file using a 30% reference.

    rf03_file50 : str
        RF-03 verification FITS file using a 50% reference.

    output_dir : str
        Directory for diagnostic figures.

    show : bool
        Display figures interactively.

    Returns
    -------
    results : list of dict
        Per-pixel diagnostic measurements.
    """

    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from astropy.io import fits

    raw_cube = np.asarray(raw_cube)
    corrected_cube = np.asarray(corrected_cube)
    sat_map = np.asarray(sat_map)
    fullwell_fraction = np.asarray(fullwell_fraction)
    good_read_mask = np.asarray(good_read_mask, dtype=bool)

    if raw_cube.ndim != 3:
        raise ValueError("Expected a 3D ramp cube.")

    if corrected_cube.shape != raw_cube.shape:
        raise ValueError("Raw and corrected cube shape mismatch.")

    if fullwell_fraction.shape != raw_cube.shape:
        raise ValueError("Full-well fraction shape mismatch.")

    if good_read_mask.shape != raw_cube.shape:
        raise ValueError("Good-read mask shape mismatch.")

    n_reads, ny, nx = raw_cube.shape

    if sat_map.shape != (ny, nx):
        raise ValueError("Saturation map shape mismatch.")

    if n_reads < 2:
        raise ValueError("At least two reads are required.")

    os.makedirs(output_dir, exist_ok=True)

    # Same timing convention as the current ramp_fit().
    dt = float(total_exptime) / n_reads

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid read interval.")

    reads = np.arange(n_reads)
    times = (reads + 0.5) * dt

    levels30 = [40, 50, 60, 70, 80, 90]
    levels50 = [60, 70, 80, 90]

    threshold_colors = {
        0.30: "tab:green",
        0.50: "tab:orange",
        0.90: "tab:red"
    }

    results = []

    with fits.open(rf03_file30) as h30, \
         fits.open(rf03_file50) as h50:

        for population, coordinates in selected_pixels.items():

            for x, y in coordinates:

                x, y = int(x), int(y)

                if not (0 <= x < nx and 0 <= y < ny):
                    print(f"Skipping invalid pixel ({x}, {y})")
                    continue

                # ------------------------------------------
                # Extract individual pixel response
                # ------------------------------------------

                raw = raw_cube[:, y, x].astype(float)

                corrected = corrected_cube[:, y, x].astype(
                    float
                )

                fw = fullwell_fraction[:, y, x].astype(float)

                good = (
                    good_read_mask[:, y, x]
                    & np.isfinite(raw)
                    & np.isfinite(corrected)
                    & np.isfinite(fw)
                )

                rejected = ~good

                sat_dn = float(sat_map[y, x])

                if np.count_nonzero(good) < 2:
                    print(f"Insufficient reads at ({x}, {y})")
                    continue

                # ------------------------------------------
                # Consecutive read differences
                # ------------------------------------------

                raw_diff = np.diff(raw)
                corrected_diff = np.diff(corrected)

                raw_rate = raw_diff / dt
                corrected_rate = corrected_diff / dt

                pair_good = (
                    good[1:]
                    & good[:-1]
                    & np.isfinite(raw_rate)
                    & np.isfinite(corrected_rate)
                )

                fw_mid = 0.5 * (fw[1:] + fw[:-1])

                # ------------------------------------------
                # Determine signal threshold crossings
                # ------------------------------------------

                threshold_reads = {}

                for level in [0.30, 0.50, 0.90]:

                    crossing = np.flatnonzero(
                        np.isfinite(fw) & (fw >= level)
                    )

                    threshold_reads[level] = (
                        int(crossing[0])
                        if crossing.size > 0
                        else None
                    )

                # ------------------------------------------
                # Diagnostic low-signal reference fit
                # ------------------------------------------
                # This is an independent OLS diagnostic,
                # not the production Brandt GLS slope.

                ref_mask = (
                    good
                    & (fw <= 0.30)
                )

                crossing = np.flatnonzero(
                    np.isfinite(fw) & (fw > 0.30)
                )

                if crossing.size:
                    ref_mask[crossing[0]:] = False

                if np.count_nonzero(ref_mask) < 2:
                    print(
                        f"Insufficient reference reads "
                        f"at ({x}, {y})"
                    )
                    continue

                ref_slope, ref_intercept = np.polyfit(
                    times[ref_mask],
                    corrected[ref_mask],
                    1
                )

                reference_model = (
                    ref_intercept + ref_slope * times
                )

                residuals = corrected - reference_model

                # ------------------------------------------
                # Actual production ramp slope ratios
                # ------------------------------------------

                ratio30 = np.array([
                    h30[f"RATIO{level}"].data[y, x]
                    for level in levels30
                ], dtype=float)

                ratio50 = np.array([
                    h50[f"RATIO{level}"].data[y, x]
                    for level in levels50
                ], dtype=float)

                dev30 = (ratio30 - 1.0) * 100.0
                dev50 = (ratio50 - 1.0) * 100.0

                # ------------------------------------------
                # Mean count rates in different intervals
                # ------------------------------------------

                rate_intervals = {}

                intervals = [
                    (0.00, 0.30),
                    (0.30, 0.50),
                    (0.50, 0.90)
                ]

                for low, high in intervals:

                    interval_mask = (
                        pair_good
                        & (fw[:-1] >= low)
                        & (fw[1:] <= high)
                        & (fw[1:] >= low)
                        & (fw[:-1] <= high)
                    )

                    key = (
                        f"{int(low * 100)}-"
                        f"{int(high * 100)}%"
                    )

                    n_pairs = np.count_nonzero(
                        interval_mask
                    )

                    rate_intervals[key] = {
                        "n_pairs": int(n_pairs),

                        "raw_mean": (
                            float(np.mean(
                                raw_rate[interval_mask]
                            ))
                            if n_pairs else np.nan
                        ),

                        "corrected_mean": (
                            float(np.mean(
                                corrected_rate[interval_mask]
                            ))
                            if n_pairs else np.nan
                        )
                    }

                # ==========================================
                # Create diagnostic figure
                # ==========================================

                fig, axes = plt.subplots(
                    3, 2,
                    figsize=(15, 13),
                    constrained_layout=True
                )

                def mark_thresholds(ax):

                    for level, read in threshold_reads.items():

                        if read is not None:

                            ax.axvline(
                                read,
                                color=threshold_colors[level],
                                ls="--",
                                alpha=0.8,
                                label=f"{level:.0%}"
                            )

                # ------------------------------------------
                # Panel 1: Raw response
                # ------------------------------------------

                ax = axes[0, 0]

                ax.plot(
                    reads, raw,
                    color="gray",
                    alpha=0.6
                )

                ax.scatter(
                    reads[good], raw[good],
                    s=15,
                    label="Usable reads"
                )

                ax.scatter(
                    reads[rejected], raw[rejected],
                    color="red",
                    marker="x",
                    s=20,
                    label="Excluded reads"
                )

                if np.isfinite(sat_dn):

                    ax.axhline(
                        sat_dn,
                        color="black",
                        ls=":",
                        label="Saturation threshold"
                    )

                mark_thresholds(ax)

                ax.set_title("Raw detector response")
                ax.set_xlabel("Read number")
                ax.set_ylabel("Signal (DN)")
                ax.legend(fontsize=8)

                # ------------------------------------------
                # Panel 2: Corrected response
                # ------------------------------------------

                ax = axes[0, 1]

                ax.plot(
                    reads, corrected,
                    color="gray",
                    alpha=0.6
                )

                ax.scatter(
                    reads[good], corrected[good],
                    s=15,
                    label="Usable reads"
                )

                ax.scatter(
                    reads[rejected], corrected[rejected],
                    color="red",
                    marker="x",
                    s=20,
                    label="Excluded reads"
                )

                ax.plot(
                    reads[good],
                    reference_model[good],
                    color="black",
                    ls="--",
                    label="30% OLS reference"
                )

                mark_thresholds(ax)

                ax.set_title("Linearity-corrected response")
                ax.set_xlabel("Read number")
                ax.set_ylabel("Signal (DN)")
                ax.legend(fontsize=8)

                # ------------------------------------------
                # Panels 3 and 4: Consecutive differences
                # ------------------------------------------

                for ax, rate, title, mean_key in [
                    (
                        axes[1, 0],
                        raw_rate,
                        "Raw consecutive read differences",
                        "raw_mean"
                    ),
                    (
                        axes[1, 1],
                        corrected_rate,
                        "Corrected consecutive read differences",
                        "corrected_mean"
                    )
                ]:

                    ax.scatter(
                        fw_mid[pair_good] * 100,
                        rate[pair_good],
                        s=22,
                        alpha=0.8,
                        label="Usable read pairs"
                    )

                    for low, high in intervals:

                        key = (
                            f"{int(low * 100)}-"
                            f"{int(high * 100)}%"
                        )

                        mean_rate = rate_intervals[key][
                            mean_key
                        ]

                        if np.isfinite(mean_rate):

                            ax.hlines(
                                mean_rate,
                                low * 100,
                                high * 100,
                                color="black",
                                lw=2
                            )

                    for level, color in threshold_colors.items():

                        ax.axvline(
                            level * 100,
                            color=color,
                            ls="--",
                            alpha=0.7
                        )

                    ax.set_title(title)
                    ax.set_xlabel("Saturation signal fraction (%)")
                    ax.set_ylabel("Count rate (DN/s)")
                    ax.legend(fontsize=8)

                # ------------------------------------------
                # Panel 5: Corrected ramp residuals
                # ------------------------------------------

                ax = axes[2, 0]

                ax.scatter(
                    reads[good],
                    residuals[good],
                    s=20
                )

                ax.axhline(
                    0,
                    color="black",
                    ls="--"
                )

                mark_thresholds(ax)

                ax.set_title(
                    "Residuals relative to 30% OLS fit"
                )

                ax.set_xlabel("Read number")
                ax.set_ylabel("Residual (DN)")

                # ------------------------------------------
                # Panel 6: Actual GLS slope deviations
                # ------------------------------------------

                ax = axes[2, 1]

                ax.plot(
                    [30] + levels30,
                    np.r_[0.0, dev30],
                    "o-",
                    label="30% reference"
                )

                ax.plot(
                    [50] + levels50,
                    np.r_[0.0, dev50],
                    "s-",
                    label="50% reference"
                )

                ax.axhline(
                    0,
                    color="black",
                    ls="--"
                )

                ax.axhspan(
                    -1, 1,
                    color="gray",
                    alpha=0.15,
                    label="±1% tolerance"
                )

                ax.set_title("Production ramp-fit slope deviation")
                ax.set_xlabel("Requested signal cutoff (%)")
                ax.set_ylabel("Slope deviation (%)")
                ax.legend(fontsize=8)

                # ------------------------------------------
                # Save figure
                # ------------------------------------------

                fig.suptitle(
                    f"{population} | Pixel (x={x}, y={y})\n"
                    f"Usable reads: {good.sum()}/{n_reads} | "
                    f"Saturation: {sat_dn:.2f} DN",
                    fontsize=14
                )

                safe_name = population.replace(" ", "_")

                filename = os.path.join(
                    output_dir,
                    f"{safe_name}_x{x}_y{y}.png"
                )

                fig.savefig(filename, dpi=160)

                if show:
                    plt.show()

                plt.close(fig)

                results.append({
                    "population": population,
                    "x": x,
                    "y": y,
                    "n_good_reads": int(good.sum()),
                    "saturation_dn": sat_dn,
                    "reference_ols_slope": float(ref_slope),
                    "deviation_30_50": float(dev30[1]),
                    "deviation_30_90": float(dev30[-1]),
                    "deviation_50_90": float(dev50[-1]),
                    "rate_intervals": rate_intervals
                })

                print(f"Saved: {filename}")

    return results
