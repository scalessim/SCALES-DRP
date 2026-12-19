"""Quality-control indicators for SCALES DRP products.

See QC_indicators_proposal.md (DRP_testing) for the indicator definitions.
"""
import numpy as np
import astropy.io.fits as pyfits
from pathlib import Path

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

####################################################################
# =====================================================================================
# E. Ramp-fitting scientific verification (RF-03 and RF-04)
# =====================================================================================

# RF-03: Linearity of recovered slopes
RF_LIN_TOL = 0.01
RF_LIN_FW_MAX = 0.90

# RF-04: Saturation recovery
RF_SAT_BIAS_MAX = 0.01
RF_SAT_NSIG = 3.0
RF_SAT_FR_MIN = 0.99

RF_FAILED_UNCERT = 1e30

RL_HARD = ['RQLINMD', 'RQLINFR']
RL_WARN = []

SR_HARD = ['RQSBIAS', 'RQS3SIG']
SR_WARN = []


def _rf_array(value, shape, name, dtype=float):
    """Convert an input to an array and validate its shape."""

    arr = np.asarray(
        getattr(value, 'array', value),
        dtype=dtype
    )

    if arr.shape != shape:
        raise ValueError(
            f"{name} shape {arr.shape} != {shape}"
        )

    return arr


def _rf_active(shape, bpm=None, border=RQ_BORDER):
    """Active detector pixels excluding the master BPM."""

    if len(shape) != 2:
        raise ValueError("Expected a 2D detector image.")

    if border < 0 or 2 * border >= min(shape):
        raise ValueError("Invalid reference-pixel border.")

    active = _active(shape, border=border)

    if bpm is not None:
        active &= ~_rf_array(
            bpm, shape, 'bpm', dtype=bool
        )

    return active


def _rf_valid_fit(
    slope,
    uncert,
    failed_mask=None,
    failed_uncert=RF_FAILED_UNCERT
):
    """Identify successfully measured ramp-fit slopes."""

    slope = np.asarray(slope, float)

    uncert = _rf_array(
        uncert, slope.shape, 'uncert'
    )

    valid = (
        np.isfinite(slope)
        & np.isfinite(uncert)
        & (uncert > 0)
        & (uncert < 0.99 * failed_uncert)
    )

    if failed_mask is not None:

        valid &= ~_rf_array(
            failed_mask,
            slope.shape,
            'failed_mask',
            dtype=bool
        )

    return valid

def ramp_linearity_qc(
    slopes,
    reference_slope,
    *,
    fullwell_fraction,
    uncertainties,
    reference_uncert,
    bpm=None,
    failed_masks=None,
    reference_failed=None,
    flux_ratio=None,
    min_reference_snr=10.0,
    tolerance=RF_LIN_TOL,
    max_fullwell=RF_LIN_FW_MAX,
    min_pass_fraction=1.0,
    border=RQ_BORDER,
    return_maps=False
):
    """RF-03: Linearity of slopes after nonlinearity correction.

    Parameters
    ----------
    slopes : ndarray, (n_levels, ny, nx)
        Ramp-fitted slope images [DN/s].

    reference_slope : ndarray, (ny, nx)
        Reference slope measured in the low-signal regime.

    fullwell_fraction : ndarray, (n_levels, ny, nx)
        Maximum accumulated charge / full-well capacity
        for each fitted ramp segment.

    uncertainties : ndarray, (n_levels, ny, nx)
        Reported slope uncertainties [DN/s].

    reference_uncert : ndarray, (ny, nx)
        Reference slope uncertainty [DN/s].

    bpm : ndarray, optional
        Master bad-pixel map. True = bad pixel.

    failed_masks : ndarray, optional
        Failed ramp-fit masks for the test slopes.

    reference_failed : ndarray, optional
        Failed ramp-fit mask for the reference slope.

    flux_ratio : array-like, (n_levels,), optional
        Incident flux / reference incident flux.
        Default is unity for constant illumination.

    min_reference_snr : float
        Minimum reference slope S/N.

    tolerance : float
        Maximum allowed fractional slope deviation.

    max_fullwell : float
        Maximum full-well fraction included in the test.

    min_pass_fraction : float
        Required fraction within tolerance at every level.
        Default 1.0 follows the strict RF-03 criterion.

    return_maps : bool
        Also return diagnostic arrays.

    Returns
    -------
    cards, failed, warned
        Standard QC results.

    diagnostics : dict, optional
        Returned when return_maps=True.
    """

    c = _Checks()

    slopes = np.asarray(slopes, float)
    reference = np.asarray(reference_slope, float)

    if slopes.ndim != 3:
        raise ValueError("slopes must be a 3D array.")

    n_levels, ny, nx = slopes.shape
    shape = (ny, nx)

    if n_levels == 0:
        raise ValueError("No signal levels supplied.")

    reference = _rf_array(
        reference, shape, 'reference_slope'
    )

    ref_unc = _rf_array(
        reference_uncert, shape, 'reference_uncert'
    )

    uncertainties = _rf_array(
        uncertainties, slopes.shape, 'uncertainties'
    )

    fw = _rf_array(
        fullwell_fraction,
        slopes.shape,
        'fullwell_fraction'
    )

    if failed_masks is not None:

        failed_masks = _rf_array(
            failed_masks,
            slopes.shape,
            'failed_masks',
            dtype=bool
        )

    if flux_ratio is None:
        flux_ratio = np.ones(n_levels)

    flux_ratio = _rf_array(
        flux_ratio, (n_levels,), 'flux_ratio'
    )

    if np.any(~np.isfinite(flux_ratio) | (flux_ratio <= 0)):
        raise ValueError("Invalid incident flux ratios.")

    if not 0 < min_pass_fraction <= 1:
        raise ValueError("Invalid minimum pass fraction.")

    # -------------------------------------------------
    # 1. Select good reference pixels
    # -------------------------------------------------

    active = _rf_active(
        shape, bpm=bpm, border=border
    )

    ref_valid = (
        active
        & _rf_valid_fit(
            reference, ref_unc, reference_failed
        )
        & (reference > 0)
        & (reference >= min_reference_snr * ref_unc)
    )

    # -------------------------------------------------
    # 2. Allocate diagnostic arrays
    # -------------------------------------------------

    level_median = np.full(n_levels, np.nan)
    level_p99 = np.full(n_levels, np.nan)
    level_fraction = np.full(n_levels, np.nan)
    level_coverage = np.full(n_levels, np.nan)
    level_fullwell = np.full(n_levels, np.nan)

    level_npix = np.zeros(n_levels, dtype=np.int64)
    level_nvalid = np.zeros(n_levels, dtype=np.int64)

    if return_maps:

        ratio_maps = np.full(
            slopes.shape, np.nan, dtype=np.float32
        )

        deviation_maps = np.full(
            slopes.shape, np.nan, dtype=np.float32
        )

    # -------------------------------------------------
    # 3. Compare slopes at each signal level
    # -------------------------------------------------

    for i in range(n_levels):

        eligible = (
            ref_valid
            & np.isfinite(fw[i])
            & (fw[i] > 0)
            & (fw[i] <= max_fullwell)
        )

        level_npix[i] = int(eligible.sum())

        if not eligible.any():
            continue

        level_fullwell[i] = float(
            np.median(fw[i][eligible])
        )

        fm = (
            failed_masks[i]
            if failed_masks is not None else None
        )

        valid = (
            eligible
            & _rf_valid_fit(
                slopes[i],
                uncertainties[i],
                fm
            )
        )

        level_nvalid[i] = int(valid.sum())

        level_coverage[i] = (
            level_nvalid[i] / level_npix[i]
        )

        if not valid.any():

            level_fraction[i] = 0.0
            continue

        ratio = (
            slopes[i][valid]
            / (reference[valid] * flux_ratio[i])
        )

        deviation = ratio - 1.0

        level_median[i] = float(np.median(ratio))

        level_p99[i] = float(
            np.percentile(np.abs(deviation), 99)
        )

        passed = np.abs(deviation) <= tolerance

        # Failed fits count against the pass fraction.
        level_fraction[i] = (
            np.count_nonzero(passed)
            / level_npix[i]
        )

        if return_maps:

            ratio_maps[i][valid] = ratio
            deviation_maps[i][valid] = deviation

    # -------------------------------------------------
    # 4. Summary statistics
    # -------------------------------------------------

    tested = level_npix > 0
    measured = np.isfinite(level_median)

    n_tested = int(tested.sum())

    if measured.any():

        # Select the level with the largest median
        # deviation from the reference slope.

        idx = np.flatnonzero(measured)

        worst = idx[
            np.argmax(
                np.abs(level_median[idx] - 1.0)
            )
        ]

        median_ratio = float(level_median[worst])

        p99 = float(
            np.nanmax(level_p99[measured])
        )

    else:

        median_ratio = np.nan
        p99 = np.nan

    pass_fraction = (
        float(np.min(level_fraction[tested]))
        if tested.any() else np.nan
    )

    coverage = (
        float(level_nvalid.sum() / level_npix.sum())
        if level_npix.sum() else np.nan
    )

    fw_valid = (
        ref_valid[None, :, :]
        & np.isfinite(fw)
        & (fw > 0)
        & (fw <= max_fullwell)
    )

    fw_max = (
        float(np.max(fw[fw_valid]))
        if fw_valid.any() else np.nan
    )

    # -------------------------------------------------
    # 5. Hard checks
    # -------------------------------------------------

    c.hard(
        'RQLINMD',
        median_ratio,
        (
            abs(median_ratio - 1.0) > tolerance
            or np.any(tested & ~measured)
        ),
        f'Worst median slope ratio, tol {tolerance:g}'
    )

    c.hard(
        'RQLINFR',
        pass_fraction,
        pass_fraction < min_pass_fraction,
        'Min fraction within slope tolerance'
    )

    # -------------------------------------------------
    # 6. Additional diagnostic keywords
    # -------------------------------------------------

    c.value(
        'RQLINP99', p99,
        'Worst level P99 absolute slope deviation'
    )

    c.value(
        'RQLINMAX', fw_max,
        'Maximum eligible full-well fraction'
    )

    c.value(
        'RQLINN', int(level_npix.sum()),
        'Eligible pixel-level measurements'
    )

    c.value(
        'RQLINLV', n_tested,
        'Number of signal levels tested'
    )

    c.value(
        'RQLINCOV', coverage,
        'Fraction with valid measured slopes'
    )

    c.value(
        'RQLINTOL', tolerance,
        'Fractional slope tolerance'
    )

    c.value(
        'RQLINSNR', min_reference_snr,
        'Minimum reference slope SNR'
    )

    cards, failed, warned = _flag_cards(
        'RL', RL_HARD, RL_WARN,
        c.fail, c.warn
    )

    cards.update(c.vals)

    if return_maps:

        diagnostics = dict(
            ratio_maps=ratio_maps,
            deviation_maps=deviation_maps,
            level_median=level_median,
            level_p99=level_p99,
            level_fraction=level_fraction,
            level_coverage=level_coverage,
            level_fullwell=level_fullwell,
            level_npix=level_npix,
            level_nvalid=level_nvalid,
            reference_valid=ref_valid
        )

        return cards, failed, warned, diagnostics

    return cards, failed, warned




def ramp_saturation_recovery_qc(
    slope,
    uncert,
    reference_slope,
    reference_uncert,
    *,
    dq,
    n_good_reads,
    n_valid_pairs=None,
    bpm=None,
    failed_mask=None,
    reference_failed=None,
    slope_covariance=None,
    independent_reference=False,
    min_reference_snr=10.0,
    bias_max=RF_SAT_BIAS_MAX,
    nsigma=RF_SAT_NSIG,
    min_pass_fraction=RF_SAT_FR_MIN,
    border=RQ_BORDER,
    return_maps=False
):
    """RF-04: Recovery of slopes from saturated ramps.

    Parameters
    ----------
    slope : ndarray, (ny, nx)
        Slope recovered from the full ramp [DN/s].

    uncert : ndarray, (ny, nx)
        Reported slope uncertainty [DN/s].

    reference_slope : ndarray, (ny, nx)
        Unsaturated slope at the same incident flux.

    reference_uncert : ndarray, (ny, nx)
        Reference slope uncertainty [DN/s].

    dq : ndarray, (ny, nx)
        Original ramp DQ map from saturation_correct.

    n_good_reads : ndarray, (ny, nx)
        Number of reads retained by saturation masking.

    n_valid_pairs : ndarray, optional
        Number of valid consecutive read differences
        before jump rejection.

    bpm : ndarray, optional
        Master bad-pixel map.

    failed_mask, reference_failed : ndarray, optional
        Original failed ramp-fit masks.

    slope_covariance : ndarray or scalar, optional
        Covariance between the recovered and reference
        slopes, in (DN/s)^2.

    independent_reference : bool
        True when the two slope estimates are independent.
        In this case the covariance is zero.

    return_maps : bool
        Return diagnostic arrays in addition to QC cards.

    Returns
    -------
    cards, failed, warned
        Standard QC results.

    diagnostics : dict, optional
        Returned when return_maps=True.
    """

    c = _Checks()

    slope = np.asarray(slope, float)

    if slope.ndim != 2:
        raise ValueError("slope must be a 2D array.")

    shape = slope.shape

    uncert = _rf_array(
        uncert, shape, 'uncert'
    )

    reference = _rf_array(
        reference_slope, shape, 'reference_slope'
    )

    ref_unc = _rf_array(
        reference_uncert, shape, 'reference_uncert'
    )

    dq = _rf_array(
        dq, shape, 'dq', dtype=np.uint32
    )

    n_good_reads = _rf_array(
        n_good_reads, shape, 'n_good_reads'
    )

    if not 0 < min_pass_fraction <= 1:
        raise ValueError("Invalid minimum pass fraction.")

    if nsigma <= 0 or bias_max < 0:
        raise ValueError("Invalid acceptance thresholds.")

    # -------------------------------------------------
    # 1. Select active, good detector pixels
    # -------------------------------------------------

    active = _rf_active(
        shape, bpm=bpm, border=border
    )

    active &= (dq & _DQ_BPM) == 0
    active &= (dq & _DQ_BADSAT) == 0

    saturated = (dq & _DQ_SAT) != 0

    neighbor = (dq & _DQ_NBR) != 0

    enough_reads = n_good_reads >= 2

    if n_valid_pairs is not None:

        pairs = _rf_array(
            n_valid_pairs, shape, 'n_valid_pairs'
        )

        enough_reads &= pairs >= 1

    # -------------------------------------------------
    # 2. Select valid reference measurements
    # -------------------------------------------------

    ref_valid = (
        _rf_valid_fit(
            reference, ref_unc, reference_failed
        )
        & (reference > 0)
        & (reference >= min_reference_snr * ref_unc)
    )

    # Eligible pixels are defined independently of
    # whether the saturated ramp fit succeeded.

    candidates = (
        active
        & saturated
        & enough_reads
    )

    eligible = candidates & ref_valid

    n_candidates = int(candidates.sum())
    n_eligible = int(eligible.sum())

    valid = (
        eligible
        & _rf_valid_fit(
            slope, uncert, failed_mask
        )
    )

    n_valid = int(valid.sum())

    # -------------------------------------------------
    # 3. Fractional slope differences
    # -------------------------------------------------

    fractional_difference = np.full(
        shape, np.nan, dtype=float
    )

    fractional_difference[valid] = (
        (slope[valid] - reference[valid])
        / reference[valid]
    )

    bias = (
        float(np.median(fractional_difference[valid]))
        if n_valid else np.nan
    )

    coverage = (
        float(n_valid / n_eligible)
        if n_eligible else np.nan
    )

    # -------------------------------------------------
    # 4. Uncertainty of the slope difference
    # -------------------------------------------------

    covariance_known = (
        slope_covariance is not None
        or independent_reference
    )

    z_map = np.full(shape, np.nan, dtype=float)

    sigma_difference = np.full(
        shape, np.nan, dtype=float
    )

    z_valid = np.zeros(shape, dtype=bool)
    within_nsigma = np.zeros(shape, dtype=bool)

    if covariance_known:

        if slope_covariance is None:

            covariance = np.zeros(shape, dtype=float)

        else:

            covariance = np.broadcast_to(
                np.asarray(slope_covariance, float),
                shape
            )

        variance_difference = (
            uncert**2
            + ref_unc**2
            - 2.0 * covariance
        )

        covariance_valid = (
            np.isfinite(covariance)
            & (np.abs(covariance) <= uncert * ref_unc)
        )

        z_valid = (
            valid
            & covariance_valid
            & np.isfinite(variance_difference)
            & (variance_difference > 0)
        )

        sigma_difference[z_valid] = np.sqrt(
            variance_difference[z_valid]
        )

        z_map[z_valid] = (
            (slope[z_valid] - reference[z_valid])
            / sigma_difference[z_valid]
        )

        within_nsigma = (
            z_valid
            & (np.abs(z_map) <= nsigma)
        )

    # -------------------------------------------------
    # 5. Summary statistics
    # -------------------------------------------------

    if covariance_known and n_eligible:

        # Failed fits and invalid uncertainty estimates
        # count against the required 99% pass fraction.

        fraction_nsigma = float(
            within_nsigma.sum() / n_eligible
        )

    else:

        fraction_nsigma = np.nan

    z_median = (
        float(np.median(z_map[z_valid]))
        if z_valid.any() else np.nan
    )

    z_p99 = (
        float(np.percentile(
            np.abs(z_map[z_valid]), 99
        ))
        if z_valid.any() else np.nan
    )

    n_active = int(active.sum())

    sat_fraction = (
        float((active & saturated).sum() / n_active)
        if n_active else np.nan
    )

    neighbor_fraction = (
        float((active & neighbor).sum() / n_active)
        if n_active else np.nan
    )

    early_sat_fraction = (
        float(
            (active & saturated & ~enough_reads).sum()
            / n_active
        )
        if n_active else np.nan
    )

    # -------------------------------------------------
    # 6. Hard checks
    # -------------------------------------------------

    c.hard(
        'RQSBIAS',
        bias,
        abs(bias) > bias_max,
        f'Median slope bias, abs max {bias_max:g}'
    )

    c.hard(
        'RQS3SIG',
        fraction_nsigma,
        (
            not covariance_known
            or fraction_nsigma < min_pass_fraction
        ),
        f'Fraction within {nsigma:g} sigma, min '
        f'{min_pass_fraction:g}'
    )

    # -------------------------------------------------
    # 7. Additional diagnostic keywords
    # -------------------------------------------------

    c.value(
        'RQSCOV', coverage,
        'Eligible pixels with valid measured slopes'
    )

    c.value(
        'RQSZMED', z_median,
        'Median normalized slope difference'
    )

    c.value(
        'RQSZP99', z_p99,
        'P99 absolute normalized slope difference'
    )

    c.value(
        'RQSNPIX', n_eligible,
        'Eligible saturated pixels with valid reference'
    )

    c.value(
        'RQSNVAL', n_valid,
        'Successfully compared saturated pixels'
    )

    c.value(
        'RQSNFAIL', n_eligible - n_valid,
        'Eligible pixels with failed slope comparison'
    )

    c.value(
        'RQSNCAND', n_candidates,
        'Saturated pixels with enough usable reads'
    )

    c.value(
        'RQSREFCV',
        n_eligible / n_candidates
        if n_candidates else np.nan,
        'Candidate fraction with valid reference'
    )

    c.value(
        'RQSCOVAR', covariance_known,
        'Slope covariance known or independent reference'
    )

    c.value(
        'RQSATFR', sat_fraction,
        'Direct saturation fraction, good active pixels'
    )

    c.value(
        'RQNBRFR', neighbor_fraction,
        'Neighbor affected fraction, good active pixels'
    )

    c.value(
        'RQSATE', early_sat_fraction,
        'Early direct saturation fraction, good pixels'
    )

    cards, failed, warned = _flag_cards(
        'SR', SR_HARD, SR_WARN,
        c.fail, c.warn
    )

    cards.update(c.vals)

    if return_maps:

        diagnostics = dict(
            candidates=candidates,
            eligible=eligible,
            valid=valid,
            fractional_difference=fractional_difference,
            sigma_difference=sigma_difference,
            z_map=z_map,
            z_valid=z_valid,
            within_nsigma=within_nsigma,
            failed_comparison=eligible & ~valid
        )

        return cards, failed, warned, diagnostics

    return cards, failed, warned

def generate_reference_ramp_fit(
    sci_cube,
    total_exptime,
    SIG_map_scaled,
    fullwell_fraction,
    ramp_fit_func,
    *,
    good_read_mask=None,
    reference_fraction=0.30,
    gain=1.0,
    ramp_fit_kwargs=None,
):
    """
    Generate reference slopes and uncertainties from
    the low-signal portion of the input ramp.

    Parameters
    ----------
    sci_cube : ndarray, (n_reads, ny, nx)
        Detector-corrected and linearity-corrected ramp.

    total_exptime : float
        Total exposure time of the original ramp.

    SIG_map_scaled : ndarray
        Read-noise map in DN.

    fullwell_fraction : ndarray
        Per-read, per-pixel accumulated charge divided
        by full-well capacity.

    ramp_fit_func : callable
        Existing SCALES ramp_fit function.

    good_read_mask : ndarray, optional
        Original saturation and valid-read mask.

    reference_fraction : float
        Maximum full-well fraction for reference fitting.

    gain : float or ndarray
        Detector gain in electrons/DN.

    Returns
    -------
    dict
        Reference slope, uncertainty, pedestal, chi-square,
        valid-read mask and failed-fit mask.
    """

    cube = np.asarray(sci_cube)
    fw = np.asarray(fullwell_fraction)

    if cube.ndim != 3:
        raise ValueError("Input ramp must be 3D.")

    if fw.shape != cube.shape:
        raise ValueError("Full-well fraction shape mismatch.")

    if not 0 < reference_fraction < 1:
        raise ValueError("Invalid reference fraction.")

    # Select reads below the reference signal level.
    valid = (
        np.isfinite(cube)
        & np.isfinite(fw)
        & (fw <= reference_fraction)
    )

    if good_read_mask is not None:

        original_mask = np.asarray(
            good_read_mask, dtype=bool
        )

        if original_mask.shape != cube.shape:
            raise ValueError("Good-read mask shape mismatch.")

        valid &= original_mask

    # Once the reference threshold is crossed,
    # reject all subsequent reads for that pixel.
    crossed = (
        np.isfinite(fw)
        & (fw > reference_fraction)
    )

    valid &= ~np.maximum.accumulate(
        crossed, axis=0
    )

    # Count valid consecutive read differences.
    valid_pairs = (
        valid[1:]
        & valid[:-1]
    )

    n_pairs = valid_pairs.sum(axis=0)

    kwargs = dict(ramp_fit_kwargs or {})

    kwargs.update(
        group_dq=valid,
        gain=gain,
        return_pedestal=True
    )

    # Keep the original cube length and exposure time
    # to preserve the original read timing.
    slope, pedestal, uncert, chisq = ramp_fit_func(
        cube,
        total_exptime,
        SIG_map_scaled,
        **kwargs
    )

    uncert = np.asarray(
        getattr(uncert, "array", uncert)
    )

    failed = (
        (n_pairs < 1)
        | ~np.isfinite(slope)
        | ~np.isfinite(uncert)
        | (uncert <= 0)
        | (uncert >= 0.99e30)
    )

    return {
        "slope": slope,
        "uncert": uncert,
        "pedestal": pedestal,
        "chisq": chisq,
        "good_read_mask": valid,
        "n_good_reads": valid.sum(axis=0),
        "n_valid_pairs": n_pairs,
        "failed_mask": failed,
        "reference_fraction": reference_fraction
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
                ax.legend(fontsize=10)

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
                ax.legend(fontsize=10)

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

#################################################################################
def verify_rf03_before_after(
    raw_cube,
    corrected_cube,
    total_exptime,
    SIG_map_scaled,
    fullwell_fraction,
    good_read_mask,
    ramp_fit_func,
    *,
    gain=1.0,
    bpm=None,
    linearity_success=None,
    reference_fractions=(0.30, 0.50),
    levels=(0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
    tolerance=0.01,
    min_reference_snr=10.0,
    border=4,
    y_min=None,
    output_dir="RF03_before_after",
    ramp_fit_kwargs=None
):
    """
    Compare RF-03 slope linearity before and after
    detector linearity correction.

    Both tests use identical input read masks and
    full-well fraction definitions.

    Failed ramp fits are excluded. No spatial
    interpolation is performed.

    Failed linearity calibrations remain included
    in the main performance assessment.
    """

    import os
    import numpy as np
    from astropy.io import fits

    os.makedirs(output_dir, exist_ok=True)

    if raw_cube.shape != corrected_cube.shape:
        raise ValueError("Raw and corrected cube shapes differ.")

    if raw_cube.shape != good_read_mask.shape:
        raise ValueError("Incompatible good-read mask.")

    if raw_cube.shape != fullwell_fraction.shape:
        raise ValueError("Incompatible full-well fraction map.")

    ny, nx = raw_cube.shape[1:]

    active = np.ones((ny, nx), dtype=bool)

    if border > 0:
        active[:border, :] = False
        active[-border:, :] = False
        active[:, :border] = False
        active[:, -border:] = False

    if y_min is not None:
        active[:y_min, :] = False

    if bpm is not None:
        active &= ~np.asarray(bpm, dtype=bool)

    # Identical input read eligibility for both tests.
    common_read_mask = (
        np.asarray(good_read_mask, dtype=bool)
        & np.isfinite(raw_cube)
        & np.isfinite(corrected_cube)
        & np.isfinite(fullwell_fraction)
    )

    fit_levels = sorted(
        set(reference_fractions) | set(levels)
    )

    fit_results = {
        "BEFORE": {},
        "AFTER": {}
    }

    # Preserve the production ramp-fitting diagnostics.
    fit_globals = getattr(ramp_fit_func, "__globals__", {})
    has_fit_info = "RAMP_FIT_LAST_INFO" in fit_globals

    original_fit_info = fit_globals.get(
        "RAMP_FIT_LAST_INFO"
    )

    try:

        for label, cube in [
            ("BEFORE", raw_cube),
            ("AFTER", corrected_cube)
        ]:

            for level in fit_levels:

                print(
                    f"RF03 {label}: "
                    f"fitting up to {level:.0%}",
                    flush=True
                )

                result = generate_reference_ramp_fit(
                    cube,
                    total_exptime,
                    SIG_map_scaled,
                    fullwell_fraction,
                    ramp_fit_func,
                    good_read_mask=common_read_mask,
                    reference_fraction=level,
                    gain=gain,
                    ramp_fit_kwargs=ramp_fit_kwargs
                )

                # Retain only the required 2D products.
                # Avoid storing multiple large 3D masks.
                fit_results[label][level] = {
                    "slope": np.array(
                        result["slope"], copy=True
                    ),
                    "uncert": np.array(
                        result["uncert"], copy=True
                    ),
                    "failed_mask": np.array(
                        result["failed_mask"],
                        dtype=bool,
                        copy=True
                    )
                }

                del result

    finally:

        if has_fit_info:
            fit_globals["RAMP_FIT_LAST_INFO"] = (
                original_fit_info
            )
        else:
            fit_globals.pop("RAMP_FIT_LAST_INFO", None)

    # -------------------------------------------------
    # Statistical assessment
    # -------------------------------------------------

    def calculate_statistics(values):

        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]

        if values.size == 0:
            return {
                "NPIX": 0,
                "BIAS": np.nan,
                "STD": np.nan,
                "MAD": np.nan,
                "P95": np.nan,
                "P99": np.nan,
                "PASS_FRACTION": np.nan
            }

        median = np.median(values)
        abs_dev = np.abs(values)

        return {
            "NPIX": int(values.size),
            "BIAS": float(median),
            "STD": float(np.std(values)),
            "MAD": float(
                1.4826 * np.median(
                    np.abs(values - median)
                )
            ),
            "P95": float(np.percentile(abs_dev, 95)),
            "P99": float(np.percentile(abs_dev, 99)),
            "PASS_FRACTION": float(
                np.mean(abs_dev <= tolerance)
            )
        }

    def valid_fit(result):

        return (
            ~result["failed_mask"]
            & np.isfinite(result["slope"])
            & np.isfinite(result["uncert"])
            & (result["uncert"] > 0)
            & (result["uncert"] < 1e30)
        )

    results = {}

    for ref_fraction in reference_fractions:

        results[ref_fraction] = {}

        ref_before = fit_results["BEFORE"][ref_fraction]
        ref_after = fit_results["AFTER"][ref_fraction]

        with np.errstate(divide="ignore", invalid="ignore"):

            snr_before = (
                ref_before["slope"] / ref_before["uncert"]
            )

            snr_after = (
                ref_after["slope"] / ref_after["uncert"]
            )

        reference_valid = (
            active
            & valid_fit(ref_before)
            & valid_fit(ref_after)
            & (ref_before["slope"] > 0)
            & (ref_after["slope"] > 0)
            & (snr_before >= min_reference_snr)
            & (snr_after >= min_reference_snr)
        )

        before_hdus = [fits.PrimaryHDU()]
        after_hdus = [fits.PrimaryHDU()]

        for level in levels:

            if level <= ref_fraction:
                continue

            before = fit_results["BEFORE"][level]
            after = fit_results["AFTER"][level]

            # Common eligible pixel population.
            eligible = (
                reference_valid
                & valid_fit(before)
                & valid_fit(after)
            )

            ratio_before = np.full(
                (ny, nx), np.nan, dtype=np.float32
            )

            ratio_after = np.full(
                (ny, nx), np.nan, dtype=np.float32
            )

            ratio_before[eligible] = (
                before["slope"][eligible]
                / ref_before["slope"][eligible]
            )

            ratio_after[eligible] = (
                after["slope"][eligible]
                / ref_after["slope"][eligible]
            )

            deviation_before = ratio_before - 1.0
            deviation_after = ratio_after - 1.0

            stats_before = calculate_statistics(
                deviation_before[eligible]
            )

            stats_after = calculate_statistics(
                deviation_after[eligible]
            )

            # Positive values indicate improvement.
            improvement = (
                np.abs(deviation_before)
                - np.abs(deviation_after)
            )

            level_results = {
                "BEFORE": stats_before,
                "AFTER": stats_after,
                "COVERAGE": (
                    np.count_nonzero(eligible)
                    / max(np.count_nonzero(active), 1)
                ),
                "IMPROVED_FRACTION": (
                    float(np.mean(improvement[eligible] > 0))
                    if np.any(eligible) else np.nan
                )
            }

            if linearity_success is not None:

                successful = (
                    eligible
                    & np.asarray(
                        linearity_success, dtype=bool
                    )
                )

                level_results["SUCCESSFUL_BEFORE"] = (
                    calculate_statistics(
                        deviation_before[successful]
                    )
                )

                level_results["SUCCESSFUL_AFTER"] = (
                    calculate_statistics(
                        deviation_after[successful]
                    )
                )

            results[ref_fraction][level] = level_results

            ext = f"RATIO{int(round(100 * level))}"

            before_hdus.append(
                fits.ImageHDU(ratio_before, name=ext)
            )

            after_hdus.append(
                fits.ImageHDU(ratio_after, name=ext)
            )

        # -------------------------------------------------
        # Write diagnostic FITS files
        # -------------------------------------------------

        ref_label = int(round(100 * ref_fraction))

        for label, hdus in [
            ("before", before_hdus),
            ("after", after_hdus)
        ]:

            header = hdus[0].header

            header["REFRAC"] = (
                ref_fraction,
                "Reference signal fraction"
            )

            header["LINAPPL"] = (
                label == "after",
                "Linearity correction applied"
            )

            header["LINTOL"] = (
                tolerance,
                "Fractional slope tolerance"
            )

            header["MINSNR"] = min_reference_snr
            header["BORDER"] = border

            if y_min is not None:
                header["YMIN"] = y_min

            filename = os.path.join(
                output_dir,
                f"RF03_linearity_qc{ref_label}_{label}.fits"
            )

            fits.HDUList(hdus).writeto(
                filename,
                overwrite=True,
                checksum=True
            )

            print(f"Saved: {filename}")

    # -------------------------------------------------
    # Print comparison
    # -------------------------------------------------

    for ref_fraction, level_results in results.items():

        print("\n" + "=" * 110)
        print(
            f"RF03 BEFORE/AFTER LINEARITY CORRECTION "
            f"| Reference = {ref_fraction:.0%}"
        )
        print("=" * 110)

        print(
            f"{'Level':>7}"
            f"{'NPIX':>12}"
            f"{'Bias before':>14}"
            f"{'Bias after':>14}"
            f"{'P99 before':>14}"
            f"{'P99 after':>14}"
            f"{'Pass before':>14}"
            f"{'Pass after':>14}"
        )

        for level, r in level_results.items():

            b = r["BEFORE"]
            a = r["AFTER"]

            print(
                f"{level:>7.0%}"
                f"{b['NPIX']:>12,}"
                f"{100*b['BIAS']:>13.4f}%"
                f"{100*a['BIAS']:>13.4f}%"
                f"{100*b['P99']:>13.4f}%"
                f"{100*a['P99']:>13.4f}%"
                f"{100*b['PASS_FRACTION']:>13.4f}%"
                f"{100*a['PASS_FRACTION']:>13.4f}%"
            )

        print("=" * 110)

    return results

def rf03_before_after_header_cards(
    results,
    reference_fraction=0.30
):
    """
    Generate FITS header cards summarizing RF-03
    before/after linearity correction performance.

    All fractional quantities are dimensionless.
    """

    import numpy as np

    if reference_fraction not in results:
        raise ValueError(
            f"Reference fraction {reference_fraction} "
            "not found in RF03 results."
        )

    levels = results[reference_fraction]

    valid = [
        r for r in levels.values()
        if r["BEFORE"]["NPIX"] > 0
        and r["AFTER"]["NPIX"] > 0
        and np.all(np.isfinite([
            r["BEFORE"]["BIAS"],
            r["AFTER"]["BIAS"],
            r["BEFORE"]["P99"],
            r["AFTER"]["P99"],
            r["BEFORE"]["PASS_FRACTION"],
            r["AFTER"]["PASS_FRACTION"],
            r["COVERAGE"]
        ]))
    ]

    # Do not silently omit unavailable signal levels.
    if not levels or len(valid) != len(levels):
        return {
            "RQLINREF": (
                float(reference_fraction),
                "Reference signal fraction"
            ),
            "RLBASTAT": (
                "N/A",
                "Incomplete before/after verification"
            )
        }

    bias_before = max(
        abs(r["BEFORE"]["BIAS"]) for r in valid
    )

    bias_after = max(
        abs(r["AFTER"]["BIAS"]) for r in valid
    )

    p99_before = max(
        r["BEFORE"]["P99"] for r in valid
    )

    p99_after = max(
        r["AFTER"]["P99"] for r in valid
    )

    pass_before = min(
        r["BEFORE"]["PASS_FRACTION"] for r in valid
    )

    pass_after = min(
        r["AFTER"]["PASS_FRACTION"] for r in valid
    )

    coverage = min(
        r["COVERAGE"] for r in valid
    )

    improvement = (
        1.0 - p99_after / p99_before
        if p99_before > 0 else "N/A"
    )

    return {
        "RLBASTAT": (
            "COMPLETE",
            "Before/after verification status"
        ),
        "RQLINREF": (
            float(reference_fraction),
            "Reference signal fraction"
        ),
        "RQLINPRE": (
            float(bias_before),
            "Worst abs median bias before correction"
        ),
        "RQLINPST": (
            float(bias_after),
            "Worst abs median bias after correction"
        ),
        "RQLINB99": (
            float(p99_before),
            "Worst P99 deviation before correction"
        ),
        "RQLINA99": (
            float(p99_after),
            "Worst P99 deviation after correction"
        ),
        "RQLINIMP": (
            improvement,
            "Fractional reduction in worst P99"
        ),
        "RQLINBFR": (
            float(pass_before),
            "Min pass fraction before correction"
        ),
        "RQLINAFR": (
            float(pass_after),
            "Min pass fraction after correction"
        ),
        "RQLINCOV": (
            float(coverage),
            "Min common measurement coverage"
        )
    }

def calculate_shared_read_covariance(
    recovered_weights,
    reference_weights,
    read_times,
    readnoise_dn,
    gain,
    count_rate_dn
):
    """
    Calculate shared-read slope covariance and the
    variance of the difference between two slope fits.

    Assumptions
    -----------
    - Individual nondestructive detector reads.
    - Independent Gaussian read noise.
    - Accumulated Poisson photon noise.
    - Fixed fitting weights and read-selection masks.
    - Effective weights include the reset-prior contribution.

    All output variances and covariances are in (DN/s)^2.
    """

    wr = np.asarray(
        recovered_weights,
        dtype=np.float64
    )

    wf = np.asarray(
        reference_weights,
        dtype=np.float64
    )

    t = np.asarray(
        read_times,
        dtype=np.float64
    )

    rn = np.asarray(
        readnoise_dn,
        dtype=np.float64
    )

    g = np.asarray(
        gain,
        dtype=np.float64
    )

    rate = np.maximum(
        np.asarray(count_rate_dn, dtype=np.float64),
        0.0
    )

    if wr.shape != wf.shape:
        raise ValueError("Weight shapes do not match.")

    if wr.shape[0] != len(t):
        raise ValueError("Read times do not match weights.")

    dt = np.diff(
        np.concatenate(([0.0], t))
    )

    if np.any(dt <= 0):
        raise ValueError("Invalid read times.")

    if np.any(~np.isfinite(g)) or np.any(g <= 0):
        raise ValueError("Invalid detector gain.")

    dt = dt.reshape(
        (-1,) + (1,) * (wr.ndim - 1)
    )

    photon_rate = rate / g

    # Difference between the two slope estimators.
    wd = wr - wf

    # Cumulative weights for accumulated photon noise.
    sr = np.cumsum(
        wr[::-1], axis=0
    )[::-1]

    sf = np.cumsum(
        wf[::-1], axis=0
    )[::-1]

    sd = np.cumsum(
        wd[::-1], axis=0
    )[::-1]

    # Read-noise contributions.
    cov_read = (
        rn**2 * np.sum(wr * wf, axis=0)
    )

    var_diff_read = (
        rn**2 * np.sum(wd**2, axis=0)
    )

    # Photon-noise contributions.
    cov_photon = (
        photon_rate
        * np.sum(dt * sr * sf, axis=0)
    )

    var_diff_photon = (
        photon_rate
        * np.sum(dt * sd**2, axis=0)
    )

    covariance = cov_read + cov_photon

    variance_difference = (
        var_diff_read + var_diff_photon
    )

    variance_recovered = (
        rn**2 * np.sum(wr**2, axis=0)
        + photon_rate
        * np.sum(dt * sr**2, axis=0)
    )

    variance_reference = (
        rn**2 * np.sum(wf**2, axis=0)
        + photon_rate
        * np.sum(dt * sf**2, axis=0)
    )

    return {
        "covariance": covariance,
        "variance_difference": variance_difference,
        "variance_recovered": variance_recovered,
        "variance_reference": variance_reference,
        "variance_difference_read": var_diff_read,
        "variance_difference_photon": var_diff_photon,
    }

def verify_rf04_covariance(
    corrected_cube,
    total_exptime,
    SIG_map_scaled,
    fullwell_fraction,
    good_read_mask,
    ramp_fit_func,
    fit_info,
    *,
    eligible_mask,
    gain=1.0,
    reference_fraction=0.30,
    block_rows=32,
    y_min=60,
    border=4,
    nsigma=3.0,
    min_pass_fraction=0.99,
    output_file="RF04_covariance_qc.fits",
    ramp_fit_kwargs=None
):
    """
    RF04 shared-ramp covariance verification.

    Process detector rows in blocks to limit memory usage.

    The supplied eligible_mask must be the original RF04
    eligibility mask, before uncertainty assessment.
    """

    from astropy.io import fits
    import numpy as np

    cube = np.asarray(corrected_cube)

    N, H, W = cube.shape

    eligible = np.asarray(
        eligible_mask,
        dtype=bool
    ).copy()

    if eligible.shape != (H, W):
        raise ValueError("Invalid eligibility mask shape.")

    region = np.zeros((H, W), dtype=bool)

    region[
        max(border, y_min + 1):H-border,
        border:W-border
    ] = True

    eligible &= region

    kwargs = dict(ramp_fit_kwargs or {})

    kwargs.update(
        return_covariance_info=True,
        return_pedestal=True
    )

    # Output maps.
    map_names = [
        "RECSLOPE",
        "REFSLOPE",
        "RECUNCERT",
        "REFUNCERT",
        "COVARIANCE",
        "DIFFUNCERT",
        "RECUMODEL",
        "REFUMODEL",
        "SLOPEDEV",
        "ZSCORE",
        "RECWERR",
        "REFWERR"
    ]

    maps = {
        name: np.full(
            (H, W),
            np.nan,
            dtype=np.float32
        )
        for name in map_names
    }

    identical = np.zeros(
        (H, W), dtype=bool
    )

    valid_z = np.zeros(
        (H, W), dtype=bool
    )

    recovered_valid = np.zeros(
        (H, W), dtype=bool
    )

    # Preserve production ramp-fitting diagnostics.
    original_info = dict(fit_info)

    try:

        for y0 in range(
            max(border, y_min + 1),
            H-border,
            block_rows
        ):
        #for y0 in [500]:

            y1 = min(
                y0 + block_rows,
                H-border
            )

            ys = slice(y0, y1)

            if not np.any(eligible[ys]):
                continue

            print(
                f"RF04 covariance: rows {y0}–{y1-1}",
                flush=True
            )

            block = cube[:, ys, :]

            mask = good_read_mask[:, ys, :]

            rn = SIG_map_scaled[ys, :]

            g = (
                gain
                if np.ndim(gain) == 0
                else gain[ys, :]
            )

            # ---------------------------------------------
            # 1. Recovered slope using unsaturated reads.
            # ---------------------------------------------

            rec, _, rec_u, _ = ramp_fit_func(
                block,
                total_exptime,
                rn,
                group_dq=mask,
                gain=g,
                **kwargs
            )

            rec_info = dict(fit_info)

            # ---------------------------------------------
            # 2. Reference slope using <=30% full well.
            # ---------------------------------------------

            ref_result = generate_reference_ramp_fit(
                block,
                total_exptime,
                rn,
                fullwell_fraction[:, ys, :],
                ramp_fit_func,
                good_read_mask=mask,
                reference_fraction=reference_fraction,
                gain=g,
                ramp_fit_kwargs=kwargs
            )

            ref = ref_result["slope"]
            ref_u = ref_result["uncert"]

            ref_info = dict(fit_info)

            wr = rec_info["read_weights"]
            wf = ref_info["read_weights"]

            t = rec_info["read_times"]

            if not np.array_equal(
                t, ref_info["read_times"]
            ):
                raise RuntimeError(
                    "Reference and recovered read times differ."
                )

            # ---------------------------------------------
            # 3. Verify effective slope weights.
            # ---------------------------------------------

            safe_block = np.where(
                np.isfinite(block),
                block,
                0.0
            )

            rec_reconstructed = np.sum(
                wr * safe_block,
                axis=0,
                dtype=np.float64
            )

            ref_reconstructed = np.sum(
                wf * safe_block,
                axis=0,
                dtype=np.float64
            )

            rec_error = rec_reconstructed - rec
            ref_error = ref_reconstructed - ref

            maps["RECWERR"][ys] = rec_error
            maps["REFWERR"][ys] = ref_error

            weights_ok = (
                np.isclose(
                    rec_reconstructed,
                    rec,
                    rtol=1e-5,
                    atol=1e-6
                )
                & np.isclose(
                    ref_reconstructed,
                    ref,
                    rtol=1e-5,
                    atol=1e-6
                )
            )

            # ---------------------------------------------
            # 4. Shared covariance noise model.
            # ---------------------------------------------

            # Use one common photon-rate estimate for both
            # estimators, rather than two covariance models.
            common_rate = np.maximum(
                rec.astype(np.float64),
                0.0
            )

            cov = calculate_shared_read_covariance(
                recovered_weights=wr,
                reference_weights=wf,
                read_times=t,
                readnoise_dn=rn,
                gain=g,
                count_rate_dn=common_rate
            )

            variance_diff = cov[
                "variance_difference"
            ]

            sigma_diff = np.sqrt(
                variance_diff
            )

            delta = (
                rec.astype(np.float64)
                - ref.astype(np.float64)
            )

            # ---------------------------------------------
            # 5. Determine valid comparisons.
            # ---------------------------------------------

            valid = (
                eligible[ys]
                & ~rec_info["failed_mask"]
                & ~ref_info["failed_mask"]
                & np.isfinite(rec)
                & np.isfinite(ref)
                & (ref > 0)
                & np.isfinite(rec_u)
                & np.isfinite(ref_u)
                & (rec_u > 0)
                & (ref_u > 0)
                & (rec_u < 1e29)
                & (ref_u < 1e29)
            )

            recovered_valid[ys] = valid

            # Confirm identical estimators from weights,
            # not simply from zero slope deviation.
            same_weights = np.all(
                np.isclose(
                    wr,
                    wf,
                    rtol=1e-10,
                    atol=1e-12
                ),
                axis=0
            )

            same_slope = np.isclose(
                rec,
                ref,
                rtol=1e-7,
                atol=1e-8
            )

            same = (
                valid
                & weights_ok
                & same_weights
                & same_slope
            )

            identical[ys] = same

            z_valid = (
                valid
                & weights_ok
                & ~same
                & np.isfinite(sigma_diff)
                & (sigma_diff > 0)
            )

            valid_z[ys] = z_valid

            # ---------------------------------------------
            # 6. Calculate relative deviation and Z-score.
            # ---------------------------------------------

            deviation = np.full(
                rec.shape,
                np.nan,
                dtype=np.float64
            )

            z = np.full_like(
                deviation,
                np.nan
            )

            deviation[valid] = (
                delta[valid] / ref[valid]
            )

            z[z_valid] = (
                delta[z_valid]
                / sigma_diff[z_valid]
            )

            maps["RECSLOPE"][ys] = rec
            maps["REFSLOPE"][ys] = ref
            maps["RECUNCERT"][ys] = rec_u
            maps["REFUNCERT"][ys] = ref_u

            maps["COVARIANCE"][ys] = cov[
                "covariance"
            ]

            maps["DIFFUNCERT"][ys] = sigma_diff

            maps["RECUMODEL"][ys] = np.sqrt(
                cov["variance_recovered"]
            )

            maps["REFUMODEL"][ys] = np.sqrt(
                cov["variance_reference"]
            )

            maps["SLOPEDEV"][ys] = deviation
            maps["ZSCORE"][ys] = z

            del rec_info, ref_info
            del wr, wf, cov, safe_block
            del ref_result

    finally:

        # Restore original production-fit diagnostics.
        fit_info.clear()
        fit_info.update(original_info)

    # =====================================================
    # 7. Full-detector statistics.
    # =====================================================

    zmap = maps["ZSCORE"]

    valid_z &= np.isfinite(zmap)

    pass3sig = (
        valid_z
        & (np.abs(zmap) <= nsigma)
    )

    n_eligible = int(eligible.sum())

    n_recovered = int(
        recovered_valid.sum()
    )

    n_identical = int(
        identical.sum()
    )

    n_z = int(valid_z.sum())

    n_pass = int(pass3sig.sum())

    n_unassessed = (
        n_eligible - n_identical - n_z
    )

    fraction_3sig = (
        n_pass / n_z
        if n_z > 0 else np.nan
    )

    z_coverage = (
        n_z / n_eligible
        if n_eligible > 0 else np.nan
    )

    z_values = zmap[valid_z]

    # Pixels outside the relative 1% tolerance.
    outside_1pct = (
        recovered_valid
        & (np.abs(maps["SLOPEDEV"]) > 0.01)
    )

    outside_assessed = (
        outside_1pct & valid_z
    )

    outside_pass = (
        outside_1pct & pass3sig
    )

    fraction_outside_pass = (
        outside_pass.sum()
        / outside_assessed.sum()
        if outside_assessed.any()
        else np.nan
    )

    # =====================================================
    # 8. Header keywords.
    # =====================================================

    def finite_card(value):
        return (
            float(value)
            if np.isfinite(value)
            else "N/A"
        )

    cards = {
        "RQSCOVAR": (
            bool(n_z > 0),
            "Shared-read covariance evaluated"
        ),
        "RQSREF": (
            reference_fraction,
            "Reference full-well fraction"
        ),
        "RQSYMIN": (
            max(border, y_min + 1),
            "Minimum assessed detector row"
        ),
        "RQSNPIX": (
            n_eligible,
            "RF04 eligible pixels"
        ),
        "RQSNVAL": (
            n_recovered,
            "Valid recovered-reference comparisons"
        ),
        "RQSZNPIX": (
            n_z,
            "Valid covariance-aware Z scores"
        ),
        "RQSZIDEN": (
            n_identical,
            "Identical-estimator comparisons"
        ),
        "RQSZMISS": (
            n_unassessed,
            "Other unassessed eligible pixels"
        ),
        "RQSZPASS": (
            n_pass,
            "Pixels passing sigma criterion"
        ),
        "RQS3SIG": (
            finite_card(fraction_3sig),
            "Fraction of valid Z within sigma limit"
        ),
        "RQSZCOV": (
            finite_card(z_coverage),
            "Fraction eligible with valid Z"
        ),
        "RQSZLIM": (
            nsigma,
            "Z-score acceptance threshold"
        ),
        "RQSZREQ": (
            min_pass_fraction,
            "Required fraction within sigma limit"
        ),
        "RQSZOUT": (
            finite_card(fraction_outside_pass),
            "3sigma pass fraction outside 1pct"
        ),
        "RQSZOK": (
            bool(
                n_z > 0
                and n_unassessed == 0
                and fraction_3sig >= min_pass_fraction
            ),
            "Complete covariance test passed"
        ),
        "RQSZMOD": (
            "FIXEDWGT",
            "Fixed-weight read and photon noise model"
        ),
        "RQSZCMP": (
            finite_card(
                (n_z + n_identical) / n_eligible
                if n_eligible > 0 else np.nan
            ),
            "Fraction of eligible comparisons assessed"
        ),
    }

    if n_z > 0:

        z_med = np.median(z_values)

        cards.update({
            "RQSZMED": (
                float(z_med),
                "Median Z score"
            ),
            "RQSZSTD": (
                float(np.std(z_values)),
                "Standard deviation of Z"
            ),
            "RQSZMAD": (
                float(
                    1.4826 * np.median(
                        np.abs(z_values - z_med)
                    )
                ),
                "Scaled MAD of Z"
            ),
            "RQSZP99": (
                float(
                    np.percentile(
                        np.abs(z_values), 99
                    )
                ),
                "P99 absolute Z score"
            )
        })

    # =====================================================
    # 9. Save FITS diagnostic products.
    # =====================================================

    header = fits.Header()

    for key, value in cards.items():
        header[key] = value

    hdus = [
        fits.PrimaryHDU(header=header)
    ]

    for name, data in maps.items():

        hdus.append(
            fits.ImageHDU(
                data=data,
                name=name
            )
        )

    for name, data in {
        "ELIGIBLE": eligible,
        "VALIDZ": valid_z,
        "IDENTICAL": identical,
        "PASS3SIG": pass3sig,
        "RECVALID": recovered_valid,
        "OUTSIDE1": outside_1pct
    }.items():

        hdus.append(
            fits.ImageHDU(
                data=data.astype(np.uint8),
                name=name
            )
        )

    fits.HDUList(hdus).writeto(
        output_file,
        overwrite=True
    )

    # =====================================================
    # 10. Print summary.
    # =====================================================

    print("\n" + "=" * 75)
    print("RF04 COVARIANCE VERIFICATION")
    print("=" * 75)

    print(
        f"Eligible pixels:           {n_eligible:,}"
    )

    print(
        f"Valid recovered slopes:    {n_recovered:,}"
    )

    print(
        f"Identical estimators:      {n_identical:,}"
    )

    print(
        f"Valid Z scores:            {n_z:,}"
    )

    print(
        f"Other unassessed pixels:   {n_unassessed:,}"
    )

    print(
        f"Within 3 sigma:            "
        f"{100*fraction_3sig:.6f}%"
    )

    print(
        f"Z-score coverage:          "
        f"{100*z_coverage:.6f}%"
    )

    print(
        f"Outside 1% but within 3σ:  "
        f"{100*fraction_outside_pass:.6f}%"
        " of assessed outside-1% pixels"
    )

    print("\nRF04 HEADER KEYWORDS")
    print("-" * 75)

    for key, value in cards.items():
        print(
            f"{key:8s} = {str(value[0]):>20s}"
            f" / {value[1]}"
        )

    print("\nSaved:", output_file)

    return cards, maps


def verify_rf01_baseline(
    chisq,
    info,
    bpm=None,
    linearity_success=None,
    *,
    border=4,
    min_dof=1,
    exclude_jumps=False,
):
    """
    RF-01 verification using existing ramp-fitting results.

    chisq : 2D unreduced chi-square map
    info  : RAMP_FIT_LAST_INFO from the same ramp fit
    bpm   : 2D master bad-pixel map (nonzero = bad)
    linearity_success : 2D boolean linearity success map

    No ramp fitting is repeated.
    """

    import numpy as np

    chisq = np.asarray(chisq, dtype=float)
    dof = np.asarray(info["dof"], dtype=float)

    if chisq.ndim != 2 or dof.shape != chisq.shape:
        raise ValueError("Invalid chisq or DOF shape.")

    ny, nx = chisq.shape

    # Active detector region
    active = np.zeros(chisq.shape, dtype=bool)

    active[
        border:ny-border,
        border:nx-border
    ] = True

    # Initial assessment population
    eligible = active.copy()

    if bpm is not None:
        eligible &= np.asarray(bpm) == 0

    if linearity_success is not None:
        eligible &= np.asarray(
            linearity_success, dtype=bool
        )

    # Exclude invalid detector calibrations
    for key in (
        "invalid_gain_mask",
        "invalid_noise_mask",
    ):
        if key in info:
            eligible &= ~np.asarray(
                info[key], dtype=bool
            )

    # Successfully fitted GLS pixels
    valid = eligible.copy()

    valid &= ~np.asarray(
        info["failed_mask"], dtype=bool
    )

    valid &= ~np.asarray(
        info["ols_mask"], dtype=bool
    )

    valid &= np.isfinite(chisq)
    valid &= chisq >= 0
    valid &= np.isfinite(dof)
    valid &= dof >= min_dof

    if "chi_valid" in info:
        valid &= np.asarray(
            info["chi_valid"], dtype=bool
        )

    if exclude_jumps:
        valid &= np.asarray(
            info["jump_count"]
        ) == 0

    # Reduced chi-square
    reduced_chisq = np.full(
        chisq.shape, np.nan, dtype=np.float32
    )

    reduced_chisq[valid] = (
        chisq[valid] / dof[valid]
    )

    values = reduced_chisq[valid]

    n_eligible = int(eligible.sum())
    n_valid = int(valid.sum())

    if n_valid == 0:
        raise RuntimeError(
            "No valid RF-01 assessment pixels."
        )

    median = float(np.median(values))
    mean = float(np.mean(values))

    p16, p84, p95, p99 = np.percentile(
        values, [16, 84, 95, 99]
    )

    mad = float(
        1.4826 * np.median(
            np.abs(values - median)
        )
    )

    fraction_above3 = float(
        np.mean(values > 3.0)
    )

    median_ok = 0.8 <= median <= 1.2
    p99_ok = p99 <= 3.0

    coverage = n_valid / n_eligible

    status = (
        "PASS" if median_ok and p99_ok
        else "FAIL"
    )

    print("\n" + "=" * 65)
    print("RF-01: RAMP-FITTING BASELINE")
    print("=" * 65)

    print(f"Active pixels       : {active.sum():,}")
    print(f"Eligible pixels     : {n_eligible:,}")
    print(f"Assessed pixels     : {n_valid:,}")
    print(f"Assessment coverage : {coverage:.6%}")
    print(f"Minimum DOF         : {min_dof}")
    print(f"Exclude jumps       : {exclude_jumps}")

    print("-" * 65)

    print(f"Median reduced chi2 : {median:.6f}")
    print(f"Mean reduced chi2   : {mean:.6f}")
    print(f"Scaled MAD          : {mad:.6f}")
    print(f"16th percentile     : {p16:.6f}")
    print(f"84th percentile     : {p84:.6f}")
    print(f"95th percentile     : {p95:.6f}")
    print(f"99th percentile     : {p99:.6f}")
    print(f"Fraction above 3    : {fraction_above3:.6%}")

    print("-" * 65)

    print(f"Median criterion    : {median_ok}")
    print(f"P99 criterion       : {p99_ok}")
    print(f"RF-01 baseline      : {status}")

    print("=" * 65)

    return {
        "reduced_chisq": reduced_chisq,
        "eligible_mask": eligible,
        "valid_mask": valid,
        "n_eligible": n_eligible,
        "n_valid": n_valid,
        "coverage": coverage,
        "median": median,
        "mean": mean,
        "mad": mad,
        "p16": float(p16),
        "p84": float(p84),
        "p95": float(p95),
        "p99": float(p99),
        "fraction_above3": fraction_above3,
        "median_ok": median_ok,
        "p99_ok": p99_ok,
        "status": status,
    }

def analyze_rf01_jump_dependence(
    rf01,
    info,
    slope,
    readnoise,
    *,
    output_dir="RF01_verification",
    prefix="RF01_dark",
    show=True,
):
    """
    Investigate the relationship between detected jumps
    and reduced chi-square.

    No ramp fitting or modification of detector data
    is performed.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rc = np.asarray(
        rf01["reduced_chisq"], dtype=float
    )

    valid = np.asarray(
        rf01["valid_mask"], dtype=bool
    ).copy()

    jumps = np.asarray(info["jump_count"])
    dof = np.asarray(info["dof"])
    slope = np.asarray(slope, dtype=float)
    rn = np.asarray(readnoise, dtype=float)

    for arr in (valid, jumps, dof, slope, rn):
        if arr.shape != rc.shape:
            raise ValueError("Input shape mismatch.")

    valid &= np.isfinite(rc)
    valid &= rc >= 0
    valid &= np.isfinite(jumps)
    valid &= jumps >= 0

    n_total = int(valid.sum())

    if n_total == 0:
        raise RuntimeError("No valid assessment pixels.")

    bins = [
        ("0", jumps == 0),
        ("1", jumps == 1),
        ("2", jumps == 2),
        ("3", jumps == 3),
        ("4–5", (jumps >= 4) & (jumps <= 5)),
        ("6–10", (jumps >= 6) & (jumps <= 10)),
        (">10", jumps > 10),
    ]

    def finite_median(arr):
        arr = arr[np.isfinite(arr)]
        return (
            float(np.median(arr))
            if arr.size else np.nan
        )

    rows = []

    print("\n" + "=" * 100)
    print("RF-01: JUMP DEPENDENCE")
    print("=" * 100)

    print(
        f"{'Jumps':>8}"
        f"{'Pixels':>12}"
        f"{'Fraction%':>12}"
        f"{'Median':>12}"
        f"{'P99':>12}"
        f"{'RN (DN)':>12}"
        f"{'Slope':>12}"
        f"{'DOF':>10}"
    )

    for label, selection in bins:

        mask = valid & selection
        n = int(mask.sum())

        if n == 0:
            continue

        values = rc[mask]

        row = {
            "bin": label,
            "n": n,
            "fraction": n / n_total,
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p16": float(np.percentile(values, 16)),
            "p84": float(np.percentile(values, 84)),
            "p99": float(np.percentile(values, 99)),
            "above3": float(np.mean(values > 3)),
            "readnoise": finite_median(rn[mask]),
            "slope": finite_median(slope[mask]),
            "dof": finite_median(dof[mask]),
        }

        rows.append(row)

        print(
            f"{label:>8}"
            f"{n:>12,}"
            f"{100*row['fraction']:>12.4f}"
            f"{row['median']:>12.4f}"
            f"{row['p99']:>12.4f}"
            f"{row['readnoise']:>12.4f}"
            f"{row['slope']:>12.4f}"
            f"{row['dof']:>10.1f}"
        )

    print("=" * 100)

    labels = [r["bin"] for r in rows]
    x = np.arange(len(rows))

    med = np.array([r["median"] for r in rows])
    p16 = np.array([r["p16"] for r in rows])
    p84 = np.array([r["p84"] for r in rows])
    p99 = np.array([r["p99"] for r in rows])
    counts = np.array([r["n"] for r in rows])

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10),
        constrained_layout=True,
    )

    # Panel A: Reduced chi-square
    ax = axes[0, 0]

    ax.fill_between(
        x, p16, p84,
        color="steelblue",
        alpha=0.2,
        label="16–84 percentile",
    )

    ax.plot(
        x, med, "o-",
        color="steelblue",
        label="Median",
    )

    ax.plot(
        x, p99, "s-",
        color="darkorange",
        label="P99",
    )

    ax.axhspan(0.8, 1.2, color="green", alpha=0.1)
    ax.axhline(3, color="red", linestyle=":")

    ax.set_ylabel(r"Reduced $\chi^2$")
    ax.set_title("(a) Chi-square versus jumps")
    ax.legend()

    # Panel B: Population size
    ax = axes[0, 1]

    ax.bar(x, counts, color="steelblue")
    ax.set_yscale("log")
    ax.set_ylabel("Number of pixels")
    ax.set_title("(b) Pixel population")

    # Panel C: Fraction above chi-square = 3
    ax = axes[0, 2]

    ax.plot(
        x,
        [100*r["above3"] for r in rows],
        "o-",
        color="darkorange",
    )

    ax.axhline(1, color="red", linestyle=":")
    ax.set_ylabel("Pixels above 3 (%)")
    ax.set_title("(c) High chi-square fraction")

    # Panel D: Read noise
    ax = axes[1, 0]

    ax.plot(
        x,
        [r["readnoise"] for r in rows],
        "o-",
    )

    ax.set_ylabel("Median read noise (DN)")
    ax.set_title("(d) Adopted read noise")

    # Panel E: Slope
    ax = axes[1, 1]

    ax.plot(
        x,
        [r["slope"] for r in rows],
        "o-",
    )

    ax.set_ylabel("Median slope (DN/s)")
    ax.set_title("(e) Count rate")

    # Panel F: Degrees of freedom
    ax = axes[1, 2]

    ax.plot(
        x,
        [r["dof"] for r in rows],
        "o-",
    )

    ax.set_ylabel("Median degrees of freedom")
    ax.set_title("(f) Remaining DOF")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Detected jump count")
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"{prefix}: RF-01 jump dependence",
        fontsize=16,
    )

    fig.savefig(
        output_dir / f"{prefix}_jump_dependence.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / f"{prefix}_jump_dependence.pdf",
        bbox_inches="tight",
    )

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "statistics": rows,
        "figure": fig,
        "n_assessed": n_total,
        "jump_pixel_fraction": float(
            np.mean(jumps[valid] > 0)
        ),
    }

def analyze_rf01_extreme_outliers(
    rf01,
    slope,
    readnoise,
    info,
    *,
    output_dir="RF01_verification",
    show=True,
):
    import numpy as np
    import matplotlib.pyplot as plt

    from pathlib import Path
    from astropy.io import fits

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rc = np.asarray(
        rf01["reduced_chisq"],
        dtype=np.float64
    )

    valid = np.asarray(
        rf01["valid_mask"],
        dtype=bool
    ).copy()

    slope = np.asarray(slope, dtype=float)
    rn = np.asarray(readnoise, dtype=float)

    jumps = np.asarray(info["jump_count"])
    dof = np.asarray(info["dof"])

    valid &= np.isfinite(rc) & (rc >= 0)

    values = rc[valid]

    if values.size == 0:
        raise RuntimeError("No valid chi-square values.")

    total = values.size
    total_chi = np.sum(values)

    print("=" * 100)
    print("RF-01: EXTREME CHI-SQUARE OUTLIERS")
    print("=" * 100)

    print("\nUPPER PERCENTILES")

    for p in [95, 99, 99.9, 99.99, 99.999, 100]:

        print(
            f"P{p:7.3f}: "
            f"{np.percentile(values, p):.6e}"
        )

    thresholds = [3, 5, 10, 20, 50, 100, 1000, 10000]

    print("\nOUTLIER POPULATIONS")

    print(
        f"{'Threshold':>10}"
        f"{'Pixels':>12}"
        f"{'Fraction%':>12}"
        f"{'RN (DN)':>12}"
        f"{'Slope':>12}"
        f"{'Jumps':>10}"
        f"{'DOF':>10}"
        f"{'Chi sum%':>12}"
    )

    statistics = []

    for threshold in thresholds:

        mask = valid & (rc > threshold)

        n = np.count_nonzero(mask)

        if n == 0:
            continue

        fraction = 100 * n / total

        contribution = (
            100 * np.sum(rc[mask]) / total_chi
        )

        med_rn = np.nanmedian(rn[mask])
        med_slope = np.nanmedian(slope[mask])
        med_jumps = np.nanmedian(jumps[mask])
        med_dof = np.nanmedian(dof[mask])

        print(
            f"{threshold:10.0f}"
            f"{n:12,d}"
            f"{fraction:12.6f}"
            f"{med_rn:12.6f}"
            f"{med_slope:12.6f}"
            f"{med_jumps:10.1f}"
            f"{med_dof:10.1f}"
            f"{contribution:12.4f}"
        )

        statistics.append({
            "threshold": threshold,
            "n_pixels": n,
            "fraction": fraction,
            "median_rn": med_rn,
            "median_slope": med_slope,
            "median_jumps": med_jumps,
            "median_dof": med_dof,
            "chi_contribution": contribution,
        })

    # Diagnostic only: assess sensitivity of the mean
    # to the extreme tail.

    print("\nMEAN SENSITIVITY TO EXTREME OUTLIERS")

    for p in [100, 99.999, 99.99, 99.9, 99]:

        cutoff = np.percentile(values, p)

        selected = values[values <= cutoff]

        print(
            f"Retained percentile={p:7.3f} | "
            f"Pixels={selected.size:10,d} | "
            f"Mean={np.mean(selected):.6f} | "
            f"Median={np.median(selected):.6f}"
        )

    # Identify the 20 most extreme pixels.

    flat_indices = np.flatnonzero(valid)

    n_top = min(20, values.size)

    top = np.argpartition(
        values, -n_top
    )[-n_top:]

    top = top[np.argsort(values[top])[::-1]]

    yy, xx = np.unravel_index(
        flat_indices[top],
        rc.shape
    )

    print("\nMOST EXTREME PIXELS")

    print(
        f"{'X':>6}"
        f"{'Y':>6}"
        f"{'RedChi2':>16}"
        f"{'RN (DN)':>14}"
        f"{'Slope':>14}"
        f"{'Jumps':>10}"
        f"{'DOF':>10}"
    )

    for y, x in zip(yy, xx):

        print(
            f"{x:6d}"
            f"{y:6d}"
            f"{rc[y, x]:16.6e}"
            f"{rn[y, x]:14.6f}"
            f"{slope[y, x]:14.6f}"
            f"{jumps[y, x]:10d}"
            f"{dof[y, x]:10d}"
        )

    # Diagnostic plots.

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 11),
        constrained_layout=True
    )

    # A: Full reduced chi-square distribution.

    positive = values[values > 0]

    if positive.size:

        bins = np.geomspace(
            positive.min(),
            max(positive.max(), positive.min() * 1.01),
            150
        )

        axes[0, 0].hist(
            positive,
            bins=bins,
            histtype="step"
        )

        axes[0, 0].set_xscale("log")
        axes[0, 0].set_yscale("log")

    axes[0, 0].axvline(
        3,
        color="red",
        linestyle="--"
    )

    axes[0, 0].set_xlabel("Reduced chi-square")
    axes[0, 0].set_ylabel("Number of pixels")
    axes[0, 0].set_title("(a) Full chi-square distribution")

    # B: Spatial distribution of extreme pixels.

    extreme = valid & (rc > 10)

    im = axes[0, 1].imshow(
        np.where(extreme, np.log10(np.maximum(rc, 1)), np.nan),
        origin="lower",
        cmap="inferno",
        interpolation="nearest"
    )

    fig.colorbar(
        im,
        ax=axes[0, 1],
        label="log10(reduced chi-square)"
    )

    axes[0, 1].set_title("(b) Extreme outliers: chi-square > 10")

    # C: Read-noise dependence.

    selection = (
        valid
        & (rc > 0)
        & np.isfinite(rn)
        & (rn > 0)
    )

    if selection.any():

        hb = axes[1, 0].hexbin(
            rn[selection],
            rc[selection],
            gridsize=100,
            xscale="log",
            yscale="log",
            bins="log",
            mincnt=1
        )

        fig.colorbar(
            hb,
            ax=axes[1, 0],
            label="Pixel density"
        )

    axes[1, 0].set_xlabel("Read noise (DN)")
    axes[1, 0].set_ylabel("Reduced chi-square")
    axes[1, 0].set_title("(c) Read-noise dependence")

    # D: Slope dependence.

    selection = extreme & np.isfinite(slope)

    axes[1, 1].scatter(
        slope[selection],
        rc[selection],
        s=3,
        alpha=0.4
    )

    axes[1, 1].set_xscale(
        "symlog",
        linthresh=0.01
    )

    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("Slope (DN/s)")
    axes[1, 1].set_ylabel("Reduced chi-square")
    axes[1, 1].set_title("(d) Extreme outlier slope dependence")

    fig.savefig(
        output_dir / "RF01_extreme_outliers.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Save diagnostic maps.

    hdul = fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(
            np.where(valid, rc, np.nan).astype(np.float32),
            name="REDCHI2"
        ),
        fits.ImageHDU(
            extreme.astype(np.uint8),
            name="EXTREME"
        ),
        fits.ImageHDU(
            rn.astype(np.float32),
            name="READNOISE"
        ),
        fits.ImageHDU(
            slope.astype(np.float32),
            name="SLOPE"
        ),
        fits.ImageHDU(
            jumps.astype(np.int32),
            name="JUMPCOUNT"
        ),
        fits.ImageHDU(
            dof.astype(np.int32),
            name="DOF"
        ),
    ])

    hdul.writeto(
        output_dir / "RF01_extreme_outliers.fits",
        overwrite=True
    )

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "statistics": statistics,
        "extreme_mask": extreme,
        "top_pixels": list(zip(xx.tolist(), yy.tolist())),
        "figure": fig,
    }

def plot_rf01_diagnostics(
    rf01,
    slope,
    readnoise,
    info,
    *,
    n_channels=4,
    n_bins=20,
    output_dir="RF01_verification",
    prefix="RF01",
    show=False,
):
    """
    Generate RF-01 ramp-fitting diagnostic plots.

    Panels
    ------
    (a) Reduced chi-square distribution.
    (b) Spatial distribution of reduced chi-square.
    (c) Reduced chi-square versus slope.
    (d) Reduced chi-square versus degrees of freedom.
    (e) Amplifier-wise reduced chi-square.
    (f) Reduced chi-square versus read noise.

    Uses the existing RF-01 valid_mask, including any
    temporary verification-only pixel exclusions.

    No ramp fitting or modification of input arrays.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    from pathlib import Path
    from scipy.stats import chi2

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rc = np.asarray(
        rf01["reduced_chisq"],
        dtype=np.float64
    )

    valid = np.asarray(
        rf01["valid_mask"],
        dtype=bool
    ).copy()

    slope = np.asarray(slope, dtype=float)
    rn = np.asarray(readnoise, dtype=float)
    dof = np.asarray(info["dof"])

    valid &= (
        np.isfinite(rc)
        & (rc >= 0)
        & np.isfinite(dof)
        & (dof > 0)
    )

    ny, nx = rc.shape

    for arr in [valid, slope, rn, dof]:

        if arr.shape != rc.shape:
            raise ValueError(
                "All input maps must have the same shape."
            )

    values = rc[valid]

    if values.size == 0:
        raise RuntimeError(
            "No valid pixels for RF-01 diagnostics."
        )

    median = np.median(values)
    mean = np.mean(values)
    p99 = np.percentile(values, 99)

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10),
        constrained_layout=True,
    )

    # =====================================================
    # Helper: binned median and percentile statistics
    # =====================================================

    def binned_statistics(x, y, edges):

        centers = []
        medians = []
        p16 = []
        p84 = []
        p99 = []
        counts = []

        for i in range(len(edges) - 1):

            if i == len(edges) - 2:
                selected = (
                    (x >= edges[i])
                    & (x <= edges[i + 1])
                )
            else:
                selected = (
                    (x >= edges[i])
                    & (x < edges[i + 1])
                )

            if selected.sum() < 20:
                continue

            xx = x[selected]
            yy = y[selected]

            centers.append(np.median(xx))
            medians.append(np.median(yy))
            p16.append(np.percentile(yy, 16))
            p84.append(np.percentile(yy, 84))
            p99.append(np.percentile(yy, 99))
            counts.append(selected.sum())

        return tuple(
            np.asarray(v) for v in [
                centers,
                medians,
                p16,
                p84,
                p99,
                counts,
            ]
        )

    def plot_binned(ax, x, y, edges):

        xc, med, lo, hi, upper, counts = (
            binned_statistics(x, y, edges)
        )

        ax.fill_between(
            xc, lo, hi,
            color="tab:blue",
            alpha=0.18,
            label="16th–84th percentile",
        )

        ax.plot(
            xc, med,
            "o-",
            color="tab:blue",
            markersize=4,
            label="Median",
        )

        ax.plot(
            xc, upper,
            "s--",
            color="tab:orange",
            markersize=3,
            label="P99",
        )

        ax.axhspan(
            0.8, 1.2,
            color="gray",
            alpha=0.12,
        )

        ax.axhline(
            1.0,
            color="black",
            linestyle=":",
        )

        ax.axhline(
            3.0,
            color="red",
            linestyle="--",
        )

        ax.set_ylabel(r"Reduced $\chi^2$")
        ax.grid(alpha=0.2)

        return {
            "centers": xc,
            "median": med,
            "p16": lo,
            "p84": hi,
            "p99": upper,
            "counts": counts,
        }

    # =====================================================
    # (a) Reduced chi-square distribution
    # =====================================================

    ax = axes[0, 0]

    xmax = max(
        5.0,
        np.percentile(values, 99.9) * 1.1
    )

    bins = np.linspace(0, xmax, 180)

    # Normalize by the complete assessed population.
    # Pixels outside the displayed range are not removed
    # from the statistical assessment.

    hist, edges = np.histogram(
        values,
        bins=bins
    )

    density = hist / (
        values.size * np.diff(edges)
    )

    ax.stairs(
        density,
        edges,
        color="tab:blue",
        linewidth=1.5,
        label="Measured",
    )

    # Theoretical distribution accounting for the
    # different degrees of freedom across the detector.

    xgrid = np.linspace(
        1e-5, xmax, 1000
    )

    unique_dof, counts = np.unique(
        dof[valid],
        return_counts=True
    )

    theoretical = np.zeros_like(xgrid)

    for nu, count in zip(unique_dof, counts):

        weight = count / values.size

        theoretical += (
            weight
            * nu
            * chi2.pdf(nu * xgrid, df=nu)
        )

    ax.plot(
        xgrid,
        theoretical,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Ideal",
    )

    ax.axvspan(
        0.8, 1.2,
        color="gray",
        alpha=0.15,
        label="Median acceptance range",
    )

    ax.axvline(
        median,
        color="tab:blue",
        linestyle="--",
        label=f"Median = {median:.3f}",
    )

    ax.axvline(
        p99,
        color="tab:orange",
        linestyle="--",
        label=f"P99 = {p99:.3f}",
    )

    #ax.axvline(
    #    3.0,
    #    color="red",
    #    linestyle=":",
    #    label="P99 requirement",
    #)

    ax.set_xlim(0, xmax)
    ax.set_xlabel(r"Reduced $\chi^2$")
    ax.set_ylabel("Probability density")
    ax.set_title("(a) Reduced chi-square distribution")
    ax.legend(fontsize=8)

    # =====================================================
    # (b) Spatial distribution
    # =====================================================

    ax = axes[0, 1]

    chi_map = np.where(
        valid,
        rc,
        np.nan
    )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    im = ax.imshow(
        chi_map,
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )

    fig.colorbar(
        im,
        ax=ax,
        extend="max",
        label=r"Reduced $\chi^2$",
    )

    ax.set_xlabel("Detector X (pixel)")
    ax.set_ylabel("Detector Y (pixel)")
    ax.set_title("(b) Spatial distribution")

    # =====================================================
    # (c) Reduced chi-square versus slope
    # =====================================================

    ax = axes[0, 2]

    selected = valid & np.isfinite(slope)

    slope_values = slope[selected]
    chi_values = rc[selected]

    slope_edges = np.unique(
        np.percentile(
            slope_values,
            np.linspace(0, 100, n_bins + 1)
        )
    ) if slope_values.size else np.array([])

    slope_stats = plot_binned(
        ax,
        slope_values,
        chi_values,
        slope_edges,
    )

    ax.set_xscale(
        "symlog",
        linthresh=0.01
    )

    ax.set_xlabel("Slope (DN/s)")
    ax.set_title("(c) Signal dependence")
    ax.legend(fontsize=8)

    # =====================================================
    # (d) Reduced chi-square versus DOF
    # =====================================================

    ax = axes[1, 0]

    dof_values = dof[valid]

    dof_edges = np.linspace(
        dof_values.min() - 0.5,
        dof_values.max() + 0.5,
        n_bins + 1,
    )

    dof_stats = plot_binned(
        ax,
        dof_values,
        values,
        dof_edges,
    )

    ax.set_xlabel("Degrees of freedom")
    ax.set_title("(d) DOF dependence")

    # =====================================================
    # (e) Amplifier-wise assessment
    # =====================================================

    ax = axes[1, 1]

    channel_edges = np.linspace(
        0, nx,
        n_channels + 1,
        dtype=int
    )

    channel_stats = []

    for channel in range(n_channels):

        x0 = channel_edges[channel]
        x1 = channel_edges[channel + 1]

        channel_valid = valid[:, x0:x1]

        channel_values = (
            rc[:, x0:x1][channel_valid]
        )

        if channel_values.size == 0:
            continue

        q16, q50, q84, q99 = np.percentile(
            channel_values,
            [16, 50, 84, 99]
        )

        channel_stats.append({
            "channel": channel + 1,
            "n_pixels": channel_values.size,
            "median": q50,
            "p16": q16,
            "p84": q84,
            "p99": q99,
            "fraction_above3": np.mean(
                channel_values > 3
            ),
        })

        ax.errorbar(
            channel + 1,
            q50,
            yerr=[
                [q50 - q16],
                [q84 - q50]
            ],
            fmt="o",
            color="tab:blue",
            capsize=5,
            label=(
                "Median and P16–P84"
                if len(channel_stats) == 1
                else None
            ),
        )

        ax.scatter(
            channel + 1,
            q99,
            marker="s",
            color="tab:orange",
            label=(
                "P99"
                if len(channel_stats) == 1
                else None
            ),
        )

    ax.axhspan(
        0.8, 1.2,
        color="gray",
        alpha=0.15
    )

    ax.axhline(
        1.0,
        color="black",
        linestyle=":"
    )

    #ax.axhline(
    #    3.0,
    #    color="red",
    #    linestyle="--"
    #)

    ax.set_xticks(
        np.arange(1, n_channels + 1)
    )

    ax.set_xlabel("Amplifier")
    ax.set_ylabel(r"Reduced $\chi^2$")
    ax.set_title("(e) Amplifier dependence")
    ax.legend(fontsize=10)

    # =====================================================
    # (f) Reduced chi-square versus read noise
    # =====================================================

    ax = axes[1, 2]

    selected = (
        valid
        & np.isfinite(rn)
        & (rn > 0)
    )

    rn_values = rn[selected]
    chi_values = rc[selected]

    rn_edges = np.unique(
        np.percentile(
            rn_values,
            np.linspace(0, 100, n_bins + 1)
        )
    ) if rn_values.size else np.array([])

    rn_stats = plot_binned(
        ax,
        rn_values,
        chi_values,
        rn_edges,
    )

    ax.set_xlabel("Read noise (DN)")
    ax.set_title("(f) Read-noise dependence")

    # =====================================================
    # Common formatting
    # =====================================================

    for ax in axes.flat:
        ax.tick_params(labelsize=10)

    fig.suptitle(
        "RF-01: Ramp-fitting goodness of fit\n"
        f"N = {values.size:,} | "
        f"Median = {median:.4f} | "
        f"Mean = {mean:.4f} | "
        f"P99 = {p99:.4f}",
        fontsize=15,
    )

    # =====================================================
    # Print amplifier-wise statistics
    # =====================================================

    print("=" * 85)
    print("RF-01: AMPLIFIER-WISE ASSESSMENT")
    print("=" * 85)

    print(
        f"{'Amp':>5}"
        f"{'Pixels':>14}"
        f"{'Median':>12}"
        f"{'P16':>12}"
        f"{'P84':>12}"
        f"{'P99':>12}"
        f"{'Above 3 (%)':>15}"
    )

    for row in channel_stats:

        print(
            f"{row['channel']:5d}"
            f"{row['n_pixels']:14,d}"
            f"{row['median']:12.4f}"
            f"{row['p16']:12.4f}"
            f"{row['p84']:12.4f}"
            f"{row['p99']:12.4f}"
            f"{100*row['fraction_above3']:15.6f}"
        )

    print("=" * 85)

    # =====================================================
    # Save figures
    # =====================================================

    for extension in ["png", "pdf"]:

        filename = (
            output_dir
            / f"{prefix}_diagnostics.{extension}"
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "median": median,
        "mean": mean,
        "p99": p99,
        "n_pixels": values.size,
        "slope_statistics": slope_stats,
        "dof_statistics": dof_stats,
        "readnoise_statistics": rn_stats,
        "channel_statistics": channel_stats,
        "figure": fig,
    }

def plot_rf01_calibration_comparison(
    output_dir="RF01_verification",
    prefix="RF01_calibration_comparison",
    dpi=300,
    save_pdf=True,
    show=False,
):
    """
    Compare RF-01 ramp-fitting performance obtained using
    different read-noise calibration methods.

    Calibration methods:
        RN-01: Original pair_diff
        RN-02: Modified pair_diff
        RN-03: stack_std
        RN-04: Full-ramp non-overlapping CDS

    The function uses measured summary statistics from
    the RF-01 verification experiments.

    No ramp fitting or FITS file loading is performed.

    Parameters
    ----------
    output_dir : str
        Directory for saving diagnostic figures.

    prefix : str
        Output filename prefix.

    dpi : int
        Resolution of the saved PNG figure.

    save_pdf : bool
        Save an additional PDF version.

    show : bool
        Display the figure interactively.

    Returns
    -------
    results : dict
        Calibration statistics and RF-01 assessment.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # =====================================================
    # 1. Measured calibration statistics
    # =====================================================

    methods = [
        "Original pair_diff",
        "Modified pair_diff",
        "stack_std",
        "Full-ramp CDS",
    ]

    labels = [
        "Original\npair_diff",
        "Modified\npair_diff",
        "stack_std",
        "Full-ramp\nCDS",
    ]

    x = np.arange(len(methods))

    # Number of CDS-derived calibration samples

    n_samples = np.array([
        7,
        7,
        15,
        840,
    ])

    # Reduced chi-square statistics

    median_chi = np.array([
        1.337058,
        1.273190,
        1.216226,
        1.145505,
    ])

    p99_chi = np.array([
        7.964806,
        5.696907,
        3.231272,
        1.590954,
    ])

    # Percentage of pixels with reduced chi-square > 3

    above3 = np.array([
        13.259885,
        8.351851,
        1.514318,
        0.001170,
    ])

    # Number of pixels with more than 10 detected jumps

    excessive_jumps = np.array([
        134449,
        23144,
        631,
        278,
    ])

    # =====================================================
    # 2. Read-noise calibration percentiles (DN)
    # =====================================================

    rn_p01 = np.array([
        0.092887,
        0.213437,
        0.316882,
        0.499573,
    ])

    rn_p16 = np.array([
        0.348713,
        0.381721,
        0.442412,
        0.529627,
    ])

    rn_p50 = np.array([
        0.522351,
        0.536989,
        0.549935,
        0.562585,
    ])

    rn_p84 = np.array([
        0.707808,
        0.716270,
        0.674765,
        0.621837,
    ])

    rn_p99 = np.array([
        0.996124,
        1.003934,
        0.890034,
        0.712232,
    ])

    # Nominal fractional statistical uncertainty in RN.
    # Assumes independent Gaussian calibration samples.

    rn_precision = (
        100.0 / np.sqrt(2.0 * (n_samples - 1))
    )

    # =====================================================
    # 3. RF-01 acceptance criteria
    # =====================================================

    median_min = 0.8
    median_max = 1.2
    p99_max = 3.0

    median_pass = (
        (median_chi >= median_min)
        & (median_chi <= median_max)
    )

    p99_pass = p99_chi <= p99_max

    rf01_pass = median_pass & p99_pass

    colors = [
        "tab:green" if passed else "tab:blue"
        for passed in rf01_pass
    ]

    # =====================================================
    # 4. Create figure
    # =====================================================

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
        constrained_layout=True,
    )

    # -----------------------------------------------------
    # Panel (a): Median reduced chi-square
    # -----------------------------------------------------

    ax = axes[0, 0]

    ax.axhspan(
        median_min,
        median_max,
        color="tab:green",
        alpha=0.12,
        label="Acceptance range",
    )

    ax.axhline(
        1.0,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label="Ideal value",
    )

    ax.axhline(
        median_max,
        color="red",
        linestyle="--",
        linewidth=1.2,
    )

    bars = ax.bar(
        x,
        median_chi,
        color=colors,
        alpha=0.85,
        width=0.6,
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.4f}" for v in median_chi],
        padding=4,
        fontsize=10,
    )

    ax.set_ylim(0, 1.55)

    ax.set_ylabel(
        r"Median reduced $\chi^2$"
    )

    ax.set_title(
        "(a) Median goodness of fit"
    )

    ax.legend(
        fontsize=9,
        loc="lower left",
    )

    # -----------------------------------------------------
    # Panel (b): P99 reduced chi-square
    # -----------------------------------------------------

    ax = axes[0, 1]

    bars = ax.bar(
        x,
        p99_chi,
        color=colors,
        alpha=0.85,
        width=0.6,
    )

    ax.axhline(
        p99_max,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="RF-01 requirement",
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.4f}" for v in p99_chi],
        padding=4,
        fontsize=10,
    )

    ax.set_ylim(
        0,
        1.2 * np.max(p99_chi),
    )

    ax.set_ylabel(
        r"P99 reduced $\chi^2$"
    )

    ax.set_title(
        "(b) Upper-tail goodness of fit"
    )

    ax.legend(fontsize=9)

    # -----------------------------------------------------
    # Panel (c): High chi-square population
    # -----------------------------------------------------

    ax = axes[0, 2]

    bars = ax.bar(
        x,
        above3,
        color=colors,
        alpha=0.85,
        width=0.6,
    )

    ax.set_yscale("log")

    ax.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="1% reference",
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.5f}%" for v in above3],
        padding=5,
        fontsize=9,
    )

    ax.set_ylim(1e-4, 50)

    ax.set_ylabel(
        r"Pixels with reduced $\chi^2 > 3$ (%)"
    )

    ax.set_title(
        "(c) High chi-square population"
    )

    ax.legend(fontsize=9)

    # -----------------------------------------------------
    # Panel (d): Excessive jump population
    # -----------------------------------------------------

    ax = axes[1, 0]

    bars = ax.bar(
        x,
        excessive_jumps,
        color=colors,
        alpha=0.85,
        width=0.6,
    )

    ax.set_yscale("log")

    ax.bar_label(
        bars,
        labels=[
            f"{v:,}" for v in excessive_jumps
        ],
        padding=5,
        fontsize=10,
    )

    ax.set_ylim(
        100,
        3 * np.max(excessive_jumps),
    )

    ax.set_ylabel("Number of pixels")

    ax.set_title(
        "(d) Pixels with >10 detected jumps"
    )

    # -----------------------------------------------------
    # Panel (e): Read-noise distribution
    # -----------------------------------------------------

    ax = axes[1, 1]

    # P1-P99 interval

    ax.errorbar(
        x,
        rn_p50,
        yerr=[
            rn_p50 - rn_p01,
            rn_p99 - rn_p50,
        ],
        fmt="none",
        ecolor="gray",
        elinewidth=1.5,
        capsize=5,
        label="P1–P99",
        zorder=1,
    )

    # P16-P84 interval

    ax.errorbar(
        x,
        rn_p50,
        yerr=[
            rn_p50 - rn_p16,
            rn_p84 - rn_p50,
        ],
        fmt="none",
        ecolor="tab:blue",
        elinewidth=7,
        alpha=0.45,
        capsize=0,
        label="P16–P84",
        zorder=2,
    )

    ax.scatter(
        x,
        rn_p50,
        c=colors,
        edgecolor="black",
        linewidth=0.6,
        s=65,
        label="Median",
        zorder=3,
    )

    for i, value in enumerate(rn_p50):

        ax.annotate(
            f"{value:.4f}",
            xy=(x[i], value),
            xytext=(9, 0),
            textcoords="offset points",
            fontsize=9,
            va="center",
        )

    ax.set_ylim(0, 1.15)
    ax.set_xlim(-0.5, 3.7)

    ax.set_ylabel("Read noise (DN)")

    ax.set_title(
        "(e) Read-noise calibration distribution"
    )

    ax.legend(
        fontsize=9,
        loc="upper right",
    )

    # -----------------------------------------------------
    # Panel (f): Statistical RN precision
    # -----------------------------------------------------

    ax = axes[1, 2]

    bars = ax.bar(
        x,
        rn_precision,
        color=colors,
        alpha=0.85,
        width=0.6,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.2f}%"
            for v in rn_precision
        ],
        padding=5,
        fontsize=10,
    )

    for i, n in enumerate(n_samples):

        ax.text(
            x[i],
            rn_precision[i] / 2,
            f"N={n}",
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            fontweight="bold",
        )

    ax.set_ylim(
        0,
        1.2 * np.max(rn_precision),
    )

    ax.set_ylabel(
        "Nominal RN uncertainty (%)"
    )

    ax.set_title(
        "(f) Read-noise statistical precision"
    )

    # =====================================================
    # 5. Common formatting
    # =====================================================

    for ax in axes.flat:

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)

        ax.grid(
            axis="y",
            alpha=0.25,
        )

        ax.set_axisbelow(True)

        ax.tick_params(
            axis="y",
            labelsize=10,
        )

    fig.suptitle(
        "RF-01: Impact of Read-noise Calibration "
        "on Ramp-fitting Performance\n"
        "115-read IFS dark ramp",
        fontsize=16,
        fontweight="bold",
    )

    # =====================================================
    # 6. Save figures
    # =====================================================

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_file = output_dir / f"{prefix}.png"

    fig.savefig(
        png_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    print(f"\nSaved figure: {png_file}")

    if save_pdf:

        pdf_file = output_dir / f"{prefix}.pdf"

        fig.savefig(
            pdf_file,
            bbox_inches="tight",
        )

        print(f"Saved figure: {pdf_file}")

    if show:
        plt.show()

    plt.close(fig)

    # =====================================================
    # 7. Print comparison table
    # =====================================================

    print("=" * 110)
    print("RF-01: READ-NOISE CALIBRATION COMPARISON")
    print("=" * 110)

    print(
        f"{'Method':<23}"
        f"{'Samples':>9}"
        f"{'RN (DN)':>11}"
        f"{'RN err%':>10}"
        f"{'Median':>11}"
        f"{'P99':>11}"
        f"{'Above3%':>13}"
        f"{'>10 jumps':>12}"
        f"{'Status':>10}"
    )

    print("-" * 110)

    for i, method in enumerate(methods):

        status = (
            "PASS" if rf01_pass[i] else "FAIL"
        )

        print(
            f"{method:<23}"
            f"{n_samples[i]:>9,d}"
            f"{rn_p50[i]:>11.6f}"
            f"{rn_precision[i]:>10.2f}"
            f"{median_chi[i]:>11.6f}"
            f"{p99_chi[i]:>11.6f}"
            f"{above3[i]:>13.6f}"
            f"{excessive_jumps[i]:>12,d}"
            f"{status:>10}"
        )

    print("=" * 110)

    # =====================================================
    # 8. Improvement relative to original calibration
    # =====================================================

    median_improvement = (
        100.0
        * (median_chi[0] - median_chi[-1])
        / median_chi[0]
    )

    p99_improvement = (
        100.0
        * (p99_chi[0] - p99_chi[-1])
        / p99_chi[0]
    )

    above3_improvement = (
        100.0
        * (above3[0] - above3[-1])
        / above3[0]
    )

    jump_improvement = (
        100.0
        * (
            excessive_jumps[0]
            - excessive_jumps[-1]
        )
        / excessive_jumps[0]
    )

    print("\nFULL-RAMP CDS IMPROVEMENT")
    print("-" * 60)

    print(
        f"Median chi-square reduction : "
        f"{median_improvement:.4f}%"
    )

    print(
        f"P99 chi-square reduction    : "
        f"{p99_improvement:.4f}%"
    )

    print(
        f"High chi-square reduction   : "
        f"{above3_improvement:.4f}%"
    )

    print(
        f"Excessive jump reduction    : "
        f"{jump_improvement:.4f}%"
    )

    print(
        f"Final RF-01 status          : "
        f"{'PASS' if rf01_pass[-1] else 'FAIL'}"
    )

    print("=" * 60)

    # =====================================================
    # 9. Return results
    # =====================================================

    results = {
        "methods": methods,
        "n_samples": n_samples,
        "median_chi": median_chi,
        "p99_chi": p99_chi,
        "above3": above3,
        "excessive_jumps": excessive_jumps,
        "rn_p01": rn_p01,
        "rn_p16": rn_p16,
        "rn_p50": rn_p50,
        "rn_p84": rn_p84,
        "rn_p99": rn_p99,
        "rn_precision": rn_precision,
        "median_pass": median_pass,
        "p99_pass": p99_pass,
        "rf01_pass": rf01_pass,
        "median_improvement": median_improvement,
        "p99_improvement": p99_improvement,
        "above3_improvement": above3_improvement,
        "jump_improvement": jump_improvement,
        "output_file": str(png_file),
    }

    return results

def plot_rf01_final_performance1(
    rf01,
    info,
    *,
    n_channels=4,
    border=4,
    median_min=0.8,
    median_max=1.2,
    p99_max=3.0,
    output_dir="RF01_verification",
    prefix="RF01_final_performance",
    dpi=300,
    save_pdf=True,
    show=False,
):
    """
    Generate a presentation-quality RF-01 verification figure.

    Panels
    ------
    (a) Reduced chi-square distribution.
    (b) Spatial distribution of reduced chi-square.
    (c) Amplifier-wise goodness of fit.
    (d) Goodness of fit versus detected jump count.

    Uses the final ramp-fitting results only.
    No comparison between read-noise calibration methods.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    from pathlib import Path

    # =====================================================
    # 1. Input arrays and assessment mask
    # =====================================================

    redchi = np.asarray(
        rf01["reduced_chisq"],
        dtype=float,
    )

    valid = np.asarray(
        rf01["valid_mask"],
        dtype=bool,
    ).copy()

    dof = np.asarray(info["dof"])

    jumps = np.asarray(info["jump_count"])

    if not (
        redchi.shape
        == valid.shape
        == dof.shape
        == jumps.shape
    ):
        raise ValueError(
            "RF-01 diagnostic arrays have different shapes."
        )

    valid &= (
        np.isfinite(redchi)
        & (redchi >= 0)
        & (dof > 0)
    )

    values = redchi[valid]

    if values.size == 0:
        raise ValueError(
            "No valid RF-01 pixels available."
        )

    ny, nx = redchi.shape

    n_valid = values.size

    median = np.median(values)

    mean = np.mean(values)

    p99 = np.percentile(values, 99)

    above3 = 100.0 * np.mean(
        values > p99_max
    )

    median_ok = (
        median_min <= median <= median_max
    )

    p99_ok = p99 <= p99_max

    status = (
        "PASS"
        if median_ok and p99_ok
        else "FAIL"
    )

    # =====================================================
    # 2. Figure configuration
    # =====================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        constrained_layout=True,
    )

    median_color = "tab:blue"
    p99_color = "tab:orange"

    # =====================================================
    # 3. Panel (a): Reduced chi-square distribution
    # =====================================================

    ax = axes[0, 0]

    xmax = max(3.5, 1.15 * p99)

    bins = np.linspace(
        0,
        xmax,
        180,
    )

    counts, edges = np.histogram(
        values,
        bins=bins,
    )

    # Normalize using the complete assessed population,
    # including pixels outside the displayed range.

    density = (
        counts
        / (n_valid * np.diff(edges))
    )

    ax.stairs(
        density,
        edges,
        color=median_color,
        linewidth=1.8,
        label="Measured",
    )

    # -----------------------------------------------------
    # Ideal chi-square mixture using measured DOF
    # -----------------------------------------------------

    xx = np.linspace(
        0.001,
        xmax,
        1000,
    )

    unique_dof, dof_counts = np.unique(
        dof[valid],
        return_counts=True,
    )

    theoretical_pdf = np.zeros_like(xx)

    for nu, count in zip(
        unique_dof,
        dof_counts,
    ):

        weight = count / n_valid

        theoretical_pdf += (
            weight
            * nu
            * chi2.pdf(nu * xx, df=nu)
        )

    ax.plot(
        xx,
        theoretical_pdf,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Ideal",
    )

    #ax.axvspan(
    #    median_min,
    #    median_max,
    #    color="tab:green",
    #    alpha=0.10,
    #    label="Median acceptance range",
    #)

    ax.axvline(
        median,
        color=median_color,
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median:.3f}",
    )

    ax.axvline(
        p99,
        color=p99_color,
        linestyle="--",
        linewidth=1.5,
        label=f"P99 = {p99:.3f}",
    )

    #ax.axvline(
    #    p99_max,
    #    color="red",
    #    linestyle=":",
    #    linewidth=1.5,
    #    label="P99 requirement",
    #)

    ax.set_xlim(0.4, 2.5)

    ax.set_xlabel(
        r"Reduced $\chi^2$"
    )

    ax.set_ylabel(
        "Probability density"
    )

    ax.set_title(
        "(a) Reduced chi-square distribution"
    )

    ax.legend(
        fontsize=8,
        loc="upper right",
    )

    # =====================================================
    # 4. Panel (b): Spatial distribution
    # =====================================================

    ax = axes[0, 1]

    spatial_map = np.where(
        valid,
        redchi,
        np.nan,
    )

    cmap = plt.get_cmap("viridis").copy()

    cmap.set_bad("lightgray")

    im = ax.imshow(
        spatial_map,
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=p99_max,
        interpolation="nearest",
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        extend="both",
    )

    cbar.set_label(
        r"Reduced $\chi^2$"
    )

    ax.set_xlabel(
        "Detector X (pixel)"
    )

    ax.set_ylabel(
        "Detector Y (pixel)"
    )

    ax.set_title(
        "(b) Spatial distribution"
    )

    # =====================================================
    # 5. Panel (c): Amplifier-wise performance
    # =====================================================

    ax = axes[1, 0]

    amp_edges = np.linspace(
        0,
        nx,
        n_channels + 1,
        dtype=int,
    )

    amp_results = []

    for amp in range(n_channels):

        x0 = amp_edges[amp]
        x1 = amp_edges[amp + 1]

        amp_valid = valid[:, x0:x1]

        amp_values = (
            redchi[:, x0:x1][amp_valid]
        )

        if amp_values.size == 0:

            amp_results.append([
                amp + 1,
                0,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ])

            continue

        p16, med, p84, amp_p99 = (
            np.percentile(
                amp_values,
                [16, 50, 84, 99],
            )
        )

        amp_results.append([
            amp + 1,
            amp_values.size,
            med,
            p16,
            p84,
            amp_p99,
        ])

    amp_results = np.asarray(
        amp_results,
        dtype=float,
    )

    amp_number = amp_results[:, 0]

    amp_median = amp_results[:, 2]
    amp_p16 = amp_results[:, 3]
    amp_p84 = amp_results[:, 4]
    amp_p99 = amp_results[:, 5]

    #ax.axhspan(
    #    median_min,
    #    median_max,
     #   color="tab:green",
     #   alpha=0.10,
    #)

    ax.axhline(
        1.0,
        color="black",
        linestyle=":",
        linewidth=1.2,
    )

    #ax.axhline(
    #    p99_max,
    #    color="red",
    #    linestyle="--",
    #    linewidth=1.3,
    #    label="P99 requirement",
    #)

    ax.errorbar(
        amp_number,
        amp_median,
        yerr=[
            amp_median - amp_p16,
            amp_p84 - amp_median,
        ],
        fmt="o",
        color=median_color,
        capsize=5,
        markersize=6,
        label="Median and P16–P84",
    )

    ax.scatter(
        amp_number,
        amp_p99,
        marker="s",
        color=p99_color,
        s=45,
        label="P99",
    )

    ax.set_xticks(
        np.arange(1, n_channels + 1)
    )

    ax.set_xlim(
        0.5,
        n_channels + 0.5,
    )

    ax.set_ylim(0.5,2.0)
    ax.set_xlabel("Amplifier")

    ax.set_ylabel(
        r"Reduced $\chi^2$"
    )

    ax.set_title(
        "(c) Amplifier dependence"
    )

    ax.legend(fontsize=9)

    # =====================================================
    # 6. Panel (d): Jump dependence
    # =====================================================

    ax = axes[1, 1]

    jump_bins = [
        ("0",   jumps == 0),
        ("1",   jumps == 1),
        ("2",   jumps == 2),
        ("3",   jumps == 3),
        ("4–5", (jumps >= 4) & (jumps <= 5)),
        ("6–10", (jumps >= 6) & (jumps <= 10)),
        (">10", jumps > 10),
    ]

    jump_labels = []
    jump_results = []

    for label, selection in jump_bins:

        jump_labels.append(label)

        selected = valid & selection

        jump_values = redchi[selected]

        if jump_values.size == 0:

            jump_results.append([
                0,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ])

            continue

        p16, med, p84, jump_p99 = (
            np.percentile(
                jump_values,
                [16, 50, 84, 99],
            )
        )

        jump_results.append([
            jump_values.size,
            med,
            p16,
            p84,
            jump_p99,
        ])

    jump_results = np.asarray(
        jump_results,
        dtype=float,
    )

    x = np.arange(len(jump_labels))

    jump_n = jump_results[:, 0]

    jump_median = jump_results[:, 1]
    jump_p16 = jump_results[:, 2]
    jump_p84 = jump_results[:, 3]
    jump_p99 = jump_results[:, 4]

    #ax.axhspan(
    #    median_min,
    #    median_max,
    #    color="tab:green",
    #    alpha=0.10,
    #)

    ax.axhline(
        1.0,
        color="black",
        linestyle=":",
        linewidth=1.2,
    )

    #ax.axhline(
    #    p99_max,
    #    color="red",
    ##    linestyle="--",
     #   linewidth=1.3,
     #   label="P99 requirement",
    #)

    ax.fill_between(
        x,
        jump_p16,
        jump_p84,
        color=median_color,
        alpha=0.15,
        label="P16–P84",
    )

    ax.plot(
        x,
        jump_median,
        "o-",
        color=median_color,
        linewidth=1.8,
        label="Median",
    )

    ax.plot(
        x,
        jump_p99,
        "s--",
        color=p99_color,
        linewidth=1.5,
        label="P99",
    )

    ax.set_xticks(x)

    # Include population fractions below each jump bin.

    tick_labels = [
        f"{label}\n({100*n/n_valid:.3f}%)"
        for label, n in zip(
            jump_labels,
            jump_n,
        )
    ]

    ax.set_xticklabels(
        tick_labels,
        fontsize=9,
    )

    ax.set_xlabel(
        "Detected jumps (pixel population)"
    )

    ax.set_ylabel(
        r"Reduced $\chi^2$"
    )

    ax.set_title(
        "(d) Jump dependence"
    )

    ax.set_ylim(
        0.5,
        max(
            3.5,
            1.1 * np.nanmax(jump_p99),
            1.1 * np.nanmax(jump_p84),
        ),
    )

    ax.legend(fontsize=10)

    # =====================================================
    # 7. Common formatting
    # =====================================================

    for ax in [
        axes[0, 0],
        axes[1, 0],
        axes[1, 1],
    ]:

        ax.grid(
            alpha=0.20,
            linestyle="-",
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "RF-01: Ramp-fitting goodness of fit\n"
        f"N = {n_valid:,} | "
        f"Median = {median:.3f} | "
        f"P99 = {p99:.3f} | "
        f"{status}",
        fontsize=15,
        fontweight="bold",
    )

    # =====================================================
    # 8. Save figures
    # =====================================================

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_file = (
        output_dir / f"{prefix}.png"
    )

    fig.savefig(
        png_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    print(f"Saved: {png_file}")

    if save_pdf:

        pdf_file = (
            output_dir / f"{prefix}.pdf"
        )

        fig.savefig(
            pdf_file,
            bbox_inches="tight",
        )

        print(f"Saved: {pdf_file}")

    if show:
        plt.show()

    plt.close(fig)

    # =====================================================
    # 9. Return verification statistics
    # =====================================================

    results = {
        "status": status,
        "n_valid": n_valid,
        "median": median,
        "mean": mean,
        "p99": p99,
        "above3_percent": above3,
        "median_ok": median_ok,
        "p99_ok": p99_ok,
        "amplifier_results": amp_results,
        "jump_labels": jump_labels,
        "jump_results": jump_results,
        "output_file": str(png_file),
    }

    return results

def analyze_rf01_high_jump_pixels(
    info,
    input_read,
    slope,
    readnoise,
    *,
    rf01=None,
    group_dq=None,
    master_bpm=None,
    min_jumps=6,
    n_channels=4,
    border=4,
    n_plot=20,
    output_dir="RF01_verification/high_jumps",
    show=False,
):
    """
    Investigate pixels with unusually high jump counts.

    No ramp fitting, interpolation or modification of
    detector data is performed.

    Parameters
    ----------
    info : dict
        RAMP_FIT_LAST_INFO from the same ramp fit.
    input_read : ndarray
        Input ramp used for fitting, shape (N, H, W), DN.
    slope : ndarray
        Ramp-fitted slope image, DN/s.
    readnoise : ndarray
        Per-read read-noise map, DN.
    rf01 : dict, optional
        Original RF-01 verification results.
    group_dq : ndarray, optional
        Boolean good-read mask. True means usable.
    master_bpm : ndarray, optional
        Nonzero indicates a bad pixel.
    min_jumps : int
        Minimum jump count for investigation.

    Returns
    -------
    dict
        Selected pixel mask, statistics and coordinates.
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cube = np.asarray(input_read)
    slope = np.asarray(slope)
    rn = np.asarray(readnoise)

    if cube.ndim != 3:
        raise ValueError("Expected a 3D ramp cube.")

    n_reads, ny, nx = cube.shape
    shape = (ny, nx)

    if "jump_count" not in info:
        raise KeyError(
            "jump_count is missing from RAMP_FIT_LAST_INFO. "
            f"Available keys: {list(info.keys())}"
        )

    jumps = np.asarray(info["jump_count"])

    for arr in (slope, rn, jumps):
        if arr.shape != shape:
            raise ValueError("Detector array shape mismatch.")

    if group_dq is not None:
        group_dq = np.asarray(group_dq, dtype=bool)

        if group_dq.shape != cube.shape:
            raise ValueError("Good-read mask shape mismatch.")

    # =====================================================
    # 1. Define the assessment population
    # =====================================================

    if rf01 is not None:

        valid = np.asarray(
            rf01["valid_mask"], dtype=bool
        ).copy()

        redchi = np.asarray(
            rf01["reduced_chisq"], dtype=float
        )

        if valid.shape != shape or redchi.shape != shape:
            raise ValueError("RF-01 shape mismatch.")

        valid &= np.isfinite(redchi)
        valid &= redchi >= 0

        population = "Original RF-01 assessment"

    else:

        valid = np.zeros(shape, dtype=bool)

        valid[
            border:ny-border,
            border:nx-border
        ] = True

        if master_bpm is not None:
            valid &= np.asarray(master_bpm) == 0

        for key in (
            "failed_mask",
            "ols_mask",
            "invalid_gain_mask",
            "invalid_noise_mask",
        ):

            if key in info:
                valid &= ~np.asarray(
                    info[key], dtype=bool
                )

        if "chi_valid" in info:
            valid &= np.asarray(
                info["chi_valid"], dtype=bool
            )

        if "dof" in info:
            valid &= np.asarray(info["dof"]) >= 1

        valid &= np.isfinite(slope)

        redchi = np.full(shape, np.nan)

        population = "Approximate RF-01 population"

    valid &= np.isfinite(jumps)
    valid &= jumps >= 0

    n_valid = int(valid.sum())

    if n_valid == 0:
        raise RuntimeError("No valid assessment pixels.")

    # =====================================================
    # 2. Select high-jump pixels
    # =====================================================

    selected = valid & (jumps >= min_jumps)

    mask_6_10 = valid & (jumps >= 6) & (jumps <= 10)
    mask_gt10 = valid & (jumps > 10)

    yy, xx = np.where(selected)

    n_selected = len(xx)

    fraction = 100.0 * n_selected / n_valid

    print("\n" + "=" * 65)
    print("RF-01: HIGH-JUMP PIXEL INVESTIGATION")
    print("=" * 65)

    print(f"Population       : {population}")
    print(f"Assessed pixels  : {n_valid:,}")
    print(f"Selected pixels  : {n_selected:,}")
    print(f"Minimum jumps    : {min_jumps}")
    print(f"Selected fraction: {fraction:.6f}%")

    print(
        f"6-10 jumps       : {mask_6_10.sum():,} "
        f"({100 * mask_6_10.sum()/n_valid:.6f}%)"
    )

    print(
        f">10 jumps        : {mask_gt10.sum():,} "
        f"({100 * mask_gt10.sum()/n_valid:.6f}%)"
    )

    if n_selected == 0:
        return {
            "selected_mask": selected,
            "n_selected": 0,
            "fraction_percent": 0.0,
        }

    # =====================================================
    # 3. Amplifier-wise distribution
    # =====================================================

    amp_edges = np.linspace(
        0, nx, n_channels + 1, dtype=int
    )

    amp_results = []

    print("\nAmplifier-wise distribution")
    print("-" * 65)

    for amp in range(n_channels):

        x0 = amp_edges[amp]
        x1 = amp_edges[amp + 1]

        n_amp_valid = int(
            valid[:, x0:x1].sum()
        )

        n_amp_selected = int(
            selected[:, x0:x1].sum()
        )

        amp_fraction = (
            100 * n_amp_selected / n_amp_valid
            if n_amp_valid > 0 else np.nan
        )

        amp_results.append({
            "amplifier": amp + 1,
            "n_valid": n_amp_valid,
            "n_selected": n_amp_selected,
            "fraction_percent": amp_fraction,
        })

        print(
            f"Amplifier {amp+1}: "
            f"{n_amp_selected:5d} pixels "
            f"({amp_fraction:.6f}%)"
        )

    # =====================================================
    # 4. Individual pixel statistics
    # =====================================================

    records = []

    for y, x in zip(yy, xx):

        ramp = np.asarray(
            cube[:, y, x], dtype=float
        )

        good = np.isfinite(ramp)

        if group_dq is not None:
            good &= group_dq[:, y, x]

        diff = np.diff(ramp)

        good_pair = (
            good[1:]
            & good[:-1]
            & np.isfinite(diff)
        )

        valid_diff = diff[good_pair]

        if valid_diff.size > 0:

            med_diff = np.median(valid_diff)

            diff_mad = 1.4826 * np.median(
                np.abs(valid_diff - med_diff)
            )

            diff_std = np.std(valid_diff)

            max_dev = np.max(
                np.abs(valid_diff - med_diff)
            )

        else:

            med_diff = np.nan
            diff_mad = np.nan
            diff_std = np.nan
            max_dev = np.nan

        # Expected difference noise for independent
        # consecutive reads in the read-noise limit.

        expected_diff_noise = (
            np.sqrt(2.0) * rn[y, x]
        )

        noise_ratio = (
            diff_std / expected_diff_noise
            if expected_diff_noise > 0
            else np.nan
        )

        amp = np.searchsorted(
            amp_edges[1:], x, side="right"
        ) + 1

        records.append({
            "x": int(x),
            "y": int(y),
            "amplifier": int(amp),
            "jump_count": int(jumps[y, x]),
            "slope_DN_s": float(slope[y, x]),
            "readnoise_DN": float(rn[y, x]),
            "reduced_chisq": float(redchi[y, x]),
            "n_good_reads": int(good.sum()),
            "n_good_pairs": int(good_pair.sum()),
            "median_difference_DN": med_diff,
            "difference_std_DN": diff_std,
            "difference_MAD_DN": diff_mad,
            "max_difference_deviation_DN": max_dev,
            "expected_difference_noise_DN":
                expected_diff_noise,
            "noise_ratio": noise_ratio,
        })

    df = pd.DataFrame(records)

    df = df.sort_values(
        ["jump_count", "noise_ratio"],
        ascending=False
    ).reset_index(drop=True)

    df.to_csv(
        output_dir / "high_jump_pixels.csv",
        index=False
    )

    pd.DataFrame(amp_results).to_csv(
        output_dir / "amplifier_statistics.csv",
        index=False
    )

    # =====================================================
    # 5. Spatial distribution
    # =====================================================

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.set_facecolor("black")

    sc = ax.scatter(
        xx,
        yy,
        c=jumps[selected],
        s=8,
        cmap="plasma"
    )

    for edge in amp_edges[1:-1]:
        ax.axvline(
            edge - 0.5,
            color="white",
            linestyle="--",
            alpha=0.5
        )

    fig.colorbar(
        sc, ax=ax,
        label="Jump count"
    )

    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_aspect("equal")

    ax.set_xlabel("Detector X (pixel)")
    ax.set_ylabel("Detector Y (pixel)")

    ax.set_title(
        f"High-jump pixels: N={n_selected:,} "
        f"({fraction:.5f}%)"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "high_jump_spatial_map.png",
        dpi=250
    )

    if show:
        plt.show()

    plt.close(fig)

    # =====================================================
    # 6. Plot representative individual ramps
    # =====================================================

    # Include both the 6-10 and >10 jump populations.

    groups = [
        df[
            (df["jump_count"] >= 6)
            & (df["jump_count"] <= 10)
        ],
        df[df["jump_count"] > 10],
    ]

    chosen = pd.concat([
        g.head(max(1, n_plot // 2))
        for g in groups
    ])

    chosen = chosen.head(n_plot)

    read_index = np.arange(n_reads)

    for _, row in chosen.iterrows():

        x = int(row["x"])
        y = int(row["y"])

        ramp = np.asarray(
            cube[:, y, x], dtype=float
        )

        good = np.isfinite(ramp)

        if group_dq is not None:
            good &= group_dq[:, y, x]

        diff = np.diff(ramp)

        good_pair = (
            good[1:]
            & good[:-1]
            & np.isfinite(diff)
        )

        center = (
            np.median(diff[good_pair])
            if good_pair.any() else np.nan
        )

        sigma = np.sqrt(2) * rn[y, x]

        fig, axes = plt.subplots(
            2, 1,
            figsize=(11, 7),
            sharex=True
        )

        # Panel 1: ramp response

        axes[0].plot(
            read_index,
            ramp,
            color="gray",
            alpha=0.7
        )

        axes[0].scatter(
            read_index[good],
            ramp[good],
            s=12,
            label="Input-valid reads"
        )

        axes[0].scatter(
            read_index[~good],
            ramp[~good],
            color="red",
            marker="x",
            label="Input-masked reads"
        )

        axes[0].set_ylabel("Signal (DN)")
        axes[0].legend()

        axes[0].set_title(
            f"Pixel ({x}, {y}) | "
            f"Jumps={int(row['jump_count'])} | "
            f"RN={rn[y,x]:.2f} DN | "
            f"Slope={slope[y,x]:.4f} DN/s"
        )

        # Panel 2: consecutive-read differences

        diff_index = read_index[1:]

        axes[1].plot(
            diff_index,
            diff,
            color="gray",
            alpha=0.6
        )

        axes[1].scatter(
            diff_index[good_pair],
            diff[good_pair],
            s=15,
            label="Input-valid differences"
        )

        axes[1].scatter(
            diff_index[~good_pair],
            diff[~good_pair],
            marker="x",
            color="red",
            label="Input-masked differences"
        )

        if np.isfinite(center):

            axes[1].axhline(
                center,
                color="black",
                linestyle="--",
                label="Median difference"
            )

            if np.isfinite(sigma) and sigma > 0:

                axes[1].axhspan(
                    center - 3*sigma,
                    center + 3*sigma,
                    alpha=0.15,
                    color="green",
                    label="Expected ±3σ read noise"
                )

        axes[1].set_ylabel("Read difference (DN)")
        axes[1].set_xlabel("Read index")
        axes[1].legend()

        for ax in axes:
            ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            output_dir /
            f"pixel_x{x}_y{y}_jumps"
            f"{int(row['jump_count'])}.png",
            dpi=200
        )

        if show:
            plt.show()

        plt.close(fig)

    print("\nHighest jump-count pixels:")
    print(df.head(20).to_string(index=False))

    print(f"\nResults saved to: {output_dir}")

    return {
        "population": population,
        "selected_mask": selected,
        "mask_6_10": mask_6_10,
        "mask_gt10": mask_gt10,
        "n_valid": n_valid,
        "n_selected": n_selected,
        "fraction_percent": fraction,
        "pixel_statistics": df,
        "amplifier_statistics": amp_results,
    }
def investigate_high_jump_ramps(
    input_read,
    slope,
    readnoise,
    info,
    total_exptime,
    gain,
    *,
    group_dq=None,
    pixels=None,
    output_dir="RF01_verification/selected_ramps",
    show=True,
):
    """
    Investigate individual high-jump detector pixels.

    Parameters
    ----------
    input_read : ndarray
        Input ramp used for ramp fitting (N, H, W), DN.
    slope : ndarray
        Ramp-fitted slope image, DN/s.
    readnoise : ndarray
        Per-read read noise, DN.
    info : dict
        RAMP_FIT_LAST_INFO from the same ramp fit.
    total_exptime : float
        Time between first and last reads, seconds.
    gain : float or ndarray
        Detector gain, electrons/DN.
    group_dq : ndarray, optional
        Input good-read mask. True means valid.
    pixels : list of tuples
        Detector coordinates in (x, y) order.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if pixels is None:
        pixels = [
            (2034, 1980),
            (1887, 28),
            (2020, 2009),
            (945, 1156),
        ]

    cube = np.asarray(input_read)
    slope = np.asarray(slope)
    rn = np.asarray(readnoise)
    gain = np.asarray(gain)

    jumps = np.asarray(info["jump_count"])
    initial = np.asarray(info["n_valid_pairs"])
    final = np.asarray(info["n_final_pairs"])
    dof = np.asarray(info["dof"])

    n_reads, ny, nx = cube.shape

    if n_reads < 2:
        raise ValueError("At least two reads are required.")

    dt = total_exptime / (n_reads - 1)

    time = np.arange(n_reads) * dt

    results = {}

    for x, y in pixels:

        if not (0 <= x < nx and 0 <= y < ny):
            raise ValueError(f"Invalid pixel ({x}, {y})")

        ramp = np.asarray(cube[:, y, x], dtype=float)

        s = float(slope[y, x])
        noise = float(rn[y, x])

        g = (
            float(gain)
            if gain.ndim == 0
            else float(gain[y, x])
        )

        if not np.isfinite(g) or g <= 0:
            raise ValueError(f"Invalid gain at ({x}, {y})")

        good = np.isfinite(ramp)

        if group_dq is not None:
            good &= np.asarray(
                group_dq[:, y, x], dtype=bool
            )

        if good.sum() < 2:
            print(f"Insufficient valid reads: ({x}, {y})")
            continue

        # -------------------------------------------------
        # 1. Reconstruct the ramp using the fitted slope.
        # Estimate an intercept for visualization only.
        # -------------------------------------------------

        intercept = np.median(
            ramp[good] - s * time[good]
        )

        model = intercept + s * time

        residual = ramp - model

        # -------------------------------------------------
        # 2. Consecutive-read differences
        # -------------------------------------------------

        diff = np.diff(ramp)

        good_pair = (
            good[1:]
            & good[:-1]
            & np.isfinite(diff)
        )

        expected_diff = s * dt

        diff_residual = diff - expected_diff

        # -------------------------------------------------
        # 3. Expected noise in DN
        # -------------------------------------------------

        read_variance = 2.0 * noise**2

        photon_variance = max(s, 0.0) * dt / g

        expected_sigma = np.sqrt(
            read_variance + photon_variance
        )

        if not np.isfinite(expected_sigma) or expected_sigma <= 0:
            print(f"Invalid noise estimate: ({x}, {y})")
            continue

        normalized_diff = diff_residual / expected_sigma

        valid_z = normalized_diff[good_pair]

        outlier_3sigma = (
            good_pair
            & (np.abs(normalized_diff) > 3)
        )

        outlier_5sigma = (
            good_pair
            & (np.abs(normalized_diff) > 5)
        )

        # -------------------------------------------------
        # 4. Print diagnostics
        # -------------------------------------------------

        print("\n" + "=" * 65)
        print(f"PIXEL ({x}, {y})")
        print("=" * 65)

        print(f"Slope (DN/s)        : {s:.6f}")
        print(f"Read noise (DN)     : {noise:.6f}")
        print(f"Gain (e-/DN)        : {g:.6f}")
        print(f"Read interval (s)   : {dt:.6f}")

        print(f"Initial pairs       : {initial[y, x]}")
        print(f"Final pairs         : {final[y, x]}")
        print(f"Brandt jump count   : {jumps[y, x]}")
        print(f"DOF                 : {dof[y, x]}")

        print(
            f"Expected difference : "
            f"{expected_diff:.6f} DN"
        )

        print(
            f"Read-noise sigma    : "
            f"{np.sqrt(read_variance):.6f} DN"
        )

        print(
            f"Photon-noise sigma  : "
            f"{np.sqrt(photon_variance):.6f} DN"
        )

        print(
            f"Combined sigma      : "
            f"{expected_sigma:.6f} DN"
        )

        print(
            f"Measured diff std   : "
            f"{np.std(diff[good_pair]):.6f} DN"
        )

        print(
            f"Normalized diff std : "
            f"{np.std(valid_z):.6f}"
        )

        print(f"Differences > 3σ    : {outlier_3sigma.sum()}")
        print(f"Differences > 5σ    : {outlier_5sigma.sum()}")

        print(
            "3σ outlier read indices:",
            np.flatnonzero(outlier_3sigma) + 1
        )

        # -------------------------------------------------
        # 5. Diagnostic plots
        # -------------------------------------------------

        fig, axes = plt.subplots(
            4, 1,
            figsize=(13, 12),
            sharex=True
        )

        # Panel A: Ramp and fitted slope

        axes[0].plot(
            time, ramp,
            color="gray",
            alpha=0.7
        )

        axes[0].scatter(
            time[good],
            ramp[good],
            s=14,
            color="royalblue",
            label="Input-valid reads"
        )

        axes[0].scatter(
            time[~good],
            ramp[~good],
            marker="x",
            color="red",
            label="Input-masked reads"
        )

        axes[0].plot(
            time, model,
            color="black",
            linestyle="--",
            label="Reconstructed fitted slope"
        )

        axes[0].set_ylabel("Signal (DN)")
        axes[0].legend()

        # Panel B: Detrended ramp

        axes[1].plot(
            time, residual,
            color="royalblue",
            marker=".",
            linewidth=0.8
        )

        axes[1].axhline(
            0, color="black", linestyle="--"
        )

        axes[1].set_ylabel("Ramp residual (DN)")

        # Panel C: Consecutive-read differences

        axes[2].plot(
            time[1:], diff,
            color="gray",
            linewidth=0.8
        )

        axes[2].scatter(
            time[1:][good_pair],
            diff[good_pair],
            s=15,
            color="royalblue"
        )

        axes[2].axhline(
            expected_diff,
            color="black",
            linestyle="--",
            label="Expected difference"
        )

        axes[2].axhspan(
            expected_diff - 3 * expected_sigma,
            expected_diff + 3 * expected_sigma,
            color="green",
            alpha=0.15,
            label="Expected ±3σ"
        )

        axes[2].scatter(
            time[1:][outlier_3sigma],
            diff[outlier_3sigma],
            color="red",
            marker="x",
            s=45,
            label="Independent 3σ outliers"
        )

        axes[2].set_ylabel("Read difference (DN)")
        axes[2].legend()

        # Panel D: Normalized differences

        axes[3].plot(
            time[1:][good_pair],
            normalized_diff[good_pair],
            color="royalblue",
            marker=".",
            linewidth=0.8
        )

        axes[3].axhline(
            0, color="black", linestyle="--"
        )

        for threshold in (-3, 3):
            axes[3].axhline(
                threshold,
                color="red",
                linestyle="--"
            )

        for threshold in (-5, 5):
            axes[3].axhline(
                threshold,
                color="orange",
                linestyle=":"
            )

        axes[3].set_ylabel("Normalized residual")
        axes[3].set_xlabel("Time (s)")

        for ax in axes:
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"Pixel ({x}, {y}) | "
            f"Brandt jumps = {jumps[y, x]} | "
            f"Slope = {s:.3f} DN/s",
            fontsize=14
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"pixel_x{x}_y{y}.png",
            dpi=250,
            bbox_inches="tight"
        )

        if show:
            plt.show()

        plt.close(fig)

        results[(x, y)] = {
            "ramp": ramp,
            "time": time,
            "model": model,
            "residual": residual,
            "differences": diff,
            "normalized_differences": normalized_diff,
            "expected_sigma": expected_sigma,
            "jump_count": int(jumps[y, x]),
            "n_outliers_3sigma": int(outlier_3sigma.sum()),
            "n_outliers_5sigma": int(outlier_5sigma.sum()),
        }

    return results

def investigate_amplifier_transient(
    input_read,
    info,
    valid_mask,
    *,
    n_channels=4,
    n_sample=5000,
    min_jumps=6,
    output_dir="RF01_verification",
    show=True,
):
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cube = np.asarray(input_read)
    jumps = np.asarray(info["jump_count"])
    valid = np.asarray(valid_mask, dtype=bool)

    n_reads, ny, nx = cube.shape

    edges = np.linspace(
        0, nx, n_channels + 1, dtype=int
    )

    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(
        n_channels, 2,
        figsize=(15, 3.5 * n_channels),
        sharex=True,
        squeeze=False
    )

    results = {}

    for amp in range(n_channels):

        x0, x1 = edges[amp:amp+2]

        amp_mask = np.zeros((ny, nx), dtype=bool)
        amp_mask[:, x0:x1] = True

        groups = {
            "Normal pixels": (
                valid & amp_mask & (jumps == 0)
            ),
            "High-jump pixels": (
                valid & amp_mask & (jumps >= min_jumps)
            ),
        }

        for col, (label, mask) in enumerate(groups.items()):

            yy, xx = np.where(mask)

            if len(xx) == 0:
                continue

            if len(xx) > n_sample:

                idx = rng.choice(
                    len(xx),
                    size=n_sample,
                    replace=False
                )

                yy = yy[idx]
                xx = xx[idx]

            # Shape: (n_reads, n_selected_pixels)
            ramps = np.asarray(
                cube[:, yy, xx],
                dtype=float
            )

            diffs = np.diff(ramps, axis=0)

            # Use the later part of the ramp as baseline.
            start = min(20, diffs.shape[0] // 2)

            baseline = np.nanmedian(
                diffs[start:],
                axis=0
            )

            residuals = diffs - baseline[None, :]

            median = np.nanmedian(
                residuals, axis=1
            )

            p16, p84 = np.nanpercentile(
                residuals,
                [16, 84],
                axis=1
            )

            read_index = np.arange(1, n_reads)

            ax = axes[amp, col]

            ax.fill_between(
                read_index,
                p16,
                p84,
                alpha=0.2,
                label="16–84 percentile"
            )

            ax.plot(
                read_index,
                median,
                linewidth=1.5,
                label="Median response"
            )

            ax.axhline(
                0, color="black", linestyle="--"
            )

            ax.axvspan(
                1, 15,
                color="orange",
                alpha=0.1
            )

            ax.set_title(
                f"Amplifier {amp+1}: {label} "
                f"(N={len(xx)})"
            )

            ax.set_ylabel("Difference residual (DN)")
            ax.grid(alpha=0.2)
            ax.legend()

            results[(amp+1, label)] = {
                "median": median,
                "p16": p16,
                "p84": p84,
                "n_pixels": len(xx),
            }

    for ax in axes[-1]:
        ax.set_xlabel("Read-difference index")

    fig.suptitle(
        "RF-01: Amplifier-dependent initial ramp transient",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "RF01_amplifier_transient.png",
        dpi=250,
        bbox_inches="tight"
    )

    if show:
        plt.show()

    plt.close(fig)

    return results


def plot_rf01_final_performance(
    rf01,
    info,
    *,
    n_channels=4,
    master_bpm=None,
    border=4,
    median_min=0.8,
    median_max=1.2,
    p99_max=3.0,
    output_dir="RF01_verification",
    prefix="RF01_final_performance",
    dpi=300,
    save_pdf=True,
    show=False,
):
    """
    Generate a presentation-quality RF-01 verification figure.

    Panels
    ------
    (a) Reduced chi-square distribution.
    (b) Spatial distribution of reduced chi-square.
    (c) Amplifier-wise goodness of fit.
    (d) Goodness of fit versus detected jump count.

    master_bpm : ndarray or None
        Nonzero pixels are excluded from all panels.
        Existing RF-01 exclusions are preserved.

    Uses the final ramp-fitting results only.
    No comparison between read-noise calibration methods.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    from pathlib import Path

    # =====================================================
    # 1. Input arrays and assessment mask
    # =====================================================

    redchi = np.asarray(
        rf01["reduced_chisq"],
        dtype=float,
    )

    valid = np.asarray(
        rf01["valid_mask"],
        dtype=bool,
    ).copy()

    dof = np.asarray(info["dof"])

    jumps = np.asarray(info["jump_count"])

    if not (
        redchi.shape
        == valid.shape
        == dof.shape
        == jumps.shape
    ):
        raise ValueError(
            "RF-01 diagnostic arrays have different shapes."
        )

    valid &= (
        np.isfinite(redchi)
        & (redchi >= 0)
        & (dof > 0)
        & np.isfinite(jumps)
        & (jumps >= 0)
        & (jumps == np.floor(jumps))
    )

    n_original = int(np.count_nonzero(valid))
    n_bpm_excluded = 0
    n_bpm_jump = 0
    n_bpm_high_jump = 0

    if master_bpm is not None:

        bpm = np.asarray(master_bpm)

        if bpm.shape != redchi.shape:
            raise ValueError(
                "Master BPM and reduced chi-square "
                "map have different shapes.")

        # Nonzero BPM values indicate bad pixels.
        bad = (bpm != 0)

        # Identify overlap between BPM and detected jumps.
        bpm_jump_overlap = valid & bad & (jumps > 0)

        bpm_high_jump_overlap = valid & bad & (jumps > 5)

        n_bpm_jump = int(
            np.count_nonzero(bpm_jump_overlap))

        n_bpm_high_jump = int(
            np.count_nonzero(bpm_high_jump_overlap))

        n_bpm_excluded = int(
            np.count_nonzero(valid & bad))

        # Exclude bad pixels from all RF-01 panels.
        valid &= ~bad

    n_remaining = int(np.count_nonzero(valid))

    print("\n" + "=" * 60)
    print("RF-01 MASTER BPM EXCLUSION")
    print("=" * 60)

    print(f"Original assessed pixels : {n_original:,}")
    print(f"BPM pixels excluded      : {n_bpm_excluded:,}")
    print(f"BPM with detected jumps  : {n_bpm_jump:,}")
    print(f"BPM with >5 jumps        : {n_bpm_high_jump:,}")
    print(f"Remaining assessed pixels: {n_remaining:,}")

    if n_original > 0:
        print(
            f"Excluded fraction        : "
            f"{100 * n_bpm_excluded / n_original:.6f}%")
    excluded_fraction = n_bpm_excluded / n_original if n_original else 0.0

    values = redchi[valid]

    if values.size == 0:
        raise ValueError(
            "No valid RF-01 pixels available."
        )

    ny, nx = redchi.shape

    n_valid = values.size

    median = np.median(values)

    mean = np.mean(values)

    p99 = np.percentile(values, 99)

    above3 = 100.0 * np.mean(
        values > p99_max
    )

    median_ok = (
        median_min <= median <= median_max
    )

    p99_ok = p99 <= p99_max

    status = (
        "PASS"
        if median_ok and p99_ok
        else "FAIL"
    )

    # =====================================================
    # 2. Figure configuration
    # =====================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        constrained_layout=True,
    )

    median_color = "tab:blue"
    p99_color = "tab:orange"

    # =====================================================
    # 3. Panel (a): Reduced chi-square distribution
    # =====================================================

    ax = axes[0, 0]

    xmax = max(3.5, 1.15 * p99)

    bins = np.linspace(
        0,
        xmax,
        180,
    )

    counts, edges = np.histogram(
        values,
        bins=bins,
    )

    # Normalize using the complete assessed population,
    # including pixels outside the displayed range.

    density = (
        counts
        / (n_valid * np.diff(edges))
    )

    ax.stairs(
        density,
        edges,
        color=median_color,
        linewidth=1.8,
        label="Measured",
    )

    # -----------------------------------------------------
    # Ideal chi-square mixture using measured DOF
    # -----------------------------------------------------

    xx = np.linspace(
        0.001,
        xmax,
        1000,
    )

    unique_dof, dof_counts = np.unique(
        dof[valid],
        return_counts=True,
    )

    theoretical_pdf = np.zeros_like(xx)

    for nu, count in zip(
        unique_dof,
        dof_counts,
    ):

        weight = count / n_valid

        theoretical_pdf += (
            weight
            * nu
            * chi2.pdf(nu * xx, df=nu)
        )

    ax.plot(
        xx,
        theoretical_pdf,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Ideal",
    )

    #ax.axvspan(
    #    median_min,
    #    median_max,
    #    color="tab:green",
    #    alpha=0.10,
    #    label="Median acceptance range",
    #)

    ax.axvline(
        median,
        color=median_color,
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median:.3f}",
    )

    ax.axvline(
        p99,
        color=p99_color,
        linestyle="--",
        linewidth=1.5,
        label=f"P99 = {p99:.3f}",
    )

    #ax.axvline(
    #    p99_max,
    #    color="red",
    #    linestyle=":",
    #    linewidth=1.5,
    #    label="P99 requirement",
    #)

    ax.set_xlim(0.4, 2.5)

    ax.set_xlabel(
        r"Reduced $\chi^2$"
    )

    ax.set_ylabel(
        "Probability density"
    )

    ax.set_title(
        "(a) Reduced chi-square distribution"
    )

    ax.legend(
        fontsize=8,
        loc="upper right",
    )

    # =====================================================
    # 4. Panel (b): Spatial distribution
    # =====================================================

    ax = axes[0, 1]

    spatial_map = np.where(
        valid,
        redchi,
        np.nan,
    )

    cmap = plt.get_cmap("viridis").copy()

    cmap.set_bad("lightgray")

    im = ax.imshow(
        spatial_map,
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=p99_max,
        interpolation="nearest",
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        extend="both",
    )

    cbar.set_label(
        r"Reduced $\chi^2$"
    )

    ax.set_xlabel(
        "Detector X (pixel)"
    )

    ax.set_ylabel(
        "Detector Y (pixel)"
    )

    ax.set_title(
        "(b) Spatial distribution"
    )

    # =====================================================
    # 5. Panel (c): Amplifier-wise performance
    # =====================================================

    ax = axes[1, 0]

    amp_edges = np.linspace(
        0,
        nx,
        n_channels + 1,
        dtype=int,
    )

    amp_results = []

    for amp in range(n_channels):

        x0 = amp_edges[amp]
        x1 = amp_edges[amp + 1]

        amp_valid = valid[:, x0:x1]

        amp_values = (
            redchi[:, x0:x1][amp_valid]
        )

        if amp_values.size == 0:

            amp_results.append([
                amp + 1,
                0,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ])

            continue

        p16, med, p84, amp_p99 = (
            np.percentile(
                amp_values,
                [16, 50, 84, 99],
            )
        )

        amp_results.append([
            amp + 1,
            amp_values.size,
            med,
            p16,
            p84,
            amp_p99,
        ])

    amp_results = np.asarray(
        amp_results,
        dtype=float,
    )

    amp_number = amp_results[:, 0]

    amp_median = amp_results[:, 2]
    amp_p16 = amp_results[:, 3]
    amp_p84 = amp_results[:, 4]
    amp_p99 = amp_results[:, 5]

    #ax.axhspan(
    #    median_min,
    #    median_max,
    #    color="tab:green",
    #    alpha=0.10,
    #)

    ax.axhline(
        1.0,
        color="black",
        linestyle=":",
        linewidth=1.2,
    )

    #ax.axhline(
    #    p99_max,
    #    color="red",
    #    linestyle="--",
    #    linewidth=1.3,
    #    label="P99 requirement",
    #)

    ax.errorbar(
        amp_number,
        amp_median,
        yerr=[
            amp_median - amp_p16,
            amp_p84 - amp_median,
        ],
        fmt="o",
        color=median_color,
        capsize=5,
        markersize=6,
        label="Median and P16–P84",
    )

    ax.scatter(
        amp_number,
        amp_p99,
        marker="s",
        color=p99_color,
        s=45,
        label="P99",
    )

    ax.set_xticks(
        np.arange(1, n_channels + 1)
    )

    ax.set_xlim(
        0.5,
        n_channels + 0.5,
    )

    ax.set_ylim(0,2.5)
    ax.set_xlabel("Amplifier")

    ax.set_ylabel(
        r"Reduced $\chi^2$"
    )

    ax.set_title(
        "(c) Amplifier dependence"
    )

    ax.legend(fontsize=9)

    # =====================================================
    # 6. Panel (d): Jump dependence
    # =====================================================

    ax = axes[1, 1]

    jump_bins = [
        ("0",   jumps == 0),
        ("1",   jumps == 1),
        ("2",   jumps == 2),
        ("3",   jumps == 3),
        ("4–5", (jumps >= 4) & (jumps <= 5)),
        ("6–10", (jumps >= 6) & (jumps <= 10)),
        (">10", jumps > 10),
    ]

    jump_labels = []
    jump_results = []

    for label, selection in jump_bins:

        jump_labels.append(label)

        selected = valid & selection

        jump_values = redchi[selected]

        if jump_values.size == 0:

            jump_results.append([
                0,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ])

            continue

        p16, med, p84, jump_p99 = (
            np.percentile(
                jump_values,
                [16, 50, 84, 99],
            )
        )

        jump_results.append([
            jump_values.size,
            med,
            p16,
            p84,
            jump_p99,
        ])

    jump_results = np.asarray(
        jump_results,
        dtype=float,
    )

    x = np.arange(len(jump_labels))

    jump_n = jump_results[:, 0]

    jump_median = jump_results[:, 1]
    jump_p16 = jump_results[:, 2]
    jump_p84 = jump_results[:, 3]
    jump_p99 = jump_results[:, 4]

    #ax.axhspan(
    #    median_min,
    #    median_max,
    #    color="tab:green",
    #    alpha=0.10,
    #)

    ax.axhline(
        1.0,
        color="black",
        linestyle=":",
        linewidth=1.2,
    )

    #ax.axhline(
    #    p99_max,
    #    color="red",
    ##    linestyle="--",
     #   linewidth=1.3,
     #   label="P99 requirement",
    #)

    ax.fill_between(
        x,
        jump_p16,
        jump_p84,
        color=median_color,
        alpha=0.15,
        label="P16–P84",
    )

    ax.plot(
        x,
        jump_median,
        "o-",
        color=median_color,
        linewidth=1.8,
        label="Median",
    )

    ax.plot(
        x,
        jump_p99,
        "s--",
        color=p99_color,
        linewidth=1.5,
        label="P99",
    )

    ax.set_xticks(x)

    # Include population fractions below each jump bin.

    tick_labels = [
        f"{label}\n({100*n/n_valid:.3f}%)"
        for label, n in zip(
            jump_labels,
            jump_n,
        )
    ]

    ax.set_xticklabels(
        tick_labels,
        fontsize=9,
    )

    ax.set_xlabel(
        "Detected jumps (pixel population)"
    )

    ax.set_ylabel(
        r"Reduced $\chi^2$"
    )

    ax.set_title(
        "(d) Jump dependence"
    )

    ax.set_ylim(
        0,
        max(
            3.5,
            1.1 * np.nanmax(jump_p99),
            1.1 * np.nanmax(jump_p84),
        ),
    )

    ax.legend(fontsize=8)

    # =====================================================
    # 7. Common formatting
    # =====================================================

    for ax in [
        axes[0, 0],
        axes[1, 0],
        axes[1, 1],
    ]:

        ax.grid(
            alpha=0.20,
            linestyle="-",
        )

        ax.set_axisbelow(True)

    # =====================================================
    # 8. Save figures
    # =====================================================

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_file = (
        output_dir / f"{prefix}.png"
    )

    fig.savefig(
        png_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    print(f"Saved: {png_file}")

    if save_pdf:

        pdf_file = (
            output_dir / f"{prefix}.pdf"
        )

        fig.savefig(
            pdf_file,
            bbox_inches="tight",
        )

        print(f"Saved: {pdf_file}")

    if show:
        plt.show()

    plt.close(fig)

    # =====================================================
    # 9. Return verification statistics
    # =====================================================

    results = {
        "status": status,
        "n_original": n_original,
        "n_bpm_excluded": n_bpm_excluded,
        "n_bpm_jump": n_bpm_jump,
        "n_bpm_high_jump": n_bpm_high_jump,
        "valid_mask": valid,
        "excluded_fraction": excluded_fraction,
        "n_valid": n_valid,
        "median": median,
        "mean": mean,
        "p99": p99,
        "above3_percent": above3,
        "median_ok": median_ok,
        "p99_ok": p99_ok,
        "amplifier_results": amp_results,
        "jump_labels": jump_labels,
        "jump_results": jump_results,
        "output_file": str(png_file),
    }

    return results

def plot_ramp_chisq_performance(
    rf01,
    info,
    *,
    master_bpm=None,
    output_dir="RF01_verification",
    prefix="RF01_chisq_performance",
    xlim=(0.4, 3.0),
    vmax=3.0,
    dpi=300,
    save_pdf=False,
    show=False,
):
    """
    Plot ramp-fitting goodness of fit using existing
    ramp-fitting results.

    Panels
    ------
    (a) Measured and theoretical reduced chi-square
        distributions.
    (b) Spatial distribution of reduced chi-square.

    No ramp fitting is repeated.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    from pathlib import Path

    # ==================================================
    # 1. Input arrays and valid pixel selection
    # ==================================================

    redchi = np.asarray(
        rf01["reduced_chisq"], dtype=float
    )

    valid = np.asarray(
        rf01["valid_mask"], dtype=bool
    ).copy()

    dof = np.asarray(info["dof"])

    if not (redchi.shape == valid.shape == dof.shape):
        raise ValueError("Diagnostic array shape mismatch.")

    valid &= (
        np.isfinite(redchi)
        & (redchi >= 0)
        & np.isfinite(dof)
        & (dof > 0)
    )

    if master_bpm is not None:

        bpm = np.asarray(master_bpm)

        if bpm.shape != redchi.shape:
            raise ValueError("Master BPM shape mismatch.")

        valid &= bpm == 0

    values = redchi[valid]

    if values.size == 0:
        raise ValueError("No valid ramp-fitting pixels.")

    # ==================================================
    # 2. Statistics
    # ==================================================

    n_valid = values.size

    median = np.median(values)
    mean = np.mean(values)

    p16, p84, p99 = np.percentile(
        values, [16, 84, 99]
    )

    fraction_above3 = np.mean(values > 3.0)

    # ==================================================
    # 3. Figure configuration
    # ==================================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.8),
        constrained_layout=True
    )

    # ==================================================
    # 4. Panel (a): Reduced chi-square distribution
    # ==================================================

    ax = axes[0]

    xmax = max(3.5, xlim[1], 1.15 * p99)

    bins = np.linspace(0, xmax, 180)

    counts, edges = np.histogram(
        values, bins=bins
    )

    # Normalize using the complete assessed population.
    density = counts / (
        n_valid * np.diff(edges)
    )

    ax.stairs(
        density,
        edges,
        color="tab:blue",
        linewidth=2.0,
        label="Measured"
    )

    # --------------------------------------------------
    # Theoretical reduced chi-square distribution
    # using the actual degrees of freedom
    # --------------------------------------------------

    xx = np.linspace(0.001, xmax, 1500)

    unique_dof, dof_counts = np.unique(
        dof[valid],
        return_counts=True
    )

    theoretical_pdf = np.zeros_like(xx)

    for nu, count in zip(unique_dof, dof_counts):

        weight = count / n_valid

        theoretical_pdf += (
            weight
            * nu
            * chi2.pdf(nu * xx, df=nu)
        )

    ax.plot(
        xx,
        theoretical_pdf,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label="Ideal"
    )

    ax.axvline(
        median,
        color="tab:blue",
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median:.3f}"
    )

    ax.axvline(
        p99,
        color="tab:orange",
        linestyle="--",
        linewidth=1.5,
        label=f"P99 = {p99:.3f}"
    )

    ax.set_xlim(*xlim)

    ax.set_xlabel(
        r"Reduced $\chi^2$", fontsize=13
    )

    ax.set_ylabel(
        "Probability density", fontsize=13
    )

    ax.set_title(
        r"(a) Reduced $\chi^2$ distribution",
        fontsize=14
    )

    ax.legend(
        fontsize=10,
        loc="upper right",
        frameon=False
    )

    ax.grid(alpha=0.2)

    # ==================================================
    # 5. Panel (b): Spatial distribution
    # ==================================================

    ax = axes[1]

    spatial_map = np.where(
        valid, redchi, np.nan
    )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    im = ax.imshow(
        spatial_map,
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        interpolation="nearest"
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        extend="max"
    )

    cbar.set_label(
        r"Reduced $\chi^2$", fontsize=13
    )

    ax.set_xlabel(
        "Detector X (pixel)", fontsize=13
    )

    ax.set_ylabel(
        "Detector Y (pixel)", fontsize=13
    )

    ax.set_title(
        r"(b) Spatial distribution of $\chi^2_\nu$",
        fontsize=14
    )

    for ax in axes:

        ax.tick_params(
            direction="in",
            which="both",
            labelsize=11,
            top=True,
            right=True
        )

    # ==================================================
    # 6. Save figure
    # ==================================================

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{prefix}.png"

    fig.savefig(
        png_path,
        dpi=dpi,
        bbox_inches="tight"
    )

    if save_pdf:

        fig.savefig(
            output_dir / f"{prefix}.pdf",
            bbox_inches="tight"
        )

    if show:
        plt.show()
    else:
        plt.close(fig)

    # ==================================================
    # 7. Print summary
    # ==================================================

    print("\n===== RAMP-FITTING CHI-SQUARE =====")

    print(f"Assessed pixels : {n_valid:,}")
    print(f"Median reduced chi2 : {median:.4f}")
    print(f"Mean reduced chi2   : {mean:.4f}")
    print(f"P16                 : {p16:.4f}")
    print(f"P84                 : {p84:.4f}")
    print(f"P99                 : {p99:.4f}")

    print(
        f"Pixels with chi2 > 3 : "
        f"{100 * fraction_above3:.4f}%"
    )

    print(f"Figure saved: {png_path}")

    return {
        "valid_mask": valid,
        "reduced_chisq": spatial_map,
        "n_valid": n_valid,
        "median": median,
        "mean": mean,
        "p16": p16,
        "p84": p84,
        "p99": p99,
        "fraction_above3": fraction_above3,
        "figure_path": str(png_path)
    }

def plot_extraction_chisq_performance(
    lsq_diag,
    flux_shape_3d,
    *,
    lenslet_mask=None,
    output_dir="EXT_verification",
    prefix="EXT_chisq_performance",
    xlim=None,
    vmax=None,
    dpi=300,
    save_pdf=False,
    show=False,
):
    """
    Assess chi-square spectral extraction performance
    using existing per-lenslet least-squares diagnostics.

    Parameters
    ----------
    lsq_diag : dict
        Diagnostics returned by
        solve_weighted_lsq_per_lenslet().

    flux_shape_3d : tuple
        Extracted cube shape (n_wave, ny, nx).

    lenslet_mask : ndarray, optional
        Boolean mask of valid lenslets.
        True indicates a lenslet to include.

    Returns
    -------
    dict
        Reduced chi-square map, valid mask,
        measured and theoretical statistics.

    Notes
    -----
    No spectral extraction is repeated.
    No uncertainty rescaling is performed.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    from scipy.optimize import brentq
    from pathlib import Path

    # ==================================================
    # 1. Read existing extraction diagnostics
    # ==================================================

    n_wave, ny, nx = flux_shape_3d

    redchi = np.asarray(
        lsq_diag["chi2_per_dof"], dtype=float
    ).reshape(ny, nx)

    dof = np.asarray(
        lsq_diag["n_dof"], dtype=float
    ).reshape(ny, nx)

    failed = np.asarray(
        lsq_diag["failed"], dtype=bool
    ).reshape(ny, nx)

    # ==================================================
    # 2. Select valid lenslets
    # ==================================================

    valid = (
        ~failed
        & np.isfinite(redchi)
        & (redchi >= 0)
        & np.isfinite(dof)
        & (dof > 0)
    )

    # Exclude unsuccessful LSMR termination codes
    if "istop" in lsq_diag:

        istop = np.asarray(
            lsq_diag["istop"]
        ).reshape(ny, nx)

        valid &= np.isin(
            istop, [0, 1, 2, 4, 5]
        )

    if lenslet_mask is not None:

        lenslet_mask = np.asarray(
            lenslet_mask, dtype=bool
        )

        if lenslet_mask.shape != (ny, nx):
            raise ValueError(
                "Invalid lenslet mask shape."
            )

        valid &= lenslet_mask

    values = redchi[valid]

    if values.size == 0:
        raise ValueError(
            "No valid lenslets for chi-square assessment."
        )

    n_valid = values.size

    # ==================================================
    # 3. Measured statistics
    # ==================================================

    median = np.median(values)
    mean = np.mean(values)

    p16, p84, p99 = np.percentile(
        values, [16, 84, 99]
    )

    # ==================================================
    # 4. Theoretical DOF-dependent distribution
    # ==================================================

    unique_dof, counts = np.unique(
        dof[valid],
        return_counts=True
    )

    weights = counts / counts.sum()

    def theoretical_cdf(x):

        return np.sum(
            weights
            * chi2.cdf(unique_dof * x, df=unique_dof)
        )

    def theoretical_quantile(q):

        upper = 10.0

        while theoretical_cdf(upper) < q:
            upper *= 2

        return brentq(
            lambda x: theoretical_cdf(x) - q,
            0.0,
            upper
        )

    ideal_median = theoretical_quantile(0.50)
    ideal_p16 = theoretical_quantile(0.16)
    ideal_p84 = theoretical_quantile(0.84)
    ideal_p99 = theoretical_quantile(0.99)

    median_ratio = median / ideal_median
    p99_ratio = p99 / ideal_p99

    # Equivalent residual noise scale discrepancy
    noise_scale_ratio = np.sqrt(median_ratio)

    # ==================================================
    # 5. Automatic plotting limits
    # ==================================================

    if xlim is None:

        xlim = (
            0,
            max(2.0, 1.15 * p99, 1.15 * ideal_p99)
        )

    if vmax is None:
        vmax = max(2.0, p99)

    xmax = max(
        xlim[1],
        1.15 * p99,
        1.15 * ideal_p99
    )

    xx = np.linspace(0.0001, xmax, 5000)

    theoretical_pdf = np.zeros_like(xx)

    for nu, weight in zip(unique_dof, weights):

        theoretical_pdf += (
            weight
            * nu
            * chi2.pdf(nu * xx, df=nu)
        )

    # ==================================================
    # 6. Create figure
    # ==================================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.8),
        constrained_layout=True
    )

    # --------------------------------------------------
    # Panel (a): Reduced chi-square distribution
    # --------------------------------------------------

    ax = axes[0]

    n_bins = int(
        np.clip(np.sqrt(n_valid), 15, 150)
    )

    bins = np.linspace(0, xmax, n_bins + 1)

    hist, edges = np.histogram(
        values, bins=bins
    )

    density = hist / (
        n_valid * np.diff(edges)
    )

    ax.stairs(
        density,
        edges,
        color="tab:blue",
        linewidth=2,
        label="Measured"
    )

    ax.plot(
        xx,
        theoretical_pdf,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label="Ideal"
    )

    ax.axvline(
        median,
        color="tab:blue",
        linestyle="--",
        label=f"Median = {median:.3f}"
    )

    ax.axvline(
        ideal_median,
        color="black",
        linestyle=":",
        label=f"Ideal median = {ideal_median:.3f}"
    )

    ax.axvline(
        p99,
        color="tab:orange",
        linestyle="--",
        label=f"P99 = {p99:.3f}"
    )

    ax.set_xlim(*xlim)

    ax.set_xlabel(
        r"Reduced $\chi^2$", fontsize=13
    )

    ax.set_ylabel(
        "Probability density", fontsize=13
    )

    ax.set_title(
        r"(a) Reduced $\chi^2$ distribution",
        fontsize=14
    )

    ax.legend(
        frameon=False,
        fontsize=10
    )

    ax.grid(alpha=0.2)

    # --------------------------------------------------
    # Panel (b): Spatial lenslet distribution
    # --------------------------------------------------

    ax = axes[1]

    spatial_map = np.where(
        valid, redchi, np.nan
    )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    im = ax.imshow(
        spatial_map,
        origin="lower",
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=vmax
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        extend="max"
    )

    cbar.set_label(
        r"Reduced $\chi^2$", fontsize=13
    )

    ax.set_xlabel("Lenslet X", fontsize=13)
    ax.set_ylabel("Lenslet Y", fontsize=13)

    ax.set_title(
        r"(b) Spatial distribution of $\chi^2_\nu$",
        fontsize=14
    )

    for ax in axes:

        ax.tick_params(
            direction="in",
            which="both",
            top=True,
            right=True,
            labelsize=11
        )

    # ==================================================
    # 7. Save figure
    # ==================================================

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    png_path = output_dir / f"{prefix}.png"

    fig.savefig(
        png_path,
        dpi=dpi,
        bbox_inches="tight"
    )

    if save_pdf:

        fig.savefig(
            output_dir / f"{prefix}.pdf",
            bbox_inches="tight"
        )

    if show:
        plt.show()
    else:
        plt.close(fig)

    # ==================================================
    # 8. Print verification statistics
    # ==================================================

    print("\n" + "=" * 65)
    print("CHI-SQUARE SPECTRAL EXTRACTION VERIFICATION")
    print("=" * 65)

    print(f"Cube shape          : {flux_shape_3d}")
    print(f"Total lenslets      : {ny * nx:,}")
    print(f"Assessed lenslets   : {n_valid:,}")
    print(f"Excluded lenslets   : {ny * nx - n_valid:,}")

    print(f"\nMinimum DOF         : {dof[valid].min():.0f}")
    print(f"Median DOF          : {np.median(dof[valid]):.1f}")
    print(f"Maximum DOF         : {dof[valid].max():.0f}")

    print(f"\n{'Statistic':<20}{'Measured':>12}{'Ideal':>12}")
    print("-" * 44)

    print(f"{'Mean':<20}{mean:12.4f}{1.0:12.4f}")
    print(f"{'Median':<20}{median:12.4f}{ideal_median:12.4f}")
    print(f"{'P16':<20}{p16:12.4f}{ideal_p16:12.4f}")
    print(f"{'P84':<20}{p84:12.4f}{ideal_p84:12.4f}")
    print(f"{'P99':<20}{p99:12.4f}{ideal_p99:12.4f}")

    print(f"\nMedian / ideal      : {median_ratio:.4f}")
    print(f"P99 / ideal         : {p99_ratio:.4f}")
    print(f"Residual noise scale: {noise_scale_ratio:.4f}")

    print(f"\nFigure saved: {png_path}")

    return {
        "valid_mask": valid,
        "reduced_chisq": spatial_map,
        "dof": dof,
        "n_valid": n_valid,
        "mean": mean,
        "median": median,
        "p16": p16,
        "p84": p84,
        "p99": p99,
        "ideal_median": ideal_median,
        "ideal_p16": ideal_p16,
        "ideal_p84": ideal_p84,
        "ideal_p99": ideal_p99,
        "median_ratio": median_ratio,
        "p99_ratio": p99_ratio,
        "noise_scale_ratio": noise_scale_ratio,
        "figure_path": str(png_path)
    }

def investigate_lenslet_chisq(
    R_matrix,
    data_vector,
    variance_vector,
    flux_cube,
    lsq_diag,
    cov_result=None,
    bad_pixel_mask=None,
    output_file="lenslet_chisq_comparison.png",
    show=False
):
    """
    Compare independent per-lenslet residuals with
    residuals from the complete detector reconstruction.

    No spectral extraction is repeated.
    No uncertainty rescaling is performed.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    flux_cube = np.asarray(flux_cube, dtype=float)

    nlam, ny, nx = flux_cube.shape

    data = np.asarray(
        data_vector, dtype=float
    ).ravel()

    variance = np.asarray(
        variance_vector, dtype=float
    ).ravel()

    R = R_matrix.tocsc()

    if R.shape != (data.size, flux_cube.size):
        raise ValueError("Response matrix shape mismatch.")

    if variance.size != data.size:
        raise ValueError("Variance vector size mismatch.")

    good = (
        np.isfinite(data)
        & np.isfinite(variance)
        & (variance > 0)
    )

    if bad_pixel_mask is not None:
        good &= ~np.asarray(
            bad_pixel_mask, dtype=bool
        ).ravel()

    # ==================================================
    # 1. Existing independent lenslet chi-square
    # ==================================================

    local_chi = np.asarray(
        lsq_diag["chi2_per_dof"], dtype=float
    ).reshape(ny, nx)

    dof_map = np.asarray(
        lsq_diag["n_dof"]
    ).reshape(ny, nx)

    valid = (
        ~np.asarray(lsq_diag["failed"], dtype=bool)
        & np.isfinite(local_chi)
        & (local_chi >= 0)
        & (dof_map > 0)
    )

    if "istop" in lsq_diag:
        valid &= np.isin(
            lsq_diag["istop"], [0, 1, 2, 4, 5]
        )

    # Exclude rank-deficient lenslets
    if cov_result is not None:

        valid &= ~cov_result["failed"]
        valid &= cov_result["rank"] == nlam

    # ==================================================
    # 2. Complete detector reconstruction
    # ==================================================

    if not np.all(np.isfinite(flux_cube)):
        raise ValueError("Nonfinite extracted flux.")

    full_model = np.asarray(
        R @ flux_cube.ravel()
    ).ravel()

    full_residual = data - full_model

    full_chi = np.full((ny, nx), np.nan)

    overlap_fraction = np.full((ny, nx), np.nan)

    neighbor_rms = np.full((ny, nx), np.nan)

    lam_offsets = np.arange(nlam) * nx * ny

    # ==================================================
    # 3. Compare residuals within each lenslet footprint
    # ==================================================

    for yy in range(ny):
        for xx in range(nx):

            if not valid[yy, xx]:
                continue

            cols = xx + yy * nx + lam_offsets

            R_cut = R[:, cols]

            rows = np.unique(R_cut.indices)
            rows = rows[good[rows]]

            if rows.size == 0:
                continue

            if not np.all(np.isfinite(full_model[rows])):
                continue

            dof = dof_map[yy, xx]

            # Contribution from current lenslet
            local_model = np.asarray(
                R_cut.tocsr()[rows]
                @ flux_cube[:, yy, xx]
            ).ravel()

            # Contribution from all other lenslets
            neighbor_model = (
                full_model[rows] - local_model
            )

            # Full-model residual statistic
            full_chi[yy, xx] = np.sum(
                full_residual[rows]**2
                / variance[rows]
            ) / dof

            # Neighbor contribution relative to
            # detector uncertainty
            neighbor_rms[yy, xx] = np.sqrt(
                np.mean(
                    neighbor_model**2
                    / variance[rows]
                )
            )

            # Relative modeled neighbor contribution
            denominator = np.sum(
                np.abs(full_model[rows])
            )

            if denominator > 0:

                overlap_fraction[yy, xx] = (
                    np.sum(np.abs(neighbor_model))
                    / denominator
                )

    valid &= np.isfinite(full_chi)

    if not np.any(valid):
        raise ValueError("No valid lenslets.")

    local_chi = np.where(valid, local_chi, np.nan)
    full_chi = np.where(valid, full_chi, np.nan)

    # ==================================================
    # 4. Statistics
    # ==================================================

    local_median = np.nanmedian(local_chi)
    full_median = np.nanmedian(full_chi)

    improvement = np.full((ny, nx), np.nan)

    positive = valid & (local_chi > 0)

    improvement[positive] = (
        100 * (
            1 - full_chi[positive]
            / local_chi[positive]
        )
    )

    print("\n===== LENSLET CHI-SQUARE INVESTIGATION =====")

    print(f"Assessed lenslets: {valid.sum():,}")

    print(
        f"Local-model median chi2/DOF: "
        f"{local_median:.4f}"
    )

    print(
        f"Full-model median residual statistic: "
        f"{full_median:.4f}"
    )

    print(
        f"Local-model P99: "
        f"{np.nanpercentile(local_chi, 99):.4f}"
    )

    print(
        f"Full-model P99: "
        f"{np.nanpercentile(full_chi, 99):.4f}"
    )

    print(
        f"Median residual reduction: "
        f"{np.nanmedian(improvement):.2f}%"
    )

    print(
        f"Median neighbor contribution / sigma: "
        f"{np.nanmedian(neighbor_rms[valid]):.4f}"
    )

    print(
        f"Median relative neighbor contribution: "
        f"{100*np.nanmedian(overlap_fraction[valid]):.2f}%"
    )

    # ==================================================
    # 5. Diagnostic plots
    # ==================================================

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 9),
        constrained_layout=True
    )

    vmax = np.nanpercentile(
        np.concatenate([
            local_chi[valid],
            full_chi[valid]
        ]),
        99
    )

    panels = [
        (
            local_chi,
            "(a) Independent lenslet model",
            r"$\chi^2_\nu$",
            "viridis", 0, vmax
        ),
        (
            full_chi,
            "(b) Complete detector model",
            r"Residual statistic",
            "viridis", 0, vmax
        ),
        (
            improvement,
            "(c) Residual reduction",
            "Reduction (%)",
            "RdBu", -100, 100
        ),
        (
            neighbor_rms,
            "(d) Neighbor contribution",
            r"RMS neighbor signal / $\sigma$",
            "magma", 0,
            max(1, np.nanpercentile(
                neighbor_rms[valid], 99
            ))
        )
    ]

    for ax, panel in zip(axes.ravel(), panels):

        image, title, label, cmap, lo, hi = panel

        im = ax.imshow(
            image,
            origin="lower",
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            interpolation="nearest"
        )

        ax.set_title(title)
        ax.set_xlabel("Lenslet X")
        ax.set_ylabel("Lenslet Y")

        fig.colorbar(
            im, ax=ax,
            label=label
        )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "local_chi": local_chi,
        "full_chi": full_chi,
        "valid_mask": valid,
        "neighbor_rms": neighbor_rms,
        "overlap_fraction": overlap_fraction,
        "improvement": improvement,
        "local_median": local_median,
        "full_median": full_median
    }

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
