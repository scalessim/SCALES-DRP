"""Read-noise calibration from pre-corrected dark CDS images or ramp cubes.
No FITS products are written by this module.
"""
from pathlib import Path
import warnings
import numpy as np
from astropy.io import fits
from scipy.ndimage import distance_transform_edt
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt

def robust_sigma_mad(x, axis=0):
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)

import numpy as np
import warnings

def investigate_readnoise_structure(
    rn_map,
    n_channels=4,
    ref_width=4,
    output_file="readnoise_structure.png",
):
    """
    Investigate amplifier, column, row and odd/even
    variations in the measured read-noise map.

    Input read-noise map must be in DN.
    """

    rn = np.asarray(rn_map, dtype=np.float64).copy()

    if rn.ndim != 2:
        raise ValueError("Expected a 2D read-noise map.")

    ny, nx = rn.shape

    if n_channels < 1 or nx % n_channels:
        raise ValueError("Invalid number of channels.")

    if ref_width < 0 or 2 * ref_width >= min(ny, nx):
        raise ValueError("Invalid reference pixel width.")

    rn[~np.isfinite(rn) | (rn <= 0)] = np.nan

    if ref_width > 0:
        rn[:ref_width, :] = np.nan
        rn[-ref_width:, :] = np.nan
        rn[:, :ref_width] = np.nan
        rn[:, -ref_width:] = np.nan

    channel_width = nx // n_channels

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10),
        constrained_layout=True,
    )

    colors = plt.cm.tab10(
        np.arange(n_channels) % 10
    )

    print("\n" + "=" * 75)
    print("READ-NOISE STRUCTURE DIAGNOSTICS")
    print("=" * 75)

    for ch in range(n_channels):

        start = ch * channel_width
        end = (ch + 1) * channel_width

        channel = rn[:, start:end]

        x = np.arange(start, end)

        # Detector column parity
        even = channel[:, x % 2 == 0]
        odd = channel[:, x % 2 == 1]

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore", RuntimeWarning
            )

            median_rn = np.nanmedian(channel)

            even_rn = np.nanmedian(even)
            odd_rn = np.nanmedian(odd)

            col_profile = np.nanmedian(
                channel, axis=0
            )

            row_profile = np.nanmedian(
                channel, axis=1
            )

        parity_difference = (
            100.0 * (even_rn - odd_rn) / median_rn
        )

        print(f"\nChannel {ch + 1}")
        print(f"Columns       : {start}–{end - 1}")
        print(f"Median RN     : {median_rn:.6f} DN")
        print(f"Even-column RN: {even_rn:.6f} DN")
        print(f"Odd-column RN : {odd_rn:.6f} DN")
        print(f"Even-odd diff : {parity_difference:.4f}%")

        # (a) Column profile
        axes[0, 0].plot(
            x,
            col_profile,
            color=colors[ch],
            label=f"CH {ch + 1}",
        )

        # (b) Row profile
        axes[0, 1].plot(
            np.arange(ny),
            row_profile,
            color=colors[ch],
            label=f"CH {ch + 1}",
        )

        # (c) Read-noise distribution
        values = channel[np.isfinite(channel)]

        if values.size:

            axes[1, 0].hist(
                values,
                bins=150,
                range=(0, 2 * np.nanmedian(rn)),
                density=True,
                histtype="step",
                color=colors[ch],
                lw=1.5,
                label=f"CH {ch + 1}",
            )

        # (d) Odd/even read noise
        axes[1, 1].bar(
            ch + 1 - 0.18,
            even_rn,
            width=0.36,
            color="tab:blue",
            label="Even" if ch == 0 else None,
        )

        axes[1, 1].bar(
            ch + 1 + 0.18,
            odd_rn,
            width=0.36,
            color="tab:orange",
            label="Odd" if ch == 0 else None,
        )

    axes[0, 0].set_title("(a) Column-wise median RN")
    axes[0, 0].set_xlabel("Detector column")
    axes[0, 0].set_ylabel("Read noise (DN)")

    axes[0, 1].set_title("(b) Row-wise median RN")
    axes[0, 1].set_xlabel("Detector row")
    axes[0, 1].set_ylabel("Read noise (DN)")

    axes[1, 0].set_title("(c) Channel-wise RN distribution")
    axes[1, 0].set_xlabel("Read noise (DN)")
    axes[1, 0].set_ylabel("Probability density")

    axes[1, 1].set_title("(d) Odd/even column RN")
    axes[1, 1].set_xlabel("Amplifier channel")
    axes[1, 1].set_ylabel("Median read noise (DN)")
    axes[1, 1].set_xticks(
        np.arange(1, n_channels + 1)
    )

    for ax in axes.ravel():
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)

    for ch in range(1, n_channels):

        axes[0, 0].axvline(
            ch * channel_width,
            color="gray",
            ls="--",
            alpha=0.5,
        )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    return fig, axes

def subtract_common_offsets(
    image,
    n_channels=4,
    subtract_global=False,
    subtract_amp=False,
    subtract_row=False,
    ref_width=4,
    active_only=True,
    subtract_col=False,
    subtract_channel_row=False,
):
    """
    Remove residual common offsets from a 2D detector image.

    Corrections are applied sequentially:

        1. Global median subtraction
        2. Amplifier-wise median subtraction
        3. Full-detector row median subtraction
        4. Channel-wise row median subtraction
        5. Column-wise median subtraction

    Parameters
    ----------
    image : ndarray
        Input 2D detector image.

    n_channels : int
        Number of detector amplifier channels.

    subtract_global : bool
        Subtract the global detector median.

    subtract_amp : bool
        Subtract the median independently within
        each amplifier.

    subtract_row : bool
        Subtract one median per full detector row.

    ref_width : int
        Width of the detector reference pixel border.

    active_only : bool
        Exclude reference pixels from offset estimation.

    subtract_col : bool
        Subtract one median per detector column.

    subtract_channel_row : bool
        Subtract the row median independently within
        each amplifier channel.

    Returns
    -------
    img : ndarray
        Offset-corrected detector image.

    Notes
    -----
    The input image is not modified.

    Reference pixels can be excluded from offset
    estimation, but the estimated corrections are
    applied to the corresponding full detector region.

    All calculations remain in the input image units.
    """

    img = np.asarray(
        image,
        dtype=np.float64,
    ).copy()

    if img.ndim != 2:
        raise ValueError("Expected a 2D detector image.")

    ny, nx = img.shape

    if n_channels < 1 or nx % n_channels != 0:
        raise ValueError(
            "Detector width must be divisible by n_channels."
        )

    if ref_width < 0 or 2 * ref_width >= min(ny, nx):
        raise ValueError("Invalid reference pixel width.")

    channel_width = nx // n_channels

    # --------------------------------------------------------
    # Valid pixels for offset estimation
    # --------------------------------------------------------
    valid = np.isfinite(img)

    if active_only and ref_width > 0:

        valid[:ref_width, :] = False
        valid[-ref_width:, :] = False

        valid[:, :ref_width] = False
        valid[:, -ref_width:] = False

    # --------------------------------------------------------
    # Helper: masked median
    # --------------------------------------------------------
    def masked_median(data, mask, axis=None):

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                category=RuntimeWarning,
            )

            offset = np.nanmedian(
                np.where(mask, data, np.nan),
                axis=axis,
            )

        # No correction where no valid samples exist.
        return np.where(
            np.isfinite(offset),
            offset,
            0.0,
        )

    # --------------------------------------------------------
    # 1. Global offset correction
    # --------------------------------------------------------
    if subtract_global:

        global_offset = masked_median(
            img,
            valid,
        )

        img -= global_offset

    # --------------------------------------------------------
    # 2. Amplifier-wise offset correction
    # --------------------------------------------------------
    if subtract_amp:

        for ch in range(n_channels):

            sl = slice(
                ch * channel_width,
                (ch + 1) * channel_width,
            )

            amp_offset = masked_median(
                img[:, sl],
                valid[:, sl],
            )

            img[:, sl] -= amp_offset

    # --------------------------------------------------------
    # 3. Full-detector row correction
    # --------------------------------------------------------
    if subtract_row:

        row_offset = masked_median(
            img,
            valid,
            axis=1,
        )

        img -= row_offset[:, None]

    # --------------------------------------------------------
    # 4. Channel-wise row correction
    # --------------------------------------------------------
    if subtract_channel_row:

        for ch in range(n_channels):

            sl = slice(
                ch * channel_width,
                (ch + 1) * channel_width,
            )

            channel_data = img[:, sl]
            channel_valid = valid[:, sl]

            channel_row_offset = masked_median(
                channel_data,
                channel_valid,
                axis=1,
            )

            img[:, sl] -= channel_row_offset[:, None]

    # --------------------------------------------------------
    # 5. Column-wise offset correction
    # --------------------------------------------------------
    if subtract_col:

        col_offset = masked_median(
            img,
            valid,
            axis=0,
        )

        img -= col_offset[None, :]

    return img

def subtract_common_offsetsss(
    image,
    n_channels=4,
    subtract_global=False,
    subtract_amp=False,
    subtract_row=False,
    ref_width=4,
    active_only=True,
    subtract_col=False,
):
    """
    Remove residual common offsets from a 2D detector image.

    Corrections are applied sequentially:
        1. Global median
        2. Amplifier-wise median
        3. Row-wise median
        4. Column-wise median

    Reference pixels are excluded from offset estimation
    when active_only=True.

    The input image is not modified.
    """

    img = np.asarray(image, dtype=np.float64).copy()

    if (
        img.ndim != 2
        or n_channels < 1
        or img.shape[1] % n_channels
    ):
        raise ValueError(
            "Expected a 2D image with width divisible "
            "by n_channels."
        )

    ny, nx = img.shape

    if not 0 <= ref_width < min(ny, nx) // 2:
        raise ValueError("Invalid ref_width.")

    valid = np.isfinite(img)

    # -----------------------------------------------------
    # Exclude reference pixels from offset estimation
    # -----------------------------------------------------
    if active_only and ref_width:

        valid[:ref_width, :] = False
        valid[-ref_width:, :] = False
        valid[:, :ref_width] = False
        valid[:, -ref_width:] = False

    # -----------------------------------------------------
    # 1. Global offset correction
    # -----------------------------------------------------
    if subtract_global and valid.any():

        global_offset = np.median(img[valid])

        img -= global_offset

    # -----------------------------------------------------
    # 2. Amplifier-wise offset correction
    # -----------------------------------------------------
    if subtract_amp:

        channel_width = nx // n_channels

        for ch in range(n_channels):

            sl = slice(
                ch * channel_width,
                (ch + 1) * channel_width,
            )

            m = valid[:, sl]

            if m.any():

                amp_offset = np.median(
                    img[:, sl][m]
                )

                img[:, sl] -= amp_offset

    # -----------------------------------------------------
    # 3. Row-wise offset correction
    # -----------------------------------------------------
    if subtract_row:

        for y in range(ny):

            if valid[y, :].any():

                row_offset = np.median(
                    img[y, valid[y, :]]
                )

                img[y, :] -= row_offset

    # -----------------------------------------------------
    # 4. Column-wise offset correction
    # -----------------------------------------------------
    if subtract_col:

        for x in range(nx):

            if valid[:, x].any():

                col_offset = np.median(
                    img[valid[:, x], x]
                )

                img[:, x] -= col_offset

    return img


def sigma_clip_stack_no_nan(stack, sigma=5.0, min_good=2, fill_value=0.0):
    """Return finite sample std, retained sample count, and unreliable-pixel mask."""
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3 or stack.shape[0] < 2:
        raise ValueError('stack must have shape (N>=2, Y, X)')
    if sigma <= 0 or min_good < 2:
        raise ValueError('sigma must be positive and min_good >= 2')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
        mad = robust_sigma_mad(stack, axis=0)
        fallback = np.nanstd(stack, axis=0, ddof=1)
        scale = np.where(np.isfinite(mad) & (mad > 0), mad, fallback)
        clip = (~np.isfinite(scale)) | (scale <= 0)
        good = np.isfinite(stack) & (clip[None] | (np.abs(stack - med[None]) <= sigma * scale[None]))
        n_good = good.sum(axis=0).astype(np.int32)
        std = np.nanstd(np.where(good, stack, np.nan), axis=0, ddof=1)
    bad = (n_good < min_good) | ~np.isfinite(std) | (std < 0)
    valid = ~bad
    replacement = float(np.median(std[valid])) if valid.any() else float(fill_value)
    if not np.isfinite(replacement) or replacement < 0:
        raise ValueError('fill_value must be finite and nonnegative')
    return np.where(bad, replacement, std), n_good, bad


def interpolate_bad_readnoise(map_e, bad_mask, *, kernel_size=3, max_iterations=8):
    """Replace invalid RN pixels using local valid neighbors, then nearest valid.

    BAD_RN remains True for every replaced pixel. Never use an originally
    invalid pixel as a donor in the local-median interpolation.
    """
    data = np.asarray(map_e, dtype=np.float64)
    bad = np.asarray(bad_mask, dtype=bool) | ~np.isfinite(data) | (data <= 0)
    if data.ndim != 2 or bad.shape != data.shape:
        raise ValueError('map_e and bad_mask must be matching 2D arrays')
    if kernel_size < 3 or kernel_size % 2 != 1 or max_iterations < 1:
        raise ValueError('kernel_size must be odd >=3; max_iterations >=1')
    valid = ~bad
    if not valid.any():
        raise ValueError('No positive, reliable RN pixels available for interpolation')
    # Nearest-neighbor seed guarantees a finite positive value in every hole.
    # Median filtering this seeded image yields a local, spatially robust fill.
    _, indices = distance_transform_edt(bad, return_indices=True)
    seeded = data.copy()
    seeded[bad] = data[tuple(indices[:, bad])]
    from scipy.ndimage import median_filter
    local = median_filter(seeded, size=kernel_size, mode='nearest')
    result = data.copy()
    result[bad] = local[bad]
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise RuntimeError('RN interpolation did not produce a finite positive map')
    return result, bad


def make_cds_from_file(fname, ext=0, read0=0, read1=1, already_cds=False):
    with fits.open(fname, memmap=True) as hdul:
        data = np.asarray(hdul[ext].data, dtype=np.float64)
    if already_cds:
        if data.ndim != 2:
            raise ValueError(f'{fname}: expected 2D CDS')
        return data
    if data.ndim != 3 or not (0 <= read0 < data.shape[0]) or not (0 <= read1 < data.shape[0]) or read0 == read1:
        raise ValueError(f'{fname}: invalid ramp dimensions or read indices')
    return data[read1] - data[read0]


def make_readnoise_header(source_header, *, gain, n_files, method, read0, read1,
                          already_cds, clip_sigma, min_good, n_channels,
                          ref_width, subtract_global, subtract_amp,
                          subtract_row, exclude_ref_pixels, fill_value,
                          n_bad, n_pairs, interpolation_kernel):
    """Copy detector/exposure metadata and append read-noise provenance."""
    hdr = source_header.copy() if source_header is not None else fits.Header()
    # Structural FITS cards are regenerated by the writer.
    for key in list(hdr):
        if key in ('SIMPLE', 'BITPIX', 'NAXIS', 'EXTEND', 'PCOUNT', 'GCOUNT') or (key.startswith('NAXIS') and key[5:].isdigit()):
            del hdr[key]
    hdr['CALTYPE'] = ('READNOISE', 'Calibration product')
    hdr['BUNIT'] = ('electron', 'Single-read RMS noise unit')
    hdr['RNMETHOD'] = (method, 'Noise estimation method')
    hdr['GAIN'] = (float(gain), 'Electrons per DN')
    hdr['NFILES'] = (int(n_files), 'Input dark exposures')
    hdr['NPAIRS'] = (int(n_pairs), 'Independent CDS difference pairs')
    hdr['READ0'] = (int(read0), 'First CDS read (zero based)')
    hdr['READ1'] = (int(read1), 'Second CDS read (zero based)')
    hdr['ALRCDS'] = (bool(already_cds), 'Input files already CDS')
    hdr['CLIPSIG'] = (float(clip_sigma), 'Sigma clip threshold')
    hdr['MINGOOD'] = (int(min_good), 'Minimum valid samples per pixel')
    hdr['NCHANS'] = (int(n_channels), 'Number of amplifier channels')
    hdr['REFWID'] = (int(ref_width), 'Reference pixel border width')
    hdr['SUBGLOB'] = bool(subtract_global)
    hdr['SUBAMP'] = bool(subtract_amp)
    hdr['SUBROW'] = bool(subtract_row)
    hdr['EXCLREF'] = bool(exclude_ref_pixels)
    hdr['FILLRN'] = (float(fill_value), 'Median valid RN in electrons (diagnostic)')
    hdr['RNINTERP'] = ('LOCALMED', 'Bad RN pixel interpolation')
    hdr['RNKERN'] = (int(interpolation_kernel), 'Local interpolation kernel width')
    hdr['NBADRN'] = (int(n_bad), 'Unreliable or excluded pixels')
    hdr.add_history('Read noise estimated from corrected dark CDS exposures.')
    hdr.add_history('BAD_RN=1 indicates interpolated or excluded pixels.')
    hdr.add_history('Nonpositive and nonfinite RN values replaced using neighbors.')
    hdr.add_history('pair_diff uses non-overlapping independent CDS pairs.')
    return hdr

def readnoise_from_full_dark_ramps(
    rn_data,
    source_header=None,
    *,
    gain=1.0,
    skip_initial_reads=2,
    n_channels=4,
    ref_width=4,
    subtract_global=True,
    subtract_amp=False,
    subtract_row=True,
    subtract_col=False,
    subtract_channel_row=False,
    exclude_ref_pixels=False,
    initial_readnoise=None,
    dark_current=None,
    clip_sigma=8.0,
    min_good_fraction=0.8,
    min_good=20,
    logger=None,
):
    """
    Estimate per-pixel read noise using non-overlapping
    CDS pairs from multiple dark ramps.

    Parameters
    ----------
    rn_data : ndarray
        Input dark ramps with shape:
        (n_files, n_reads, ny, nx).

        Input data must be in DN.

    source_header : fits.Header, optional
        Header inherited from the input calibration data.

    gain : float or 2D ndarray
        Detector gain in electrons/DN.

        Used only for dark-current photon-noise
        subtraction. Output read noise remains in DN.

    skip_initial_reads : int
        Number of initial reads excluded from estimation.

    initial_readnoise : float or 2D ndarray, optional
        Independent initial read-noise estimate in DN.

        Used for identifying anomalous CDS measurements.
        If None, sigma clipping is disabled.

    dark_current : float or 2D ndarray, optional
        Independently estimated dark-current slope
        in DN/s.

        If None, no photon-noise subtraction is applied.
        The result then represents effective CDS-derived
        read noise, including dark-current shot noise.

    clip_sigma : float or None
        Rejection threshold relative to the initial
        CDS noise estimate.

        None disables clipping.

    min_good_fraction : float
        Minimum fraction of CDS measurements retained.

    min_good : int
        Absolute minimum number of retained CDS samples.

    Returns
    -------
    rn_dn : 2D ndarray
        Estimated single-read noise in DN.

    cds_noise_dn : 2D ndarray
        Measured CDS noise before photon-noise
        subtraction, in DN.

    n_good : 2D ndarray
        Number of retained CDS measurements.

    bad_rn : 2D ndarray
        Unreliable read-noise calibration mask.

    hdr : fits.Header
        Calibration metadata.

    Notes
    -----
    - Uses non-overlapping CDS pairs.
    - Uses online Welford variance accumulation.
    - Does not modify the input dark ramps.
    - Does not modify the master BPM.
    - Invalid RN estimates remain NaN and are flagged.
    - No spatial interpolation or arbitrary RN floor.
    """

    import numpy as np
    from astropy.io import fits
    from pathlib import Path

    def report(message):

        if logger is not None:
            logger.info(message)
        else:
            print(message, flush=True)

    # =====================================================
    # 1. Validate inputs
    # =====================================================

    if rn_data.ndim != 4:
        raise ValueError(
            "rn_data must have shape "
            "(n_files, n_reads, ny, nx)"
        )

    n_files, n_reads, ny, nx = rn_data.shape

    shape = (ny, nx)

    if n_files < 1:
        raise ValueError("No input dark ramps.")

    if source_header is None or "ITIME" not in source_header:
        raise ValueError(
            "Read interval unavailable. Provide read_time "
            "or a source_header containing ITIME.")

    read_time = source_header["ITIME"]

    if not 0 <= skip_initial_reads < n_reads - 1:
        raise ValueError("Invalid skip_initial_reads.")

    if not 0 < min_good_fraction <= 1:
        raise ValueError(
            "min_good_fraction must be in (0, 1]."
        )

    if min_good < 2:
        raise ValueError("min_good must be >= 2.")

    if clip_sigma is not None and clip_sigma <= 0:
        raise ValueError("clip_sigma must be positive.")

    if not 0 <= ref_width < min(ny, nx) // 2:
        raise ValueError("Invalid reference-pixel width.")

    def prepare_map(value, name):

        arr = np.asarray(value, dtype=np.float64)

        if arr.ndim == 0:
            return np.full(shape, float(arr))

        if arr.shape != shape:
            raise ValueError(
                f"{name} must be scalar or shape {shape}."
            )

        return arr

    gain_map = prepare_map(gain, "gain")

    gain_valid = (
        np.isfinite(gain_map)
        & (gain_map > 0)
    )

    # =====================================================
    # 2. Define non-overlapping CDS pairs
    # =====================================================

    pair_indices = list(
        range(
            skip_initial_reads,
            n_reads - 1,
            2
        )
    )

    n_pairs_per_ramp = len(pair_indices)

    n_total_pairs = (
        n_files * n_pairs_per_ramp
    )

    required_samples = max(
        min_good,
        int(np.ceil(
            min_good_fraction * n_total_pairs
        ))
    )

    if required_samples > n_total_pairs:
        raise ValueError(
            f"Only {n_total_pairs} CDS pairs available, "
            f"but {required_samples} are required."
        )

    # =====================================================
    # 3. Dark-current photon-noise variance
    # =====================================================

    photon_variance = np.zeros(
        shape,
        dtype=np.float64
    )

    photon_valid = np.ones(
        shape,
        dtype=bool
    )

    if dark_current is not None:

        dark_map = prepare_map(
            dark_current,
            "dark_current"
        )

        photon_valid = (
            np.isfinite(dark_map)
            & gain_valid
        )

        photon_variance[photon_valid] = (
            np.maximum(
                dark_map[photon_valid],
                0.0
            )
            * read_time
            / gain_map[photon_valid]
        )

    # =====================================================
    # 4. Initial read-noise map for clipping
    # =====================================================

    use_clipping = (
        initial_readnoise is not None
        and clip_sigma is not None
    )

    if use_clipping:

        initial_rn = prepare_map(
            initial_readnoise,
            "initial_readnoise"
        ).copy()

        initial_valid = (
            np.isfinite(initial_rn)
            & (initial_rn > 0)
        )

        active = np.ones(shape, dtype=bool)

        if ref_width > 0:

            active[:ref_width] = False
            active[-ref_width:] = False
            active[:, :ref_width] = False
            active[:, -ref_width:] = False

        donors = initial_valid & active

        if not donors.any():
            raise ValueError(
                "Initial RN map has no valid active pixels."
            )

        global_rn = np.median(
            initial_rn[donors]
        )

        # Use a conservative clipping scale.
        #
        # The initial map is noisy, so a small RN estimate
        # should not produce an excessively narrow clipping
        # interval.
        #
        # This modifies only the rejection threshold,
        # not the final estimated read noise.

        clipping_rn = np.where(
            initial_valid,
            np.maximum(initial_rn, global_rn),
            global_rn
        )

        clipping_sigma = np.sqrt(
            2.0 * clipping_rn**2
            + photon_variance
        )

        clipping_limit = (
            clip_sigma * clipping_sigma
        )

    else:

        clipping_limit = None
        global_rn = np.nan

    # =====================================================
    # 5. Allocate online statistics
    # =====================================================

    mean = np.zeros(
        shape,
        dtype=np.float64
    )

    M2 = np.zeros(
        shape,
        dtype=np.float64
    )

    n_good = np.zeros(
        shape,
        dtype=np.int32
    )

    n_finite = np.zeros(
        shape,
        dtype=np.int32
    )

    n_rejected = np.zeros(
        shape,
        dtype=np.int32
    )

    # =====================================================
    # 6. Report calibration configuration
    # =====================================================

    report("=" * 75)
    report("FULL-RAMP READ-NOISE ESTIMATION")
    report("=" * 75)

    report(f"Input ramps          : {n_files}")
    report(f"Reads per ramp       : {n_reads}")
    report(f"Detector shape       : {shape}")
    report(f"Skipped initial reads: {skip_initial_reads}")
    report(f"CDS pairs per ramp   : {n_pairs_per_ramp}")
    report(f"Total CDS pairs      : {n_total_pairs}")
    report(f"Required samples     : {required_samples}")
    report(f"Read interval        : {read_time:.6f} s")
    report(f"Global correction    : {subtract_global}")
    report(f"Amplifier correction : {subtract_amp}")
    report(f"Row correction       : {subtract_row}")
    report(f"Sigma clipping       : {use_clipping}")
    report(f"Photon subtraction   : {dark_current is not None}")
    report(f"Column correction    : {subtract_col}")
    # =====================================================
    # 7. Construct one corrected CDS image
    # =====================================================

    def get_cds(file_index, read_index):

        cds = (
            np.asarray(
                rn_data[file_index, read_index + 1],
                dtype=np.float64)
            - np.asarray(
                rn_data[file_index, read_index],
                dtype=np.float64))

        cds = subtract_common_offsets(
            cds,
            n_channels=n_channels,
            subtract_global=subtract_global,
            subtract_amp=subtract_amp,
            subtract_row=subtract_row,
            subtract_col=subtract_col,
            subtract_channel_row=subtract_channel_row,
            ref_width=ref_width,
            active_only=True)

        return cds

    # =====================================================
    # 8. Estimate expected CDS signal for clipping
    # =====================================================
    #
    # The clipping center is estimated from a small,
    # distributed subset of CDS images.
    #
    # Using a median avoids allowing a single jump to
    # strongly bias the clipping center.
    #
    # All CDS measurements, including those used here,
    # are subsequently included in the variance estimator.

    if use_clipping:

        n_center_samples = min(
            15,
            n_total_pairs
        )

        sample_indices = np.unique(
            np.linspace(
                0,
                n_total_pairs - 1,
                n_center_samples,
                dtype=int
            )
        )

        center_stack = np.empty(
            (len(sample_indices), ny, nx),
            dtype=np.float32
        )

        report("Estimating robust CDS clipping center...")

        for j, index in enumerate(sample_indices):

            file_index = (
                index // n_pairs_per_ramp
            )

            pair_index = (
                index % n_pairs_per_ramp
            )

            read_index = pair_indices[pair_index]

            center_stack[j] = get_cds(
                file_index,
                read_index
            )

        import warnings

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                RuntimeWarning
            )

            clipping_center = np.nanmedian(
                center_stack,
                axis=0
            ).astype(np.float64)

        del center_stack

    else:

        clipping_center = None

    # =====================================================
    # 9. Accumulate CDS statistics
    # =====================================================

    for file_index in range(n_files):

        for read_index in pair_indices:

            cds = get_cds(
                file_index,
                read_index
            )

            finite = np.isfinite(cds)

            n_finite += finite

            good = finite.copy()

            if use_clipping:

                # Do not clip pixels for which a reliable
                # clipping center could not be estimated.

                center_valid = np.isfinite(
                    clipping_center
                )

                within_limit = (
                    np.abs(
                        cds - clipping_center
                    )
                    <= clipping_limit
                )

                good &= (
                    ~center_valid
                    | within_limit
                )

            n_rejected += finite & ~good

            # ---------------------------------------------
            # Welford online mean and variance update
            # ---------------------------------------------

            n_good[good] += 1

            delta = (
                cds[good] - mean[good]
            )

            mean[good] += (
                delta / n_good[good]
            )

            delta2 = (
                cds[good] - mean[good]
            )

            M2[good] += delta * delta2

        report(
            f"Processed ramp "
            f"{file_index + 1:3d}/{n_files}"
        )

    # =====================================================
    # 10. Calculate measured CDS variance
    # =====================================================

    cds_variance = np.full(
        shape,
        np.nan,
        dtype=np.float64
    )

    sufficient = n_good >= 2

    cds_variance[sufficient] = (
        M2[sufficient]
        / (n_good[sufficient] - 1)
    )

    # Guard against tiny negative numerical round-off.

    cds_variance = np.where(
        np.isfinite(cds_variance),
        np.maximum(cds_variance, 0.0),
        np.nan
    )

    cds_noise_dn = np.sqrt(
        cds_variance
    )

    # =====================================================
    # 11. Subtract photon noise
    # =====================================================

    rn_variance = (
        cds_variance - photon_variance
    ) / 2.0

    # Do not replace negative variance estimates with
    # an arbitrary positive read-noise floor.

    bad_rn = (
        (n_good < required_samples)
        | ~np.isfinite(rn_variance)
        | (rn_variance <= 0)
        | ~photon_valid
    )

    rn_dn = np.full(
        shape,
        np.nan,
        dtype=np.float64
    )

    valid_rn = ~bad_rn

    rn_dn[valid_rn] = np.sqrt(
        rn_variance[valid_rn]
    )

    # =====================================================
    # 12. Active detector statistics
    # =====================================================

    active = np.ones(
        shape,
        dtype=bool
    )

    if ref_width > 0:

        active[:ref_width] = False
        active[-ref_width:] = False
        active[:, :ref_width] = False
        active[:, -ref_width:] = False

    valid_active = active & valid_rn

    n_active = np.count_nonzero(active)

    n_valid = np.count_nonzero(
        valid_active
    )

    n_bad = np.count_nonzero(
        active & bad_rn
    )

    if n_valid == 0:
        raise RuntimeError(
            "No valid active read-noise estimates."
        )

    rn_values = rn_dn[valid_active]

    rn_median = np.median(
        rn_values
    )

    n_good_median = np.median(
        n_good[valid_active]
    )

    rn_precision = (
        100.0
        / np.sqrt(
            2.0 * (n_good_median - 1)
        )
    )

    total_finite = np.sum(
        n_finite[active],
        dtype=np.int64
    )

    total_rejected = np.sum(
        n_rejected[active],
        dtype=np.int64
    )

    rejected_fraction = (
        total_rejected / total_finite
        if total_finite > 0
        else np.nan
    )

    report("=" * 75)
    report("FULL-RAMP READ-NOISE RESULTS")
    report("=" * 75)

    report(f"Active pixels       : {n_active:,}")
    report(f"Valid RN pixels     : {n_valid:,}")
    report(f"Invalid RN pixels   : {n_bad:,}")

    report(
        f"Valid fraction      : "
        f"{100*n_valid/n_active:.6f}%"
    )

    report(
        f"Median CDS samples  : "
        f"{n_good_median:.1f}"
    )

    report(
        f"Rejected CDS samples: "
        f"{total_rejected:,}"
    )

    report(
        f"Rejected fraction   : "
        f"{100*rejected_fraction:.6f}%"
    )

    report(
        f"Median RN           : "
        f"{rn_median:.6f} DN"
    )

    report(
        f"Nominal RN precision: "
        f"{rn_precision:.4f}%"
    )

    report("\nREAD-NOISE DISTRIBUTION")
    report(f"Channel row correction: {subtract_channel_row}")
    for p in [
        0, 1, 5, 16, 25, 50,
        75, 84, 95, 99, 100
    ]:

        report(
            f"P{p:03d}: "
            f"{np.percentile(rn_values, p):.6f} DN"
        )

    # =====================================================
    # 13. Prepare FITS header
    # =====================================================

    hdr = (
        source_header.copy()
        if source_header is not None
        else fits.Header()
    )

    hdr["IMTYPE"] = (
        "READNOISE",
        "Read-noise calibration"
    )

    hdr["BUNIT"] = (
        "DN",
        "Single-read noise in DN"
    )

    hdr["RNMETHOD"] = (
        "FULL_CDS",
        "Non-overlapping full-ramp CDS"
    )

    hdr["NFILES"] = (
        n_files,
        "Number of input dark ramps"
    )

    hdr["NREADS"] = (
        n_reads,
        "Reads per input ramp"
    )

    hdr["NPAIRS"] = (
        n_total_pairs,
        "Total available CDS pairs"
    )

    hdr["PAIRPRMP"] = (
        n_pairs_per_ramp,
        "CDS pairs per ramp"
    )

    hdr["SKIPREAD"] = (
        skip_initial_reads,
        "Initial reads excluded"
    )

    hdr["READTIME"] = (
        float(read_time),
        "Time between reads [s]"
    )

    hdr["GAIN"] = (
        float(np.median(gain_map[gain_valid]))
        if gain_valid.any() else "N/A",
        "Detector gain [electron/DN]"
    )

    hdr["SUBGLOB"] = bool(subtract_global)
    hdr["SUBAMP"] = bool(subtract_amp)
    hdr["SUBROW"] = bool(subtract_row)

    hdr["NCHANS"] = n_channels
    hdr["REFWID"] = ref_width
    hdr["EXCLREF"] = bool(exclude_ref_pixels)

    hdr["RNCLIP"] = (
        bool(use_clipping),
        "CDS outlier rejection enabled"
    )
    hdr["SUBCOL"] = (
        bool(subtract_col),
        "Column-wise CDS offset subtraction")
    
    hdr["CLIPSIG"] = (
        float(clip_sigma)
        if use_clipping else "N/A",
        "CDS rejection threshold"
    )

    hdr["MINGOOD"] = (
        required_samples,
        "Minimum retained CDS samples"
    )

    hdr["MINGFRAC"] = (
        float(min_good_fraction),
        "Minimum retained sample fraction"
    )

    hdr["PHOTSUB"] = (
        dark_current is not None,
        "Dark-current shot noise subtracted"
    )

    hdr["NBADRN"] = (
        int(np.count_nonzero(bad_rn)),
        "Invalid RN estimates, full detector"
    )

    hdr["RNACTBAD"] = (
        int(n_bad),
        "Invalid active RN estimates"
    )

    hdr["RNMED"] = (
        float(rn_median),
        "Median active read noise [DN]"
    )

    hdr["RNNMED"] = (
        float(n_good_median),
        "Median retained CDS sample count"
    )

    hdr["RNERR"] = (
        float(rn_precision),
        "Nominal statistical RN error [%]"
    )

    hdr["RNREJFR"] = (
        float(rejected_fraction)
        if np.isfinite(rejected_fraction) else "N/A",
        "Rejected fraction of finite active CDS"
    )

    hdr["RNVALID"] = (
        float(n_valid / n_active),
        "Valid active RN fraction"
    )

    hdr["FILLRN"] = (
        "N/A",
        "Invalid RN estimates not interpolated"
    )

    hdr.add_history(
        "Read noise estimated using non-overlapping CDS."
    )

    hdr.add_history(
        "Variance calculated using Welford accumulation."
    )

    hdr.add_history(
        "Invalid read-noise estimates flagged and set to NaN."
    )

    # =====================================================
    # 14. Prepare output arrays
    # =====================================================

    rn_dn = rn_dn.astype(np.float32)

    cds_noise_dn = cds_noise_dn.astype(
        np.float32
    )

    bad_rn = bad_rn.astype(np.uint8)
    return (
        rn_dn,
        cds_noise_dn,
        n_good,
        bad_rn,
        hdr
    )


def readnoise_from_cds_dark_exposures(
    rn_data,
    source_header=None,
    *,
    gain=1.0,
    read0=0,
    read1=1,
    n_channels=4,
    ref_width=4,
    subtract_global=True,
    subtract_amp=True,
    subtract_row=True,
    subtract_channel_row=True,
    exclude_ref_pixels=False,
    clip_sigma=50.0,
    min_good=2,
    method="pair_diff",
    fill_bad_with="median",
    interpolation_kernel=3,
    interpolation_iterations=8,
):
    """
    Estimate single-read noise from a stack of corrected dark ramps.

    Parameters
    ----------
    rn_data : ndarray
        Input ramp stack with shape:
        (n_exposures, n_reads, ny, nx).

        Input data are assumed to have undergone ACN and
        1/f correction and to be expressed in DN.

    source_header : fits.Header, optional
        Header from the original dark exposure.

    gain : float
        Detector gain in electrons/DN.

    read0, read1 : int
        Zero-based read indices used to construct CDS images.

    n_channels : int
        Number of detector amplifier channels.

    ref_width : int
        Width of the reference-pixel border.

    subtract_global, subtract_amp, subtract_row : bool
        Apply additional common-offset subtraction to each
        CDS image before estimating noise.

    exclude_ref_pixels : bool
        Exclude reference pixels from the measured RN map
        and replace them through interpolation.

    clip_sigma : float
        Sigma-clipping threshold.

    min_good : int
        Minimum number of valid samples per pixel.

    method : {"pair_diff", "stack_std"}
        pair_diff:
            Construct non-overlapping CDS exposure pairs.
            RN = std(CDS_i - CDS_j) / 2.

        stack_std:
            RN = std(CDS exposures) / sqrt(2).

    fill_bad_with : {"median", float}
        Diagnostic fallback value recorded in the header.
        Actual invalid pixels are interpolated using neighbors.

    interpolation_kernel : int
        Odd local interpolation kernel size.

    interpolation_iterations : int
        Passed to the interpolation function.

    Returns
    -------
    rn_e : ndarray
        Single-read noise map in electrons.
        All values are finite and strictly positive.

    cds_noise_dn : ndarray
        Equivalent CDS noise map in DN.

    n_good : ndarray
        Number of valid samples used per pixel.

    bad_rn : ndarray
        Boolean mask identifying unreliable, excluded,
        or interpolated pixels.

    hdr : fits.Header
        FITS header containing calibration metadata.

    Notes
    -----
    Assumes independent, equally noisy reads and
    negligible dark-current shot noise.
    """

    # ---------------------------------------------------------
    # 1. Validate input data
    # ---------------------------------------------------------

    rn_data = np.asarray(rn_data)

    if rn_data.ndim != 4:
        raise ValueError(
            "rn_data must have shape "
            "(n_exposures, n_reads, ny, nx). "
            f"Received {rn_data.shape}."
        )

    n_files, n_reads, ny, nx = rn_data.shape

    if method not in ("pair_diff", "stack_std"):
        raise ValueError(
            "method must be 'pair_diff' or 'stack_std'."
        )

    if not np.isfinite(gain) or gain <= 0:
        raise ValueError(
            "gain must be finite and positive."
        )

    if not (0 <= read0 < n_reads):
        raise ValueError(
            f"Invalid read0={read0}; n_reads={n_reads}."
        )

    if not (0 <= read1 < n_reads):
        raise ValueError(
            f"Invalid read1={read1}; n_reads={n_reads}."
        )

    if read0 == read1:
        raise ValueError(
            "read0 and read1 must be different."
        )

    if read1 <= read0:
        raise ValueError(
            "read1 must be greater than read0."
        )

    if min_good < 2:
        raise ValueError(
            "min_good must be at least 2."
        )

    if not np.isfinite(clip_sigma) or clip_sigma <= 0:
        raise ValueError(
            "clip_sigma must be finite and positive."
        )

    if method == "pair_diff":
        minimum_files = max(4, 2 * min_good)
    else:
        minimum_files = max(2, min_good)

    if n_files < minimum_files:
        raise ValueError(
            f"Insufficient dark exposures for {method}. "
            f"Found {n_files}, require at least "
            f"{minimum_files}."
        )

    if not (
        isinstance(fill_bad_with, str)
        and fill_bad_with == "median"
    ):
        try:
            fill_value = float(fill_bad_with)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "fill_bad_with must be 'median' "
                "or a finite nonnegative number."
            ) from exc

        if not np.isfinite(fill_value) or fill_value < 0:
            raise ValueError(
                "fill_bad_with must be nonnegative and finite."
            )

    # ---------------------------------------------------------
    # 2. Construct CDS images
    # ---------------------------------------------------------

    # Convert only the selected reads to float64.
    # Avoid converting the entire 4D ramp stack.

    cds_stack = (
        rn_data[:, read1, :, :].astype(np.float64)
        - rn_data[:, read0, :, :].astype(np.float64)
    )

    # ---------------------------------------------------------
    # 3. Remove residual common offsets
    # ---------------------------------------------------------

    for i in range(n_files):

        cds_stack[i] = subtract_common_offsets(
            cds_stack[i],
            n_channels=n_channels,
            subtract_global=subtract_global,
            subtract_amp=subtract_amp,
            subtract_row=subtract_row,
            ref_width=ref_width,
            active_only=True,
        )

    # ---------------------------------------------------------
    # 4. Construct noise-estimation samples
    # ---------------------------------------------------------

    if method == "pair_diff":

        # Independent, non-overlapping exposure pairs:
        # (0,1), (2,3), (4,5), ...

        n_pairs = n_files // 2

        samples = (
            cds_stack[1:2*n_pairs:2]
            - cds_stack[0:2*n_pairs:2]
        )

        # Var(CDS_i - CDS_j) = 4 * RN^2
        scale = 2.0

    else:

        samples = cds_stack
        n_pairs = 0

        # Var(CDS) = 2 * RN^2
        scale = np.sqrt(2.0)

    # ---------------------------------------------------------
    # 5. Sigma-clipped noise estimation
    # ---------------------------------------------------------

    noise_dn, n_good, bad_rn = (
        sigma_clip_stack_no_nan(
            samples,
            sigma=clip_sigma,
            min_good=min_good,
        )
    )

    # Convert measured noise to electrons
    raw_rn = noise_dn * gain / scale

    # ---------------------------------------------------------
    # 6. Identify unreliable and nonphysical pixels
    # ---------------------------------------------------------

    bad_rn = np.asarray(bad_rn, dtype=bool).copy()

    bad_rn |= (
        ~np.isfinite(raw_rn)
        | (raw_rn <= 0)
        | (n_good < min_good)
    )

    # Optionally exclude reference pixels
    if exclude_ref_pixels and ref_width > 0:

        bad_rn[:ref_width, :] = True
        bad_rn[-ref_width:, :] = True

        bad_rn[:, :ref_width] = True
        bad_rn[:, -ref_width:] = True

    # ---------------------------------------------------------
    # 7. Determine diagnostic median
    # ---------------------------------------------------------

    reliable = (
        ~bad_rn
        & np.isfinite(raw_rn)
        & (raw_rn > 0)
    )

    if not np.any(reliable):
        raise ValueError(
            "No reliable positive read-noise measurements "
            "available for interpolation."
        )

    if fill_bad_with == "median":

        fill_rn = float(
            np.median(raw_rn[reliable])
        )

    else:

        fill_rn = float(fill_bad_with)

    # ---------------------------------------------------------
    # 8. Interpolate unreliable pixels
    # ---------------------------------------------------------

    rn_e, bad_rn = interpolate_bad_readnoise(
        raw_rn,
        bad_rn,
        kernel_size=interpolation_kernel,
        max_iterations=interpolation_iterations,
    )

    # ---------------------------------------------------------
    # 9. Construct equivalent CDS noise map
    # ---------------------------------------------------------

    cds_noise_dn = (
        rn_e * np.sqrt(2.0) / gain
    )

    # ---------------------------------------------------------
    # 10. Final validation
    # ---------------------------------------------------------

    if not np.all(np.isfinite(rn_e)):
        raise RuntimeError(
            "Read-noise map contains NaNs or infinities "
            "after interpolation."
        )

    if np.any(rn_e <= 0):
        raise RuntimeError(
            "Read-noise map contains nonpositive values "
            "after interpolation."
        )

    if not np.all(np.isfinite(cds_noise_dn)):
        raise RuntimeError(
            "CDS noise map contains invalid values."
        )

    # ---------------------------------------------------------
    # 11. Create FITS header
    # ---------------------------------------------------------

    hdr = make_readnoise_header(
        source_header,
        gain=gain,
        n_files=n_files,
        method=method,
        read0=read0,
        read1=read1,
        already_cds=False,
        clip_sigma=clip_sigma,
        min_good=min_good,
        n_channels=n_channels,
        ref_width=ref_width,
        subtract_global=subtract_global,
        subtract_amp=subtract_amp,
        subtract_row=subtract_row,
        exclude_ref_pixels=exclude_ref_pixels,
        fill_value=fill_rn,
        n_bad=int(np.count_nonzero(bad_rn)),
        n_pairs=n_pairs,
        interpolation_kernel=interpolation_kernel,
    )

    # ---------------------------------------------------------
    # 12. Return calibration products
    # ---------------------------------------------------------

    return rn_e, cds_noise_dn, n_good, bad_rn, hdr


############ Brandt (2025) dark-ramp maximum likelihood #######################
#
# Brandt, "Computing the Electronic Gain for Detectors Read Out Up-The-Ramp"
# (arXiv:2512.09131, PASP in press); code RomanSpaceTelescope/SOCReferenceFileCode,
# CalcGain/fit_gain.py (fit_gain_linearity) and fitramp_cython.py (fit_ramps, logsum).
# Per pixel, over all its dark ramps:
#   1. sig_rn = median over ramps of std(read differences / sqrt(2), ddof=1)
#   2. use read differences with |d| < clip_sigma * sig_rn (fit_gain.py: 6)
#   3. read noise = argmax over sigma of
#        logL = sum over ramps [ -chisq/2 - 0.5 log det C + log(sigma_rate) ]
#      with fitramp's covariance for read times 1..N (no pedestal; adjacent
#      differences correlated), gain 1 and the count rate marginalised per ramp.
# Brandt maximises with parabolas through three points; here logL is evaluated
# on a per-pixel grid in log(sigma) around sig_rn and the parabola is fitted
# through the maximum and its neighbours, which finds the same maximum.
# Ramps are read one at a time, so memory is set by one ramp, not the stack.

BRANDT_GRID = np.arange(-4, 5) * 0.05          # log(sigma / sig_rn) trial values


def _brandt_covar_terms(n_reads):
    """fitramp.Covar(arange(n_reads) + 1) terms: single-read resultants, unit spacing."""
    import scalesdrp.primitives.fitramp as fitramp
    C = fitramp.Covar(np.arange(n_reads) + 1.0)
    return C.alpha_phnoise, C.beta_phnoise, C.alpha_readnoise, C.beta_readnoise


def _brandt_fit_ramps(diffs, d2u, aph, bph, arn, brn, sig, cguess):
    """Port of fitramp_cython.fit_ramps, vectorised over columns.

    diffs, d2u: (n, m) read differences and use-mask; sig, cguess: (m,).
    Returns logdetC, chisq, uncert, each (m,). Masked differences keep their
    diagonal covariance term and lose the off-diagonal ones, as in the original.
    """
    n, m = diffs.shape
    d2u = d2u.astype(float)
    scale = cguess * aph[0] + sig ** 2 * arn[0]
    logscale = np.log(scale)
    iscale = 1.0 / scale
    ctr = iscale * cguess
    rnvar = iscale * sig ** 2
    alpha = ctr[None] * aph[:, None] + rnvar[None] * arn[:, None]
    d = diffs * d2u
    beta = d2u[:-1] * d2u[1:] * (ctr[None] * bph[:, None] + rnvar[None] * brn[:, None])
    phi = np.ones((n + 1, m))
    Phi = np.zeros((n, m))
    phi[n - 1] = alpha[n - 1]
    sgn = 2 * ((n - 1) % 2) - 1
    for i in range(n - 2, -1, -1):
        phi[i] = alpha[i] * phi[i + 1] - beta[i] ** 2 * phi[i + 2]
        Phi[i] = beta[i] * (Phi[i + 1] + sgn * phi[i + 2])
        sgn *= -1
    theta1 = alpha[0]
    Theta1 = -beta[0] + theta1
    ThetaD1 = -d[0]
    ThetaD = beta[0] * ThetaD1 + d[1] * theta1
    A = d[0] * phi[1] * d[0]
    dC = -(-phi[1] + Phi[0]) * d2u[0]
    B = d[0] * dC
    Cs = dC.copy()
    A = A + d[1] * phi[2] * (2 * beta[0] * ThetaD1 + d[1] * theta1)
    dC = (phi[2] * Theta1 + theta1 * Phi[1]) * d2u[1]
    B = B + d[1] * dC
    Cs = Cs + dC
    th_m2, th_m1, Th_m1 = np.ones(m), theta1, Theta1
    sgn = -1
    for i in range(2, n):
        th = alpha[i - 1] * th_m1 - beta[i - 2] ** 2 * th_m2
        th_m2, th_m1 = th_m1, th
        Th = Th_m1 * beta[i - 1] + sgn * th
        Th_m1 = Th
        A = A + d[i] * phi[i + 1] * (2 * sgn * beta[i - 1] * ThetaD + d[i] * th)
        dC = sgn * (phi[i + 1] * Th + th * Phi[i]) * d2u[i]
        B = B + d[i] * dC
        Cs = Cs + dC
        ThetaD = beta[i - 1] * ThetaD + sgn * d[i] * th
        sgn = -sgn
    theta_n = alpha[n - 1] * th_m1 - beta[n - 2] ** 2 * th_m2
    iT = 1.0 / theta_n
    A = A * iT * iscale
    B = B * iT * iscale
    Cs = Cs * iT * iscale
    with np.errstate(invalid='ignore', divide='ignore'):
        chisq = A - B ** 2 / Cs
        uncert = np.sqrt(1.0 / Cs)
        logdetC = -np.log(iT) + n * logscale
    return logdetC, chisq, uncert


def _brandt_parabola_max(logL, grid):
    """Maximum over the grid (axis 0) by a parabola through the maximum and its
    neighbours. Returns best offset and a flag where the maximum is on the grid edge."""
    K = len(grid)
    k = np.argmax(logL, axis=0)
    edge = (k == 0) | (k == K - 1)
    kc = np.clip(k, 1, K - 2)
    take = lambda j: np.take_along_axis(logL, j[None], 0)[0]
    l0, l1, l2 = take(kc - 1), take(kc), take(kc + 1)
    den = l0 - 2 * l1 + l2
    with np.errstate(invalid='ignore', divide='ignore'):
        off = np.where(den < 0, 0.5 * (l0 - l2) / np.where(den < 0, den, -1.0), 0.0)
    best = grid[kc] + np.clip(off, -1, 1) * (grid[1] - grid[0])
    return np.where(edge, grid[k], best), edge


def _brandt_read_ramp(path, ext=0, skip_diffs=0):
    """Read differences (n_diff, ny, nx) of one dark ramp, float64, first
    skip_diffs differences dropped (e.g. for a reset anomaly)."""
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[ext].data, dtype=np.float64)
        hdr = hdul[ext].header.copy()
    if data.ndim != 3 or data.shape[0] < 3 + skip_diffs:
        raise ValueError(f'{path}: need a 3-D ramp with >= {3 + skip_diffs} reads, got {data.shape}')
    d = np.diff(data, axis=0)[skip_diffs:]
    return d, hdr


def readnoise_brandt_from_dark_ramps(paths, *, ext=0, clip_sigma=6.0, skip_diffs=0,
                                     min_diffs=3, interpolation_kernel=3,
                                     interpolation_iterations=8, logger=None):
    """
    Per-pixel read noise (DN per read) from dark ramps with Brandt's (2025)
    maximum-likelihood method (see the block comment above).

    paths: dark ramp files (e.g. the _L13 products, already reference-pixel /
        1/f corrected), all with the same number of reads. Each is read twice
        (initial estimate, then likelihood), one at a time.
    clip_sigma: read differences with |d| >= clip_sigma * initial estimate are
        not used (fit_gain.py uses 6; the paper text says 5).
    skip_diffs: leading read differences of each ramp to drop.
    min_diffs: pixels with fewer usable differences in a ramp contribute
        nothing from that ramp.

    Returns rn_dn, cds_noise_dn, n_good, bad_rn, hdr like
    readnoise_from_cds_dark_exposures, with rn in DN (BUNIT 'DN'). n_good is
    the number of differences used per pixel; bad_rn flags interpolated pixels
    and pixels whose maximum lies on the edge of the trial grid (those keep the
    edge value).
    """
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError('readnoise_brandt_from_dark_ramps needs at least 2 dark ramps.')
    log = logger.info if logger is not None else (lambda *a, **k: None)

    # pass 1: initial estimate
    stds, n_reads, src_hdr = [], None, None
    for k, p in enumerate(paths):
        d, hdr = _brandt_read_ramp(p, ext, skip_diffs)
        if n_reads is None:
            n_reads, src_hdr = d.shape[0] + 1, hdr
        elif d.shape[0] + 1 != n_reads:
            raise ValueError(f'{p}: {d.shape[0] + 1} reads, expected {n_reads} (all ramps must match).')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            stds.append(np.nanstd(d / np.sqrt(2.0), axis=0, ddof=1).astype(np.float32))
        log(f'Brandt read noise: initial estimate {k + 1}/{len(paths)}')
        del d
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sig_rn = np.nanmedian(np.array(stds), axis=0).astype(np.float64)
    del stds
    ok_pix = np.isfinite(sig_rn) & (sig_rn > 0)

    # pass 2: likelihood on the trial grid, summed over ramps
    aph, bph, arn, brn = _brandt_covar_terms(n_reads)
    grid = BRANDT_GRID
    ny, nx = sig_rn.shape
    logL = np.zeros((len(grid), ny, nx))
    nused = np.zeros((ny, nx), dtype=np.int32)
    for k, p in enumerate(paths):
        d, _ = _brandt_read_ramp(p, ext, skip_diffs)
        for i in range(ny):
            cols = np.flatnonzero(ok_pix[i])
            if not len(cols):
                continue
            dr = d[:, i, cols]
            s0 = sig_rn[i, cols]
            fin = np.isfinite(dr)
            dr = np.where(fin, dr, 0.0)
            u = (fin & (np.abs(dr) < clip_sigma * s0[None])).astype(np.uint8)
            nu = u.sum(axis=0).astype(np.int32)
            use = nu >= min_diffs
            nused[i, cols] += np.where(use, nu, 0)
            c = np.sum(dr * u, axis=0) / np.maximum(nu, 1)
            c = c * (c > 0)
            for g, off in enumerate(grid):
                ld, chi, unc = _brandt_fit_ramps(dr, u, aph, bph, arn, brn, s0 * np.exp(off), c)
                v = -chi / 2 - 0.5 * ld + np.log(unc)
                logL[g, i, cols] += np.where(use & np.isfinite(v), v, 0.0)
        log(f'Brandt read noise: likelihood {k + 1}/{len(paths)}')
        del d

    best, edge = _brandt_parabola_max(logL, grid)
    raw_rn = sig_rn * np.exp(best)
    bad = ~ok_pix | ~np.isfinite(raw_rn) | (raw_rn <= 0) | (nused < min_diffs)
    rn_dn, bad_rn = interpolate_bad_readnoise(raw_rn, bad, kernel_size=interpolation_kernel,
                                              max_iterations=interpolation_iterations)
    bad_rn = bad_rn | (edge & ok_pix)
    cds_noise_dn = rn_dn * np.sqrt(2.0)

    hdr = src_hdr.copy() if src_hdr is not None else fits.Header()
    for key in list(hdr):
        if key in ('SIMPLE', 'BITPIX', 'NAXIS', 'EXTEND', 'PCOUNT', 'GCOUNT') or (key.startswith('NAXIS') and key[5:].isdigit()):
            del hdr[key]
    hdr['CALTYPE'] = ('READNOISE', 'Calibration product')
    hdr['BUNIT'] = ('DN', 'Single-read RMS noise unit')
    hdr['RNMETHOD'] = ('brandt_ml', 'Brandt 2025 dark-ramp maximum likelihood')
    hdr['RNREF'] = ('arXiv:2512.09131', 'SOCReferenceFileCode CalcGain/fit_gain.py')
    hdr['NFILES'] = (len(paths), 'Input dark ramps')
    hdr['NREADS'] = (int(n_reads + skip_diffs), 'Reads per ramp')
    hdr['SKIPDIFF'] = (int(skip_diffs), 'Leading read differences dropped')
    hdr['CLIPSIG'] = (float(clip_sigma), 'Difference clip, x initial estimate')
    hdr['MINDIFF'] = (int(min_diffs), 'Minimum usable differences per ramp')
    hdr['FILLRN'] = (float(np.median(rn_dn[~bad_rn])) if (~bad_rn).any() else np.nan, 'Median valid RN (DN)')
    hdr['NEDGE'] = (int(np.count_nonzero(edge & ok_pix)), 'Maximum on trial-grid edge')
    hdr['NBADRN'] = (int(np.count_nonzero(bad_rn)), 'Interpolated or edge pixels')
    hdr['RNINTERP'] = ('LOCALMED', 'Bad RN pixel interpolation')
    hdr['RNKERN'] = (int(interpolation_kernel), 'Local interpolation kernel width')
    hdr.add_history('Read noise: Brandt (2025) maximum likelihood over all read differences.')
    hdr.add_history('BAD_RN=1: interpolated pixels, or maximum on the trial-grid edge.')
    return rn_dn, cds_noise_dn, nused, bad_rn, hdr


############plotting###########################################################

def plot_readnoise_diagnostics(
    rn,
    cds_noise,
    n_good,
    bad_rn,
    output_dir,
    *,
    filename="readnoise_diagnostics.png",
    title="SCALES Read-Noise Calibration",
    dpi=200,
    show=False,
):
    """
    Create and save a 2x2 read-noise diagnostic figure.

    Parameters
    ----------
    rn : ndarray
        2D single-read noise map in electrons.
    cds_noise : ndarray
        2D CDS noise map in DN. Used for consistency checks.
    n_good : ndarray
        2D number of valid samples per pixel.
    bad_rn : ndarray
        2D boolean mask; True indicates interpolated/excluded pixels.
    output_dir : str or Path
        Directory where the figure will be saved.
    filename : str
        Output figure filename.
    title : str
        Figure title.
    dpi : int
        Figure resolution.
    show : bool
        Display figure interactively.

    Returns
    -------
    Path
        Saved figure path.
    """

    rn = np.asarray(rn, dtype=float)
    cds_noise = np.asarray(cds_noise, dtype=float)
    n_good = np.asarray(n_good)
    bad_rn = np.asarray(bad_rn, dtype=bool)

    if rn.ndim != 2:
        raise ValueError("Read-noise map must be 2D.")

    if any(arr.shape != rn.shape for arr in
           (cds_noise, n_good, bad_rn)):
        raise ValueError("All input arrays must have identical shapes.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    savepath = output_dir / filename

    # Measured, physically valid pixels only
    valid = (
        np.isfinite(rn)
        & (rn > 0)
        & (~bad_rn)
        & (n_good >= 2)
    )

    if not np.any(valid):
        raise ValueError(
            "No valid measured read-noise pixels available."
        )

    values = rn[valid]

    median_rn = np.median(values)
    p5, p95 = np.percentile(values, [5, 95])
    vmin, vmax = np.percentile(values, [1, 99])

    if vmax <= vmin:
        vmax = vmin + max(abs(vmin) * 0.01, 1e-6)

    bad_fraction = 100.0 * np.mean(bad_rn)

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10),
        constrained_layout=True
    )

    fig.suptitle(title, fontsize=16, fontweight="bold")

    # --------------------------------------------------
    # Panel 1: Read-noise spatial map
    # --------------------------------------------------
    ax = axes[0, 0]

    im = ax.imshow(
        rn,
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    fig.colorbar(
        im, ax=ax,
        label="Single-read noise (DN)",
        fraction=0.046,
        pad=0.04,
    )

    ax.set_title("Read-Noise Map")
    ax.set_xlabel("Detector X (pixel)")
    ax.set_ylabel("Detector Y (pixel)")

    # --------------------------------------------------
    # Panel 2: Read-noise distribution
    # --------------------------------------------------
    ax = axes[0, 1]

    ax.hist(
        values,
        bins=100,
        range=(p5, p95),
        histtype="stepfilled",
        alpha=0.7,
        color="steelblue",
    )

    ax.axvline(
        median_rn, color="red", linestyle="--",
        linewidth=1.8,
        label=f"Median = {median_rn:.2f} e⁻"
    )

    ax.axvline(
        p5, color="black", linestyle=":",
        label=f"P5 = {p5:.2f} e⁻"
    )

    ax.axvline(
        p95, color="black", linestyle=":",
        label=f"P95 = {p95:.2f} e⁻"
    )

    ax.set_title("Read-Noise Distribution (Measured Pixels)")
    ax.set_xlabel("Single-read noise (DN)")
    ax.set_ylabel("Number of pixels")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # --------------------------------------------------
    # Panel 3: Number of valid samples
    # --------------------------------------------------
    ax = axes[1, 0]

    im = ax.imshow(
        n_good,
        origin="lower",
        cmap="cividis",
        interpolation="nearest",
        vmin=0,
        vmax=max(int(np.max(n_good)), 1),
    )

    fig.colorbar(
        im, ax=ax,
        label="Valid samples",
        fraction=0.046,
        pad=0.04,
    )

    ax.set_title(
        f"Valid Samples (Median = {np.median(n_good):.0f})"
    )
    ax.set_xlabel("Detector X (pixel)")
    ax.set_ylabel("Detector Y (pixel)")

    # --------------------------------------------------
    # Panel 4: Bad/interpolated pixel mask
    # --------------------------------------------------
    ax = axes[1, 1]

    cmap = ListedColormap(["#243746", "#e76f51"])

    im = ax.imshow(
        bad_rn.astype(int),
        origin="lower",
        cmap=cmap,
        vmin=-0.5,
        vmax=1.5,
        interpolation="nearest",
    )

    cbar = fig.colorbar(
        im, ax=ax,
        ticks=[0, 1],
        fraction=0.046,
        pad=0.04,
    )
    cbar.ax.set_yticklabels(["Valid", "Interpolated / Bad"])

    ax.set_title(
        f"Bad / Interpolated Pixels ({bad_fraction:.3f}%)"
    )
    ax.set_xlabel("Detector X (pixel)")
    ax.set_ylabel("Detector Y (pixel)")

    # --------------------------------------------------
    # Save
    # --------------------------------------------------
    fig.savefig(
        savepath,
        dpi=dpi,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return savepath















