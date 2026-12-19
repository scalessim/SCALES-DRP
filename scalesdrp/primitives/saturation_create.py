"""
Automatic per-pixel saturation-threshold estimation

The detector is processed in row blocks. Input ramps should have shape
(n_ramps, n_reads, nrows, nx). Currently the input is ACN and 1/f corrected.
The main output maps have shape (nrows, nx), 2D saturation map
"""
import argparse
import warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
# ======================================================================
# Saturation-quality DQ flags
# ======================================================================

SAT_DQ = {
    "NONFINITE":             np.uint32(1 << 0),
    "LOW_REFERENCE_DIFF":    np.uint32(1 << 1),
    "NO_SATURATION_FOUND":   np.uint32(1 << 2),
    "FALLBACK_USED":         np.uint32(1 << 3),
    "SATURATION_TOO_LOW":    np.uint32(1 << 4),
    "SATURATION_TOO_HIGH":   np.uint32(1 << 5),
    "LOW_CONFIDENCE":        np.uint32(1 << 6),
    "TOO_FEW_VALID_RAMPS":   np.uint32(1 << 7),
    "EARLY_SATURATION":      np.uint32(1 << 8),
    "INCONSISTENT_RAMPS":    np.uint32(1 << 9),
    "NEIGHBOR_FILL_USED":    np.uint32(1 << 10),
    "GLOBAL_FILL_USED":      np.uint32(1 << 11),
}

def first_sustained_true(condition, window=3):
    """
    Find the first index where a condition is True for a sustained window.
    Three consecutive difference two be True
    Parameters
    ----------
    condition : ndarray of bool
        Boolean array with shape

            (..., n_differences)

        The last axis is interpreted as the ramp-difference axis.

    window : int, optional
        Number of consecutive True values required.

    Returns
    -------
    first_index : ndarray of int32
        First index where the sustained condition begins.

        Shape is ``condition.shape[:-1]``.

        A value of -1 means no sustained sequence was found.

    detected : ndarray of bool
        True where a sustained sequence was found.
    """

    condition = np.asarray(condition, dtype=bool)

    if condition.ndim < 1:
        raise ValueError("condition must have at least one dimension.")

    window = int(window)

    if window < 1:
        raise ValueError("window must be at least 1.")

    ndiff = condition.shape[-1]

    if ndiff < window: #if the number of difference in less than the window size,
        #detection is not possible
        output_shape = condition.shape[:-1]

        return (
            np.full(output_shape, -1, dtype=np.int32), #-1 for every first index
            np.zeros(output_shape, dtype=bool),
        )

    #create a array filled with True
    sustained = np.ones(
        condition.shape[:-1] + (ndiff - window + 1,),
        dtype=bool,
    )

    for offset in range(window):
        sustained &= condition[..., offset:offset + ndiff - window + 1]

    detected = np.any(sustained, axis=-1) #return true if one valid sustained window exist

    #return the index of the first maximum value
    #if the entire sequence is False, np.argmax() still returns 0
    first_index = np.argmax(sustained, axis=-1).astype(np.int32)

    #For elements where no sustained window was found,
    #the misleading 0 returned by argmax() is replaced with -1.
    first_index = np.where(detected, first_index, -1).astype(np.int32)

    #returns the difference index and detected=True or False
    return first_index, detected

def estimate_reference_difference(
    differences,
    *,
    start_difference=1,
    n_reference_differences=10,
    minimum_valid=3,
):
    """
    Estimate the normal early-ramp difference for every ramp and pixel.

    Parameters
    ----------
    differences : ndarray
        Ramp differences with shape

            (n_ramps, n_differences, nrows, nx)

    start_difference : int, optional
        First ramp-difference index used for estimating the linear signal.

        Setting this to 1 skips the first difference, which may contain
        reset-related behavior.

    n_reference_differences : int, optional
        Maximum number of early differences used.

    minimum_valid : int, optional
        Minimum number of finite differences required.

    Returns
    -------
    reference_difference : ndarray
        Per-ramp, per-pixel early-ramp reference difference with shape

            (n_ramps, nrows, nx)

    n_valid_reference : ndarray
        Number of finite early differences used, with shape

            (n_ramps, nrows, nx)
    """

    differences = np.asarray(differences)

    if differences.ndim != 4:
        raise ValueError(
            "differences must have shape "
            "(n_ramps, n_differences, nrows, nx)."
        )

    if minimum_valid < 1:
        raise ValueError("minimum_valid must be positive.")
    ndiff = differences.shape[1]

    start_difference = int(start_difference)
    n_reference_differences = int(n_reference_differences)
    minimum_valid = int(minimum_valid)

    if start_difference < 0:
        raise ValueError("start_difference must be non-negative.")

    if n_reference_differences < 1:
        raise ValueError(
            "n_reference_differences must be at least 1."
        )

    stop_difference = min(
        start_difference + n_reference_differences,
        ndiff,
    )

    if start_difference >= stop_difference:
        raise ValueError(
            "The requested reference-difference range is empty."
        )

    reference_region = differences[
        :,
        start_difference:stop_difference,
        :,
        :,
    ]

    #boolean array where True for finite values & False otherwise
    finite = np.isfinite(reference_region)

    #count usable differences
    n_valid_reference = np.sum(
        finite,
        axis=1,
        dtype=np.uint32,
    )

    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        reference_difference = np.nanmedian(
            np.where(finite, reference_region, np.nan),
            axis=1,
        )

    reference_difference[
        n_valid_reference < minimum_valid
    ] = np.nan
    #returns median early ramp difference & number fo finite sample used
    return reference_difference, n_valid_reference

def estimate_saturation_block(
    ramps,
    *,
    drop_fraction=0.85,
    sustained_window=3, 
    start_difference=1,
    n_reference_differences=10,
    minimum_reference_differences=3,
    minimum_reference_signal=1.0,
    minimum_saturation_dn=2000.0,
    maximum_saturation_dn=None,
    fallback_saturation_dn=None,
    minimum_valid_ramps=1,
    minimum_detected_ramps=3,
    search_after_reference=False,
    minimum_detection_fraction=0.5,
    maximum_ramp_scatter_fraction=0.10,
    skip_initial_reads=2,
):
    """Measure one block; no filling or fallback is performed here.

    Input shape: (ramps, reads, rows, columns), with equal read cadence.
    Defaults: 0.85 drop, three sustained differences, early reference indices
    1:11. Detection searches the whole ramp unless search_after_reference=True.
    Early hits are retained and flagged if their onset overlaps the reference
    interval or precedes skip_initial_reads. This does not prove the reference
    is linear; inspect early flagged ramps or shorten the reference interval.

    Absolute input DN at read k+1 is used when difference k first drops.
    Match calibration and science preprocessing, including linearity correction
    and pedestal convention. No reset-pedestal subtraction is performed.
    SAT_READ is the rounded median zero-based read index; SATURATION_RAW is
    independently the median DN. They need not represent the same ramp.
    NVALIDRAMPS counts usable references; NDETECTED counts finite hits.
    SAT_SCATTER is 1.4826*MAD, NaN for fewer than three hits. SAT_FRACTION
    is NaN without usable references. LOW_CONFIDENCE retains the measurement.
    fallback_saturation_dn is retained only to reject legacy block-level filling.
    """

    ramps = np.asarray(ramps)

    if ramps.ndim != 4:
        raise ValueError(
            "ramps must have shape "
            "(n_ramps, n_reads, nrows, nx)."
        )

    nramps, nreads, nrows, nx = ramps.shape

    if min(nrows, nx) < 1:
        raise ValueError("Spatial dimensions must be nonempty.")
    if minimum_valid_ramps < 1 or minimum_detected_ramps < 1:
        raise ValueError("Minimum ramp counts must be positive.")
    if minimum_reference_signal <= 0 or maximum_ramp_scatter_fraction < 0:
        raise ValueError("Reference signal must be positive; scatter limit nonnegative.")
    if skip_initial_reads < 0:
        raise ValueError("skip_initial_reads must be nonnegative.")
    if maximum_saturation_dn is not None and maximum_saturation_dn < minimum_saturation_dn:
        raise ValueError("Maximum saturation must be at least the minimum.")
    if fallback_saturation_dn is not None:
        raise ValueError("Apply fallback in finalize_saturation_map(), after assembling all blocks.")
    if nramps < 1:
        raise ValueError("At least one ramp is required.")

    if nreads < 3:
        raise ValueError(
            "At least three reads are required for saturation detection."
        )

    if not 0.0 < drop_fraction < 1.0:
        raise ValueError(
            "drop_fraction must be between 0 and 1."
        )

    if not 0.0 <= minimum_detection_fraction <= 1.0:
        raise ValueError(
            "minimum_detection_fraction must be between 0 and 1."
        )

    # --------------------------------------------------------------
    # Compute read-to-read differences
    # --------------------------------------------------------------

    differences = np.diff(
        ramps.astype(np.float32, copy=False),
        axis=1,
    )

    # --------------------------------------------------------------
    # Estimate normal early-ramp difference
    # --------------------------------------------------------------
    #for ramp and pixel:
    #reference_per_ramp contains the median early difference (n_ramps,nrows,nx),
    #n_reference_valid (n_ramps,nrows,nx) contains the number of finite early differences used.
    reference_per_ramp, n_reference_valid = (
        estimate_reference_difference(
            differences,
            start_difference=start_difference,
            n_reference_differences=n_reference_differences,
            minimum_valid=minimum_reference_differences,
        )
    )
    #A reference estimate is usable only when both conditions are satisfied:
    valid_reference = (
        np.isfinite(reference_per_ramp)
        & (reference_per_ramp >= minimum_reference_signal)
    )

    # --------------------------------------------------------------
    # Identify sustained difference drops
    # --------------------------------------------------------------
    #add a new axis to position 1 (n_ramps,1,nrows,nx)
    threshold = (
        reference_per_ramp[:, None, :, :]
        * np.float32(drop_fraction)
    )

    finite_difference = np.isfinite(differences)
    #A sample becomes True only when all three conditions hold:
    below_threshold = (
        finite_difference
        & valid_reference[:, None, :, :]
        & (differences < threshold)
    )

    reference_stop = min(start_difference + n_reference_differences, nreads - 1)
    # Keep early detections by default for diagnostics. Optionally search only
    # after the reference interval; short ramps then legitimately yield no hit.
    if search_after_reference:
        below_threshold[:, :reference_stop] = False

    # Move the difference axis to the end because first_sustained_true()
    # expects the search axis to be last.
    #(n_ramps, n_differences, nrows, nx) ==> (n_ramps, nrows, nx, n_differences)
    below_threshold_last = np.moveaxis(
        below_threshold,
        1,
        -1,
    )

    #This searches for the first sequence of sustained_window consecutive low differences.
    first_difference_index, detected = first_sustained_true(
        below_threshold_last,
        window=sustained_window,
    )

    # Therefore the corresponding first affected read is k + 1.
    #convert difference index to read index
    saturation_read_per_ramp = np.where(
        detected,
        first_difference_index + 1,
        -1,
    ).astype(np.int32)

    # --------------------------------------------------------------
    # Extract signal value at first saturated read
    # --------------------------------------------------------------
    #Pixels without a detection have index -1, after temporarly asigned to 0 here.
    safe_read_index = np.clip(
        saturation_read_per_ramp,
        0,
        nreads - 1,
    )
    #(nramps,nrows,nx)
    saturation_per_ramp = np.take_along_axis(
        ramps,
        safe_read_index[:, None, :, :],
        axis=1,
    )[:, 0, :, :].astype(np.float32, copy=False)
    #pixels without valid detection assigned with temporary NaN values.
    saturation_per_ramp[~detected] = np.nan

    # --------------------------------------------------------------
    # Combine ramps & count valid detection and valid ramps
    # --------------------------------------------------------------

    detected_and_finite = (
        detected
        & np.isfinite(saturation_per_ramp)
    )
    #Counts how many ramps detected finite saturation for each pixel.
    n_detected = np.sum(
        detected_and_finite,
        axis=0,
        dtype=np.uint32,
    )
    #Counts how many ramps had a usable early-ramp reference difference for each pixel.
    n_valid_ramps = np.sum(
        valid_reference,
        axis=0,
        dtype=np.uint32,
    )
    #Combines the ramp-specific saturation DN estimates using the median.
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        saturation = np.nanmedian(
            saturation_per_ramp,
            axis=0,
        ).astype(np.float32)
        #This first creates an array where invalid reference values are replaced with NaN.
        #Then it calculates the median reference difference across ramps.
        reference_difference = np.nanmedian(
            np.where(
                valid_reference,
                reference_per_ramp,
                np.nan,
            ),
            axis=0,
        ).astype(np.float32)
        
        #This calculates the median saturation-read index
        #across the ramps that actually detected saturation.
        saturation_read_float = np.nanmedian(
            np.where(
                detected,
                saturation_read_per_ramp.astype(np.float32),
                np.nan,
            ),
            axis=0,
        )
    #Creates the final two-dimensional saturation-read map with -1 ==> no valid median detected.
    saturation_read = np.full(
        (nrows, nx),
        -1,
        dtype=np.int32,
    )
    #Identifies pixels where at least one valid saturation-read estimate exists.
    valid_read_median = np.isfinite(saturation_read_float)

    saturation_read[valid_read_median] = np.rint(
        saturation_read_float[valid_read_median]
    ).astype(np.int32)

    # --------------------------------------------------------------
    # Robust ramp-to-ramp scatter
    # --------------------------------------------------------------
    #Calculates the median saturation value but retains the ramp axis as a length-one dimension.
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        sat_median_expanded = np.nanmedian(
            saturation_per_ramp,
            axis=0,
            keepdims=True,
        )
        #calculate MAD
        saturation_mad = np.nanmedian(
            np.abs(
                saturation_per_ramp
                - sat_median_expanded
            ),
            axis=0,
        )

    saturation_scatter = (1.4826 * saturation_mad).astype(np.float32)
    saturation_scatter[n_detected < 3] = np.nan
    #saturation fraction map initialized
    saturation_fraction = np.full((nrows, nx), np.nan, dtype=np.float32)

    valid_denominator = n_valid_ramps > 0

    saturation_fraction[valid_denominator] = (
        n_detected[valid_denominator]
        / n_valid_ramps[valid_denominator]
    )

    # --------------------------------------------------------------
    # Build saturation-quality map
    # --------------------------------------------------------------

    sat_quality = np.zeros(
        (nrows, nx),
        dtype=np.uint32,
    )

    # Retain the unfiltered reference median: filtering first makes LOW_REFERENCE_DIFF unreachable.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        reference_difference = np.nanmedian(reference_per_ramp, axis=0).astype(np.float32)
    no_finite_reference = ~np.isfinite(reference_difference)

    sat_quality[no_finite_reference | ~np.isfinite(saturation)] |= SAT_DQ["NONFINITE"]

    low_reference = (
        np.isfinite(reference_difference)
        & (reference_difference < minimum_reference_signal)
    )

    sat_quality[low_reference] |= SAT_DQ["LOW_REFERENCE_DIFF"]

    too_few_valid_ramps = (
        n_valid_ramps < minimum_valid_ramps
    )

    sat_quality[too_few_valid_ramps] |= (
        SAT_DQ["TOO_FEW_VALID_RAMPS"]
    )

    no_saturation = n_detected == 0

    sat_quality[no_saturation] |= (
        SAT_DQ["NO_SATURATION_FOUND"]
    )

    low_confidence = (
        (n_valid_ramps > 0)
        & (
            saturation_fraction
            < minimum_detection_fraction
        )
    )

    sat_quality[low_confidence | (n_detected < minimum_detected_ramps)] |= SAT_DQ["LOW_CONFIDENCE"]

    too_low = (
        np.isfinite(saturation)
        & (saturation < minimum_saturation_dn)
    )

    sat_quality[too_low] |= SAT_DQ["SATURATION_TOO_LOW"]

    if maximum_saturation_dn is not None:
        too_high = (
            np.isfinite(saturation)
            & (saturation > maximum_saturation_dn)
        )

        sat_quality[too_high] |= SAT_DQ["SATURATION_TOO_HIGH"]

    early_saturation = np.any(
        detected_and_finite & ((saturation_read_per_ramp < skip_initial_reads)
                              | (first_difference_index < reference_stop)), axis=0)

    sat_quality[early_saturation] |= SAT_DQ["EARLY_SATURATION"]

    valid_scatter_test = (
        np.isfinite(saturation)
        & np.isfinite(saturation_scatter)
        & (np.abs(saturation) > 0)
    )

    relative_scatter = np.full(
        (nrows, nx),
        np.nan,
        dtype=np.float32,
    )

    relative_scatter[valid_scatter_test] = (
        saturation_scatter[valid_scatter_test]
        / np.abs(saturation[valid_scatter_test])
    )

    inconsistent_ramps = (
        valid_scatter_test
        & (
            relative_scatter
            > maximum_ramp_scatter_fraction
        )
    )

    sat_quality[inconsistent_ramps] |= (
        SAT_DQ["INCONSISTENT_RAMPS"]
    )

    # Block output is measurement-only. Interpolate once on the full detector.
    return {
        "SATURATION": saturation.copy(),
        "SATURATION_RAW": saturation,
        "SAT_QUALITY": sat_quality,
        "SAT_READ": saturation_read,
        "REF_DIFF": reference_difference,
        "NDETECTED": n_detected,
        "NVALIDRAMPS": n_valid_ramps,
        "SAT_SCATTER": saturation_scatter,
        "SAT_FRACTION": saturation_fraction,
        "SATURATION_PER_RAMP": saturation_per_ramp,
        "SAT_READ_PER_RAMP": saturation_read_per_ramp,
        "REFERENCE_PER_RAMP": reference_per_ramp,
        "N_REFERENCE_VALID": n_reference_valid,

    }

def fill_invalid_saturation_neighbors(
    saturation,
    *,
    minimum_saturation_dn=None,
    maximum_saturation_dn=None,
    maximum_iterations=5,
    final_fallback=None,
    invalid_mask=None,
):
    """Fill rejected/missing pixels from synchronous eight-neighbor medians.

    maximum_iterations=5 limits propagation to five Chebyshev pixels. None
    permits detector-wide propagation. No edge wrapping occurs. invalid_mask
    excludes flagged seeds. final_fallback=None leaves unresolved NaNs;
    'median' uses ORIGINAL accepted measurements, or supply a finite scalar.
    Returns (filled, neighbor_filled, global_filled, originally_invalid).
    No valid seeds is allowed with None/scalar fallback; median fallback raises.
    """

    filled = np.asarray(saturation, dtype=np.float32).copy()

    if filled.ndim != 2:
        raise ValueError("saturation must be a two-dimensional array.")

    valid = np.isfinite(filled)

    if minimum_saturation_dn is not None:
        valid &= filled >= float(minimum_saturation_dn)

    if maximum_saturation_dn is not None:
        valid &= filled <= float(maximum_saturation_dn)

    originally_invalid = ~valid

    if minimum_saturation_dn is not None and maximum_saturation_dn is not None:
        if maximum_saturation_dn < minimum_saturation_dn:
            raise ValueError("Invalid saturation limits.")
    if invalid_mask is not None:
        invalid_mask = np.asarray(invalid_mask, dtype=bool)
        if invalid_mask.shape != filled.shape:
            raise ValueError("invalid_mask must match saturation shape.")
        valid &= ~invalid_mask
    originally_invalid = ~valid
    original_seeds = filled[valid].copy()

    # Remove invalid and unrealistic seed values before interpolation.
    filled[~valid] = np.nan

    neighbor_filled = np.zeros(filled.shape, dtype=bool)
    global_filled = np.zeros(filled.shape, dtype=bool)

    if maximum_iterations is None:
        maximum_iterations = max(filled.shape)
    else:
        maximum_iterations = int(maximum_iterations)

        if maximum_iterations < 0:
            raise ValueError(
                "maximum_iterations must be non-negative or None."
            )

    def shift_with_nan(array, dy, dx):
        """Shift a 2-D array without wrapping across detector edges."""

        shifted = np.full(
            array.shape,
            np.nan,
            dtype=np.float32,
        )

        ny, nx = array.shape

        source_y0 = max(0, -dy)
        source_y1 = min(ny, ny - dy)
        source_x0 = max(0, -dx)
        source_x1 = min(nx, nx - dx)

        target_y0 = max(0, dy)
        target_y1 = min(ny, ny + dy)
        target_x0 = max(0, dx)
        target_x1 = min(nx, nx + dx)

        shifted[
            target_y0:target_y1,
            target_x0:target_x1,
        ] = array[
            source_y0:source_y1,
            source_x0:source_x1,
        ]

        return shifted

    neighbor_offsets = (
        (-1, -1),
        (-1,  0),
        (-1,  1),
        ( 0, -1),
        ( 0,  1),
        ( 1, -1),
        ( 1,  0),
        ( 1,  1),
    )

    for _ in range(maximum_iterations):
        unresolved = ~np.isfinite(filled)

        if not np.any(unresolved):
            break

        neighbor_stack = np.stack(
            [
                shift_with_nan(filled, dy, dx)
                for dy, dx in neighbor_offsets
            ],
            axis=0,
        )

        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            neighbor_median = np.nanmedian(
                neighbor_stack,
                axis=0,
            )

        can_fill = (
            unresolved
            & np.isfinite(neighbor_median)
        )

        if not np.any(can_fill):
            break

        filled[can_fill] = neighbor_median[can_fill]
        neighbor_filled[can_fill] = True

    # Catch any large isolated region that could not be reached.
    unresolved = ~np.isfinite(filled)

    if np.any(unresolved) and final_fallback is not None:
        valid_values = original_seeds

        if isinstance(final_fallback, str):
            if final_fallback.lower() != "median":
                raise ValueError(
                    "final_fallback must be 'median', a scalar, or None."
                )

            if valid_values.size == 0:
                raise ValueError("Cannot use median fallback without valid measured seeds.")
            fallback_value = float(np.median(valid_values))
        else:
            fallback_value = float(final_fallback)

        if not np.isfinite(fallback_value):
            raise ValueError(
                "The final saturation fallback must be finite."
            )

        if (
            minimum_saturation_dn is not None
            and fallback_value < minimum_saturation_dn
        ):
            fallback_value = float(minimum_saturation_dn)

        if (
            maximum_saturation_dn is not None
            and fallback_value > maximum_saturation_dn
        ):
            fallback_value = float(maximum_saturation_dn)

        filled[unresolved] = np.float32(fallback_value)
        global_filled[unresolved] = True

    # Final safety clipping.
    if minimum_saturation_dn is not None:
        filled = np.maximum(
            filled,
            np.float32(minimum_saturation_dn),
        )

    if maximum_saturation_dn is not None:
        filled = np.minimum(
            filled,
            np.float32(maximum_saturation_dn),
        )

    return (
        filled.astype(np.float32, copy=False),
        neighbor_filled,
        global_filled,
        originally_invalid,
    )


# Severe measurement flags excluded from interpolation seeds. Low-confidence
# measurements are retained by default; set reject_low_confidence=True to omit.
DEFAULT_REJECT_FLAGS = int(
    SAT_DQ['SATURATION_TOO_LOW'] | SAT_DQ['SATURATION_TOO_HIGH']
    | SAT_DQ['EARLY_SATURATION'] | SAT_DQ['INCONSISTENT_RAMPS']
    | SAT_DQ['TOO_FEW_VALID_RAMPS']
)
MAP_KEYS = ('SATURATION_RAW', 'SAT_QUALITY', 'SAT_READ', 'REF_DIFF',
            'NDETECTED', 'NVALIDRAMPS', 'SAT_SCATTER', 'SAT_FRACTION')


def finalize_saturation_map(products, *, minimum_saturation_dn=2000.0,
                            maximum_saturation_dn=None, maximum_iterations=5,
                            final_fallback=None, reject_flags=DEFAULT_REJECT_FLAGS,
                            reject_low_confidence=False):
    """Return full-detector products with quality-aware filling and intact raw data.

    SAT_REJECTED marks measurements excluded before interpolation; SAT_UNRESOLVED
    identifies final NaNs. Original DQ bits survive filling. Diagnostics always
    describe measurements, never interpolated values. Call once after assembly.
    """
    result = {key: np.array(value, copy=True) for key, value in products.items()}
    raw = result['SATURATION_RAW']
    quality = result['SAT_QUALITY']
    if raw.ndim != 2 or quality.shape != raw.shape:
        raise ValueError('Raw saturation and quality must have matching 2-D shapes.')
    if reject_low_confidence:
        reject_flags |= int(SAT_DQ['LOW_CONFIDENCE'])
    invalid = (quality & np.uint32(reject_flags)) != 0
    filled, neighbors, global_fill, rejected = fill_invalid_saturation_neighbors(
        raw, minimum_saturation_dn=minimum_saturation_dn,
        maximum_saturation_dn=maximum_saturation_dn,
        maximum_iterations=maximum_iterations, final_fallback=final_fallback,
        invalid_mask=invalid)
    quality[neighbors] |= SAT_DQ['FALLBACK_USED'] | SAT_DQ['NEIGHBOR_FILL_USED']
    quality[global_fill] |= SAT_DQ['FALLBACK_USED'] | SAT_DQ['GLOBAL_FILL_USED']
    result.update(SATURATION=filled, SAT_NEIGHBOR_FILLED=neighbors,
                  SAT_GLOBAL_FILLED=global_fill, SAT_ORIGINALLY_INVALID=rejected,
                  SAT_REJECTED=rejected, SAT_UNRESOLVED=~np.isfinite(filled))
    return result


def write_saturation_fits(
    products, output, *, header=None, filenames=None, camera=None,
    mclock=None, exptime=None, calibration_options=None, overwrite=False,
):
    """Write maps, quality diagnostics and calibration metadata.

    calibration_options accepts the same estimation/filling settings used in
    create_saturation_map(). Pass your actual options when changing defaults.
    Existing header cards are preserved unless explicitly overridden here.
    filenames supplies NCOMBINE and input-file history. No ramps are reprocessed.
    """
    primary_header = fits.Header() if header is None else header.copy()
    options = dict(calibration_options or {})
    cards = {
        'drop_fraction': ('SATDROP', 0.85, 'Fractional difference threshold'),
        'sustained_window': ('SATWIN', 3, 'Number of sustained low differences'),
        'start_difference': ('REFSTRT', 1, 'First reference difference; zero-based'),
        'n_reference_differences': ('NREFDIFF', 10, 'Maximum reference differences'),
        'minimum_reference_differences': ('MINREF', 3, 'Minimum finite reference differences'),
        'minimum_reference_signal': ('MINRSIG', 1.0, 'Minimum usable reference difference DN'),
        'minimum_saturation_dn': ('MINSAT', 2000.0, 'Minimum accepted saturation DN'),
        'maximum_saturation_dn': ('MAXSAT', None, 'Upper saturation limit DN; NONE if unset'),
        'minimum_valid_ramps': ('MINRAMPS', 1, 'Minimum ramps with usable references'),
        'minimum_detected_ramps': ('MINDET', 3, 'Minimum detections for confidence'),
        'minimum_detection_fraction': ('SATFRMIN', 0.5, 'Minimum saturation detection fraction'),
        'maximum_ramp_scatter_fraction': ('SATSCMAX', 0.10, 'Maximum relative robust ramp scatter'),
        'skip_initial_reads': ('SKIPRD', 2, 'Early saturation read threshold'),
        'search_after_reference': ('SRCHREF', False, 'Search only after reference interval'),
        'maximum_iterations': ('FILLITER', 5, 'Maximum neighbor-fill iterations'),
        'fallback_saturation_dn': ('FALLBACK', None, 'Global fallback DN, MEDIAN or NONE'),
        'reject_low_confidence': ('REJLOW', False, 'Reject low-confidence measurements'),
        'block_rows': ('BLKROWS', 32, 'Rows processed per measurement block'),
    }
    unknown = set(options) - set(cards)
    if unknown:
        raise ValueError(f'Unknown calibration options: {sorted(unknown)}')
    for name, (keyword, default, comment) in cards.items():
        if name in options or keyword not in primary_header:
            value = options.get(name, default)
            if value is None:
                value = -1 if name == 'maximum_iterations' else 'NONE'
            elif name == 'fallback_saturation_dn' and isinstance(value, str):
                value = value.upper()
            primary_header[keyword] = (value, comment)
    primary_header['CALTYPE'] = ('SATURATION', 'Calibration product type')
    primary_header['SATCONV'] = ('ABSOLUTE', 'Input DN; no pedestal subtraction')
    for keyword, value in (('CAMERA', camera), ('MCLOCK', mclock), ('EXPTIME', exptime)):
        if value is not None:
            primary_header[keyword] = value
    if filenames is not None:
        filenames = list(filenames)
        primary_header['NCOMBINE'] = (len(filenames), 'Number of L11 ramps used')
        primary_header.add_history(f'Combined {len(filenames)} L11 ramps')
        for filename in filenames:
            primary_header.add_history(f'Input: {filename}')
    elif 'NCOMBINE' not in primary_header and 'SATURATION_PER_RAMP' in products:
        primary_header['NCOMBINE'] = (products['SATURATION_PER_RAMP'].shape[0],
                                     'Number of L11 ramps used')
    for line in (
        'SCALES detector saturation map created from L11 ramps',
        'SATURATION_RAW preserves measurements before rejection and filling',
        'Quality-aware neighbor filling performed on the full detector',
        'Original quality flags retained after filling',
        'Early flags include detections within the reference interval',
        'SAT_READ and SATURATION_RAW are independent median summaries',
        'SAT_SCATTER is NaN for fewer than three detections',
    ):
        primary_header.add_history(line)
    # Add input-preprocessing history in the supplied header: it is not inferred.
    extensions = [
        ('SATURATION', 'SATURATION', np.float32),
        ('SATURATION_RAW', 'SATURATION_RAW', np.float32),
        ('SAT_READ', 'SAT_READ', np.int32),
        ('SAT_QUALITY', 'SAT_QUALITY', np.uint32),
        ('REF_DIFF', 'REF_DIFF', np.float32),
        ('NDETECTED', 'NDETECTED', np.uint32),
        ('NVALIDRAMPS', 'NVALIDRAMP', np.uint32),
        ('SAT_SCATTER', 'SATSCAT', np.float32),
        ('SAT_FRACTION', 'SATFRAC', np.float32),
        ('SAT_ORIGINALLY_INVALID', 'ORIGINVAL', np.uint8),
        ('SAT_NEIGHBOR_FILLED', 'NEIGHFILL', np.uint8),
        ('SAT_GLOBAL_FILLED', 'GLOBALFILL', np.uint8),
        ('SAT_UNRESOLVED', 'UNRESOLV', np.uint8),
    ]
    shape = np.asarray(products['SATURATION']).shape
    if len(shape) != 2:
        raise ValueError('SATURATION must be a two-dimensional map.')
    hdus = [fits.PrimaryHDU(header=primary_header)]
    for key, extension_name, dtype in extensions:
        value = np.asarray(products[key], dtype=dtype)
        if value.shape != shape:
            raise ValueError(f'{key} must have shape {shape}.')
        hdu = fits.ImageHDU(value, name=extension_name)
        if key in ('SATURATION', 'SATURATION_RAW', 'REF_DIFF', 'SAT_SCATTER'):
            hdu.header['BUNIT'] = 'DN'
        if key == 'SAT_READ':
            hdu.header['INDEX0'] = (True, 'Zero-based; -1 means no detection')
        hdus.append(hdu)
    names = list(SAT_DQ)
    hdus.append(fits.BinTableHDU.from_columns([
        fits.Column(name='FLAG', format='32A', array=names),
        fits.Column(name='VALUE', format='K', array=[int(SAT_DQ[n]) for n in names]),
    ], name='DQ_DEFINITIONS'))
    fits.HDUList(hdus).writeto(output, overwrite=overwrite, checksum=True)


def create_saturation_map(
    ramps,
    *,
    drop_fraction=0.85,
    sustained_window=3,
    start_difference=1,
    n_reference_differences=10,
    minimum_reference_differences=3,
    minimum_reference_signal=1.0,
    minimum_saturation_dn=2000.0,
    maximum_saturation_dn=None,
    fallback_saturation_dn=None,
    minimum_valid_ramps=1,
    minimum_detection_fraction=0.5,
    maximum_ramp_scatter_fraction=0.10,
    skip_initial_reads=2,
    minimum_detected_ramps=3,
    search_after_reference=False,
    block_rows=32,
    maximum_iterations=5,
    reject_low_confidence=False,
):
    """Create a full-detector map and return the input script's dictionary format.

    ramps has shape (n_ramps, n_reads, nrows, nx). Detection is processed in
    row blocks; interpolation runs only after all blocks are assembled.
    The same keys as the original estimate_saturation_block() are returned,
    plus SATURATION_RAW, SAT_REJECTED and SAT_UNRESOLVED. Per-ramp diagnostics
    have shape (n_ramps, nrows, nx); all other products have shape (nrows, nx).
    No file is written. Use write_saturation_fits(result, path) if desired.

    fallback_saturation_dn=None leaves unresolved pixels as NaN after bounded
    neighbor filling. Set it to a numeric DN value or 'median' to fill the rest.
    Raw measurements and their quality flags are preserved in every case.
    """
    ramps = np.asarray(ramps)
    if ramps.ndim != 4 or any(size < 1 for size in ramps.shape):
        raise ValueError('ramps must have nonempty shape (ramps, reads, rows, columns).')
    if not isinstance(block_rows, (int, np.integer)) or block_rows < 1:
        raise ValueError('block_rows must be a positive integer.')
    nramps, _, ny, nx = ramps.shape
    per_ramp_keys = ('SATURATION_PER_RAMP', 'SAT_READ_PER_RAMP',
                     'REFERENCE_PER_RAMP', 'N_REFERENCE_VALID')
    products = None
    for y0 in range(0, ny, block_rows):
        y1 = min(y0 + block_rows, ny)
        block = estimate_saturation_block(
            ramps[:, :, y0:y1, :],
            drop_fraction=drop_fraction, sustained_window=sustained_window,
            start_difference=start_difference,
            n_reference_differences=n_reference_differences,
            minimum_reference_differences=minimum_reference_differences,
            minimum_reference_signal=minimum_reference_signal,
            minimum_saturation_dn=minimum_saturation_dn,
            maximum_saturation_dn=maximum_saturation_dn,
            minimum_valid_ramps=minimum_valid_ramps,
            minimum_detection_fraction=minimum_detection_fraction,
            maximum_ramp_scatter_fraction=maximum_ramp_scatter_fraction,
            skip_initial_reads=skip_initial_reads,
            minimum_detected_ramps=minimum_detected_ramps,
            search_after_reference=search_after_reference)
        if products is None:
            products = {key: np.empty((ny, nx), dtype=block[key].dtype)
                        for key in MAP_KEYS}
            products.update({key: np.empty((nramps, ny, nx), dtype=block[key].dtype)
                             for key in per_ramp_keys})
        for key in MAP_KEYS:
            products[key][y0:y1, :] = block[key]
        for key in per_ramp_keys:
            products[key][:, y0:y1, :] = block[key]
    result = finalize_saturation_map(
        products, minimum_saturation_dn=minimum_saturation_dn,
        maximum_saturation_dn=maximum_saturation_dn,
        maximum_iterations=maximum_iterations,
        final_fallback=fallback_saturation_dn,
        reject_low_confidence=reject_low_confidence)
    return {
        'SATURATION': result['SATURATION'],
        'SAT_QUALITY': result['SAT_QUALITY'],
        'SAT_READ': result['SAT_READ'],
        'REF_DIFF': result['REF_DIFF'],
        'NDETECTED': result['NDETECTED'],
        'NVALIDRAMPS': result['NVALIDRAMPS'],
        'SAT_SCATTER': result['SAT_SCATTER'],
        'SAT_FRACTION': result['SAT_FRACTION'],
        'SATURATION_PER_RAMP': result['SATURATION_PER_RAMP'],
        'SAT_READ_PER_RAMP': result['SAT_READ_PER_RAMP'],
        'REFERENCE_PER_RAMP': result['REFERENCE_PER_RAMP'],
        'N_REFERENCE_VALID': result['N_REFERENCE_VALID'],
        'SAT_NEIGHBOR_FILLED': result['SAT_NEIGHBOR_FILLED'],
        'SAT_GLOBAL_FILLED': result['SAT_GLOBAL_FILLED'],
        'SAT_ORIGINALLY_INVALID': result['SAT_ORIGINALLY_INVALID'],
        'SATURATION_RAW': result['SATURATION_RAW'],
        'SAT_REJECTED': result['SAT_REJECTED'],
        'SAT_UNRESOLVED': result['SAT_UNRESOLVED'],
    }


def create_saturation_map_from_fits(input_files, output=None, *, extension=0, block_rows=32,
                          overwrite=False, maximum_iterations=5, final_fallback=None,
                          reject_low_confidence=False, **estimator_options):
    """Read FITS cubes (reads, rows, columns), process blocks, then fill globally.

    All cubes must share shape, read cadence, detector configuration, units and
    preprocessing; shape is checked here, other properties must be checked by
    the caller. FITS section reads support scaled integer images. Only one row
    block of all input cubes is loaded at a time. No per-ramp cubes are saved.
    """
    from contextlib import ExitStack
    paths = [Path(p) for p in input_files]
    if not paths or block_rows < 1:
        raise ValueError('Provide input files and a positive block_rows.')
    with ExitStack() as stack:
        cubes = [stack.enter_context(fits.open(p, memmap=False))[extension] for p in paths]
        shape = cubes[0].shape
        if len(shape) != 3 or any(c.shape != shape for c in cubes):
            raise ValueError('All FITS cubes must share shape (reads, rows, columns).')
        _, ny, nx = shape
        products = None
        for y0 in range(0, ny, block_rows):
            y1 = min(y0 + block_rows, ny)
            ramps = np.stack([np.asarray(c.section[:, y0:y1, :], dtype=np.float32)
                              for c in cubes])
            block = estimate_saturation_block(ramps, **estimator_options)
            if products is None:
                products = {k: np.empty((ny, nx), dtype=block[k].dtype) for k in MAP_KEYS}
            for key in MAP_KEYS:
                products[key][y0:y1] = block[key]
            print(f'Saturation measurements: rows {y0}:{y1} / {ny}', flush=True)
    result = finalize_saturation_map(
        products, minimum_saturation_dn=estimator_options.get('minimum_saturation_dn', 2000.),
        maximum_saturation_dn=estimator_options.get('maximum_saturation_dn'),
        maximum_iterations=maximum_iterations, final_fallback=final_fallback,
        reject_low_confidence=reject_low_confidence)
    if output is not None:
        header = fits.Header()
        header['DROPFRC'] = estimator_options.get('drop_fraction', 0.85)
        header['SUSTWIN'] = estimator_options.get('sustained_window', 3)
        header['NRAMPS'] = len(paths)
        header['FILLITER'] = -1 if maximum_iterations is None else maximum_iterations
        header['FALLBACK'] = str(final_fallback)
        header['REJFLAGS'] = DEFAULT_REJECT_FLAGS | (int(SAT_DQ['LOW_CONFIDENCE']) if reject_low_confidence else 0)
        for key, value in estimator_options.items():
            header.add_history(f'{key}={value}')
        for path in paths:
            header.add_history(f'Input: {path}')
        writer_options = dict(estimator_options)
        writer_options.update(block_rows=block_rows, maximum_iterations=maximum_iterations,
                              fallback_saturation_dn=final_fallback,
                              reject_low_confidence=reject_low_confidence)
        write_saturation_fits(result, output, header=header, filenames=paths,
                              calibration_options=writer_options, overwrite=overwrite)
    return result

#################################################################
# ======================================================================
# Plateau saturation estimation + complete cutoff validation
# ======================================================================
# Append this section to saturation_create.py. The existing response-drop
# routines remain unchanged. Requires numpy, scipy, astropy and matplotlib.
# The module already imports numpy as np, warnings, Path and astropy.io.fits.
#
# Public routines:
#   measure_plateau_block()                 one ramp/row block
#   aggregate_plateaus()                     repeated ramp QC
#   validate_and_fill_saturation()          independent validation/filling
#   finalize_plateau_saturation_map()        preserves measurement diagnostics
#   create_saturation_map_plateau()          4-D arrays / sequence of 3-D cubes
#   create_saturation_map_plateau_from_fits() memory-bounded FITS processing
#   write_plateau_saturation_fits()          compatible FITS extensions
#   compare_plateau_to_legacy()              original measured pixels only
#   plot_plateau_saturation()                diagnostic maps and distributions
#
# Cutoffs are absolute DN. Match calibration and threshold-comparison domains.
# A measured DN plateau is an empirical saturation proxy, not charge full well.

import warnings
from pathlib import Path
import numpy as np

def _plateau_nanmedian(a, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _plateau_finite(a):
    return np.where(np.isfinite(a), a, np.nan)


# Bits shared with saturation_create.py where the meanings agree.
PLATEAU_DQ = {'NO_PLATEAU': 1 << 2, 'TOO_LOW': 1 << 4, 'TOO_HIGH': 1 << 5,
      'LOW_CONFIDENCE': 1 << 6, 'TOO_FEW_RAMPS': 1 << 7,
      'INCONSISTENT_RAMPS': 1 << 9}


def measure_plateau_block(cube, *, read_noise_dn=0.0, fraction=0.95,
                          skip_initial_reads=2, reference_diffs=10,
                          tail_reads=8, plateau_fraction=0.05,
                          minimum_reference_dn=1.0, min_reference_snr=3.0,
                          reference_mad_fraction=0.25, noise_sigma=4.0,
                          minimum_rise_dn=2000.0, minimum_cutoff_dn=2000.0,
                          maximum_cutoff_dn=None):
    """Measure one ramp and block. Return 2-D maps; NaN means no accepted hit.

    Early reference differences estimate the unsaturated rate (DN/read);
    the early ramp intercept, extrapolated to read index zero, estimates
    the pedestal. The reference interval must precede saturation.

    Every terminal increment must be near zero, the fitted terminal trend
    must be small, and the plateau must be reached after a substantial
    positive rise. Reject terminal rollovers relative to earlier samples.
    Noise tolerance includes both relative rate and optional read noise
    (per-read sigma in DN, not CDS sigma). No assumption of zero pedestal.

    A ramp with NaNs in its terminal window is rejected for that pixel.
    The final tail rather than an isolated early flat stretch is used so
    a transient pause followed by further rise cannot qualify on its own.
    """
    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3 or min(cube.shape) < 1:
        raise ValueError('cube must have shape (reads, y, x)')
    if (not 0 < fraction <= 1 or not 0 < plateau_fraction < 1 or
            skip_initial_reads < 0 or reference_diffs < 3 or tail_reads < 6 or
            minimum_reference_dn <= 0 or min_reference_snr < 0 or
            reference_mad_fraction <= 0 or noise_sigma < 0 or
            minimum_rise_dn <= 0 or minimum_cutoff_dn <= 0 or
            not all(np.isfinite(v) for v in (minimum_reference_dn,
                    min_reference_snr, reference_mad_fraction, noise_sigma,
                    minimum_rise_dn, minimum_cutoff_dn)) or
            (maximum_cutoff_dn is not None and
             (not np.isfinite(maximum_cutoff_dn) or maximum_cutoff_dn < minimum_cutoff_dn))):
        raise ValueError('Invalid measurement parameters')
    n, ny, nx = cube.shape
    stop = skip_initial_reads + reference_diffs + 1
    if n < stop + tail_reads + 1:
        raise ValueError(f'Need at least {stop + tail_reads + 1} reads to separate reference and tail')
    rn = np.broadcast_to(np.asarray(read_noise_dn, dtype=np.float32), (ny, nx))
    noise_ok = np.isfinite(rn) & (rn >= 0)
    rn = np.where(noise_ok, rn, np.nan)
    ref_reads = _plateau_finite(cube[skip_initial_reads:stop])
    ref_diff = np.diff(ref_reads, axis=0)
    rate = _plateau_nanmedian(ref_diff)
    spread = 1.4826 * _plateau_nanmedian(np.abs(ref_diff - rate))
    ref_count = np.sum(np.isfinite(ref_diff), axis=0)
    ref_good = (noise_ok & np.isfinite(rate) & (rate >= minimum_reference_dn) &
                (rate >= min_reference_snr * np.sqrt(2.0) * rn) &
                (ref_count >= max(3, int(np.ceil(0.8 * reference_diffs)))) &
                (spread <= reference_mad_fraction * rate + np.sqrt(2.0) * rn) &
                (np.sum(ref_diff > 0, axis=0) >= int(np.ceil(0.7 * reference_diffs))))
    t_ref = np.arange(skip_initial_reads, stop, dtype=np.float32)[:, None, None]
    pedestal = _plateau_nanmedian(ref_reads - t_ref * rate)

    tail = _plateau_finite(cube[-tail_reads:])
    plateau = _plateau_nanmedian(tail)
    tail_diff = np.diff(tail, axis=0)
    relative_tol = plateau_fraction * rate
    diff_tol = np.maximum(relative_tol, noise_sigma * np.sqrt(2.0) * rn)
    # Least-squares tail slope, independent of a single last-read difference.
    t = np.arange(tail_reads, dtype=np.float32)
    t -= t.mean()
    tail_slope = np.sum(t[:, None, None] * (tail - plateau), axis=0) / np.sum(t*t)
    trend_tol = relative_tol + noise_sigma * rn / np.sqrt(np.sum(t*t))
    stable = (np.all(np.isfinite(tail), axis=0) &
              np.all(np.abs(tail_diff) <= diff_tol, axis=0) &
              (np.abs(tail_slope) <= trend_tol))
    rise = plateau - pedestal
    # An early interval that has already reached the tail cannot qualify.
    ref_end = _plateau_nanmedian(ref_reads[-3:])
    rise_ok = (np.isfinite(rise) & (rise >= minimum_rise_dn) &
               (plateau - ref_end >= 2 * np.maximum(rate, diff_tol)))
    # Reject overshoot/rollover: an earlier finite sample cannot be much
    # higher than the final plateau. Allow noise and a small rate increment.
    peak = np.full((ny, nx), -np.inf, dtype=np.float32)
    for read in cube[skip_initial_reads:]:
        np.maximum(peak, np.where(np.isfinite(read), read, -np.inf), out=peak)
    rollover_ok = peak <= plateau + np.maximum(rate, noise_sigma * rn)
    cutoff = pedestal + fraction * rise
    low = np.isfinite(cutoff) & (cutoff < minimum_cutoff_dn)
    high = (np.zeros_like(low) if maximum_cutoff_dn is None else
            (np.isfinite(cutoff) & (cutoff > maximum_cutoff_dn)))
    detected = ref_good & stable & rise_ok & rollover_ok & np.isfinite(cutoff) & ~low & ~high
    # First read at or above the actual fraction cutoff, zero-based.
    first = np.full((ny, nx), -1, np.int32)
    for i in range(skip_initial_reads, n):
        hit = detected & (first < 0) & np.isfinite(cube[i]) & (cube[i] >= cutoff)
        first[hit] = i
    detected &= (first >= 0)
    first[~detected] = -1

    def accepted(a):
        return np.where(detected, a, np.nan).astype(np.float32)

    return dict(cutoff=accepted(cutoff), plateau=accepted(plateau),
                pedestal=accepted(pedestal), rise=accepted(rise),
                rate=np.where(ref_good, rate, np.nan).astype(np.float32),
                tail_slope=accepted(tail_slope), first_read=first,
                valid_reference=ref_good, detected=detected,
                too_low=ref_good & stable & rise_ok & rollover_ok & low,
                too_high=ref_good & stable & rise_ok & rollover_ok & high)


def aggregate_plateaus(per_ramp, *, minimum_detected_ramps=3,
                       minimum_detection_fraction=0.5,
                       maximum_scatter_fraction=0.10):
    """Combine independent ramp detections, retaining raw measurement QC.

    Quality tests use the number of hits and robust scatter of the DN rise.
    Median cutoffs are computed per ramp before combination. Scatter is
    NaN with fewer than 3 hits; request >=3 for the default high-confidence map.
    """
    if (minimum_detected_ramps < 1 or not 0 <= minimum_detection_fraction <= 1
        or not np.isfinite(maximum_scatter_fraction) or maximum_scatter_fraction <= 0):
        raise ValueError('Invalid aggregation parameters')
    stack = lambda key: np.stack([m[key] for m in per_ramp], axis=0)
    nvalid = np.sum(stack('valid_reference'), axis=0, dtype=np.int32)
    ndet = np.sum(stack('detected'), axis=0, dtype=np.int32)
    detection_fraction = np.divide(ndet, nvalid, out=np.full(ndet.shape, np.nan, np.float32),
                                   where=nvalid > 0)
    cutoff = _plateau_nanmedian(stack('cutoff'))
    rise = _plateau_nanmedian(stack('rise'))
    rise_scatter = 1.4826 * _plateau_nanmedian(np.abs(stack('rise') - rise))
    cutoff_scatter = 1.4826 * _plateau_nanmedian(np.abs(stack('cutoff') - cutoff))
    rise_scatter[ndet < 3] = np.nan
    cutoff_scatter[ndet < 3] = np.nan
    inconsistent = (ndet >= 3) & (rise_scatter > maximum_scatter_fraction * rise)
    # Also test worst deviation: repeated identical values can make MAD zero.
    max_dev = np.max(np.where(np.isfinite(stack('rise')),
                             np.abs(stack('rise') - rise), 0), axis=0)
    inconsistent |= (ndet >= 2) & (max_dev > maximum_scatter_fraction * rise)
    max_cutoff_dev = np.max(np.where(np.isfinite(stack('cutoff')),
                                    np.abs(stack('cutoff') - cutoff), 0), axis=0)
    inconsistent |= (ndet >= 2) & (max_cutoff_dev > maximum_scatter_fraction * rise)
    too_few = ndet < minimum_detected_ramps
    low_conf = (nvalid > 0) & (detection_fraction < minimum_detection_fraction)
    accepted = np.isfinite(cutoff) & ~too_few & ~low_conf & ~inconsistent
    quality = np.zeros(ndet.shape, np.uint32)
    for mask, key in [(ndet == 0, 'NO_PLATEAU'), (too_few, 'TOO_FEW_RAMPS'),
                      (low_conf, 'LOW_CONFIDENCE'), (inconsistent, 'INCONSISTENT_RAMPS'),
                      ((ndet == 0) & np.any(stack('too_low'), axis=0), 'TOO_LOW'),
                      ((ndet == 0) & np.any(stack('too_high'), axis=0), 'TOO_HIGH')]:
        quality[mask] |= PLATEAU_DQ[key]
    quality[nvalid == 0] |= np.uint32(1 << 1)  # no usable early reference
    reads = _plateau_nanmedian(np.where(stack('first_read') >= 0, stack('first_read'), np.nan))
    return dict(SATURATION_RAW=cutoff.astype(np.float32),
                SAT_ACCEPTED=accepted.astype(np.uint8), SAT_QUALITY=quality,
                PLATEAU=_plateau_nanmedian(stack('plateau')).astype(np.float32),
                PEDESTAL=_plateau_nanmedian(stack('pedestal')).astype(np.float32),
                FULLWELL_DN=rise.astype(np.float32), FWSCAT=rise_scatter.astype(np.float32),
                SAT_SCATTER=cutoff_scatter.astype(np.float32),
                REF_DIFF=_plateau_nanmedian(stack('rate')).astype(np.float32),
                TAILSLOPE=_plateau_nanmedian(stack('tail_slope')).astype(np.float32),
                NDETECTED=ndet, NVALIDRAMPS=nvalid, SAT_FRACTION=detection_fraction,
                SAT_READ=np.where(np.isfinite(reads), np.rint(reads), -1).astype(np.int32))



_SAT_FILL_FALLBACK = np.uint32(1 << 3)
_SAT_FILL_NEIGHBOR = np.uint32(1 << 10)
_SAT_FILL_GLOBAL = np.uint32(1 << 11)
_SAT_FILL_AMP = np.uint32(1 << 12)
_SAT_FILL_REF = np.uint32(1 << 13)
_SAT_FILL_BPM = np.uint32(1 << 14)
_SAT_FILL_INVALID = np.uint32(1 << 15)
FILL_DQ = {'FALLBACK_USED': _SAT_FILL_FALLBACK, 'NEIGHBOR_FILL_USED': _SAT_FILL_NEIGHBOR,
           'GLOBAL_FILL_USED': _SAT_FILL_GLOBAL, 'AMP_FILL_USED': _SAT_FILL_AMP,
           'REFERENCE_PIXEL': _SAT_FILL_REF, 'BPM_EXCLUDED': _SAT_FILL_BPM,
           'INVALID_CUTOFF': _SAT_FILL_INVALID}
_SAT_LEGACY_REJECT = (1 << 4) | (1 << 5) | (1 << 8) | (1 << 9) | (1 << 7)


def validate_and_fill_saturation(raw, *, accepted=None, quality=None,
                                 bpm=None, n_channels=4, ref_width=4,
                                 minimum_dn=2000.0, maximum_dn=None,
                                 min_neighbors=4, max_neighbors=8,
                                 max_radius=10.0, logger=None):
    """Return filled map, masks, original QC and fill provenance.

    raw: measured absolute-DN map; accepted: boolean measurement QC mask.
    If accepted is None, existing quality flags are used when available.
    Without either mask, finite in-range raw values are assumed measured.
    BPM: optional 2D bool or 0/1 map; excluded from calibration donors, not edited.
    Channels are equal-width, contiguous vertical detector strips.
    Valid measured science pixels stay unchanged (represented in float32).
    Local donors: up to max_neighbors within max_radius Euclidean pixels,
    at least min_neighbors; median (not distance-weighted) resists outliers.
    Filled pixels cannot become donors; fallback medians also use original seeds.
    FILLTYPE: 0=measured, 1=local, 2=amp median, 3=detector median.
    """
    from scipy.spatial import cKDTree
    report = logger.info if logger is not None else print
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError('raw must be a nonempty two-dimensional cutoff map')
    ny, nx = raw.shape
    if n_channels < 1 or nx % n_channels:
        raise ValueError('nx must divide evenly into n_channels vertical strips')
    if ref_width < 0 or 2*ref_width >= min(ny,nx):
        raise ValueError('Invalid reference border width')
    if (not np.isfinite(minimum_dn) or minimum_dn <= 0 or
            (maximum_dn is not None and (not np.isfinite(maximum_dn) or maximum_dn < minimum_dn))):
        raise ValueError('Require finite positive cutoff bounds')
    if min_neighbors < 1 or max_neighbors < min_neighbors or not np.isfinite(max_radius) or max_radius <= 0:
        raise ValueError('Invalid local interpolation settings')
    def mask(a, default, name):
        if a is None:
            return np.full(raw.shape, default, bool)
        a = np.asarray(a)
        if a.shape != raw.shape:
            raise ValueError(f'{name} shape mismatch')
        if not np.all(np.isfinite(a)):
            raise ValueError(f'{name} contains nonfinite values')
        return a.astype(bool)
    if accepted is None and quality is not None:
        q = np.asarray(quality, dtype=np.uint32)
        accepted = (q & np.uint32(_SAT_LEGACY_REJECT | (1 << 6) | (1 << 3))) == 0
    trusted = mask(accepted, True, 'accepted')
    bad = mask(bpm, False, 'BPM')
    if quality is None:
        dq = np.zeros(raw.shape, np.uint32)
    else:
        dq = np.array(quality, dtype=np.uint32, copy=True)
        if dq.shape != raw.shape:
            raise ValueError('SAT_QUALITY shape mismatch')
    ref = np.zeros(raw.shape, bool)
    if ref_width:
        ref[:ref_width] = ref[-ref_width:] = True
        ref[:, :ref_width] = ref[:, -ref_width:] = True
    numeric = np.isfinite(raw) & (raw > 0) & (raw >= minimum_dn)
    if maximum_dn is not None:
        numeric &= raw <= maximum_dn
    seeds = trusted & numeric & ~bad & ~ref
    if not np.any(seeds):
        raise ValueError('No accepted science-pixel cutoff measurements: cannot construct a defensible map.')
    filled = np.where(seeds, raw, np.nan).astype(np.float32)
    kind = np.full(raw.shape, 255, np.uint8)
    kind[seeds] = 0
    distance = np.full(raw.shape, np.nan, np.float32)
    support = np.zeros(raw.shape, np.int32)
    global_median = np.median(raw[seeds])
    width = nx // n_channels
    report('\nSATURATION VALIDATION AND FILLING')
    report(f'Detector size: {ny} x {nx} ({raw.size:,} pixels)')
    report(f'Numerically invalid raw measurements: {(~numeric).sum():,}')
    report(f'Accepted original science donors:     {seeds.sum():,}')
    report(f'Reference pixels:                     {ref.sum():,}')
    report(f'BPM pixels excluded as donors:        {bad.sum():,}')
    for amp in range(n_channels):
        x0, x1 = amp*width, (amp+1)*width
        sub = np.s_[:, x0:x1]
        donor_yx = np.argwhere(seeds[sub])
        target_yx = np.argwhere(~seeds[sub])
        if not len(target_yx):
            report(f'Amp {amp+1}: no missing values')
            continue
        v = raw[sub][seeds[sub]]
        subfilled, subkind = filled[sub], kind[sub]
        subdistance, subsupport = distance[sub], support[sub]
        if v.size >= min_neighbors:
            tree = cKDTree(donor_yx)
            k = min(max_neighbors, v.size)
            # Chunk query to limit large allocations on poorly illuminated maps.
            for start in range(0, len(target_yx), 100_000):
                targets = target_yx[start:start+100_000]
                d, i = tree.query(targets, k=k, distance_upper_bound=np.nextafter(max_radius, np.inf))
                if k == 1:
                    d, i = d[:,None], i[:,None]
                valid = np.isfinite(d) & (i < len(v))
                ns = valid.sum(axis=1)
                good = ns >= min_neighbors
                if np.any(good):
                    values = np.where(valid[good], v[np.minimum(i[good], len(v)-1)], np.nan)
                    yy, xx = targets[good].T
                    subfilled[yy,xx] = np.nanmedian(values, axis=1)
                    subkind[yy,xx] = 1
                    subdistance[yy,xx] = np.max(np.where(valid[good], d[good], 0), axis=1)
                    subsupport[yy,xx] = ns[good]
        remain = subkind == 255
        if v.size >= min_neighbors:
            # Use a channel-wide median only when there is adequate support.
            subfilled[remain] = np.median(v)
            subkind[remain] = 2
            subsupport[remain] = v.size
        else:
            subfilled[remain] = global_median
            subkind[remain] = 3
            subsupport[remain] = seeds.sum()
        counts = [(subkind == i).sum() for i in range(4)]
        report(f'Amp {amp+1}: measured={counts[0]:,}, local={counts[1]:,}, '
              f'amp median={counts[2]:,}, detector median={counts[3]:,}')
    local, ampfill, globalfill = (kind == i for i in (1,2,3))
    dq[local] |= _SAT_FILL_FALLBACK | _SAT_FILL_NEIGHBOR
    dq[ampfill] |= _SAT_FILL_FALLBACK | _SAT_FILL_AMP
    dq[globalfill] |= _SAT_FILL_FALLBACK | _SAT_FILL_GLOBAL
    dq[ref] |= _SAT_FILL_REF
    dq[bad] |= _SAT_FILL_BPM
    dq[~numeric] |= _SAT_FILL_INVALID
    valid_final = np.isfinite(filled) & (filled > 0) & (filled >= minimum_dn)
    if maximum_dn is not None:
        valid_final &= filled <= maximum_dn
    if not valid_final.all() or not np.array_equal(filled[seeds], raw[seeds]):
        raise RuntimeError('Final cutoff map failed validation; no science-use output should be saved')
    if np.any(kind == 255):
        raise RuntimeError('Internal error: unclassified cutoff')
    report(f'Measured retained:     {seeds.sum():,} ({100*seeds.mean():.4f}% of full detector)')
    science = ~ref & ~bad
    coverage = seeds.sum() / science.sum()
    report(f'Measured eligible science pixels: {100*coverage:.4f}%')
    if coverage < 0.90:
        warnings.warn('Fewer than 90% of eligible science pixels have accepted measurements. Inspect before adopting this calibration; acquire more flats if needed.')
    report(f'Local interpolation:  {local.sum():,}')
    report(f'Amplifier medians:     {ampfill.sum():,}')
    report(f'Detector median:      {globalfill.sum():,}')
    report(f'Invalid final values: {(~valid_final).sum():,}')
    report(f'Final cutoff DN (min / median / max): {filled.min():.2f} / {np.median(filled):.2f} / {filled.max():.2f}')
    report('Original accepted measurements unchanged: True')
    if ampfill.any() or globalfill.any():
        warnings.warn('Some cutoffs are broad median estimates; inspect FILLTYPE before science use.')
    return dict(SATURATION=filled, SATURATION_RAW=raw.copy(),
                SAT_QUALITY=dq, SAT_ACCEPTED=trusted.astype(np.uint8),
                MEASURED=seeds.astype(np.uint8), SAT_ORIGINALLY_INVALID=(~seeds).astype(np.uint8), SAT_REJECTED=(~seeds).astype(np.uint8),
                FILLTYPE=kind, SAT_NEIGHBOR_FILLED=local.astype(np.uint8),
                SAT_AMPLIFIER_FILLED=ampfill.astype(np.uint8), SAT_GLOBAL_FILLED=globalfill.astype(np.uint8),
                SAT_UNRESOLVED=(~valid_final).astype(np.uint8),
                REFPIX=ref.astype(np.uint8), BPMEXCL=bad.astype(np.uint8),
                FILLSUP=support, FILLDIST=distance)



def finalize_plateau_saturation_map(products, *, bpm=None, n_channels=4,
                                    ref_width=4, minimum_saturation_dn=None,
                                    maximum_saturation_dn=None, min_neighbors=4,
                                    max_neighbors=8, max_radius=10.0, logger=None):
    """Validate and fill after plateau measurements on the entire detector.

    Keeps raw measurements, maps of the pedestal/plateau, ramp counts and
    scatter. Never interpolates measurement diagnostics. If no acceptable
    donor exists anywhere, raises ValueError instead of making up a map.
    """
    meta = dict(products.get('_PLATEAU_OPTIONS', {}))
    low = (meta.get('minimum_saturation_dn', 2000.0)
           if minimum_saturation_dn is None else minimum_saturation_dn)
    high = (meta.get('maximum_saturation_dn')
            if maximum_saturation_dn is None else maximum_saturation_dn)
    fills = validate_and_fill_saturation(
        products['SATURATION_RAW'], accepted=products.get('SAT_ACCEPTED'),
        quality=products.get('SAT_QUALITY'), bpm=bpm, n_channels=n_channels,
        ref_width=ref_width, minimum_dn=low, maximum_dn=high,
        min_neighbors=min_neighbors, max_neighbors=max_neighbors,
        max_radius=max_radius, logger=logger)
    result = dict(products)
    result.update(fills)
    meta.update(minimum_saturation_dn=low, maximum_saturation_dn=high,
                n_channels=n_channels, ref_width=ref_width, min_neighbors=min_neighbors,
                max_neighbors=max_neighbors, max_radius=max_radius, validate=True,
                bpm_excluded=bpm is not None)
    result['_PLATEAU_OPTIONS'] = meta
    return result


def _assemble_plateau_maps(shapes, get_block, *, fraction=0.95,
                           plateau_fraction=0.05, tail_reads=8,
                           skip_initial_reads=2, n_reference_differences=10,
                           minimum_reference_signal=1.0, read_noise_dn=0.0,
                           min_reference_snr=3.0, reference_mad_fraction=0.25,
                           noise_sigma=4.0, minimum_rise_dn=2000.0,
                           minimum_saturation_dn=2000.0, maximum_saturation_dn=None,
                           minimum_detected_ramps=3, minimum_detection_fraction=0.5,
                           maximum_ramp_scatter_fraction=0.10, block_rows=8,
                           bpm=None, n_channels=4, ref_width=4,
                           min_neighbors=4, max_neighbors=8, max_radius=10.0,
                           validate=True, signal_domain='DETCORR', logger=None):
    """Shared implementation for in-memory and FITS inputs."""
    report = logger.info if logger is not None else print
    if not shapes or not isinstance(block_rows, (int, np.integer)) or block_rows < 1:
        raise ValueError('Supply ramps and positive integer block_rows')
    if any(len(s) != 3 or min(s) < 1 for s in shapes):
        raise ValueError('Individual flat ramps must have shape (n_reads, ny, nx)')
    ny, nx = shapes[0][1:]
    if any(s[1:] != (ny,nx) for s in shapes):
        raise ValueError('All input detector dimensions must match')
    if len(shapes) < minimum_detected_ramps:
        raise ValueError('Fewer input ramps than minimum_detected_ramps; supply more flats or lower explicitly.')
    if signal_domain not in ('DETCORR','LINEAR'):
        raise ValueError("signal_domain must be 'DETCORR' or 'LINEAR'")
    rn = np.broadcast_to(np.asarray(read_noise_dn), (ny,nx))
    products = None
    for y0 in range(0, ny, block_rows):
        y1 = min(ny, y0 + block_rows)
        per_ramp = []
        for i in range(len(shapes)):
            block = get_block(i,y0,y1)
            per_ramp.append(measure_plateau_block(
                block, read_noise_dn=rn[y0:y1], fraction=fraction,
                skip_initial_reads=skip_initial_reads,
                reference_diffs=n_reference_differences, tail_reads=tail_reads,
                plateau_fraction=plateau_fraction,
                minimum_reference_dn=minimum_reference_signal,
                min_reference_snr=min_reference_snr,
                reference_mad_fraction=reference_mad_fraction, noise_sigma=noise_sigma,
                minimum_rise_dn=minimum_rise_dn, minimum_cutoff_dn=minimum_saturation_dn,
                maximum_cutoff_dn=maximum_saturation_dn))
            del block
        b = aggregate_plateaus(per_ramp, minimum_detected_ramps=minimum_detected_ramps,
                               minimum_detection_fraction=minimum_detection_fraction,
                               maximum_scatter_fraction=maximum_ramp_scatter_fraction)
        if products is None:
            products = {k: np.empty((ny,nx), dtype=v.dtype) for k,v in b.items()}
        for k,v in b.items():
            products[k][y0:y1] = v
        if y0 == 0 or y1 == ny or (y0 // block_rows) % 16 == 0:
            report(f'Plateau estimation: rows {y0}:{y1} / {ny}')
    # Save actual settings, not the old response-drop defaults.
    products['_PLATEAU_OPTIONS'] = dict(
        fraction=fraction, plateau_fraction=plateau_fraction, tail_reads=tail_reads,
        skip_initial_reads=skip_initial_reads, n_reference_differences=n_reference_differences,
        minimum_reference_signal=minimum_reference_signal, min_reference_snr=min_reference_snr,
        reference_mad_fraction=reference_mad_fraction, noise_sigma=noise_sigma,
        minimum_rise_dn=minimum_rise_dn, minimum_saturation_dn=minimum_saturation_dn,
        maximum_saturation_dn=maximum_saturation_dn,
        minimum_detected_ramps=minimum_detected_ramps,
        minimum_detection_fraction=minimum_detection_fraction,
        maximum_ramp_scatter_fraction=maximum_ramp_scatter_fraction, block_rows=block_rows,
        n_channels=n_channels, ref_width=ref_width, min_neighbors=min_neighbors,
        max_neighbors=max_neighbors, max_radius=max_radius, validate=False,
        signal_domain=signal_domain, n_ramps=len(shapes),
        read_noise_dn=(float(read_noise_dn) if np.ndim(read_noise_dn)==0 else 'MAP'))
    report('PLATEAU MEASUREMENT SUMMARY (before interpolation)')
    detected = np.isfinite(products['SATURATION_RAW'])
    measured = products['SAT_ACCEPTED'].astype(bool)
    report(f'Input ramps:              {len(shapes)}')
    report(f'Any plateau measurements: {detected.sum():,}/{detected.size:,}')
    report(f'Passed measurement QC:    {measured.sum():,}/{measured.size:,}')
    if measured.any():
        for k in ('PLATEAU','PEDESTAL','FULLWELL_DN','SATURATION_RAW'):
            report(f'Median {k}: {np.median(products[k][measured]):.3f} DN')
    if validate:
        products = finalize_plateau_saturation_map(
            products, bpm=bpm, n_channels=n_channels, ref_width=ref_width,
            minimum_saturation_dn=minimum_saturation_dn, maximum_saturation_dn=maximum_saturation_dn,
            min_neighbors=min_neighbors, max_neighbors=max_neighbors, max_radius=max_radius,
            logger=logger)
    return products


def create_saturation_map_plateau(ramps, **options):
    """Main in-memory API for an existing sat_data array.

    ramps: 4-D (n_ramps, n_reads, ny, nx), or sequence of 3-D arrays.
    See _assemble_plateau_maps() for options. The default estimates the
    95% empirical plateau cutoff and validates/fills missing measurements.
    Pass validate=False to inspect raw measurements first; later call
    finalize_plateau_saturation_map(result, ...).
    Input ramps are never changed. Only a row block per ramp is converted.
    Returns a dictionary with legacy keys plus new plateau diagnostics.
    """
    if isinstance(ramps, np.ndarray):
        if ramps.ndim == 3:
            ramps = (ramps,)
        elif ramps.ndim != 4:
            raise ValueError('ramps must be 4D (ramps, reads, y, x) or a sequence of 3D arrays')
    else:
        ramps = tuple(np.asarray(r) for r in ramps)
    return _assemble_plateau_maps(
        [r.shape for r in ramps],
        lambda i,y0,y1: ramps[i][:,y0:y1,:], **options)


def create_saturation_map_plateau_from_fits(input_files, output=None, *,
                                             extension=0, overwrite=False,
                                             **options):
    """Alternative API for multiple FITS files, without a full 4D allocation."""
    from contextlib import ExitStack
    from astropy.io import fits
    paths = [Path(p).resolve() for p in input_files]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Provide distinct input flat-ramp paths')
    with ExitStack() as context:
        files = [context.enter_context(fits.open(p, memmap=False)) for p in paths]
        images = [f[extension] for f in files]
        # Verify obvious mode/cadence/unit mismatches when header cards exist.
        for key in ('CAMERA','MCLOCK','BUNIT'):
            values = {str(h.header.get(key, f[0].header.get(key))).strip().upper()
                      for f,h in zip(files,images)
                      if h.header.get(key, f[0].header.get(key)) is not None}
            if len(values) > 1:
                raise ValueError(f'Inconsistent {key}: {values}')
        hdr = files[0][0].header.copy()
        result = _assemble_plateau_maps(
            [h.shape for h in images],
            lambda i,y0,y1: images[i].section[:,y0:y1,:], **options)
    if output is not None:
        write_plateau_saturation_fits(result, output, header=hdr, filenames=paths,
                                      overwrite=overwrite)
    return result


def write_plateau_saturation_fits(
    products,
    output,
    *,
    header=None,
    filenames=None,
    camera=None,
    mclock=None,
    exptime=None,
    calibration_options=None,
    overwrite=False,
):
    """
    Write the plateau-based saturation calibration to a FITS file.

    Parameters
    ----------
    products : dict
        Output from create_saturation_map_plateau().

    output : str or Path
        Full path of the output saturation FITS file.

    header : fits.Header, optional
        Input detector header.

    filenames : str, Path, or list, optional
        Either the output calibration filename, for compatibility
        with the existing SCALES-DRP calling convention, or a list
        of individual input flat-ramp filenames.

    camera : str, optional
        Detector camera identifier.

    mclock : float, optional
        Detector master clock.

    exptime : float, optional
        Exposure time.

    calibration_options : dict, optional
        Calibration parameters used for plateau estimation.

    overwrite : bool
        Allow overwriting an existing output FITS file.
    """

    from pathlib import Path
    import numpy as np
    from astropy.io import fits

    # ==============================================================
    # 1. Retrieve actual calibration settings
    # ==============================================================

    meta = dict(products.get("_PLATEAU_OPTIONS", {}))

    for key, value in (calibration_options or {}).items():

        if key not in meta:
            continue

        if key in ("logger", "read_noise_dn"):
            continue

        if np.ndim(value) != 0:
            continue

        if value != meta[key]:
            raise ValueError(
                f"Calibration option {key} differs from "
                f"actual plateau settings: "
                f"{value} vs {meta[key]}"
            )

    # ==============================================================
    # 2. Validate the final saturation map
    # ==============================================================

    ready = "SATURATION" in products

    if ready:

        sat_map = np.asarray(products["SATURATION"])

        minimum_dn = meta.get(
            "minimum_saturation_dn", 2000.0
        )

        maximum_dn = meta.get(
            "maximum_saturation_dn", None
        )

        valid = (
            np.isfinite(sat_map)
            & (sat_map > 0)
            & (sat_map >= minimum_dn)
        )

        if maximum_dn is not None:
            valid &= sat_map <= maximum_dn

        unresolved = np.asarray(
            products["SAT_UNRESOLVED"],
            dtype=bool
        )

        if not np.all(valid) or np.any(unresolved):

            raise ValueError(
                "Refusing to write an invalid final saturation map."
            )

    # ==============================================================
    # 3. Prepare the primary FITS header
    # ==============================================================

    hdr = (
        fits.Header()
        if header is None
        else header.copy()
    )

    # Remove outdated response-drop calibration keywords.

    old_keywords = (
        "SATDROP",
        "DROPFRC",
        "SUSTWIN",
        "SATWIN",
        "SRCHREF",
        "FILLITER",
        "FALLBACK",
    )

    for key in old_keywords:

        if key in hdr:
            del hdr[key]

    hdr["CALTYPE"] = (
        "SATURATION",
        "Calibration product type"
    )

    hdr["SATMETH"] = (
        "PLATEAU",
        "Empirical terminal plateau method"
    )

    hdr["SATCONV"] = (
        "ABSOLUTE",
        "Absolute input DN threshold"
    )

    hdr["SATDOM"] = (
        meta.get("signal_domain", "DETCORR"),
        "Saturation threshold signal domain"
    )

    hdr["SATREADY"] = (
        ready,
        "Final cutoff map passed numeric validation"
    )

    # ==============================================================
    # 4. Record calibration parameters
    # ==============================================================

    cards = {
        "fraction": (
            "SATFRC",
            "Fraction of measured plateau signal"
        ),
        "plateau_fraction": (
            "PLATFRC",
            "Plateau reference rate fraction"
        ),
        "tail_reads": (
            "PLATWIN",
            "Terminal reads used for plateau"
        ),
        "skip_initial_reads": (
            "SKIPRD",
            "Number of initial reads skipped"
        ),
        "n_reference_differences": (
            "NREFDIFF",
            "Number of reference differences"
        ),
        "minimum_reference_signal": (
            "MINRSIG",
            "Minimum reference difference DN"
        ),
        "minimum_saturation_dn": (
            "MINSAT",
            "Minimum accepted saturation DN"
        ),
        "maximum_saturation_dn": (
            "MAXSAT",
            "Maximum accepted saturation DN"
        ),
        "minimum_detected_ramps": (
            "MINDET",
            "Minimum detected plateaus"
        ),
        "minimum_detection_fraction": (
            "SATFRMIN",
            "Minimum plateau detection fraction"
        ),
        "maximum_ramp_scatter_fraction": (
            "SATSCMAX",
            "Maximum relative ramp scatter"
        ),
        "minimum_rise_dn": (
            "MINRISE",
            "Minimum signal rise in DN"
        ),
        "block_rows": (
            "BLKROWS",
            "Detector rows processed per block"
        ),
        "n_channels": (
            "NCHANS",
            "Number of detector channels"
        ),
        "ref_width": (
            "REFWIDTH",
            "Reference pixel border width"
        ),
        "max_radius": (
            "FILLRAD",
            "Maximum interpolation radius"
        ),
        "min_neighbors": (
            "FILLMIN",
            "Minimum interpolation neighbours"
        ),
        "max_neighbors": (
            "FILLMAX",
            "Maximum interpolation neighbours"
        ),
    }

    for name, (keyword, comment) in cards.items():

        if name in meta:

            value = meta[name]

            if value is None:
                value = "NONE"

            hdr[keyword] = (value, comment)

    # ==============================================================
    # 5. Detector and exposure metadata
    # ==============================================================

    for keyword, value in (
        ("CAMERA", camera),
        ("MCLOCK", mclock),
        ("EXPTIME", exptime),
    ):

        if value is not None:
            hdr[keyword] = value

    # ==============================================================
    # 6. Input/output filename handling
    # ==============================================================

    # The actual number of input ramps is obtained from
    # the plateau estimation diagnostics.

    if "n_ramps" in meta:

        hdr["NCOMBINE"] = (
            int(meta["n_ramps"]),
            "Number of input flat ramps combined"
        )

    # Compatibility with the current SCALES-DRP convention:
    #
    # sat_output_path = os.path.join(calib_dir, sat_filename)
    # filenames = sat_filename

    if isinstance(filenames, (str, Path)):

        if Path(filenames).name == Path(output).name:

            # This is the output calibration filename,
            # not an individual input ramp.
            filenames = None

        else:

            # Treat as an individual input filename.
            filenames = [filenames]

    # Record input filenames when a genuine list is provided.

    if filenames is not None:

        filenames = list(filenames)

        if "n_ramps" in meta:

            if len(filenames) != int(meta["n_ramps"]):

                raise ValueError(
                    "Number of input filenames does not match "
                    "number of input ramps."
                )

        hdr["NCOMBINE"] = (
            len(filenames),
            "Number of input flat ramps combined"
        )

        for filename in filenames:
            hdr.add_history(f"Input: {filename}")

    hdr.add_history(
        f"Output calibration: {Path(output).name}"
    )

    # ==============================================================
    # 7. Calibration history
    # ==============================================================

    for key, value in meta.items():

        hdr.add_history(f"{key}={value}")

    hdr.add_history(
        "Saturation map derived from detector-corrected long flat ramps."
    )

    hdr.add_history(
        "Cutoff = pedestal + fraction * (plateau - pedestal)."
    )

    hdr.add_history(
        "Measured plateau is an empirical saturation proxy in DN."
    )

    hdr.add_history(
        "Raw cutoff is the median of per-ramp cutoff measurements."
    )

    hdr.add_history(
        "Missing or rejected measurements filled using original donors."
    )

    hdr.add_history(
        "FILLTYPE: 0=measured; 1=local interpolation."
    )

    hdr.add_history(
        "FILLTYPE: 2=amplifier median; 3=detector median."
    )

    # ==============================================================
    # 8. FITS extension names
    # ==============================================================

    # Preserve compatibility with the older saturation products.

    extension_names = {
        "SAT_SCATTER": "SATSCAT",
        "SAT_FRACTION": "SATFRAC",
        "NVALIDRAMPS": "NVALIDRAMP",
        "SAT_ORIGINALLY_INVALID": "ORIGINVAL",
        "SAT_NEIGHBOR_FILLED": "NEIGHFILL",
        "SAT_AMPLIFIER_FILLED": "AMPFILL",
        "SAT_GLOBAL_FILLED": "GLOBALFILL",
        "SAT_UNRESOLVED": "UNRESOLV",
        "SAT_REJECTED": "SAT_REJECTED",
    }

    if "SATURATION_RAW" not in products:

        raise ValueError(
            "SATURATION_RAW is missing from the calibration products."
        )

    shape = np.asarray(
        products["SATURATION_RAW"]
    ).shape

    if len(shape) != 2:

        raise ValueError(
            "Saturation calibration must be a 2D detector map."
        )

    # ==============================================================
    # 9. Construct FITS HDUs
    # ==============================================================

    hdus = [
        fits.PrimaryHDU(header=hdr)
    ]

    # Keep the final saturation map as extension 1,
    # compatible with the existing DRP loader.

    keys = []

    if ready:
        keys.append("SATURATION")

    keys.append("SATURATION_RAW")

    keys += [
        key for key in products
        if key not in keys
        and not key.startswith("_")
    ]

    for key in keys:

        data = np.asarray(products[key])

        if data.shape != shape:

            raise ValueError(
                f"Extension {key} has shape {data.shape}; "
                f"expected {shape}."
            )

        # FITS does not support boolean image arrays directly.

        if data.dtype == bool:
            data = data.astype(np.uint8)

        extension_name = extension_names.get(
            key, key
        )

        hdu = fits.ImageHDU(
            data=data,
            name=extension_name
        )

        # ----------------------------------------------------------
        # Assign units
        # ----------------------------------------------------------

        if key in (
            "SATURATION",
            "SATURATION_RAW",
            "PLATEAU",
            "PEDESTAL",
            "FULLWELL_DN",
            "FWSCAT",
            "SAT_SCATTER",
        ):

            hdu.header["BUNIT"] = "DN"

        elif key in (
            "REF_DIFF",
            "TAILSLOPE",
        ):

            hdu.header["BUNIT"] = "DN/read"

        elif key == "SAT_READ":

            hdu.header["INDEX0"] = (
                True,
                "Zero-based index; -1 means no detection"
            )

        elif key == "FILLDIST":

            hdu.header["BUNIT"] = "pixel"

        elif key == "FILLTYPE":

            hdu.header["FILL0"] = "MEASURED"
            hdu.header["FILL1"] = "LOCAL"
            hdu.header["FILL2"] = "AMP_MEDIAN"
            hdu.header["FILL3"] = "DET_MEDIAN"

        hdus.append(hdu)

    # ==============================================================
    # 10. Data-quality flag definitions
    # ==============================================================

    dq_defs = dict(
        globals().get("SAT_DQ", PLATEAU_DQ)
    )

    dq_defs.update(FILL_DQ)

    dq_table = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="FLAG",
                format="32A",
                array=list(dq_defs.keys())
            ),

            fits.Column(
                name="VALUE",
                format="K",
                array=[
                    int(value)
                    for value in dq_defs.values()
                ]
            ),
        ],
        name="DQ_DEFINITIONS"
    )

    hdus.append(dq_table)

    # ==============================================================
    # 11. Write the FITS calibration file
    # ==============================================================

    fits.HDUList(hdus).writeto(
        output,
        overwrite=overwrite,
        checksum=True
    )

    # ==============================================================
    # 12. Verify the written saturation map
    # ==============================================================

    if ready:

        with fits.open(output, memmap=False) as check:

            saved_map = check["SATURATION"].data

            if not np.array_equal(
                saved_map,
                products["SATURATION"]
            ):

                raise RuntimeError(
                    "Saved saturation map verification failed."
                )


def compare_plateau_to_legacy(products, old_raw, *, old_accepted=None, logger=None):
    """Compare maps in the SAME DN domain, using measured science pixels only.

    old_raw should be the old SATURATION_RAW, not the filled SATURATION map.
    old_accepted should select original trusted measurements if available.
    """
    report = logger.info if logger is not None else print
    old = np.asarray(old_raw, dtype=float)
    ped, rise = products['PEDESTAL'],products['FULLWELL_DN']
    if old.shape != ped.shape:
        raise ValueError('Old saturation map shape mismatch')
    seed = products.get('MEASURED',products['SAT_ACCEPTED']).astype(bool)
    valid = seed & np.isfinite(old) & (old > 0) & np.isfinite(ped) & np.isfinite(rise) & (rise > 0)
    if old_accepted is not None:
        if np.shape(old_accepted) != old.shape:
            raise ValueError('Old acceptance mask shape mismatch')
        valid &= np.asarray(old_accepted,bool)
    ratio = np.full(old.shape,np.nan,np.float32)
    delta = ratio.copy()
    ratio[valid] = (old[valid]-ped[valid])/rise[valid]
    delta[valid] = old[valid]-products['SATURATION_RAW'][valid]
    report(f'Mutually measured pixels: {valid.sum():,}')
    if valid.any():
        report(f'Old cutoff fraction (5/50/95 percentiles): {np.percentile(ratio[valid],[5,50,95])}')
        report(f'Median old minus new cutoff: {np.median(delta[valid]):.2f} DN')
    return dict(OLD_FRACTION=ratio, OLD_MINUS_NEW=delta, VALID=valid)


def plot_plateau_saturation(products, *, comparison=None, output_path=None,
                            figsize=(15,9), dpi=150):
    """Plot raw measurements, validated thresholds and donor provenance."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    raw = products['SATURATION_RAW']
    final = products.get('SATURATION')
    measured = products.get('MEASURED',products['SAT_ACCEPTED']).astype(bool)
    fig,axes = plt.subplots(2,3,figsize=figsize,constrained_layout=True)
    for ax,key,title in zip(axes[0],('PLATEAU','SATURATION_RAW','SATURATION'),
                           ('Measured plateau','Raw cutoff','Validated cutoff')):
        img = products.get(key)
        if img is None:
            ax.set_title('Validation not yet performed')
            ax.axis('off')
            continue
        vals = img[measured & np.isfinite(img)]
        if vals.size:
            lo,hi=np.percentile(vals,[2,98])
            if hi<=lo: hi=lo+1
        else: lo,hi=0,1
        im=ax.imshow(img,origin='lower',cmap='viridis',vmin=lo,vmax=hi)
        ax.set_title(title)
        fig.colorbar(im,ax=ax,label='DN',shrink=.8)
    ax=axes[1,0]
    if measured.any():
        ax.hist(raw[measured],bins=100,histtype='step',label='Measured')
        if final is not None and (~measured).any():
            ax.hist(final[~measured],bins=100,histtype='step',label='Estimated')
        ax.legend()
    ax.set(xlabel='Absolute cutoff (DN)',ylabel='Pixels',title='Cutoff distribution')
    ax=axes[1,1]
    if 'FILLTYPE' in products:
        cmap=ListedColormap(['#007d63','#59a6e8','#efb342','#bd4d4d'])
        im=ax.imshow(products['FILLTYPE'],origin='lower',cmap=cmap,norm=BoundaryNorm(np.arange(-.5,4.5),4))
        cb=fig.colorbar(im,ax=ax,ticks=range(4),shrink=.8)
        cb.ax.set_yticklabels(['Measured','Local','Amp median','Detector median'])
        ax.set_title('Cutoff provenance')
    else:
        im=ax.imshow(measured,origin='lower',vmin=0,vmax=1,cmap='viridis')
        fig.colorbar(im,ax=ax,shrink=.8)
        ax.set_title('Measurement acceptance')
    ax=axes[1,2]
    if comparison is not None:
        ratio=comparison['OLD_FRACTION']
        if np.isfinite(ratio).any():
            ax.hist(ratio[np.isfinite(ratio)],bins=100,histtype='step')
        fraction=products.get('_PLATEAU_OPTIONS',{}).get('fraction',.95)
        ax.axvline(fraction,ls='--',color='tab:red',label=f'{100*fraction:g}% target')
        ax.legend()
        ax.set(xlabel='(Old cutoff − pedestal) / plateau rise',ylabel='Pixels',title='Old cutoff fraction')
    else:
        im=ax.imshow(products['SAT_FRACTION'],origin='lower',cmap='viridis',vmin=0,vmax=1)
        fig.colorbar(im,ax=ax,shrink=.8)
        ax.set_title('Fraction of usable ramps detected')
    if output_path is not None:
        output_path=Path(output_path)
        output_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(output_path,dpi=dpi,bbox_inches='tight')
    return fig,axes

##################################################################
# ======================================================================
# Plateau saturation estimation + complete cutoff validation
# ======================================================================
# Append this section to saturation_create.py. The existing response-drop
# routines remain unchanged. Requires numpy, scipy, astropy and matplotlib.
# The module already imports numpy as np, warnings, Path and astropy.io.fits.
#
# Public routines:
#   measure_plateau_block()                 one ramp/row block
#   aggregate_plateaus()                     repeated ramp QC
#   validate_and_fill_saturation()          independent validation/filling
#   finalize_plateau_saturation_map()        preserves measurement diagnostics
#   create_saturation_map_plateau()          4-D arrays / sequence of 3-D cubes
#   create_saturation_map_plateau_from_fits() memory-bounded FITS processing
#   write_plateau_saturation_fits()          compatible FITS extensions
#   compare_plateau_to_legacy()              original measured pixels only
#   plot_plateau_saturation()                diagnostic maps and distributions
#
# Cutoffs are absolute DN. Match calibration and threshold-comparison domains.
# A measured DN plateau is an empirical saturation proxy, not charge full well.

import warnings
from pathlib import Path
import numpy as np

def _plateau_nanmedian(a, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _plateau_finite(a):
    return np.where(np.isfinite(a), a, np.nan)


# Bits shared with saturation_create.py where the meanings agree.
PLATEAU_DQ = {'NO_PLATEAU': 1 << 2, 'TOO_LOW': 1 << 4, 'TOO_HIGH': 1 << 5,
      'LOW_CONFIDENCE': 1 << 6, 'TOO_FEW_RAMPS': 1 << 7,
      'INCONSISTENT_RAMPS': 1 << 9}


def measure_plateau_block(cube, *, read_noise_dn=0.0, fraction=0.95,
                          skip_initial_reads=2, reference_diffs=10,
                          tail_reads=8, plateau_fraction=0.05,
                          minimum_reference_dn=1.0, min_reference_snr=3.0,
                          reference_mad_fraction=0.25, noise_sigma=4.0,
                          minimum_rise_dn=2000.0, minimum_cutoff_dn=2000.0,
                          maximum_cutoff_dn=None):
    """Measure one ramp and block. Return 2-D maps; NaN means no accepted hit.

    Early reference differences estimate the unsaturated rate (DN/read);
    the early ramp intercept, extrapolated to read index zero, estimates
    the pedestal. The reference interval must precede saturation.

    Every terminal increment must be near zero, the fitted terminal trend
    must be small, and the plateau must be reached after a substantial
    positive rise. Reject terminal rollovers relative to earlier samples.
    Noise tolerance includes both relative rate and optional read noise
    (per-read sigma in DN, not CDS sigma). No assumption of zero pedestal.

    A ramp with NaNs in its terminal window is rejected for that pixel.
    The final tail rather than an isolated early flat stretch is used so
    a transient pause followed by further rise cannot qualify on its own.
    """
    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3 or min(cube.shape) < 1:
        raise ValueError('cube must have shape (reads, y, x)')
    if (not 0 < fraction <= 1 or not 0 < plateau_fraction < 1 or
            skip_initial_reads < 0 or reference_diffs < 3 or tail_reads < 6 or
            minimum_reference_dn <= 0 or min_reference_snr < 0 or
            reference_mad_fraction <= 0 or noise_sigma < 0 or
            minimum_rise_dn <= 0 or minimum_cutoff_dn <= 0 or
            not all(np.isfinite(v) for v in (minimum_reference_dn,
                    min_reference_snr, reference_mad_fraction, noise_sigma,
                    minimum_rise_dn, minimum_cutoff_dn)) or
            (maximum_cutoff_dn is not None and
             (not np.isfinite(maximum_cutoff_dn) or maximum_cutoff_dn < minimum_cutoff_dn))):
        raise ValueError('Invalid measurement parameters')
    n, ny, nx = cube.shape
    stop = skip_initial_reads + reference_diffs + 1
    if n < stop + tail_reads + 1:
        raise ValueError(f'Need at least {stop + tail_reads + 1} reads to separate reference and tail')
    rn = np.broadcast_to(np.asarray(read_noise_dn, dtype=np.float32), (ny, nx))
    noise_ok = np.isfinite(rn) & (rn >= 0)
    rn = np.where(noise_ok, rn, np.nan)
    ref_reads = _plateau_finite(cube[skip_initial_reads:stop])
    ref_diff = np.diff(ref_reads, axis=0)
    rate = _plateau_nanmedian(ref_diff)
    spread = 1.4826 * _plateau_nanmedian(np.abs(ref_diff - rate))
    ref_count = np.sum(np.isfinite(ref_diff), axis=0)
    ref_good = (noise_ok & np.isfinite(rate) & (rate >= minimum_reference_dn) &
                (rate >= min_reference_snr * np.sqrt(2.0) * rn) &
                (ref_count >= max(3, int(np.ceil(0.8 * reference_diffs)))) &
                (spread <= reference_mad_fraction * rate + np.sqrt(2.0) * rn) &
                (np.sum(ref_diff > 0, axis=0) >= int(np.ceil(0.7 * reference_diffs))))
    t_ref = np.arange(skip_initial_reads, stop, dtype=np.float32)[:, None, None]
    pedestal = _plateau_nanmedian(ref_reads - t_ref * rate)

    tail = _plateau_finite(cube[-tail_reads:])
    plateau = _plateau_nanmedian(tail)
    tail_diff = np.diff(tail, axis=0)
    relative_tol = plateau_fraction * rate
    diff_tol = np.maximum(relative_tol, noise_sigma * np.sqrt(2.0) * rn)
    # Least-squares tail slope, independent of a single last-read difference.
    t = np.arange(tail_reads, dtype=np.float32)
    t -= t.mean()
    tail_slope = np.sum(t[:, None, None] * (tail - plateau), axis=0) / np.sum(t*t)
    trend_tol = relative_tol + noise_sigma * rn / np.sqrt(np.sum(t*t))
    stable = (np.all(np.isfinite(tail), axis=0) &
              np.all(np.abs(tail_diff) <= diff_tol, axis=0) &
              (np.abs(tail_slope) <= trend_tol))
    rise = plateau - pedestal
    # An early interval that has already reached the tail cannot qualify.
    ref_end = _plateau_nanmedian(ref_reads[-3:])
    rise_ok = (np.isfinite(rise) & (rise >= minimum_rise_dn) &
               (plateau - ref_end >= 2 * np.maximum(rate, diff_tol)))
    # Reject overshoot/rollover: an earlier finite sample cannot be much
    # higher than the final plateau. Allow noise and a small rate increment.
    peak = np.full((ny, nx), -np.inf, dtype=np.float32)
    for read in cube[skip_initial_reads:]:
        np.maximum(peak, np.where(np.isfinite(read), read, -np.inf), out=peak)
    rollover_ok = peak <= plateau + np.maximum(rate, noise_sigma * rn)
    cutoff = pedestal + fraction * rise
    low = np.isfinite(cutoff) & (cutoff < minimum_cutoff_dn)
    high = (np.zeros_like(low) if maximum_cutoff_dn is None else
            (np.isfinite(cutoff) & (cutoff > maximum_cutoff_dn)))
    detected = ref_good & stable & rise_ok & rollover_ok & np.isfinite(cutoff) & ~low & ~high
    # First read at or above the actual fraction cutoff, zero-based.
    first = np.full((ny, nx), -1, np.int32)
    for i in range(skip_initial_reads, n):
        hit = detected & (first < 0) & np.isfinite(cube[i]) & (cube[i] >= cutoff)
        first[hit] = i
    detected &= (first >= 0)
    first[~detected] = -1

    def accepted(a):
        return np.where(detected, a, np.nan).astype(np.float32)

    return dict(cutoff=accepted(cutoff), plateau=accepted(plateau),
                pedestal=accepted(pedestal), rise=accepted(rise),
                rate=np.where(ref_good, rate, np.nan).astype(np.float32),
                tail_slope=accepted(tail_slope), first_read=first,
                valid_reference=ref_good, detected=detected,
                too_low=ref_good & stable & rise_ok & rollover_ok & low,
                too_high=ref_good & stable & rise_ok & rollover_ok & high)


def aggregate_plateaus(per_ramp, *, minimum_detected_ramps=3,
                       minimum_detection_fraction=0.5,
                       maximum_scatter_fraction=0.10):
    """Combine independent ramp detections, retaining raw measurement QC.

    Quality tests use the number of hits and robust scatter of the DN rise.
    Median cutoffs are computed per ramp before combination. Scatter is
    NaN with fewer than 3 hits; request >=3 for the default high-confidence map.
    """
    if (minimum_detected_ramps < 1 or not 0 <= minimum_detection_fraction <= 1
        or not np.isfinite(maximum_scatter_fraction) or maximum_scatter_fraction <= 0):
        raise ValueError('Invalid aggregation parameters')
    stack = lambda key: np.stack([m[key] for m in per_ramp], axis=0)
    nvalid = np.sum(stack('valid_reference'), axis=0, dtype=np.int32)
    ndet = np.sum(stack('detected'), axis=0, dtype=np.int32)
    detection_fraction = np.divide(ndet, nvalid, out=np.full(ndet.shape, np.nan, np.float32),
                                   where=nvalid > 0)
    cutoff = _plateau_nanmedian(stack('cutoff'))
    rise = _plateau_nanmedian(stack('rise'))
    rise_scatter = 1.4826 * _plateau_nanmedian(np.abs(stack('rise') - rise))
    cutoff_scatter = 1.4826 * _plateau_nanmedian(np.abs(stack('cutoff') - cutoff))
    rise_scatter[ndet < 3] = np.nan
    cutoff_scatter[ndet < 3] = np.nan
    inconsistent = (ndet >= 3) & (rise_scatter > maximum_scatter_fraction * rise)
    # Also test worst deviation: repeated identical values can make MAD zero.
    max_dev = np.max(np.where(np.isfinite(stack('rise')),
                             np.abs(stack('rise') - rise), 0), axis=0)
    inconsistent |= (ndet >= 2) & (max_dev > maximum_scatter_fraction * rise)
    max_cutoff_dev = np.max(np.where(np.isfinite(stack('cutoff')),
                                    np.abs(stack('cutoff') - cutoff), 0), axis=0)
    inconsistent |= (ndet >= 2) & (max_cutoff_dev > maximum_scatter_fraction * rise)
    too_few = ndet < minimum_detected_ramps
    low_conf = (nvalid > 0) & (detection_fraction < minimum_detection_fraction)
    accepted = np.isfinite(cutoff) & ~too_few & ~low_conf & ~inconsistent
    quality = np.zeros(ndet.shape, np.uint32)
    for mask, key in [(ndet == 0, 'NO_PLATEAU'), (too_few, 'TOO_FEW_RAMPS'),
                      (low_conf, 'LOW_CONFIDENCE'), (inconsistent, 'INCONSISTENT_RAMPS'),
                      ((ndet == 0) & np.any(stack('too_low'), axis=0), 'TOO_LOW'),
                      ((ndet == 0) & np.any(stack('too_high'), axis=0), 'TOO_HIGH')]:
        quality[mask] |= PLATEAU_DQ[key]
    quality[nvalid == 0] |= np.uint32(1 << 1)  # no usable early reference
    reads = _plateau_nanmedian(np.where(stack('first_read') >= 0, stack('first_read'), np.nan))
    return dict(SATURATION_RAW=cutoff.astype(np.float32),
                SAT_ACCEPTED=accepted.astype(np.uint8), SAT_QUALITY=quality,
                PLATEAU=_plateau_nanmedian(stack('plateau')).astype(np.float32),
                PEDESTAL=_plateau_nanmedian(stack('pedestal')).astype(np.float32),
                FULLWELL_DN=rise.astype(np.float32), FWSCAT=rise_scatter.astype(np.float32),
                SAT_SCATTER=cutoff_scatter.astype(np.float32),
                REF_DIFF=_plateau_nanmedian(stack('rate')).astype(np.float32),
                TAILSLOPE=_plateau_nanmedian(stack('tail_slope')).astype(np.float32),
                NDETECTED=ndet, NVALIDRAMPS=nvalid, SAT_FRACTION=detection_fraction,
                SAT_READ=np.where(np.isfinite(reads), np.rint(reads), -1).astype(np.int32))



_SAT_FILL_FALLBACK = np.uint32(1 << 3)
_SAT_FILL_NEIGHBOR = np.uint32(1 << 10)
_SAT_FILL_GLOBAL = np.uint32(1 << 11)
_SAT_FILL_AMP = np.uint32(1 << 12)
_SAT_FILL_REF = np.uint32(1 << 13)
_SAT_FILL_BPM = np.uint32(1 << 14)
_SAT_FILL_INVALID = np.uint32(1 << 15)
FILL_DQ = {'FALLBACK_USED': _SAT_FILL_FALLBACK, 'NEIGHBOR_FILL_USED': _SAT_FILL_NEIGHBOR,
           'GLOBAL_FILL_USED': _SAT_FILL_GLOBAL, 'AMP_FILL_USED': _SAT_FILL_AMP,
           'REFERENCE_PIXEL': _SAT_FILL_REF, 'BPM_EXCLUDED': _SAT_FILL_BPM,
           'INVALID_CUTOFF': _SAT_FILL_INVALID}
_SAT_LEGACY_REJECT = (1 << 4) | (1 << 5) | (1 << 8) | (1 << 9) | (1 << 7)


def validate_and_fill_saturation(raw, *, accepted=None, quality=None,
                                 bpm=None, n_channels=4, ref_width=4,
                                 minimum_dn=2000.0, maximum_dn=None,
                                 min_neighbors=4, max_neighbors=8,
                                 max_radius=10.0, logger=None):
    """Return filled map, masks, original QC and fill provenance.

    raw: measured absolute-DN map; accepted: boolean measurement QC mask.
    If accepted is None, existing quality flags are used when available.
    Without either mask, finite in-range raw values are assumed measured.
    BPM: optional 2D bool or 0/1 map; excluded from calibration donors, not edited.
    Channels are equal-width, contiguous vertical detector strips.
    Valid measured science pixels stay unchanged (represented in float32).
    Local donors: up to max_neighbors within max_radius Euclidean pixels,
    at least min_neighbors; median (not distance-weighted) resists outliers.
    Filled pixels cannot become donors; fallback medians also use original seeds.
    FILLTYPE: 0=measured, 1=local, 2=amp median, 3=detector median.
    """
    from scipy.spatial import cKDTree
    report = logger.info if logger is not None else print
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError('raw must be a nonempty two-dimensional cutoff map')
    ny, nx = raw.shape
    if n_channels < 1 or nx % n_channels:
        raise ValueError('nx must divide evenly into n_channels vertical strips')
    if ref_width < 0 or 2*ref_width >= min(ny,nx):
        raise ValueError('Invalid reference border width')
    if (not np.isfinite(minimum_dn) or minimum_dn <= 0 or
            (maximum_dn is not None and (not np.isfinite(maximum_dn) or maximum_dn < minimum_dn))):
        raise ValueError('Require finite positive cutoff bounds')
    if min_neighbors < 1 or max_neighbors < min_neighbors or not np.isfinite(max_radius) or max_radius <= 0:
        raise ValueError('Invalid local interpolation settings')
    def mask(a, default, name):
        if a is None:
            return np.full(raw.shape, default, bool)
        a = np.asarray(a)
        if a.shape != raw.shape:
            raise ValueError(f'{name} shape mismatch')
        if not np.all(np.isfinite(a)):
            raise ValueError(f'{name} contains nonfinite values')
        return a.astype(bool)
    if accepted is None and quality is not None:
        q = np.asarray(quality, dtype=np.uint32)
        accepted = (q & np.uint32(_SAT_LEGACY_REJECT | (1 << 6) | (1 << 3))) == 0
    trusted = mask(accepted, True, 'accepted')
    bad = mask(bpm, False, 'BPM')
    if quality is None:
        dq = np.zeros(raw.shape, np.uint32)
    else:
        dq = np.array(quality, dtype=np.uint32, copy=True)
        if dq.shape != raw.shape:
            raise ValueError('SAT_QUALITY shape mismatch')
    ref = np.zeros(raw.shape, bool)
    if ref_width:
        ref[:ref_width] = ref[-ref_width:] = True
        ref[:, :ref_width] = ref[:, -ref_width:] = True
    numeric = np.isfinite(raw) & (raw > 0) & (raw >= minimum_dn)
    if maximum_dn is not None:
        numeric &= raw <= maximum_dn
    seeds = trusted & numeric & ~bad & ~ref
    if not np.any(seeds):
        raise ValueError('No accepted science-pixel cutoff measurements: cannot construct a defensible map.')
    filled = np.where(seeds, raw, np.nan).astype(np.float32)
    kind = np.full(raw.shape, 255, np.uint8)
    kind[seeds] = 0
    distance = np.full(raw.shape, np.nan, np.float32)
    support = np.zeros(raw.shape, np.int32)
    global_median = np.median(raw[seeds])
    width = nx // n_channels
    report('\nSATURATION VALIDATION AND FILLING')
    report(f'Detector size: {ny} x {nx} ({raw.size:,} pixels)')
    report(f'Numerically invalid raw measurements: {(~numeric).sum():,}')
    report(f'Accepted original science donors:     {seeds.sum():,}')
    report(f'Reference pixels:                     {ref.sum():,}')
    report(f'BPM pixels excluded as donors:        {bad.sum():,}')
    for amp in range(n_channels):
        x0, x1 = amp*width, (amp+1)*width
        sub = np.s_[:, x0:x1]
        donor_yx = np.argwhere(seeds[sub])
        target_yx = np.argwhere(~seeds[sub])
        if not len(target_yx):
            report(f'Amp {amp+1}: no missing values')
            continue
        v = raw[sub][seeds[sub]]
        subfilled, subkind = filled[sub], kind[sub]
        subdistance, subsupport = distance[sub], support[sub]
        if v.size >= min_neighbors:
            tree = cKDTree(donor_yx)
            k = min(max_neighbors, v.size)
            # Chunk query to limit large allocations on poorly illuminated maps.
            for start in range(0, len(target_yx), 100_000):
                targets = target_yx[start:start+100_000]
                d, i = tree.query(targets, k=k, distance_upper_bound=np.nextafter(max_radius, np.inf))
                if k == 1:
                    d, i = d[:,None], i[:,None]
                valid = np.isfinite(d) & (i < len(v))
                ns = valid.sum(axis=1)
                good = ns >= min_neighbors
                if np.any(good):
                    values = np.where(valid[good], v[np.minimum(i[good], len(v)-1)], np.nan)
                    yy, xx = targets[good].T
                    subfilled[yy,xx] = np.nanmedian(values, axis=1)
                    subkind[yy,xx] = 1
                    subdistance[yy,xx] = np.max(np.where(valid[good], d[good], 0), axis=1)
                    subsupport[yy,xx] = ns[good]
        remain = subkind == 255
        if v.size >= min_neighbors:
            # Use a channel-wide median only when there is adequate support.
            subfilled[remain] = np.median(v)
            subkind[remain] = 2
            subsupport[remain] = v.size
        else:
            subfilled[remain] = global_median
            subkind[remain] = 3
            subsupport[remain] = seeds.sum()
        counts = [(subkind == i).sum() for i in range(4)]
        report(f'Amp {amp+1}: measured={counts[0]:,}, local={counts[1]:,}, '
              f'amp median={counts[2]:,}, detector median={counts[3]:,}')
    local, ampfill, globalfill = (kind == i for i in (1,2,3))
    dq[local] |= _SAT_FILL_FALLBACK | _SAT_FILL_NEIGHBOR
    dq[ampfill] |= _SAT_FILL_FALLBACK | _SAT_FILL_AMP
    dq[globalfill] |= _SAT_FILL_FALLBACK | _SAT_FILL_GLOBAL
    dq[ref] |= _SAT_FILL_REF
    dq[bad] |= _SAT_FILL_BPM
    dq[~numeric] |= _SAT_FILL_INVALID
    valid_final = np.isfinite(filled) & (filled > 0) & (filled >= minimum_dn)
    if maximum_dn is not None:
        valid_final &= filled <= maximum_dn
    if not valid_final.all() or not np.array_equal(filled[seeds], raw[seeds]):
        raise RuntimeError('Final cutoff map failed validation; no science-use output should be saved')
    if np.any(kind == 255):
        raise RuntimeError('Internal error: unclassified cutoff')
    report(f'Measured retained:     {seeds.sum():,} ({100*seeds.mean():.4f}% of full detector)')
    science = ~ref & ~bad
    coverage = seeds.sum() / science.sum()
    report(f'Measured eligible science pixels: {100*coverage:.4f}%')
    if coverage < 0.90:
        warnings.warn('Fewer than 90% of eligible science pixels have accepted measurements. Inspect before adopting this calibration; acquire more flats if needed.')
    report(f'Local interpolation:  {local.sum():,}')
    report(f'Amplifier medians:     {ampfill.sum():,}')
    report(f'Detector median:      {globalfill.sum():,}')
    report(f'Invalid final values: {(~valid_final).sum():,}')
    report(f'Final cutoff DN (min / median / max): {filled.min():.2f} / {np.median(filled):.2f} / {filled.max():.2f}')
    report('Original accepted measurements unchanged: True')
    if ampfill.any() or globalfill.any():
        warnings.warn('Some cutoffs are broad median estimates; inspect FILLTYPE before science use.')
    return dict(SATURATION=filled, SATURATION_RAW=raw.copy(),
                SAT_QUALITY=dq, SAT_ACCEPTED=trusted.astype(np.uint8),
                MEASURED=seeds.astype(np.uint8), SAT_ORIGINALLY_INVALID=(~seeds).astype(np.uint8), SAT_REJECTED=(~seeds).astype(np.uint8),
                FILLTYPE=kind, SAT_NEIGHBOR_FILLED=local.astype(np.uint8),
                SAT_AMPLIFIER_FILLED=ampfill.astype(np.uint8), SAT_GLOBAL_FILLED=globalfill.astype(np.uint8),
                SAT_UNRESOLVED=(~valid_final).astype(np.uint8),
                REFPIX=ref.astype(np.uint8), BPMEXCL=bad.astype(np.uint8),
                FILLSUP=support, FILLDIST=distance)



def finalize_plateau_saturation_map(products, *, bpm=None, n_channels=4,
                                    ref_width=4, minimum_saturation_dn=None,
                                    maximum_saturation_dn=None, min_neighbors=4,
                                    max_neighbors=8, max_radius=10.0, logger=None):
    """Validate and fill after plateau measurements on the entire detector.

    Keeps raw measurements, maps of the pedestal/plateau, ramp counts and
    scatter. Never interpolates measurement diagnostics. If no acceptable
    donor exists anywhere, raises ValueError instead of making up a map.
    """
    meta = dict(products.get('_PLATEAU_OPTIONS', {}))
    low = (meta.get('minimum_saturation_dn', 2000.0)
           if minimum_saturation_dn is None else minimum_saturation_dn)
    high = (meta.get('maximum_saturation_dn')
            if maximum_saturation_dn is None else maximum_saturation_dn)
    fills = validate_and_fill_saturation(
        products['SATURATION_RAW'], accepted=products.get('SAT_ACCEPTED'),
        quality=products.get('SAT_QUALITY'), bpm=bpm, n_channels=n_channels,
        ref_width=ref_width, minimum_dn=low, maximum_dn=high,
        min_neighbors=min_neighbors, max_neighbors=max_neighbors,
        max_radius=max_radius, logger=logger)
    result = dict(products)
    result.update(fills)
    meta.update(minimum_saturation_dn=low, maximum_saturation_dn=high,
                n_channels=n_channels, ref_width=ref_width, min_neighbors=min_neighbors,
                max_neighbors=max_neighbors, max_radius=max_radius, validate=True,
                bpm_excluded=bpm is not None)
    result['_PLATEAU_OPTIONS'] = meta
    return result


def _assemble_plateau_maps(shapes, get_block, *, fraction=0.95,
                           plateau_fraction=0.05, tail_reads=8,
                           skip_initial_reads=2, n_reference_differences=10,
                           minimum_reference_signal=1.0, read_noise_dn=0.0,
                           min_reference_snr=3.0, reference_mad_fraction=0.25,
                           noise_sigma=4.0, minimum_rise_dn=2000.0,
                           minimum_saturation_dn=2000.0, maximum_saturation_dn=None,
                           minimum_detected_ramps=3, minimum_detection_fraction=0.5,
                           maximum_ramp_scatter_fraction=0.10, block_rows=8,
                           bpm=None, n_channels=4, ref_width=4,
                           min_neighbors=4, max_neighbors=8, max_radius=10.0,
                           validate=True, signal_domain='DETCORR', logger=None):
    """Shared implementation for in-memory and FITS inputs."""
    report = logger.info if logger is not None else print
    if not shapes or not isinstance(block_rows, (int, np.integer)) or block_rows < 1:
        raise ValueError('Supply ramps and positive integer block_rows')
    if any(len(s) != 3 or min(s) < 1 for s in shapes):
        raise ValueError('Individual flat ramps must have shape (n_reads, ny, nx)')
    ny, nx = shapes[0][1:]
    if any(s[1:] != (ny,nx) for s in shapes):
        raise ValueError('All input detector dimensions must match')
    if len(shapes) < minimum_detected_ramps:
        raise ValueError('Fewer input ramps than minimum_detected_ramps; supply more flats or lower explicitly.')
    if signal_domain not in ('DETCORR','LINEAR'):
        raise ValueError("signal_domain must be 'DETCORR' or 'LINEAR'")
    rn = np.broadcast_to(np.asarray(read_noise_dn), (ny,nx))
    products = None
    for y0 in range(0, ny, block_rows):
        y1 = min(ny, y0 + block_rows)
        per_ramp = []
        for i in range(len(shapes)):
            block = get_block(i,y0,y1)
            per_ramp.append(measure_plateau_block(
                block, read_noise_dn=rn[y0:y1], fraction=fraction,
                skip_initial_reads=skip_initial_reads,
                reference_diffs=n_reference_differences, tail_reads=tail_reads,
                plateau_fraction=plateau_fraction,
                minimum_reference_dn=minimum_reference_signal,
                min_reference_snr=min_reference_snr,
                reference_mad_fraction=reference_mad_fraction, noise_sigma=noise_sigma,
                minimum_rise_dn=minimum_rise_dn, minimum_cutoff_dn=minimum_saturation_dn,
                maximum_cutoff_dn=maximum_saturation_dn))
            del block
        b = aggregate_plateaus(per_ramp, minimum_detected_ramps=minimum_detected_ramps,
                               minimum_detection_fraction=minimum_detection_fraction,
                               maximum_scatter_fraction=maximum_ramp_scatter_fraction)
        if products is None:
            products = {k: np.empty((ny,nx), dtype=v.dtype) for k,v in b.items()}
        for k,v in b.items():
            products[k][y0:y1] = v
        if y0 == 0 or y1 == ny or (y0 // block_rows) % 16 == 0:
            report(f'Plateau estimation: rows {y0}:{y1} / {ny}')
    # Save actual settings, not the old response-drop defaults.
    products['_PLATEAU_OPTIONS'] = dict(
        fraction=fraction, plateau_fraction=plateau_fraction, tail_reads=tail_reads,
        skip_initial_reads=skip_initial_reads, n_reference_differences=n_reference_differences,
        minimum_reference_signal=minimum_reference_signal, min_reference_snr=min_reference_snr,
        reference_mad_fraction=reference_mad_fraction, noise_sigma=noise_sigma,
        minimum_rise_dn=minimum_rise_dn, minimum_saturation_dn=minimum_saturation_dn,
        maximum_saturation_dn=maximum_saturation_dn,
        minimum_detected_ramps=minimum_detected_ramps,
        minimum_detection_fraction=minimum_detection_fraction,
        maximum_ramp_scatter_fraction=maximum_ramp_scatter_fraction, block_rows=block_rows,
        n_channels=n_channels, ref_width=ref_width, min_neighbors=min_neighbors,
        max_neighbors=max_neighbors, max_radius=max_radius, validate=False,
        signal_domain=signal_domain, n_ramps=len(shapes),
        read_noise_dn=(float(read_noise_dn) if np.ndim(read_noise_dn)==0 else 'MAP'))
    report('PLATEAU MEASUREMENT SUMMARY (before interpolation)')
    detected = np.isfinite(products['SATURATION_RAW'])
    measured = products['SAT_ACCEPTED'].astype(bool)
    report(f'Input ramps:              {len(shapes)}')
    report(f'Any plateau measurements: {detected.sum():,}/{detected.size:,}')
    report(f'Passed measurement QC:    {measured.sum():,}/{measured.size:,}')
    if measured.any():
        for k in ('PLATEAU','PEDESTAL','FULLWELL_DN','SATURATION_RAW'):
            report(f'Median {k}: {np.median(products[k][measured]):.3f} DN')
    if validate:
        products = finalize_plateau_saturation_map(
            products, bpm=bpm, n_channels=n_channels, ref_width=ref_width,
            minimum_saturation_dn=minimum_saturation_dn, maximum_saturation_dn=maximum_saturation_dn,
            min_neighbors=min_neighbors, max_neighbors=max_neighbors, max_radius=max_radius,
            logger=logger)
    return products


def create_saturation_map_plateau(ramps, **options):
    """Main in-memory API for an existing sat_data array.

    ramps: 4-D (n_ramps, n_reads, ny, nx), or sequence of 3-D arrays.
    See _assemble_plateau_maps() for options. The default estimates the
    95% empirical plateau cutoff and validates/fills missing measurements.
    Pass validate=False to inspect raw measurements first; later call
    finalize_plateau_saturation_map(result, ...).
    Input ramps are never changed. Only a row block per ramp is converted.
    Returns a dictionary with legacy keys plus new plateau diagnostics.
    """
    if isinstance(ramps, np.ndarray):
        if ramps.ndim == 3:
            ramps = (ramps,)
        elif ramps.ndim != 4:
            raise ValueError('ramps must be 4D (ramps, reads, y, x) or a sequence of 3D arrays')
    else:
        ramps = tuple(np.asarray(r) for r in ramps)
    return _assemble_plateau_maps(
        [r.shape for r in ramps],
        lambda i,y0,y1: ramps[i][:,y0:y1,:], **options)


def create_saturation_map_plateau_from_fits(input_files, output=None, *,
                                             extension=0, overwrite=False,
                                             **options):
    """Alternative API for multiple FITS files, without a full 4D allocation."""
    from contextlib import ExitStack
    from astropy.io import fits
    paths = [Path(p).resolve() for p in input_files]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Provide distinct input flat-ramp paths')
    with ExitStack() as context:
        files = [context.enter_context(fits.open(p, memmap=False)) for p in paths]
        images = [f[extension] for f in files]
        # Verify obvious mode/cadence/unit mismatches when header cards exist.
        for key in ('CAMERA','MCLOCK','BUNIT'):
            values = {str(h.header.get(key, f[0].header.get(key))).strip().upper()
                      for f,h in zip(files,images)
                      if h.header.get(key, f[0].header.get(key)) is not None}
            if len(values) > 1:
                raise ValueError(f'Inconsistent {key}: {values}')
        hdr = files[0][0].header.copy()
        result = _assemble_plateau_maps(
            [h.shape for h in images],
            lambda i,y0,y1: images[i].section[:,y0:y1,:], **options)
    if output is not None:
        write_plateau_saturation_fits(result, output, header=hdr, filenames=paths,
                                      overwrite=overwrite)
    return result




def compare_plateau_to_legacy(products, old_raw, *, old_accepted=None, logger=None):
    """Compare maps in the SAME DN domain, using measured science pixels only.

    old_raw should be the old SATURATION_RAW, not the filled SATURATION map.
    old_accepted should select original trusted measurements if available.
    """
    report = logger.info if logger is not None else print
    old = np.asarray(old_raw, dtype=float)
    ped, rise = products['PEDESTAL'],products['FULLWELL_DN']
    if old.shape != ped.shape:
        raise ValueError('Old saturation map shape mismatch')
    seed = products.get('MEASURED',products['SAT_ACCEPTED']).astype(bool)
    valid = seed & np.isfinite(old) & (old > 0) & np.isfinite(ped) & np.isfinite(rise) & (rise > 0)
    if old_accepted is not None:
        if np.shape(old_accepted) != old.shape:
            raise ValueError('Old acceptance mask shape mismatch')
        valid &= np.asarray(old_accepted,bool)
    ratio = np.full(old.shape,np.nan,np.float32)
    delta = ratio.copy()
    ratio[valid] = (old[valid]-ped[valid])/rise[valid]
    delta[valid] = old[valid]-products['SATURATION_RAW'][valid]
    report(f'Mutually measured pixels: {valid.sum():,}')
    if valid.any():
        report(f'Old cutoff fraction (5/50/95 percentiles): {np.percentile(ratio[valid],[5,50,95])}')
        report(f'Median old minus new cutoff: {np.median(delta[valid]):.2f} DN')
    return dict(OLD_FRACTION=ratio, OLD_MINUS_NEW=delta, VALID=valid)


def plot_plateau_saturation(products, *, comparison=None, output_path=None,
                            figsize=(15,9), dpi=150):
    """Plot raw measurements, validated thresholds and donor provenance."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    raw = products['SATURATION_RAW']
    final = products.get('SATURATION')
    measured = products.get('MEASURED',products['SAT_ACCEPTED']).astype(bool)
    fig,axes = plt.subplots(2,3,figsize=figsize,constrained_layout=True)
    for ax,key,title in zip(axes[0],('PLATEAU','SATURATION_RAW','SATURATION'),
                           ('Measured plateau','Raw cutoff','Validated cutoff')):
        img = products.get(key)
        if img is None:
            ax.set_title('Validation not yet performed')
            ax.axis('off')
            continue
        vals = img[measured & np.isfinite(img)]
        if vals.size:
            lo,hi=np.percentile(vals,[2,98])
            if hi<=lo: hi=lo+1
        else: lo,hi=0,1
        im=ax.imshow(img,origin='lower',cmap='viridis',vmin=lo,vmax=hi)
        ax.set_title(title)
        fig.colorbar(im,ax=ax,label='DN',shrink=.8)
    ax=axes[1,0]
    if measured.any():
        ax.hist(raw[measured],bins=100,histtype='step',label='Measured')
        if final is not None and (~measured).any():
            ax.hist(final[~measured],bins=100,histtype='step',label='Estimated')
        ax.legend()
    ax.set(xlabel='Absolute cutoff (DN)',ylabel='Pixels',title='Cutoff distribution')
    ax=axes[1,1]
    if 'FILLTYPE' in products:
        cmap=ListedColormap(['#007d63','#59a6e8','#efb342','#bd4d4d'])
        im=ax.imshow(products['FILLTYPE'],origin='lower',cmap=cmap,norm=BoundaryNorm(np.arange(-.5,4.5),4))
        cb=fig.colorbar(im,ax=ax,ticks=range(4),shrink=.8)
        cb.ax.set_yticklabels(['Measured','Local','Amp median','Detector median'])
        ax.set_title('Cutoff provenance')
    else:
        im=ax.imshow(measured,origin='lower',vmin=0,vmax=1,cmap='viridis')
        fig.colorbar(im,ax=ax,shrink=.8)
        ax.set_title('Measurement acceptance')
    ax=axes[1,2]
    if comparison is not None:
        ratio=comparison['OLD_FRACTION']
        if np.isfinite(ratio).any():
            ax.hist(ratio[np.isfinite(ratio)],bins=100,histtype='step')
        fraction=products.get('_PLATEAU_OPTIONS',{}).get('fraction',.95)
        ax.axvline(fraction,ls='--',color='tab:red',label=f'{100*fraction:g}% target')
        ax.legend()
        ax.set(xlabel='(Old cutoff − pedestal) / plateau rise',ylabel='Pixels',title='Old cutoff fraction')
    else:
        im=ax.imshow(products['SAT_FRACTION'],origin='lower',cmap='viridis',vmin=0,vmax=1)
        fig.colorbar(im,ax=ax,shrink=.8)
        ax.set_title('Fraction of usable ramps detected')
    if output_path is not None:
        output_path=Path(output_path)
        output_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(output_path,dpi=dpi,bbox_inches='tight')
    return fig,axes

###################plotting################################################
def plot_sat(
    result, *, title='Saturation calibration', bins=100,
    figsize=(15, 11), map_percentiles=(1, 99), log_counts=True,
    output_path=None, dpi=180):
    """Plot a single 2x2 figure and return (fig, axes).

    Panels: final DN map; accepted raw versus final DN distributions;
    saturation detection fraction; final-map provenance.
    Works with create_saturation_map() and create_saturation_map_from_fits().
    Display limits affect only the DN-map colors, never the data/histograms.
    Each histogram sample represents one detector pixel, not one ramp.
    NaNs are omitted from distributions and displayed gray in detector maps.
    This function does not alter result or interpolate any values.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    required = ('SATURATION', 'SATURATION_RAW', 'SAT_FRACTION',
                'SAT_ORIGINALLY_INVALID', 'SAT_NEIGHBOR_FILLED', 'SAT_GLOBAL_FILLED')
    maps = {key: np.asarray(result[key]) for key in required}
    shape = maps['SATURATION'].shape
    if len(shape) != 2 or min(shape) == 0:
        raise ValueError('SATURATION must be a nonempty 2-D map.')
    if any(value.shape != shape for value in maps.values()):
        raise ValueError('All diagnostic maps must share the detector shape.')
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')
    lo, hi = map_percentiles
    if not (0 <= lo < hi <= 100):
        raise ValueError('map_percentiles must satisfy 0 <= low < high <= 100.')

    final = maps['SATURATION']
    raw = maps['SATURATION_RAW']
    rejected = maps['SAT_ORIGINALLY_INVALID'].astype(bool)
    neighbor = maps['SAT_NEIGHBOR_FILLED'].astype(bool)
    global_fill = maps['SAT_GLOBAL_FILLED'].astype(bool)
    finite_final = np.isfinite(final)
    accepted_raw = np.isfinite(raw) & ~rejected
    raw_values = raw[accepted_raw]
    final_values = final[finite_final]
    npixels = final.size

    fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#d0d0d0')
    vmin, vmax = (0., 1.)
    if final_values.size:
        vmin, vmax = np.percentile(final_values, (lo, hi))
        if vmin == vmax:
            padding = max(abs(float(vmin)) * 0.01, 1.)
            vmin, vmax = vmin - padding, vmax + padding
    im = axes[0, 0].imshow(np.ma.masked_invalid(final), origin='lower',
                            interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f'Final saturation threshold\nFinite: {final_values.size:,}/{npixels:,} pixels')
    fig.colorbar(im, ax=axes[0, 0], label='Saturation threshold (DN)', extend='both')

    ax = axes[0, 1]
    if raw_values.size or final_values.size:
        minima = [float(v.min()) for v in (raw_values, final_values) if v.size]
        maxima = [float(v.max()) for v in (raw_values, final_values) if v.size]
        left, right = min(minima), max(maxima)
        if left == right:
            padding = max(abs(left) * 0.01, 1.)
            left, right = left - padding, right + padding
        edges = np.linspace(left, right, bins + 1)
        if final_values.size:
            ax.hist(final_values, bins=edges, histtype='step', linewidth=1.8,
                    color='#c96c12', label=f'Final map ({final_values.size:,})')
        if raw_values.size:
            ax.hist(raw_values, bins=edges, histtype='step', linewidth=1.6,
                    linestyle='--', color='#2463a6',
                    label=f'Accepted raw measurements ({raw_values.size:,})')
        if log_counts:
            ax.set_yscale('log')
        ax.legend(fontsize=9)
        if final_values.size:
            p16, median, p84 = np.percentile(final_values, (16, 50, 84))
            ax.axvline(median, color='0.4', linewidth=1, linestyle=':')
            ax.text(.98, .95, f'Final median: {median:,.0f} DN\n'
                    f'16–84%: {p16:,.0f}–{p84:,.0f} DN',
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
    else:
        ax.text(.5, .5, 'No finite saturation values', ha='center', va='center', transform=ax.transAxes)
    ax.set(title='Per-pixel saturation DN distribution', xlabel='Saturation threshold (DN)',
           ylabel='Number of detector pixels')
    ax.grid(alpha=.2)

    fraction = np.ma.masked_invalid(maps['SAT_FRACTION'])
    im = axes[1, 0].imshow(fraction, origin='lower', interpolation='nearest',
                            cmap=cmap, vmin=0, vmax=1)
    axes[1, 0].set_title('Saturation detection fraction\nNDETECTED / NVALIDRAMPS (before filling)')
    fig.colorbar(im, ax=axes[1, 0], label='Detection fraction')

    # Disjoint categories; nonfinite final values always count as unresolved.
    provenance = np.full(shape, 3, dtype=np.uint8)
    provenance[finite_final & ~rejected] = 0
    provenance[finite_final & neighbor] = 1
    provenance[finite_final & global_fill] = 2
    labels = ('Measured', 'Neighbor filled', 'Global fallback', 'Unresolved')
    colors = ('#287a56', '#3478b7', '#e2a32b', '#d0d0d0')
    counts = np.bincount(provenance.ravel(), minlength=4)
    im = axes[1, 1].imshow(provenance, origin='lower', interpolation='nearest',
                            cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(5)-.5, 4))
    axes[1, 1].set_title('Final-map provenance')
    cb = fig.colorbar(im, ax=axes[1, 1], ticks=range(4))
    cb.ax.set_yticklabels([f'{label}: {count:,} ({100*count/npixels:.2f}%)'
                          for label, count in zip(labels, counts)])
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.set(xlabel='Detector column', ylabel='Detector row')
    fig.suptitle(title, fontsize=16)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    return fig, axes

