import numpy as np
from astropy.io import fits
from scipy.ndimage import convolve, median_filter
from scipy.interpolate import griddata
import os
from astropy.stats import sigma_clipped_stats
from astropy.convolution import convolve as astropy_convolve
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans
from scipy.stats import median_abs_deviation
import time
from keckdrpframework.primitives.base_primitive import BasePrimitive
from scalesdrp.primitives.scales_file_primitives import scales_fits_writer
from scalesdrp.core.scales_pkg_resources import get_resource_path
import time
from scipy import sparse
from scipy.ndimage import median_filter, binary_dilation, label, minimum_filter
######### bpm correction ############################
# ============================================================
# DQ BIT DEFINITIONS
# ============================================================
DQ_BITS = {
    "NONFINITE":        1,
    "UNSTABLE":         2,
    "HOT":              4,
    "COLD":             8,
    "LOW_QE":           16,
    "HIGH_RESPONSE":    32,
    "SPATIAL_OUTLIER":  64,
    "ADJ_HOT":          128,
    "ADJ_LOW_QE":       256,
    "ADJ_OPEN":         512,
    "CLUSTER":          1024,
    "REFERENCE_PIXEL":  2048,
}


def robust_sigma_from_mad(values, floor=1e-6):
    '''
    This estimates a robust standard deviation using Median Absolute Deviation.
    '''
    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return floor

    med = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - med))
    #Converts MAD to Gaussian-equivalent sigma
    return max(1.4826 * mad, floor)


def add_bit(dq_map, mask, bit_name):
    #This adds a DQ flag to selected pixels.
    dq_map[mask] |= DQ_BITS[bit_name]


def make_reference_pixel_mask(shape, ref_width=4):
    #Creates a reference-pixel mask for the 4-pixel detector border.
    ny, nx = shape

    ref_mask = np.zeros((ny, nx), dtype=bool)
    ref_mask[:, :ref_width] = True
    ref_mask[:, nx-ref_width:] = True
    ref_mask[:ref_width, :] = True
    ref_mask[ny-ref_width:, :] = True

    science_mask = ~ref_mask
    return ref_mask, science_mask


def expand_neighbors(mask, science_mask=None, radius=1):
    #This flags neighbors around bad pixels. radius 1==> 3x3 box
    if radius <= 0:
        expanded = mask.copy()
    else:
        structure = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        expanded = binary_dilation(mask, structure=structure)

    adjacent = expanded & (~mask)

    if science_mask is not None:
        adjacent &= science_mask
    #return neighbour only mask
    return adjacent


def detect_clusters(mask, min_cluster_size=6, science_mask=None):
    #detect connected groups on bad pixels
    work = mask.copy()

    if science_mask is not None:
        work &= science_mask
    #define 8 connected neighbours
    structure = np.ones((3, 3), dtype=int)
    labels, nlab = label(work, structure=structure)

    cluster_mask = np.zeros_like(mask, dtype=bool)
    #loop through each connected component
    for lab in range(1, nlab + 1):
        comp = labels == lab
        #if the connected component is large enough
        if np.sum(comp) >= min_cluster_size:
            cluster_mask |= comp

    return cluster_mask


def save_category_maps(output_dir, prefix, masks, dq_map, final_bpm, products=None):
    os.makedirs(output_dir, exist_ok=True)

    fits.PrimaryHDU(final_bpm.astype(np.uint8)).writeto(
        os.path.join(output_dir, f"{prefix}_bpm_bool.fits"),
        overwrite=True,
    )

    fits.PrimaryHDU(dq_map.astype(np.uint16)).writeto(
        os.path.join(output_dir, f"{prefix}_dq.fits"),
        overwrite=True,
    )

    for name, mask in masks.items():
        fits.PrimaryHDU(mask.astype(np.uint8)).writeto(
            os.path.join(output_dir, f"{prefix}_{name}.fits"),
            overwrite=True,
        )

    if products is not None:
        for name, arr in products.items():
            if arr is None:
                continue
            fits.PrimaryHDU(arr).writeto(
                os.path.join(output_dir, f"{prefix}_{name}.fits"),
                overwrite=True,
            )

# ============================================================

def remove_frame_common_mode(
    stack,
    stats_mask,
    remove_global=True,
    remove_rows=True,
    remove_cols=False,
):
    """
    This one used to estimate unstable pixels.
    Remove frame-to-frame common-mode structure before estimating
    temporal instability.

    This removes frmae to frame structure before measuring temporal instability
    like the cross hatching stripes of the imager.

    Parameters
    ----------
    stack : ndarray
        Shape = (n_frames, ny, nx)
    stats_mask : 2D bool
        True where pixels should be used for statistics.
    remove_global : bool
        Subtract one global median per frame.
    remove_rows : bool
        Subtract one row median per frame.
    remove_cols : bool
        Subtract one column median per frame.

    Returns
    -------
    clean_stack : ndarray
        Common-mode corrected stack.
    """
    clean = np.asarray(stack, dtype=np.float32).copy()
    n_frames, ny, nx = clean.shape

    for k in range(n_frames):
        frame = clean[k].copy()

        good = stats_mask & np.isfinite(frame)

        if remove_global and np.any(good):
            frame -= np.nanmedian(frame[good])

        if remove_rows:
            for y in range(ny):
                row_good = stats_mask[y, :] & np.isfinite(frame[y, :])
                if np.any(row_good):
                    frame[y, :] -= np.nanmedian(frame[y, row_good])

        if remove_cols:
            for x in range(nx):
                col_good = stats_mask[:, x] & np.isfinite(frame[:, x])
                if np.any(col_good):
                    frame[:, x] -= np.nanmedian(frame[col_good, x])

        clean[k] = frame
    #return common mode corrected stack
    return clean


def detect_unstable_pixels_from_temporal_scatter(
    stack,
    stats_mask,
    temporal_sigma_thresh=10.0,
    mad_floor=1e-6,
    remove_global=True,
    remove_rows=True,
    remove_cols=False,
):
    """
    Detect temporally unstable pixels using excess temporal scatter.

    Old method:
        Count how many frames a pixel deviates from its own temporal median.

    Problem:
        Common-mode row/stripe variations can look like unstable pixels.

    New method:
        1. Remove frame-level global/row/column structure.
        2. Compute per-pixel temporal scatter.
        3. Compare each pixel's temporal scatter against the detector population.

    This detects pixels that are truly noisy/flickering relative to other pixels.
    """
    #clean the common mode
    clean_stack = remove_frame_common_mode(
        stack,
        stats_mask=stats_mask,
        remove_global=remove_global,
        remove_rows=remove_rows,
        remove_cols=remove_cols,
    )
    #for each pixel, calaculate the temporal MAD across the frames
    temporal_median = np.nanmedian(clean_stack, axis=0)

    temporal_mad = np.nanmedian(
        np.abs(clean_stack - temporal_median[None, :, :]),
        axis=0,
    )

    temporal_sigma_map = 1.4826 * temporal_mad

    valid = np.isfinite(temporal_sigma_map) & stats_mask

    unstable = np.zeros_like(stats_mask, dtype=bool)

    if not np.any(valid):
        return unstable, temporal_sigma_map, np.nan
    #median temporal noise level
    population_median = np.nanmedian(temporal_sigma_map[valid])
    #scatter of the temporal noise values
    population_sigma = robust_sigma_from_mad(
        temporal_sigma_map[valid],
        floor=mad_floor,
    )
    #define unstable threshold
    threshold = population_median + temporal_sigma_thresh * population_sigma

    unstable = temporal_sigma_map > threshold
    unstable &= stats_mask

    print(f"Temporal scatter median: {population_median:.6g}")
    print(f"Temporal scatter sigma:  {population_sigma:.6g}")
    print(f"Temporal unstable thresh: {threshold:.6g}")
    #Returns unstable mask, temporal sigma map, and threshold
    return unstable, temporal_sigma_map, threshold


# ============================================================

def generate_bpm_classified_v4(
    image_stack,
    stack_name="Image Stack",
    mode="dark",

    # reference pixels
    ref_width=4,
    flag_reference_pixels=True,
    exclude_reference_from_stats=True,

    # temporal instability
    temporal_sigma_thresh=10.0,
    temporal_remove_global=True,
    temporal_remove_rows=True,
    temporal_remove_cols=False,

    # spatial local outlier
    spatial_sigma_thresh=8.0,
    spatial_kernel_size=7,
    min_frames_bad_spatial=4,

    # dark hot/cold
    dark_hot_sigma=8.0,
    dark_cold_sigma=8.0,

    # flat response / QE
    normalize_flats=True,
    flat_norm_kernel_size=31,
    flat_low_response_thresh=0.4,
    flat_high_response_thresh=1.5,

    # neighbor and cluster logic
    neighbor_radius=0,
    cluster_min_size=6,

    # general
    mad_floor_fraction=0.05,
):
    """
    Generate classified detector BPM from dark & flat slope-image stacks.

    Categories
    ----------
    NONFINITE
        NaN/Inf in calibration frames.

    UNSTABLE
        Excess temporal scatter after removing frame-level common-mode,
        row, and optionally column structure.

    HOT
        Dark-stack only. Persistent high dark current.

    COLD
        Dark-stack only. Persistent low dark signal.

    LOW_QE
        Flat-stack only. Low normalized flat response.

    HIGH_RESPONSE
        Flat-stack only. High normalized flat response / open-like pixel.

    SPATIAL_OUTLIER
        Persistent local spatial outlier across frames.

    ADJ_*
        Neighbor pixels around selected defect classes.

    CLUSTER
        Connected group of core bad pixels.

    REFERENCE_PIXEL
        Four-pixel detector reference border.

    Returns
    -------
    final_bpm : 2D bool
    dq_map : 2D uint16
    masks : dict
    products : dict
    """
    if image_stack.ndim != 3:
        raise ValueError("image_stack must have shape (n_frames, ny, nx)")

    if mode not in {"dark", "flat"}:
        raise ValueError("mode must be 'dark' or 'flat'")

    stack = np.asarray(image_stack, dtype=np.float32)
    n_frames, ny, nx = stack.shape

    if spatial_kernel_size % 2 == 0:
        spatial_kernel_size += 1

    if flat_norm_kernel_size % 2 == 0:
        flat_norm_kernel_size += 1

    print(f"\n=== Generating classified BPM for: {stack_name} ===")
    print(f"Mode: {mode}")
    print(f"Stack shape: {stack.shape}")

    #create reference mask and science mask
    ref_mask, science_mask = make_reference_pixel_mask((ny, nx), ref_width=ref_width)

    stats_mask = science_mask.copy() if exclude_reference_from_stats else np.ones((ny, nx), dtype=bool)

    dq_map = np.zeros((ny, nx), dtype=np.uint16)

    masks = {
        "nonfinite": np.zeros((ny, nx), dtype=bool),
        "unstable": np.zeros((ny, nx), dtype=bool),
        "hot": np.zeros((ny, nx), dtype=bool),
        "cold": np.zeros((ny, nx), dtype=bool),
        "low_qe": np.zeros((ny, nx), dtype=bool),
        "high_response": np.zeros((ny, nx), dtype=bool),
        "spatial_outlier": np.zeros((ny, nx), dtype=bool),
        "adj_hot": np.zeros((ny, nx), dtype=bool),
        "adj_low_qe": np.zeros((ny, nx), dtype=bool),
        "adj_open": np.zeros((ny, nx), dtype=bool),
        "cluster": np.zeros((ny, nx), dtype=bool),
        "reference_pixel": ref_mask.copy(),
        "science_pixel": science_mask.copy(),
    }

    if flag_reference_pixels:
        add_bit(dq_map, ref_mask, "REFERENCE_PIXEL")

    # 0. Non-finite pixels
    # --------------------------------------------------
    nonfinite_any = np.any(~np.isfinite(stack), axis=0)
    nonfinite_any &= stats_mask

    masks["nonfinite"] = nonfinite_any
    add_bit(dq_map, nonfinite_any, "NONFINITE")

    print(f"Reference pixels: {np.sum(ref_mask)}")
    print(f"Science pixels:   {np.sum(science_mask)}")
    print(f"Any-frame non-finite science pixels: {np.sum(nonfinite_any)}")


    # 1. Median image
    stack_median = np.nanmedian(stack, axis=0)

    # 2. NEW temporal instability
    start = time.time()

    unstable, temporal_sigma_map, temporal_unstable_threshold = (
        detect_unstable_pixels_from_temporal_scatter(
            stack,
            stats_mask=stats_mask,
            temporal_sigma_thresh=temporal_sigma_thresh,
            remove_global=temporal_remove_global,
            remove_rows=temporal_remove_rows,
            remove_cols=temporal_remove_cols,
        )
    )

    masks["unstable"] = unstable
    add_bit(dq_map, unstable, "UNSTABLE")

    print(f"Unstable pixels: {np.sum(unstable)} ({time.time() - start:.2f}s)")

    # --------------------------------------------------
    # 3. Dark-specific hot/cold
    # --------------------------------------------------
    dark_level_image = None

    if mode == "dark":
        finite = np.isfinite(stack_median) & stats_mask
        #global dark level
        global_dark_med = np.nanmedian(stack_median[finite])
        #robust scatter of dark levels
        global_dark_sigma = robust_sigma_from_mad(stack_median[finite])
        #flags hot pixels
        hot = stack_median > (
            global_dark_med + dark_hot_sigma * global_dark_sigma
        )
        #flags cold pixels
        cold = stack_median < (
            global_dark_med - dark_cold_sigma * global_dark_sigma
        )

        hot &= finite
        cold &= finite

        masks["hot"] = hot
        masks["cold"] = cold

        add_bit(dq_map, hot, "HOT")
        add_bit(dq_map, cold, "COLD")

        dark_level_image = stack_median

        print(f"Dark global median: {global_dark_med:.6g}")
        print(f"Dark robust sigma:  {global_dark_sigma:.6g}")
        print(f"Hot pixels:         {np.sum(hot)}")
        print(f"Cold pixels:        {np.sum(cold)}")

    # --------------------------------------------------
    # 4. Flat-specific low-QE/high-response
    # --------------------------------------------------
    flat_response = None

    if mode == "flat":
        flat_med = stack_median.copy()
        finite = np.isfinite(flat_med) & stats_mask

        fill_value = np.nanmedian(flat_med[finite]) if np.any(finite) else 1.0

        flat_fill = flat_med.copy()
        flat_fill[~finite] = fill_value
        #normalize the flat with the defined kernal size
        if normalize_flats:
            illum = median_filter(
                flat_fill,
                size=flat_norm_kernel_size,
                mode="reflect",
            )
            #prevents division by 0
            illum[~np.isfinite(illum) | (illum <= 1e-6)] = 1e-6
            flat_response = flat_fill / illum
        else:
            norm = np.nanmedian(flat_fill[finite]) if np.any(finite) else 1.0
            if norm <= 0:
                norm = 1.0
            flat_response = flat_fill / norm
        #low and high QE mask cutoff
        low_qe = flat_response < flat_low_response_thresh
        high_response = flat_response > flat_high_response_thresh

        low_qe &= finite
        high_response &= finite

        masks["low_qe"] = low_qe
        masks["high_response"] = high_response

        add_bit(dq_map, low_qe, "LOW_QE")
        add_bit(dq_map, high_response, "HIGH_RESPONSE")

        print(f"Flat low-QE pixels:        {np.sum(low_qe)}")
        print(f"Flat high-response pixels: {np.sum(high_response)}")
        print(f"Flat response median:      {np.nanmedian(flat_response[finite]):.6g}")

    # --------------------------------------------------
    # 5. Spatial persistent outliers
    # --------------------------------------------------
    start = time.time()

    spatial_count = np.zeros((ny, nx), dtype=np.uint16)
    #loop over each frame
    for i in range(n_frames):
        frame = stack[i].copy()

        finite = np.isfinite(frame) & stats_mask
        fill_value = np.nanmedian(frame[finite]) if np.any(finite) else 0.0

        frame_fill = frame.copy()
        frame_fill[~finite] = fill_value

        if mode == "flat" and normalize_flats:
            illum = median_filter(
                frame_fill,
                size=flat_norm_kernel_size,
                mode="reflect",
            )
            illum[~np.isfinite(illum) | (illum <= 1e-6)] = 1e-6
            test_frame = frame_fill / illum
        else:
            test_frame = frame_fill
        #local median of the image
        local_med = median_filter(
            test_frame,
            size=spatial_kernel_size,
            mode="reflect",
        )

        abs_dev = np.abs(test_frame - local_med)
        #local robust scatter
        local_mad = median_filter(
            abs_dev,
            size=spatial_kernel_size,
            mode="reflect",
        )

        local_sigma = 1.4826 * local_mad

        finite_local_sigma = local_sigma[
            np.isfinite(local_sigma) & (local_sigma > 0) & stats_mask
        ]

        if finite_local_sigma.size > 0:
            local_sigma_floor = max(
                np.nanmedian(finite_local_sigma) * mad_floor_fraction,
                1e-6,
            )
        else:
            local_sigma_floor = 1e-6

        local_sigma[
            ~np.isfinite(local_sigma) | (local_sigma <= 0)
        ] = local_sigma_floor
        #spatial cutoff applied
        spatial_outlier = abs_dev > (spatial_sigma_thresh * local_sigma)
        spatial_outlier &= stats_mask

        spatial_count += spatial_outlier.astype(np.uint16)

    spatial_bpm = spatial_count >= min_frames_bad_spatial
    spatial_bpm &= stats_mask

    masks["spatial_outlier"] = spatial_bpm
    add_bit(dq_map, spatial_bpm, "SPATIAL_OUTLIER")

    print(f"Spatial persistent outliers: {np.sum(spatial_bpm)} ({time.time() - start:.2f}s)")

    # --------------------------------------------------
    # 6. Find neighbors of each catogery
    # --------------------------------------------------
    adj_hot = expand_neighbors(
        masks["hot"],
        science_mask=science_mask,
        radius=neighbor_radius,
    )

    adj_low_qe = expand_neighbors(
        masks["low_qe"],
        science_mask=science_mask,
        radius=neighbor_radius,
    )

    adj_open = expand_neighbors(
        masks["high_response"],
        science_mask=science_mask,
        radius=neighbor_radius,
    )

    masks["adj_hot"] = adj_hot
    masks["adj_low_qe"] = adj_low_qe
    masks["adj_open"] = adj_open

    add_bit(dq_map, adj_hot, "ADJ_HOT")
    add_bit(dq_map, adj_low_qe, "ADJ_LOW_QE")
    add_bit(dq_map, adj_open, "ADJ_OPEN")

    print(f"Adjacent-to-hot pixels:       {np.sum(adj_hot)}")
    print(f"Adjacent-to-low-QE pixels:    {np.sum(adj_low_qe)}")
    print(f"Adjacent-to-open-like pixels: {np.sum(adj_open)}")

    # --------------------------------------------------
    # 7. Cluster detection
    # --------------------------------------------------
    #combine all primary bad pixels
    core_defect_mask = (
        masks["nonfinite"]
        | masks["unstable"]
        | masks["hot"]
        | masks["cold"]
        | masks["low_qe"]
        | masks["high_response"]
        | masks["spatial_outlier"]
    )

    cluster_mask = detect_clusters(
        core_defect_mask,
        min_cluster_size=cluster_min_size,
        science_mask=science_mask,
    )

    masks["cluster"] = cluster_mask
    add_bit(dq_map, cluster_mask, "CLUSTER")

    print(f"Cluster pixels: {np.sum(cluster_mask)}")

    # --------------------------------------------------
    # 8. Final summary
    # --------------------------------------------------
    final_bpm = dq_map != 0

    print(f"\nSummary for {stack_name}:")
    for key, mask in masks.items():
        print(f"  {key:18s}: {np.sum(mask):8d}")

    print(f"  {'TOTAL':18s}: {np.sum(final_bpm):8d}")
    print(f"  Fraction flagged: {100.0 * np.sum(final_bpm) / final_bpm.size:.4f}%")

    products = {
        "stack_median": stack_median,
        "temporal_sigma_map": temporal_sigma_map,
        "temporal_unstable_threshold": np.array([temporal_unstable_threshold], dtype=np.float32),
        "spatial_count": spatial_count,
        "flat_response": flat_response,
        "dark_level_image": dark_level_image,
    }

    return final_bpm, dq_map, masks, products

############# R.matrix based .npz FILE bpm correction #########################
def bpm_correction(bpmap, min_good_pixels=4, max_box_size=21):
    """
    Build a sparse matrix that replaces BPM pixels with an inverse-distance
    weighted average of nearby good pixels.

    bpmap: 2D array
        1 = bad pixel, 0 = good pixel
    """
    bpmap = np.asarray(bpmap)
    ypix, xpix = bpmap.shape

    matrowinds = []
    matcolinds = []
    matvals = []

    for i in range(ypix):
        for j in range(xpix):

            pixind = np.ravel_multi_index((i, j), (ypix, xpix))

            if bpmap[i, j] == 1:
                found_good_box = False
                sbox = 1

                while not found_good_box:
                    sbox += 2

                    if sbox > max_box_size:
                        # If no good neighbors found, leave pixel unchanged
                        matrowinds.append(pixind)
                        matcolinds.append(pixind)
                        matvals.append(1.0)
                        found_good_box = True
                        break

                    half = sbox // 2

                    xs = max(0, j - half)
                    xe = min(xpix, j + half + 1)

                    ys = max(0, i - half)
                    ye = min(ypix, i + half + 1)   # FIXED: use ypix

                    box = bpmap[ys:ye, xs:xe]

                    if np.sum(box == 0) >= min_good_pixels:
                        found_good_box = True

                if sbox <= max_box_size:
                    weights = []
                    indsy = []
                    indsx = []

                    for yy in range(ys, ye):
                        for xx in range(xs, xe):
                            if bpmap[yy, xx] == 0:
                                dist = np.sqrt((yy - i)**2 + (xx - j)**2)

                                if dist == 0:
                                    continue

                                weights.append(1.0 / dist)
                                indsy.append(yy)
                                indsx.append(xx)

                    weights = np.asarray(weights, dtype=float)

                    if weights.size > 0:
                        weights /= np.sum(weights)
                        avginds = np.ravel_multi_index((indsy, indsx), (ypix, xpix))

                        for colind, w in zip(avginds, weights):
                            matrowinds.append(pixind)
                            matcolinds.append(colind)
                            matvals.append(w)
                    else:
                        matrowinds.append(pixind)
                        matcolinds.append(pixind)
                        matvals.append(1.0)

            else:
                matrowinds.append(pixind)
                matcolinds.append(pixind)
                matvals.append(1.0)

    rmat = sparse.csr_matrix(
        (matvals, (matrowinds, matcolinds)),
        shape=(ypix * xpix, ypix * xpix),
    )
    #sparse.save_npz('bpmat_ifs.npz',rmat)
    return rmat



################ dynamic mask not implemented yet ##################################################
def detect_transient_bad_pixels(
    image,
    master_bpm=None,
    kernel_size=5,
    sigma_thresh=7.0,
    mad_floor=1e-6,
    ignore_negative=False,
    return_diagnostics=False,
):
    """
    Detect transient bad pixels in a single 2D image using a local median + MAD test.

    A pixel is flagged if it is a strong local outlier relative to nearby pixels.
    This is useful for one-exposure defects that are not present in the master BPM.

    Parameters
    ----------
    image : 2D ndarray
        Input image.
    master_bpm : 2D bool ndarray or None, optional
        Persistent bad-pixel mask. These pixels are excluded from local statistics
        and are not re-flagged by the transient detector.
    kernel_size : int, optional
        Odd kernel size for local statistics.
    sigma_thresh : float, optional
        Outlier threshold in units of robust local sigma.
    mad_floor : float, optional
        Minimum local sigma floor to avoid division problems.
    ignore_negative : bool, optional
        If True, detect only positive outliers.
        If False, detect both positive and negative outliers.
    return_diagnostics : bool, optional
        If True, also return local median, local sigma, and significance map.

    Returns
    -------
    transient_mask : 2D bool ndarray
        True where a transient bad pixel is detected.

    If return_diagnostics=True, also returns:
    local_median : 2D ndarray
        Local median image.
    local_sigma : 2D ndarray
        Local robust sigma image.
    significance : 2D ndarray
        Signed significance map: (image - local_median) / local_sigma
    """
    image = np.asarray(image, dtype=np.float32)

    if kernel_size % 2 == 0:
        kernel_size += 1

    if master_bpm is None:
        master_bpm = np.zeros_like(image, dtype=bool)
    else:
        master_bpm = np.asarray(master_bpm, dtype=bool)
        if master_bpm.shape != image.shape:
            raise ValueError(
                f"Shape mismatch: image {image.shape}, master_bpm {master_bpm.shape}"
            )

    transient_mask = np.zeros_like(image, dtype=bool)

    # Build a working image for local statistics
    work = image.copy()
    finite_vals = work[np.isfinite(work) & (~master_bpm)]

    #if there is no usable pixels present
    if finite_vals.size == 0:
        if return_diagnostics:
            local_median = np.full_like(image, np.nan, dtype=np.float32)
            local_sigma = np.full_like(image, np.nan, dtype=np.float32)
            significance = np.full_like(image, np.nan, dtype=np.float32)
            return transient_mask, local_median, local_sigma, significance
        return transient_mask

    #compute the global median fill value (temporary)
    global_med = np.median(finite_vals)

    # Exclude master BPM and non-finite pixels from local-stat estimation
    excluded_for_stats = master_bpm | (~np.isfinite(work))
    #assign the global median vaue to the excluded pixels
    work[excluded_for_stats] = global_med

    # Local median
    local_median = median_filter(work, size=kernel_size, mode="reflect")

    # Local robust sigma from MAD, 'reflect' will take care of boundary artifacts
    #local absolute deviation
    abs_dev = np.abs(work - local_median)
    #natural variation of local deviation
    local_mad = median_filter(abs_dev, size=kernel_size, mode="reflect")
    #Gaussian distribution
    local_sigma = 1.4826 * local_mad
    #adding a minimum floor to avoid artificial errors
    local_sigma[~np.isfinite(local_sigma) | (local_sigma < mad_floor)] = mad_floor

    #signiificance map
    significance = (image - local_median) / local_sigma
    significance[~np.isfinite(significance)] = np.nan

    if ignore_negative:
        transient_mask = significance > sigma_thresh
    else:
        transient_mask = np.abs(significance) > sigma_thresh

    # Do not re-flag master BPM pixels here; keep the roles separate
    transient_mask[master_bpm] = False

    # Always flag non-finite pixels in this image as transient bad
    transient_mask[~np.isfinite(image)] = True

    if return_diagnostics:
        return transient_mask, local_median, local_sigma, significance

    return transient_mask


######################################################################

def correct_bad_pixels(
    final_slope,
    uncert,
    bpmap,
    failed_mask=None,
    min_good_pixels=4,
    max_box_size=21,
    uncertainty_limit=1e20,
    ref_width=4,
    exclude_zero_slope=True,
    return_diagnostics=False,
    logger=None,
    *,
    quality_map=None,
    good_read_mask=None,
    saturation_map=None,
    ramp_cube=None,
    fit_cube=None,
    fit_info=None,
    neighbor_radius=1,
    min_valid_pairs=2,
    exclude_saturated_sources=False,
    sentinel_uncertainty=1e30,
    preserve_failed_fits=False,
):
    """Interpolate original master BPM and its exposure-dependent regions.

    Parameters
    ----------
    final_slope, uncert : 2D arrays
        Original fitted slope and standard-deviation maps, before BPM.
    bpmap : 2D array
        Master BPM: nonzero = bad.
    failed_mask : 2D bool array or None
        Original ramp-fit failures. Optional. If supplied, failed pixels
        are excluded as donors even in master-BPM-only mode.
    quality_map : 2D integer array or None
        Original make_ramp_quality_mask DQ. Uses SATURATED=2,
        SAT_NEIGHBOR=4, INVALID_SAT_MAP=8. Optional. Available DQ
        flags are still used for donor exclusion in master-BPM mode.
    good_read_mask : 3D bool array
        Original read-validity mask passed to ramp fitting (True = usable).
    saturation_map : 2D array
        Same per-pixel saturation thresholds used to construct DQ and
        good_read_mask. Required only for exposure-dependent expansion.
    ramp_cube : 3D array
        Same cube used to construct quality_map and good_read_mask.
        Required only for exposure-dependent expansion. Assumes SCALES
        make_ramp_quality_mask rejects reads
        due to saturation, invalid thresholds and nonfinite read values,
        with no other read-level rejection mixed into good_read_mask.
    fit_cube : 3D array or None
        Actual ramp-fitting cube if different from ramp_cube (e.g.,
        linearity-corrected). Both cubes must contain finite values for
        a read to count as valid. No full cube copies are made.
    fit_info : dict or None
        Optional original ramp-fit diagnostics. Known independent failure
        flags (invalid_gain_mask, invalid_noise_mask, jump_emptied,
        jump_failed) disqualify added neighbors, but not master BPM.
    neighbor_radius : int
        Must match the radius used by make_ramp_quality_mask.
    min_valid_pairs : int
        Match the ramp fitter's minimum adjacent read-pair requirement.
        Default 2 = at least three consecutive usable reads or two
        non-overlapping valid adjacent pairs, as appropriate to fitter.
    min_good_pixels, max_box_size : int
        Minimum original donors. Search expands from 3x3 to max_box_size.
    exclude_zero_slope : bool
        Exclude zero slopes from donors only.
    exclude_saturated_sources : bool
        Default permits successfully fitted pre-saturation science slopes
        as donors. True excludes any saturation-flagged donor.
    sentinel_uncertainty : float
        Assigned to unrecoverable targets only; slopes remain unchanged.

    Returns
    -------
    final_ramp, final_uncert [, diagnostics]
        No inputs, DQ flags or original fit diagnostics are changed.
        Corrected non-BPM pixels are only the identified BPM-induced
        neighbors. The correction mask identifies interpolated estimates.
        Propagated uncertainty assumes independent donor errors and does
        not include interpolation-model error or shared-donor covariance.

    Notes
    -----
    If any of failed_mask, quality_map, good_read_mask, saturation_map
    or ramp_cube is None, or the supplied cube represents one read,
    correction automatically uses only the master BPM. Missing optional
    diagnostics do not prevent interpolation. Available failed-fit and
    DQ masks still protect the donor pool. Malformed provided donor masks
    raise errors; malformed timing inputs raise errors when expansion
    is enabled. No unrelated failed pixels are ever added as targets.

    To attribute a failed neighboring fit conservatively, require:
      * SAT_NEIGHBOR and failed fit, but not INVALID_SAT_MAP;
      * proximity to a directly saturated science BPM;
      * earliest BPM saturation precedes every non-BPM/reference
        saturation in the same footprint, including the target itself;
      * fewer than min_valid_pairs after original masking but enough
        finite pairs before the independently imposed cutoff if BPM
        saturation propagation were removed.
    Pixels that independently saturate later are eligible if the
    counterfactual read-pair evidence supports BPM-induced failure.
    Ambiguous cases are kept unchanged. This identifies masking-induced
    failures, not proof of physical detector contamination.
    """
    slope = np.asarray(final_slope, dtype=np.float64)
    sigma = np.asarray(uncert, dtype=np.float64)
    bpm = np.asarray(bpmap) != 0
    if slope.ndim != 2 or sigma.shape != slope.shape or bpm.shape != slope.shape:
        raise ValueError("Slope, uncertainty and BPM must have matching 2D shapes.")
    if not isinstance(max_box_size, (int, np.integer)) or max_box_size < 3 or max_box_size % 2 == 0:
        raise ValueError("max_box_size must be odd and >= 3.")
    if not isinstance(min_good_pixels, (int, np.integer)) or min_good_pixels < 1:
        raise ValueError("min_good_pixels must be a positive integer.")
    if not isinstance(min_valid_pairs, (int, np.integer)) or min_valid_pairs < 1:
        raise ValueError("min_valid_pairs must be a positive integer.")
    if not isinstance(neighbor_radius, (int, np.integer)) or neighbor_radius < 0:
        raise ValueError("neighbor_radius must be a nonnegative integer.")
    if not np.isfinite(uncertainty_limit) or uncertainty_limit <= 0:
        raise ValueError("Invalid uncertainty_limit.")
    if not np.isfinite(sentinel_uncertainty) or sentinel_uncertainty < uncertainty_limit:
        raise ValueError("Invalid sentinel_uncertainty.")

    ny, nx = slope.shape
    if not isinstance(ref_width, (int, np.integer)) or ref_width < 0 or 2 * ref_width >= min(ny, nx):
        raise ValueError("Invalid reference pixel width.")
    science = np.ones(slope.shape, dtype=bool)
    if ref_width:
        science[:ref_width, :] = False
        science[-ref_width:, :] = False
        science[:, :ref_width] = False
        science[:, -ref_width:] = False

    final_ramp = slope.copy()
    final_uncert = sigma.copy()
    master_targets = bpm & science
    failed = np.zeros(slope.shape, dtype=bool)
    if failed_mask is not None:
        failed = np.asarray(failed_mask, dtype=bool)
        if failed.shape != slope.shape:
            raise ValueError("Failed-mask shape mismatch.")

    saturated = np.zeros(slope.shape, dtype=bool)
    sat_neighbor = np.zeros_like(saturated)
    invalid_sat_map = np.zeros_like(saturated)
    saturated_bpm = np.zeros_like(saturated)
    candidates = np.zeros_like(saturated)
    ambiguous = np.zeros_like(saturated)
    independent_fit_failure = np.zeros_like(saturated)
    added_neighbors = np.zeros_like(saturated)
    without_pair_evidence = np.zeros_like(saturated)
    timing_mismatch = np.zeros_like(saturated)
    independent_early_cutoff = np.zeros_like(saturated)

    # 1. Determine whether enough inputs exist for neighbor expansion.
    # None is a supported input state, not an error. Do not use truth
    # values of numpy arrays here.
    timing_inputs = {
        "failed_mask": failed_mask,
        "quality_map": quality_map,
        "good_read_mask": good_read_mask,
        "saturation_map": saturation_map,
        "ramp_cube": ramp_cube,
    }
    missing_timing_inputs = tuple(
        name for name, value in timing_inputs.items() if value is None
    )
    single_read = False
    if ramp_cube is not None:
        cube_shape = np.shape(ramp_cube)
        single_read = (cube_shape == slope.shape
                       or cube_shape == (1,) + slope.shape)
    use_effective_bpm = not missing_timing_inputs and not single_read
    correction_mode = "exposure_dependent" if use_effective_bpm else "master_only"

    # Use any available DQ for donor protection even when the rest of
    # the timing inputs are missing. Validate provided donor masks.
    if quality_map is not None:
        dq = np.asarray(quality_map)
        if dq.shape != slope.shape or dq.dtype.kind not in "iu":
            raise ValueError("quality_map must be a matching 2D integer array.")
        saturated = (dq & 2) != 0
        sat_neighbor = (dq & 4) != 0
        invalid_sat_map = (dq & 8) != 0
        saturated_bpm = master_targets & saturated

    # Exposure-dependent footprint: only attributable to master BPM.
    if use_effective_bpm:
        reads = np.asarray(ramp_cube)
        fit_reads = reads if fit_cube is None else np.asarray(fit_cube)
        good_reads = np.asarray(good_read_mask)
        if (reads.ndim != 3 or reads.shape[0] == 0 or reads.shape[1:] != slope.shape
                or fit_reads.shape != reads.shape or good_reads.shape != reads.shape
                or good_reads.dtype.kind != "b"):
            raise ValueError("Ramp cubes and boolean good_read_mask must have matching (N,H,W) shapes.")

        footprint = np.ones((2 * neighbor_radius + 1,) * 2, dtype=bool)
        near_bpm = binary_dilation(saturated_bpm, structure=footprint)
        # A target may itself saturate in later reads. This is not a
        # reason to exclude it if the BPM caused the earlier failed fit.
        candidates = (science & ~bpm & failed & sat_neighbor
                      & ~invalid_sat_map & near_bpm)
        sat_map = np.asarray(saturation_map)
        if sat_map.shape != slope.shape:
            raise ValueError("saturation_map must match slope shape.")

        if fit_info is not None:
            for key in ("invalid_gain_mask", "invalid_noise_mask",
                        "jump_emptied", "jump_failed"):
                if fit_info.get(key) is not None:
                    mask = np.asarray(fit_info[key], dtype=bool)
                    if mask.shape != slope.shape:
                        raise ValueError(f"Invalid fit_info shape for {key}")
                    independent_fit_failure |= mask
        # Reconstruct saturation timing only in the candidate footprints.
        # This avoids allocating a second full 3D threshold-crossing cube.
        n_reads = reads.shape[0]
        relevant = binary_dilation(candidates, structure=footprint)
        valid_threshold = np.isfinite(sat_map) & (sat_map > 0)
        sy, sx = np.where(relevant & valid_threshold)
        first_direct = np.full(slope.shape, n_reads, dtype=np.int32)
        if sy.size:
            first = np.full(sy.size, n_reads, dtype=np.int32)
            thresholds = sat_map[sy, sx]
            for i in range(n_reads):
                values = reads[i, sy, sx]
                crossing = ((first == n_reads) & np.isfinite(values)
                            & (values >= thresholds))
                first[crossing] = i
                if not np.any(first == n_reads):
                    break
            first_direct[sy, sx] = first

        # Verify that the supplied ramp and saturation map match DQ.
        dq_disagreement = relevant & (
            ((first_direct < n_reads) != saturated)
            | ((~valid_threshold) != invalid_sat_map)
        )
        timing_mismatch = candidates & binary_dilation(
            dq_disagreement, structure=footprint
        )

        # Compare earliest BPM-induced cutoff and earliest independent
        # cutoff (including the target itself and reference pixels).
        size = 2 * neighbor_radius + 1
        bpm_cutoff = minimum_filter(
            np.where(master_targets, first_direct, n_reads),
            size=size, mode="constant", cval=n_reads
        )
        other_cutoff = minimum_filter(
            np.where(~master_targets, first_direct, n_reads),
            size=size, mode="constant", cval=n_reads
        )
        actual_cutoff = np.minimum(bpm_cutoff, other_cutoff)
        # An independent source that saturates earlier or at the same
        # read is a competing cause; later saturation by itself is not.
        ambiguous = (candidates & ~timing_mismatch
                     & (bpm_cutoff >= other_cutoff))
        possible = (candidates & ~timing_mismatch & ~ambiguous
                    & ~independent_fit_failure)

        # Count actual and counterfactual adjacent valid pairs. The
        # counterfactual removes only saturation from master BPM pixels;
        # all independently imposed saturation cutoffs remain.
        yy, xx = np.where(possible)
        if yy.size:
            masked_pairs = np.zeros(yy.size, dtype=np.int32)
            counterfactual_pairs = np.zeros(yy.size, dtype=np.int32)
            finite_pairs = np.zeros(yy.size, dtype=np.int32)
            consistent = np.ones(yy.size, dtype=bool)
            cutoff_actual = actual_cutoff[yy, xx]
            cutoff_without_bpm = other_cutoff[yy, xx]

            for i in range(n_reads):
                finite_mask = np.isfinite(reads[i, yy, xx])
                finite_now = finite_mask & np.isfinite(fit_reads[i, yy, xx])
                actual_read = good_reads[i, yy, xx]
                expected_read = finite_mask & (i < cutoff_actual)
                consistent &= actual_read == expected_read
                masked_now = finite_now & actual_read
                counterfactual_now = finite_now & (i < cutoff_without_bpm)
                if i:
                    masked_pairs += masked_prev & masked_now
                    counterfactual_pairs += counterfactual_prev & counterfactual_now
                    finite_pairs += finite_prev & finite_now
                masked_prev = masked_now
                counterfactual_prev = counterfactual_now
                finite_prev = finite_now

            timing_mismatch[yy[~consistent], xx[~consistent]] = True
            # Counterfactual still fails specifically due to independently
            # imposed saturation, even though enough finite reads exist.
            early = (consistent & (masked_pairs < min_valid_pairs)
                     & (counterfactual_pairs < min_valid_pairs)
                     & (finite_pairs >= min_valid_pairs))
            independent_early_cutoff[yy[early], xx[early]] = True
            attributable = (consistent & (masked_pairs < min_valid_pairs)
                            & (counterfactual_pairs >= min_valid_pairs))
            added_neighbors[yy[attributable], xx[attributable]] = True
            other_failure = consistent & ~attributable & ~early
            without_pair_evidence[yy[other_failure], xx[other_failure]] = True

    #targets = master_targets | added_neighbors
    # All potential BPM correction targets.
    original_targets = master_targets | added_neighbors

    if preserve_failed_fits:

        if failed_mask is None:
            raise ValueError(
                "failed_mask is required when "
                "preserve_failed_fits=True.")

        # Defer all failed ramp fits to independent handling.
        targets = original_targets & ~failed

    else:

        # Retain the existing exposure-dependent correction.
        targets = original_targets.copy()

    # Failed fits deliberately excluded from BPM correction.
    deferred_failed = original_targets & ~targets

    # 2. Donors are original valid science pixels; all effective BPM
    # targets and all failed fits are excluded from the donor pool.
    invalid = (~np.isfinite(slope) | ~np.isfinite(sigma)
               | (sigma <= 0) | (sigma >= uncertainty_limit)
               | failed | invalid_sat_map)
    if exclude_zero_slope:
        invalid |= slope == 0
    if exclude_saturated_sources:
        invalid |= saturated | sat_neighbor
    valid_sources = science & ~bpm & ~targets & ~invalid

    # 3. Interpolate all targets from the fixed original donor mask.
    # No immediate-neighbor requirement: a saturated BPM cluster may
    # need donors outside its entire 3x3 footprint.
    corrected_mask = np.zeros(slope.shape, dtype=bool)
    box_size_map = np.zeros(slope.shape, dtype=np.int32)
    neighbor_count_map = np.zeros(slope.shape, dtype=np.int32)
    for y, x in zip(*np.where(targets)):
        for sbox in range(3, max_box_size + 1, 2):
            half = sbox // 2
            ys, ye = max(0, y - half), min(ny, y + half + 1)
            xs, xe = max(0, x - half), min(nx, x + half + 1)
            yy, xx = np.where(valid_sources[ys:ye, xs:xe])
            n_good = yy.size
            if n_good < min_good_pixels:
                continue
            yy += ys
            xx += xs
            weights = 1.0 / np.hypot(yy - y, xx - x)
            weights /= weights.sum()
            v = np.sum(weights * slope[yy, xx])
            u = np.sqrt(np.sum((weights * sigma[yy, xx]) ** 2))
            if not np.isfinite(v) or not np.isfinite(u) or not (0 < u < uncertainty_limit):
                continue
            final_ramp[y, x] = v
            final_uncert[y, x] = u
            corrected_mask[y, x] = True
            box_size_map[y, x] = sbox
            neighbor_count_map[y, x] = n_good
            break

    unrecovered_mask = targets & ~corrected_mask
    final_uncert[unrecovered_mask] = sentinel_uncertainty
    corrected_master = corrected_mask & master_targets
    corrected_neighbors = corrected_mask & added_neighbors
    #unrelated_failed = science & failed & ~targets
    unrelated_failed = (science & failed & ~original_targets)
    n_targets = int(targets.sum())
    n_corrected = int(corrected_mask.sum())
    n_unrecovered = int(unrecovered_mask.sum())
    fraction = n_corrected / n_targets if n_targets else np.nan
    messages = [
        "", "=" * 65,
        "EXPOSURE-DEPENDENT BAD PIXEL CORRECTION" if use_effective_bpm
        else "MASTER BAD PIXEL CORRECTION",
        "=" * 65,
        f"Correction mode:                            {correction_mode}",
        f"Master BPM pixels:                          {bpm.sum():,}",
        f"Reference BPM pixels (untouched):           {(bpm & ~science).sum():,}",
        f"Science master BPM:                         {master_targets.sum():,}",
    ]
    if use_effective_bpm:
        messages.extend([
            f"Directly saturated science BPM:             {saturated_bpm.sum():,}",
            f"Candidate BPM-induced failed neighbours:    {candidates.sum():,}",
            f"Candidates also directly saturated:         {(candidates & saturated).sum():,}",
            f"Excluded earlier/tied independent saturation: {ambiguous.sum():,}",
            f"Excluded independently insufficient pairs:  {independent_early_cutoff.sum():,}",
            f"Excluded inconsistent DQ/read timing:       {timing_mismatch.sum():,}",
            f"Excluded independent fit flags:              {(candidates & ~ambiguous & ~timing_mismatch & independent_fit_failure).sum():,}",
            f"Excluded insufficient causal pair evidence: {without_pair_evidence.sum():,}",
            f"Added BPM-induced neighbours:               {added_neighbors.sum():,}",
            f"Added neighbours also saturated later:      {(added_neighbors & saturated).sum():,}",
        ])
    else:
        if single_read:
            messages.append("Neighbour expansion disabled: single-read exposure.")
        if missing_timing_inputs:
            messages.append("Neighbour expansion disabled; missing: "
                            + ", ".join(missing_timing_inputs))
        messages.append("Only master-BPM pixels are interpolation targets.")
    messages.extend([
        f"Effective BPM science targets:              {n_targets:,}",
        f"Original valid donors:                       {valid_sources.sum():,}",
        f"Corrected master BPM:                        {corrected_master.sum():,}",
        f"Corrected added neighbours:                  {corrected_neighbors.sum():,}",
        f"Successfully corrected total:               {n_corrected:,}",
        f"Unrecoverable targets:                       {n_unrecovered:,}",
        f"Recovery fraction:                           {100 * fraction:.6f}%",
        ("Failed science fits outside effective BPM (untouched): "
         + (f"{unrelated_failed.sum():,}" if failed_mask is not None
            else "N/A (no failed-fit mask)")),
        "", "Interpolation box distribution:",
    ])
    for sbox in range(3, max_box_size + 1, 2):
        messages.append(f"  {sbox:2d} x {sbox:2d}: {np.count_nonzero(box_size_map == sbox):8,d}")
    messages.append("=" * 65)
    for msg in messages:
        if logger is None:
            print(msg)
        else:
            logger.info(msg)

    diagnostics = {
        "correction_mode": correction_mode,
        "neighbor_expansion_enabled": use_effective_bpm,
        "missing_timing_inputs": missing_timing_inputs,
        "failed_mask_available": failed_mask is not None,
        "quality_map_available": quality_map is not None,
        "master_target_mask": master_targets,
        "saturated_bpm_mask": saturated_bpm,
        "candidate_neighbor_mask": candidates,
        "ambiguous_neighbor_mask": ambiguous,
        "independent_early_cutoff_mask": independent_early_cutoff,
        "timing_mismatch_mask": timing_mismatch,
        "directly_saturated_candidate_mask": candidates & saturated,
        "independent_fit_failure_mask": independent_fit_failure,
        "without_pair_evidence_mask": without_pair_evidence,
        "added_neighbor_mask": added_neighbors,
        "effective_bpm": targets,
        "target_mask": targets,
        "invalid_sources": invalid,
        "valid_sources": valid_sources,
        "corrected_mask": corrected_mask,
        "corrected_master_mask": corrected_master,
        "corrected_neighbor_mask": corrected_neighbors,
        "unrecovered_mask": unrecovered_mask,
        "unrelated_failed_mask": unrelated_failed,
        "box_size_map": box_size_map,
        "neighbor_count_map": neighbor_count_map,
        "n_targets": n_targets,
        "n_master_targets": int(master_targets.sum()),
        "n_added_neighbors": int(added_neighbors.sum()),
        "n_added_later_saturated_neighbors": int((added_neighbors & saturated).sum()),
        "n_corrected": n_corrected,
        "n_corrected_master": int(corrected_master.sum()),
        "n_corrected_neighbors": int(corrected_neighbors.sum()),
        "n_unrecovered": n_unrecovered,
        "recovery_fraction": fraction,
        "preserve_failed_fits": preserve_failed_fits,
        "original_target_mask": original_targets,
        "deferred_failed_mask": deferred_failed,
        "deferred_failed_master_mask": (deferred_failed & master_targets),
        "deferred_failed_neighbor_mask": (deferred_failed & added_neighbors),
        "failed_fit_donor_mask": (failed & valid_sources),
        "corrected_failed_fit_mask": (failed & corrected_mask),
        "n_deferred_failed": int(deferred_failed.sum()),
    }
    if return_diagnostics:
        return final_ramp, final_uncert, diagnostics
    return final_ramp, final_uncert