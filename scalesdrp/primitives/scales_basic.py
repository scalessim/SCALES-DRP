from scalesdrp.core.scales_proctab import Proctab
from scalesdrp.core.scales_pkg_resources import get_resource_path
from scalesdrp.core.matplot_plotting import mpl_plot, mpl_clear
import scalesdrp.primitives.fitramp as fitramp
import scalesdrp.primitives.robust as robust
import scipy.sparse as sp
import pandas as pd
import numpy as np
import pickle
from scipy.stats import trim_mean
from importlib.resources import files
from pathlib import Path
from astropy.io import fits
import warnings
import astropy.units as u
from scipy import sparse
from scipy.optimize import lsq_linear
from astropy.coordinates import Angle
from astropy.wcs import WCS
import astropy.io.fits as pyfits
from scipy.optimize import curve_fit
import os
import re
import matplotlib.pyplot as plt
from scipy.optimize import leastsq
import time
import logging
from pathlib import Path
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.cm import ScalarMappable
import warnings
from scipy.signal import savgol_filter
from scipy.ndimage import convolve, median_filter
from scipy.interpolate import griddata
from scipy.stats import median_abs_deviation
from scipy.ndimage import median_filter
from astropy.stats import sigma_clipped_stats
from astropy.convolution import convolve as astropy_convolve
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans
from scipy.ndimage import distance_transform_edt, gaussian_filter
from keckdrpframework.primitives.base_primitive import BasePrimitive
from keckdrpframework.models.arguments import Arguments
import scalesdrp.primitives.reference as reference
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import (binary_dilation, binary_opening, label,median_filter, gaussian_filter)
############# functions to check avoid processing again #########################
def read_existing_l1(l1_path):

    with fits.open(l1_path) as hdul:
        slope = hdul[0].data
        header = hdul[0].header.copy()

        if slope is None:
            raise RuntimeError("Primary HDU has no data.")

        if slope.ndim != 2:
            raise RuntimeError(
                f"Expected 2D slope image, got {slope.ndim}D."
            )

        if not np.any(np.isfinite(slope)):
            raise RuntimeError(
                "Slope image has no finite values."
            )

        # -------------------------
        # UNCERTAINTY
        # -------------------------
        uncert = None

        for hdu in hdul[1:]:
            if hdu.name.upper() in [
                "UNCERT", "ERROR", "ERR", "SIGMA"
            ]:
                uncert = hdu.data
                break

        if uncert is None:
            raise RuntimeError(
                "No uncertainty extension found."
            )

        if uncert.shape != slope.shape:
            raise RuntimeError(
                f"Uncertainty shape {uncert.shape} does not "
                f"match slope shape {slope.shape}."
            )

        # -------------------------
        # DQ
        # -------------------------
        dq = None

        if "DQ" in hdul:
            if hdul["DQ"].data is not None:
                dq = np.asarray(
                    hdul["DQ"].data,
                    dtype=np.uint32
                )

                if dq.shape != slope.shape:
                    raise RuntimeError(
                        f"DQ shape {dq.shape} does not "
                        f"match slope shape {slope.shape}."
                    )

        # -------------------------
        # CHISQ
        # -------------------------
        chisq = None

        if "CHISQ" in hdul:
            if hdul["CHISQ"].data is not None:
                chisq = np.asarray(
                    hdul["CHISQ"].data,
                    dtype=np.float32
                )

                if chisq.shape != slope.shape:
                    raise RuntimeError(
                        f"CHISQ shape {chisq.shape} does not "
                        f"match slope shape {slope.shape}."
                    )

        slope = np.asarray(
            slope,
            dtype=np.float32
        )

        uncert = np.asarray(
            uncert,
            dtype=np.float32
        )

    return slope, uncert, dq, chisq, header

def read_existing_l2(l2_path):

    with fits.open(l2_path) as hdul:
        slope = hdul[0].data
        header = hdul[0].header

        if slope is None:
            raise RuntimeError("Primary HDU has no data.")

        if slope.ndim != 3:
            raise RuntimeError(f"Expected 3D cube image, got {slope.ndim}D.")

        if not np.any(np.isfinite(slope)):
            raise RuntimeError("Cube image has no finite values.")

        uncert = None
        for hdu in hdul[1:]:
            if hdu.name.upper() in ["UNCERT", "ERROR", "ERR", "SIGMA"]:
                uncert = hdu.data
                break

        if uncert is None:
            raise RuntimeError("No uncertainty extension found.")

        if uncert.shape != slope.shape:
            raise RuntimeError(
               f"Uncertainty shape {uncert.shape} does not match slope shape {slope.shape}."
            )

    return slope, uncert, header

def _strip_fits_extension(filename):
    base = os.path.basename(filename)
    for ext in [".fits"]:
        if base.endswith(ext):
            return base[:-len(ext)]
    return os.path.splitext(base)[0]


def get_l1_path_from_raw(input_filename, output_dir):
    stem = _strip_fits_extension(input_filename)
    return os.path.join(output_dir,f"{stem}_L1.fits")

def get_l2_path_from_raw(input_filename, output_dir, suffix="_opt_L2"):
    stem = _strip_fits_extension(input_filename)
    return os.path.join(output_dir,f"{stem}{suffix}.fits")

def find_existing_proc_file1(
    input_filename,
    redux_dir,
    suffix=None,
):
    """
    Find an existing processed product for a raw input file.

    Parameters
    ----------
    input_filename : str
        Original raw FITS filename.

    redux_dir : str
        Directory containing scales.proc and processed products.

    suffix : str or None, optional
        If specified, search only for this suffix
        (e.g. '_L1', '_L10', '_L11', '_L12', '_L2').

        If None, search all supported processing levels.

    Returns
    -------
    str or None
        Full path to an existing processed product.
        None if no matching product exists.
    """

    proctab_path = os.path.join(
        redux_dir,
        "scales.proc")

    if not os.path.isfile(proctab_path):
        return None

    try:
        proc = pd.read_csv(
            proctab_path,
            sep="|",
            engine="python",
            skipinitialspace=True,
        )

    except Exception as exc:
        print(
            f"Could not read proctab "
            f"{proctab_path}: {exc}"
        )
        return None

    # ---------------------------------------------------------
    # Clean processing table
    # ---------------------------------------------------------

    proc.columns = [
        str(c).strip()
        for c in proc.columns
    ]

    proc = proc.loc[
        :,
        [c for c in proc.columns if c != ""]
    ]

    if (
        "filename" not in proc.columns
        or "SUFF" not in proc.columns
    ):
        print(
            "Could not search proctab because "
            "filename/SUFF columns are missing."
        )
        return None

    proc["filename"] = (
        proc["filename"]
        .astype(str)
        .str.strip()
    )

    proc["SUFF"] = (
        proc["SUFF"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # ---------------------------------------------------------
    # Raw filename stem
    # ---------------------------------------------------------

    raw_stem = _strip_fits_extension(
        os.path.basename(input_filename)
    )

    # ---------------------------------------------------------
    # Select suffix(es) to search
    # ---------------------------------------------------------

    valid_suffixes = [
        "_L1",
        "_L10",
        "_L11",
        "_L12",
        "_L13",
        "_OPT_L2",
        "_CHI_L2",
        "_mcalunit",
        "_mbias",
        "_mflatlamp",
        "_mdark",
    ]

    if suffix is None:

        suffixes_to_search = valid_suffixes

    else:

        suffix = str(suffix).strip().upper()

        if suffix not in valid_suffixes:
            raise ValueError(
                f"Unsupported processing suffix: {suffix}. "
                f"Expected one of {valid_suffixes}."
            )

        suffixes_to_search = [suffix]

    # ---------------------------------------------------------
    # Search proc table
    # ---------------------------------------------------------

    matches = proc[
        proc["SUFF"].isin(suffixes_to_search)
        &
        proc["filename"].str.contains(
            raw_stem,
            regex=False,
            na=False,
        )
    ]

    if len(matches) == 0:
        return None

    # ---------------------------------------------------------
    # Confirm that the actual FITS file exists
    # ---------------------------------------------------------

    for _, row in matches.iloc[::-1].iterrows():

        found_name = str(
            row["filename"]
        ).strip()

        found_path = os.path.join(
            redux_dir,
            found_name
        )

        if os.path.isfile(found_path):
            return found_path

    return None


def find_existing_proc_file(
    input_filename,
    redux_dir,
    suffix=None,
):
    """
    Find an existing processed FITS product using scales.proc.

    Parameters
    ----------
    input_filename : str
        Original raw FITS filename.

    redux_dir : str
        Directory containing scales.proc and processed FITS files.

    suffix : str, list, tuple, set, or None, optional
        Processing suffix(es) to search.

        Examples:
            "_L1"
            "_mdark"
            ["_mdark", "_mflatlamp", "_mcalunit"]

        If None, search all supported processing levels.

    Returns
    -------
    str or None
        Full path to the first matching existing FITS product.
        Returns None if no matching file exists.

    Notes
    -----
    - Suffix matching is case-insensitive.
    - Only files registered in scales.proc are considered.
    - The actual FITS file must exist on disk.
    - If multiple files match, the most recently listed
      matching product in scales.proc is returned.
    """

    redux_dir = os.path.abspath(os.fspath(redux_dir))

    proctab_path = os.path.join(
        redux_dir,
        "scales.proc")

    if not os.path.isfile(proctab_path):
        return None

    # ---------------------------------------------------------
    # Read processing table
    # ---------------------------------------------------------

    try:
        proc = pd.read_csv(
            proctab_path,
            sep="|",
            engine="python",
            skipinitialspace=True,
        )

    except Exception as exc:
        print(
            f"Could not read proctab "
            f"{proctab_path}: {exc}"
        )
        return None

    # ---------------------------------------------------------
    # Clean processing table
    # ---------------------------------------------------------

    proc.columns = [
        str(c).strip()
        for c in proc.columns
    ]

    proc = proc.loc[
        :,
        [c for c in proc.columns if c != ""]
    ].copy()

    if (
        "filename" not in proc.columns
        or "SUFF" not in proc.columns
    ):
        print(
            "Could not search proctab because "
            "filename/SUFF columns are missing."
        )
        return None

    proc["filename"] = (
        proc["filename"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    proc["SUFF"] = (
        proc["SUFF"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # ---------------------------------------------------------
    # Supported processing suffixes
    # ---------------------------------------------------------

    valid_suffixes = [
        "_L1",
        "_L10",
        "_L11",
        "_L12",
        "_L13",
        "_OPT_L2",
        "_CHI_L2",
        "_mcalunit",
        "_mbias",
        "_mflatlamp",
        "_mdark",
    ]

    valid_upper = {
        s.upper()
        for s in valid_suffixes
    }

    # ---------------------------------------------------------
    # Select suffixes
    # ---------------------------------------------------------

    if suffix is None:

        suffixes_to_search = list(valid_upper)

    elif isinstance(suffix, (list, tuple, set)):

        suffixes_to_search = [
            str(s).strip().upper()
            for s in suffix
        ]

    else:

        suffixes_to_search = [
            str(suffix).strip().upper()
        ]

    invalid_suffixes = [
        s for s in suffixes_to_search
        if s not in valid_upper
    ]

    if invalid_suffixes:
        raise ValueError(
            f"Unsupported processing suffix(es): "
            f"{invalid_suffixes}. "
            f"Supported suffixes: {valid_suffixes}"
        )

    if not suffixes_to_search:
        return None

    # ---------------------------------------------------------
    # Determine original raw filename stem
    # ---------------------------------------------------------

    raw_stem = _strip_fits_extension(
        os.path.basename(
            os.fspath(input_filename)
        )
    )

    # ---------------------------------------------------------
    # Match filenames and processing suffixes
    # ---------------------------------------------------------

    # Require the processed filename to begin with the
    # original raw filename stem followed by a separator.
    #
    # Examples:
    #
    # raw:
    #   ss260605_04802.fits
    #
    # processed:
    #   ss260605_04802_L1.fits
    #   ss260605_04802_L1_2370.25_mcalunit.fits

    proc_names = proc["filename"].map(
        lambda name: os.path.basename(name)
    )

    filename_match = (
        proc_names.str.startswith(raw_stem + "_")
        | proc_names.eq(raw_stem + ".fits")
        | proc_names.eq(raw_stem + ".fits.gz")
    )

    suffix_match = proc["SUFF"].isin(
        suffixes_to_search
    )

    matches = proc.loc[
        filename_match & suffix_match
    ]

    if matches.empty:
        return None

    # ---------------------------------------------------------
    # Confirm FITS file exists
    # ---------------------------------------------------------

    for _, row in matches.iloc[::-1].iterrows():

        found_name = str(
            row["filename"]
        ).strip()

        if os.path.isabs(found_name):
            found_path = found_name
        else:
            found_path = os.path.join(
                redux_dir,
                found_name
            )
        if os.path.isfile(found_path):
            return found_path

    return None
##############################################################################

def load_single_master_file_calib(expected_keywords, master_type):
    """
    Load one matching master calibration file from ./redux or package calib/.
    """

    master_type = master_type.upper()

    tail_map = {
        "DARK": "_L1_mdark.fits",
        "BIAS": "_L1_mbias.fits",
        "FLATLAMP": "_L1_mflatlamp.fits",
        "FLATLENS": "_L1_mflatlens.fits",
        "CALUNIT": "_L1_mcalunit.fits",
    }

    tail = tail_map.get(master_type)
    if tail is None:
        return (None, None)

    #search_dirs = [] #
    search_dirs = [os.path.join(os.getcwd(), "redux")]
    #package = __name__.split(".")[0]
    #calib_path = str(get_resource_path(package, "calib/"))
    #search_dirs.append([os.path.join(os.getcwd(), "redux")])

    for base in search_dirs:
        if not os.path.isdir(base):
            continue

        candidates = [
            os.path.join(base, fname)
            for fname in os.listdir(base)
            if fname.lower().endswith(".fits") and fname.endswith(tail)
        ]

        for path in candidates:
            try:
                with fits.open(path) as hdul:
                    hdr = hdul[0].header
                    data = hdul[0].data
                    uncert = hdul["UNCERT"].data if "UNCERT" in hdul else None
            except Exception:
                continue

            file_imtype = (hdr.get("IMTYPE") or "").upper()
            if file_imtype != master_type:
                continue

            mismatch = False

            for key, expected_value in expected_keywords.items():
                if expected_value is None:
                    continue

                if key == "EXPTIME" and master_type != "DARK":
                    continue

                if key == "IFSMODE" and master_type != "FLATLENS":
                    continue

                if key == "MONOWAVE" and master_type != "CALUNIT":
                    continue

                actual_value = hdr.get(key)

                if key in ["EXPTIME", "MONOWAVE"]:
                    try:
                        if not np.isclose(
                            float(actual_value),
                            float(expected_value),
                            rtol=0,
                            atol=1e-6,
                        ):
                            mismatch = True
                            break
                    except Exception:
                        mismatch = True
                        break
                else:
                    if str(actual_value).strip() != str(expected_value).strip():
                        mismatch = True
                        break

            if mismatch:
                continue

            return (data, uncert)

    return (None, None)

def fits_headers_to_dataframe(directory, pattern="*.fits", recursive=False, include_filename=True):
    """
    Build a pandas DataFrame from the headers of all FITS files in a directory.

    Parameters
    ----------
    directory : str or Path
        Directory containing the FITS files.
    pattern : str, optional
        Glob pattern to match files (default "*.fits"). Use "*.fit" or
        "*.fits.gz" etc. if your files use different extensions.
    recursive : bool, optional
        If True, search subdirectories as well.
    include_filename : bool, optional
        If True, add a "filename" column with each file's name.

    Returns
    -------
    pd.DataFrame
        One row per FITS file, one column per unique header keyword.
        Missing keywords are filled with NaN.
    """
    directory = Path(directory)
    glob_fn = directory.rglob if recursive else directory.glob
    files = sorted(glob_fn(pattern))

    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' found in {directory}")

    rows = []
    for f in files:
        with fits.open(f) as hdul:
            header = hdul[0].header  # primary HDU header
            row = dict(header)
            if include_filename:
                row["filename"] = f.name
            rows.append(row)

    df = pd.DataFrame(rows)

    if include_filename:
        # move filename to the front for readability
        cols = ["filename"] + [c for c in df.columns if c != "filename"]
        df = df[cols]

    return df


#######################################################################################
def swap_odd_even_columns(cube,n_amps=4,do_swap=True):
    if not do_swap:
        return cube
    nreads,n_rows,n_cols = cube.shape
    ramp = np.empty_like(cube)
    block = n_cols // n_amps
    for a in range(n_amps):
        x0, x1 = a * block, (a + 1) * block
        sub = cube[..., x0:x1]
        nsub = sub.shape[-1]
        new_order = []
        for i in range(0, nsub, 2):
            if i + 1 < nsub:
                new_order.extend([i + 1, i])
            else:
                new_order.append(i)
        ramp[..., x0:x1] = sub[..., new_order]
    return ramp

############### spectral extraction ###############################################
def optimal_extract_with_error(
    R_matrix,
    data_image,
    sigma_image,
):
    """
    Extract a cube and propagate the detector uncertainty.

    Assumptions
    -----------
    - R_matrix is a detector-to-cube rectification matrix.
    - R_matrix contains nonnegative, already-normalized extraction weights.
    - sigma_image is the ramp-fit 1-sigma uncertainty and already includes
      the relevant read-noise and photon-noise terms.

    Parameters
    ----------
    R_matrix : scipy sparse matrix
        Shape (N_cube_voxels, N_detector_pixels).

    data_image : ndarray
        Two-dimensional detector slope image.

    sigma_image : ndarray or uncertainty object
        Two-dimensional ramp-fit 1-sigma uncertainty image.

    cube_shape : tuple
        Output cube shape, for example (179, 17, 18).

    Returns
    -------
    flux_cube : ndarray
        Extracted flux cube.

    error_cube : ndarray
        Propagated 1-sigma error cube.
    """

    print("Optimal extraction started")
    start_time = time.time()

    data_vector = np.asarray(
        data_image,
        dtype=np.float64,
    ).ravel()

    if hasattr(sigma_image, "array"):
        sigma_vector = np.asarray(
            sigma_image.array,
            dtype=np.float64,
        ).ravel()
    else:
        sigma_vector = np.asarray(
            sigma_image,
            dtype=np.float64,
        ).ravel()

    # Invalid science pixels contribute zero to the extracted cube.
    data_safe = np.where(
        np.isfinite(data_vector),
        data_vector,
        0.0,
    )

    # Extract flux using the existing rectification matrix.
    flux_vector = np.asarray(
        R_matrix @ data_safe
    ).ravel()

    # Ramp-fit variance.
    variance_vector = sigma_vector**2

    # Invalid uncertainties contribute no propagated variance.
    variance_safe = np.where(
        np.isfinite(variance_vector) & (variance_vector >= 0),
        variance_vector,
        0.0,
    )

    # Propagate independent detector-pixel variances:
    #
    # Var(f_j) = sum_i R_ji^2 Var(d_i)
    R_squared = R_matrix.multiply(R_matrix)

    flux_variance_vector = np.asarray(
        R_squared @ variance_safe
    ).ravel()

    error_vector = np.sqrt(
        np.maximum(flux_variance_vector, 0.0)
    )

    elapsed = time.time() - start_time

    print(
        f"Optimal extraction finished in {elapsed:.4f} seconds."
    )

    return flux_vector, error_vector


def optimal_extract_horne(
    R_matrix,
    data_image,
    sigma_image,
):
    """
    Perform Horne-style optimal extraction.

    For each cube voxel k, the extracted flux is

        F_k = sum_i [P_ki * d_i / sigma_i^2]
              --------------------------------
              sum_i [P_ki^2 / sigma_i^2]

    where
        d_i       : detector pixel value
        sigma_i   : 1-sigma uncertainty of detector pixel i
        P_ki      : normalized detector profile for cube voxel k

    The formal uncertainty is

        sigma_F,k = 1 / sqrt(
                        sum_i [P_ki^2 / sigma_i^2]
                    )

    Assumptions
    -----------
    - R_matrix has shape
          (N_cube_voxels, N_detector_pixels)

    - Each row of R_matrix represents the detector profile P_ki
      associated with one cube voxel.

    - The profiles are non-negative and appropriately normalized.

    - sigma_image contains the detector-pixel 1-sigma uncertainties
      from the ramp fitting.

    - Detector-pixel errors are independent.

    Parameters
    ----------
    R_matrix : scipy.sparse matrix
        Rectification/profile matrix with shape
        (N_cube_voxels, N_detector_pixels).

    data_image : ndarray
        Two-dimensional detector slope image.

    sigma_image : ndarray or uncertainty object
        Two-dimensional detector 1-sigma uncertainty image.

    Returns
    -------
    flux_vector : ndarray
        Horne optimally extracted flux for each cube voxel.

    error_vector : ndarray
        Formal 1-sigma uncertainty for each extracted cube voxel.
    """

    print("Horne optimal extraction started")
    start_time = time.time()

    # ------------------------------------------------------------
    # Flatten detector data
    # ------------------------------------------------------------
    data_vector = np.asarray(
        data_image,
        dtype=np.float64,
    ).ravel()

    if hasattr(sigma_image, "array"):
        sigma_vector = np.asarray(
            sigma_image.array,
            dtype=np.float64,
        ).ravel()
    else:
        sigma_vector = np.asarray(
            sigma_image,
            dtype=np.float64,
        ).ravel()

    # ------------------------------------------------------------
    # Check dimensions
    # ------------------------------------------------------------
    if R_matrix.shape[1] != data_vector.size:
        raise ValueError(
            f"R_matrix has {R_matrix.shape[1]} detector pixels, "
            f"but data_image contains {data_vector.size} pixels."
        )

    if sigma_vector.size != data_vector.size:
        raise ValueError(
            "sigma_image and data_image must contain the same "
            "number of detector pixels."
        )

    # ------------------------------------------------------------
    # Construct valid-pixel mask
    # ------------------------------------------------------------
    valid = (
        np.isfinite(data_vector)
        & np.isfinite(sigma_vector)
        & (sigma_vector > 0)
    )

    # Inverse variance:
    #
    #     w_i = 1 / sigma_i^2
    #
    inv_variance = np.zeros_like(sigma_vector)

    inv_variance[valid] = (
        1.0 / sigma_vector[valid]**2
    )

    # Invalid detector data are set to zero. Since their
    # inverse variance is also zero, they do not contribute.
    data_safe = np.where(
        valid,
        data_vector,
        0.0,
    )

    # ------------------------------------------------------------
    # Horne numerator
    #
    #     numerator_k =
    #         sum_i P_ki d_i / sigma_i^2
    #
    # ------------------------------------------------------------
    weighted_data = data_safe * inv_variance

    numerator = np.asarray(
        R_matrix @ weighted_data
    ).ravel()

    # ------------------------------------------------------------
    # Horne denominator
    #
    #     denominator_k =
    #         sum_i P_ki^2 / sigma_i^2
    #
    # ------------------------------------------------------------
    R_squared = R_matrix.multiply(R_matrix)

    denominator = np.asarray(
        R_squared @ inv_variance
    ).ravel()

    # ------------------------------------------------------------
    # Extracted flux
    #
    #     F_k = numerator_k / denominator_k
    #
    # ------------------------------------------------------------
    flux_vector = np.full(
        denominator.shape,
        np.nan,
        dtype=np.float64,
    )

    good = (
        np.isfinite(denominator)
        & (denominator > 0)
    )

    flux_vector[good] = (
        numerator[good] / denominator[good]
    )

    # ------------------------------------------------------------
    # Formal Horne uncertainty
    #
    #     sigma_F,k =
    #         1 / sqrt(denominator_k)
    #
    # ------------------------------------------------------------
    error_vector = np.full(
        denominator.shape,
        np.nan,
        dtype=np.float64,
    )

    error_vector[good] = (
        1.0 / np.sqrt(denominator[good])
    )

    elapsed = time.time() - start_time

    print(
        f"Horne optimal extraction finished in "
        f"{elapsed:.4f} seconds."
    )

    return flux_vector, error_vector

def optimal_extract_fast(
    R_transpose: sp.spmatrix,
    data_image: np.ndarray) -> np.ndarray:
    t0 = time.time()
    optimized_flux = np.array(R_transpose*np.matrix(data_image.reshape([2048*2048,1])))
    return optimized_flux


def solve_bounded_weighted_nnls(
    R_matrix: sp.spmatrix,
    data_vector: np.ndarray,
    read_noise_variance_vector: np.ndarray,
    gain: float,
    A_guess: np.ndarray,
    bound_factor: float = 1.0,
    tolerance: float = 1e-6) -> np.ndarray:
    """
    Args:
        R_matrix: The (N_pixels, N_fluxes) sparse rectification matrix.
        data_vector: The (H,W) input data vector.
        read_noise_variance_vector: The (N_pixels,) 1D vector of read noise variance.
        gain: The detector gain, used for calculating photon noise.
        A_guess: Amplutide guess from the optimal extraction 1D array (N_fluxes,)
        bound_factor:  How many times the guess to set the upper bound
    Returns:
        Returns the best-fit amplitude
    """
    print("\nSolving with BOUNDED weighted non-negative least squares...")
    photon_noise_variance = data_vector.clip(min=0) / gain
    total_variance = read_noise_variance_vector + photon_noise_variance
    total_variance[total_variance <= 0] = 1e-9
    weights = 1.0 / np.sqrt(total_variance)
    W = sp.diags(weights, format='csr')
    R_prime = W @ R_matrix
    d_prime = W @ data_vector
    lower_bounds = 0
    upper_bounds = np.maximum(0, A_guess) * bound_factor
    upper_bounds += 1e-9
    bounds = (lower_bounds, upper_bounds)
    start_time = time.time()
    lsq_options = {'tol': tolerance, 'verbose': 0}
    res = lsq_linear(R_prime, d_prime, bounds=bounds, **lsq_options)
    end_time = time.time()
    t = (end_time - start_time)/60.0
    print(f"Bounded lsq_linear finished in {t:.4f} mins.")
    return res.x


############### rectmat I/O with cube shape #########################
N_DET_PIX = 2048 * 2048


def _rectmat_n_flux(R_matrix, n_det_pix=N_DET_PIX):
    """Number of cube voxels in a rectmat of either orientation:
    C2 is (n_det_pix, n_flux), OPT is (n_flux, n_det_pix)."""
    if R_matrix.shape[0] == n_det_pix:
        return R_matrix.shape[1]
    if R_matrix.shape[1] == n_det_pix:
        return R_matrix.shape[0]
    raise ValueError(f"Neither rectmat axis {R_matrix.shape} matches "
                     f"{n_det_pix} detector pixels.")


def save_rectmat(path, R_matrix, cube_shape):
    """
    Save a rectmat as a standard scipy sparse .npz, plus a 'cube_shape'
    entry (nlam, ny, nx) describing how its flux axis maps onto the cube.

    The file still loads with scipy.sparse.load_npz (the extra key is
    ignored); use load_rectmat to also get the cube shape back.

    cube_shape must match the column/row ordering used to build the
    rectmat, i.e. flux index = x + y*nx + lam*nx*ny.
    """
    cube_shape = tuple(int(n) for n in cube_shape)
    if len(cube_shape) != 3:
        raise ValueError(f"cube_shape must be (nlam, ny, nx), got {cube_shape}.")
    n_flux = _rectmat_n_flux(R_matrix)
    if n_flux != int(np.prod(cube_shape)):
        raise ValueError(f"Rectmat has {n_flux} flux elements but cube_shape "
                         f"{cube_shape} implies {int(np.prod(cube_shape))}.")
    R = R_matrix if R_matrix.format in ('csr', 'csc') else R_matrix.tocsr()
    np.savez_compressed(
        path,
        format=np.array(R.format.encode('ascii')),
        shape=np.array(R.shape),
        data=R.data,
        indices=R.indices,
        indptr=R.indptr,
        cube_shape=np.array(cube_shape),
    )


def add_rectmat_header(path, header):
    """
    Embed a FITS header (e.g. the QC header) in an existing rectmat .npz as a
    'header' entry holding the header card string. The file is a zip archive, so
    this appends one small member without rewriting the matrix; an existing
    'header' entry is replaced. sp.load_npz and load_rectmat ignore it.
    """
    import zipfile
    import io
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.array(header.tostring()), allow_pickle=False)
    with zipfile.ZipFile(path) as z:
        has = 'header.npy' in z.namelist()
    if has:
        # zip has no in-place delete: rewrite the archive without the old member
        tmp = path + '.tmp'
        with zipfile.ZipFile(path) as zin, \
                zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename != 'header.npy':
                    zout.writestr(item, zin.read(item.filename))
        os.replace(tmp, path)
    with zipfile.ZipFile(path, 'a', zipfile.ZIP_DEFLATED) as z:
        z.writestr('header.npy', buf.getvalue())


def read_rectmat_header(path):
    """The FITS header embedded by add_rectmat_header, or None if there is none."""
    from astropy.io import fits
    with np.load(path) as z:
        if 'header' not in z.files:
            return None
        return fits.Header.fromstring(str(z['header']))


def load_rectmat(path, lenslet_grid=None):
    """
    Load a rectmat and the cube shape (nlam, ny, nx) of its flux axis.

    Rectmats written by save_rectmat carry their own cube_shape, which is
    used (and checked against the matrix). Older rectmats have none; then
    nlam is derived from the matrix size and lenslet_grid = (ny, nx).

    Returns:
        R_matrix (scipy sparse), cube_shape (tuple of 3 ints)
    """
    R_matrix = sp.load_npz(path)
    n_flux = _rectmat_n_flux(R_matrix)

    with np.load(path) as z:
        stored = tuple(int(n) for n in z['cube_shape']) if 'cube_shape' in z.files else None

    if stored is not None:
        if int(np.prod(stored)) != n_flux:
            raise ValueError(f"{os.path.basename(path)}: stored cube_shape {stored} "
                             f"does not match its {n_flux} flux elements.")
        return R_matrix, stored

    if lenslet_grid is None:
        raise ValueError(f"{os.path.basename(path)} has no stored cube_shape; "
                         f"pass lenslet_grid=(ny, nx) to infer it.")
    ny, nx = (int(n) for n in lenslet_grid)
    if n_flux % (ny * nx):
        raise ValueError(f"{os.path.basename(path)} has {n_flux} flux elements, "
                         f"not divisible by the lenslet grid ny*nx = {ny}*{nx}. "
                         f"Check the lenslet grid for this mode, or regenerate "
                         f"the rectmat so it stores its cube_shape.")
    return R_matrix, (n_flux // (ny * nx), ny, nx)


def solve_weighted_lsq_per_lenslet(
    R_matrix: sp.spmatrix,
    data_vector: np.ndarray,
    variance_vector: np.ndarray,
    A_guess: np.ndarray,
    flux_shape_3d: tuple,
    bad_pixel_mask: np.ndarray = None,
    fill_value: float = 0.0,
    tolerance: float = 1e-10,
    maxiter: int = 100000,
    return_diagnostics: bool = False,
    logger: logging.Logger = None):
    """
    Weighted, unbounded linear least squares solved one lenslet at a time.

    Alternative to solve_bounded_weighted_nnls with the same flat
    (N_fluxes,) output that reshapes to flux_shape_3d. Differences:
      - no bounds (plain linear least squares, solved with scipy lsmr)
      - each lenslet's nlam columns of R are fit independently, using only
        the detector pixels that lenslet touches.
      - takes the TOTAL per-pixel variance (e.g. the L1 UNCERT plane
        squared, which already includes read + photon noise); no photon
        term is added here.

    Column ordering of R matches flux_shape_3d = (nlam, ny, nx)
    in C order, i.e. column = x + y*nx + lam*nx*ny.

    Args:
        R_matrix: The (N_pixels, N_fluxes) sparse rectification matrix.
        data_vector: The (N_pixels,) or (H, W) input data.
        variance_vector: The (N_pixels,) or (H, W) total 1-sigma variance
            of each pixel. Pixels with non-finite or <= 0 variance are
            excluded from the fit.
        A_guess: Initial guess (N_fluxes,), e.g. from optimal extraction.
            Used as lsmr's warm start (x0); it changes iteration count,
            not the converged answer. Pass None to start from zero.
        flux_shape_3d: (nlam, ny, nx) shape of the output cube.
        bad_pixel_mask: Optional (N_pixels,) or (H, W) bool, True = exclude.
        fill_value: Value for lenslets with no usable pixels or that failed.
        tolerance: lsmr atol/btol.
        maxiter: lsmr iteration limit per lenslet.
        return_diagnostics: If True, also return a dict of per-lenslet
            (ny, nx) arrays: chi2_per_dof, n_dof, istop, n_iters,
            failed, fail_msg.
        logger: Logger for progress messages (e.g. the primitive's
            self.logger). Defaults to this module's logger.
    Returns:
        Best-fit amplitude vector (N_fluxes,)
        [, diagnostics dict if return_diagnostics]
    """
    from scipy.sparse.linalg import lsmr

    logger = logger or logging.getLogger(__name__)
    logger.info("\nSolving with per-lenslet weighted linear least squares...")
    nlam, ny, nx = flux_shape_3d
    n_flux = nlam * ny * nx
    if R_matrix.shape[1] != n_flux:
        raise ValueError(
            f"R_matrix has {R_matrix.shape[1]} columns but flux_shape_3d "
            f"{tuple(flux_shape_3d)} implies {n_flux}.")

    data_vector = np.asarray(data_vector, dtype=np.float64).ravel()
    variance = np.asarray(variance_vector, dtype=np.float64).ravel()

    good = np.isfinite(data_vector) & np.isfinite(variance) & (variance > 0)
    weights = np.zeros_like(variance)
    weights[good] = 1.0 / np.sqrt(variance[good])
    if bad_pixel_mask is not None:
        good &= ~np.asarray(bad_pixel_mask, dtype=bool).ravel()

    R_csc = R_matrix.tocsc()
    A_guess_cube = None
    if A_guess is not None:
        A_guess_cube = np.nan_to_num(np.asarray(A_guess, dtype=np.float64)
                                     ).reshape(flux_shape_3d)

    flux_cube = np.full(flux_shape_3d, fill_value, dtype=np.float64)
    chi2_per_dof = np.full((ny, nx), np.nan)
    n_dof = np.zeros((ny, nx), dtype=int)
    istop_arr = np.zeros((ny, nx), dtype=int)
    n_iters = np.zeros((ny, nx), dtype=int)
    failed = np.zeros((ny, nx), dtype=bool)
    fail_msg = np.empty((ny, nx), dtype=object)

    lam_offsets = np.arange(nlam) * (nx * ny)
    start_time = time.time()
    for yy in range(ny):
        for xx in range(nx):
            cols = xx + yy * nx + lam_offsets
            R_cut = R_csc[:, cols]
            # unique: a pixel hit by several wavelength columns of this
            # lenslet must only count once
            rows = np.unique(R_cut.indices)
            rows = rows[good[rows]]
            if len(rows) == 0:
                continue
            try:
                w = weights[rows]
                R_fit = sp.diags(w) @ R_cut.tocsr()[rows]
                d_fit = data_vector[rows] * w
                x0 = A_guess_cube[:, yy, xx] if A_guess_cube is not None else None
                x, istop, itn, *_ = lsmr(R_fit, d_fit, x0=x0, atol=tolerance,
                                         btol=tolerance, maxiter=maxiter)
                flux_cube[:, yy, xx] = x
                istop_arr[yy, xx] = istop
                n_iters[yy, xx] = itn
                dof = len(rows) - nlam
                n_dof[yy, xx] = dof
                if dof > 0:
                    resid = R_fit @ x - d_fit
                    chi2_per_dof[yy, xx] = np.sum(resid**2) / dof
            except Exception as e:
                failed[yy, xx] = True
                fail_msg[yy, xx] = f"{type(e).__name__}: {e}"

    t = (time.time() - start_time) / 60.0
    logger.info(f"Per-lenslet lsmr finished in {t:.4f} mins "
          f"({failed.sum()} lenslets failed).")

    flux_vector = flux_cube.ravel()
    if return_diagnostics:
        diag = dict(chi2_per_dof=chi2_per_dof, n_dof=n_dof, istop=istop_arr,
                    n_iters=n_iters, failed=failed, fail_msg=fail_msg)
        return flux_vector, diag
    return flux_vector

    ############### chi sqaure error estimation #########################
def calculate_error_flux_cube(
    R_matrix: sp.spmatrix,
    variance_vector: np.ndarray,
    flux_shape_3d: tuple) -> np.ndarray:
    """
    This provides a fast and reliable estimate of the standard deviation for each
    flux element from a least-squares fit.
    The variance of each flux parameter A_j is approximated as:
    Var(A_j) ≈ 1 / H_jj
    where H is the Hessian matrix H_jj = Σ_i (R_ij^2 / σ_i^2).
    Args:
        R_matrix: The (N_pixels, N_fluxes) sparse rectification matrix.
        variance_vector: The (N_pixels,) or (H, W) total per-pixel variance
            (e.g. L1 UNCERT squared, which already includes read + photon
            noise). Non-finite or <= 0 entries are treated as excluded.
        flux_shape_3d: The 3D shape of the final flux cube (e.g., (54, 108, 108)).
    Returns:
        A 3D NumPy array containing the standard deviation (error) for each flux element.
    """
    print("\nCalculating the error flux cube...")
    start_time = time.time()
    total_var_vector = np.asarray(variance_vector, dtype=np.float64).ravel().copy()
    total_var_vector[~np.isfinite(total_var_vector) | (total_var_vector <= 0)] = np.inf
    R_squared = R_matrix.power(2)
    inverse_variance_vector = 1.0 / total_var_vector
    hessian_diagonal = R_squared.T @ inverse_variance_vector
    flux_variance_vector = np.zeros_like(hessian_diagonal)
    valid_mask = hessian_diagonal > 0
    flux_variance_vector[valid_mask] = 1.0 / hessian_diagonal[valid_mask]
    flux_variance_vector[~valid_mask] = np.inf
    error_flux_vector = np.sqrt(flux_variance_vector)
    error_cube = error_flux_vector.reshape(flux_shape_3d)
    end_time = time.time()
    print(f"Error cube calculation finished in {end_time - start_time:.2f} seconds.")
    return error_cube

def calculate_lsq_covariance_per_lenslet(
    R_matrix,
    variance_vector,
    flux_shape_3d,
    data_vector=None,
    bad_pixel_mask=None,
    rcond=1e-10,
    logger=None,
):
    """
    Calculate covariance-based uncertainties for independent
    per-lenslet weighted least-squares extraction.

    Assumptions
    -----------
    - Independent detector pixel noise.
    - Fixed detector variances.
    - Unbounded linear least squares.
    - Full-rank response matrix within each lenslet.

    Returns
    -------
    result : dict
        uncertainty:
            Covariance-based uncertainty cube.

        diagonal_uncertainty:
            Uncertainty cube using the original diagonal
            Hessian approximation.

        variance_ratio:
            Covariance-based variance divided by the
            diagonal-approximation variance.

        rank:
            Numerical rank of each lenslet response matrix.

        condition:
            Condition number of each weighted response matrix.

        failed:
            Lenslets without a reliable full-rank solution.

        n_pixels:
            Number of usable detector pixels per lenslet.
    """

    import time
    import logging
    import numpy as np

    logger = logger or logging.getLogger(__name__)
    start_time = time.time()

    nlam, ny, nx = flux_shape_3d
    n_pixels, n_flux = R_matrix.shape

    if n_flux != nlam * ny * nx:
        raise ValueError(
            "Response matrix and flux cube shape mismatch."
        )

    variance = np.asarray(
        variance_vector, dtype=np.float64
    ).ravel()

    if variance.size != n_pixels:
        raise ValueError("Variance vector size mismatch.")

    good = np.isfinite(variance) & (variance > 0)

    if data_vector is not None:
        data = np.asarray(data_vector).ravel()

        if data.size != n_pixels:
            raise ValueError("Data vector size mismatch.")

        good &= np.isfinite(data)

    if bad_pixel_mask is not None:
        bpm = np.asarray(
            bad_pixel_mask, dtype=bool
        ).ravel()

        if bpm.size != n_pixels:
            raise ValueError("Bad pixel mask size mismatch.")

        good &= ~bpm

    weights = np.zeros(n_pixels, dtype=np.float64)
    weights[good] = 1.0 / np.sqrt(variance[good])

    R_csc = R_matrix.tocsc()

    uncertainty = np.full(
        flux_shape_3d, np.inf, dtype=np.float64
    )

    diagonal_uncertainty = np.full(
        flux_shape_3d, np.inf, dtype=np.float64
    )

    variance_ratio = np.full(
        flux_shape_3d, np.nan, dtype=np.float64
    )

    rank_map = np.zeros((ny, nx), dtype=np.int32)
    condition_map = np.full((ny, nx), np.inf)
    failed = np.ones((ny, nx), dtype=bool)
    n_pixel_map = np.zeros((ny, nx), dtype=np.int32)

    lam_offsets = np.arange(nlam) * (nx * ny)

    for yy in range(ny):
        for xx in range(nx):

            cols = xx + yy * nx + lam_offsets

            R_cut = R_csc[:, cols]

            rows = np.unique(R_cut.indices)
            rows = rows[good[rows]]

            n_pixel_map[yy, xx] = len(rows)

            if len(rows) == 0:
                continue

            try:
                # Same weighted response matrix as the
                # per-lenslet LSMR extraction.

                R_fit = (
                    R_cut.tocsr()[rows].toarray()
                    * weights[rows, None]
                )

                # Original diagonal Hessian approximation.

                hdiag = np.sum(R_fit**2, axis=0)

                var_diag = np.full(nlam, np.inf)

                valid_diag = (
                    np.isfinite(hdiag) & (hdiag > 0)
                )

                var_diag[valid_diag] = (
                    1.0 / hdiag[valid_diag]
                )

                diagonal_uncertainty[:, yy, xx] = (
                    np.sqrt(var_diag)
                )

                # SVD of the weighted response matrix.
                #
                # R_fit = U S V^T
                #
                # Covariance = V S^-2 V^T

                _, s, Vt = np.linalg.svd(
                    R_fit,
                    full_matrices=False
                )

                if s.size == 0 or s[0] <= 0:
                    continue

                keep = s > rcond * s[0]
                rank = np.count_nonzero(keep)

                rank_map[yy, xx] = rank

                if rank != nlam:
                    continue

                condition_map[yy, xx] = s[0] / s[-1]

                # Only the covariance diagonal is required.
                # No need to construct the full inverse.

                var_cov = np.sum(
                    (Vt.T / s[None, :])**2,
                    axis=1
                )

                if not np.all(
                    np.isfinite(var_cov) & (var_cov > 0)
                ):
                    continue

                uncertainty[:, yy, xx] = np.sqrt(var_cov)

                variance_ratio[:, yy, xx] = (
                    var_cov * hdiag
                )

                failed[yy, xx] = False

            except (ValueError, np.linalg.LinAlgError):
                continue

    elapsed = time.time() - start_time

    logger.info(
        "Per-lenslet covariance calculation finished "
        "in %.2f seconds.", elapsed
    )

    logger.info(
        "Successful lenslets: %d / %d",
        np.count_nonzero(~failed),
        ny * nx
    )

    logger.info(
        "Failed or rank-deficient lenslets: %d",
        np.count_nonzero(failed)
    )

    return {
        "uncertainty": uncertainty,
        "diagonal_uncertainty": diagonal_uncertainty,
        "variance_ratio": variance_ratio,
        "rank": rank_map,
        "condition": condition_map,
        "failed": failed,
        "n_pixels": n_pixel_map,
    }


##################################################################################################
def get_base_output_dir(output_dir):
    output_dir = os.path.abspath(output_dir)
    if os.path.basename(output_dir) == "redux":
        return os.path.dirname(output_dir)
    return output_dir


def proctab_update(
	header,output_dir,input_filename,
	suffix,frame=None,proctab=None,
	proctab_path=None,newtype=None):

	output_dir = get_base_output_dir(output_dir)
	base_name = os.path.basename(input_filename)
	file_root, file_ext = os.path.splitext(base_name)
	output_filename = f"{file_root}{suffix}{file_ext}"
	redux_output_dir = os.path.join(output_dir, "redux")
	os.makedirs(redux_output_dir, exist_ok=True)
	output_path = os.path.join(redux_output_dir, output_filename)

	if proctab is not None:
		if proctab_path is None:
			proctab_path = os.path.join(redux_output_dir, "scales.proc")
		try:
			proctab.read_proctab(proctab_path)
		except Exception as e:
			proctab.new_proctab()

		if frame is not None:
			use_frame = frame
		else:
			class _FrameShim():
				def __init__(self,hdr):
					self.header = hdr
			use_frame = _FrameShim(header)
		try:
			proctab.update_proctab(
				use_frame,
				suffix=suffix,
				filename=output_filename,
				newtype=newtype)
			proctab.write_proctab(proctab_path)
			print("Proctab updated: %s", proctab_path)
		except Exception as e:
			print("Proctab update failed for %s: %s",output_path, str(e))
	return output_path

def proctab_update_sa(
    header,output_dir,input_filename,
    suffix,frame=None,proctab=None,
    proctab_path=None,newtype=None):

    # The proctab lives in output_dir itself, next to the products, which is
    # where its readers look (CalibPostProcessSA, find_existing_proc_file).
    # get_base_output_dir() would move it up a level when output_dir is
    # 'redux/', and CalibPostProcessSA then finds no products.
    redux_output_dir = os.path.abspath(output_dir)
    base_name = os.path.basename(input_filename)
    file_root, file_ext = os.path.splitext(base_name)
    output_filename = f"{file_root}{suffix}{file_ext}"
    os.makedirs(redux_output_dir, exist_ok=True)
    output_path = os.path.join(redux_output_dir, output_filename)

    if proctab is not None:
        if proctab_path is None:
            proctab_path = os.path.join(redux_output_dir, "scales.proc")
        try:
            proctab.read_proctab(proctab_path)
        except Exception as e:
            proctab.new_proctab()

        if frame is not None:
            use_frame = frame
        else:
            class _FrameShim():
                def __init__(self,hdr):
                    self.header = hdr
            use_frame = _FrameShim(header)
        try:
            proctab.update_proctab(
                use_frame,
                suffix=suffix,
                filename=output_filename,
                newtype=newtype)
            proctab.write_proctab(proctab_path)
            print("Proctab updated: %s", proctab_path)
        except Exception as e:
            print("Proctab update failed for %s: %s",output_path, str(e))
    return output_path


def build_master_from_stack(
    data_stack,                 # (N,H,W) or list of (H,W)
    sigma_stack=None,           # None or (N,H,W)
    chisq_stack=None,           # None or (N,H,W)
    quality_stack=None,         # None or (N,H,W), uint16 DQ maps
    *,
    method="ivw",               # 'ivw', 'mean', or 'median'
    clip_sigma=5.0,             # sigma threshold for iterative clipping
    iterations=3,               # maximum clipping iterations
    min_valid=2,                # minimum surviving frames per pixel
    frame_scales=None,          # optional multiplicative scale per frame
    return_mask=False,          # optionally return final combination mask
):
    """
    Combine a stack of L1 calibration products into a master calibration.

    Each L1 product may contain:

        DATA    : calibrated 2-D image
        UNCERT  : 1-sigma uncertainty
        CHISQ   : ramp-fit chi-square diagnostic
        DQ      : uint16 detector quality map

    The DATA stack is combined using inverse-variance weighting, mean,
    or median after iterative sigma clipping.

    UNCERT is propagated according to the selected combination method.

    CHISQ is treated as a diagnostic quantity and is propagated using
    the median of the CHISQ values corresponding to samples that survive
    the DATA sigma-clipping.

    DQ is also diagnostic at this stage and does NOT reject samples from
    the master combination. The master DQ is constructed using a bitwise
    OR across the input L1 DQ maps, preserving any detector-quality flag
    that occurred in any contributing exposure.

    Parameters
    ----------
    data_stack : array-like
        Stack of input frames with shape (N,H,W), or a single (H,W)
        frame.

    sigma_stack : array-like or None
        Stack of 1-sigma uncertainties with the same shape as data_stack.
        Required when method='ivw'.

    chisq_stack : array-like or None
        Stack of CHISQ images with the same shape as data_stack.

    quality_stack : array-like or None
        Stack of uint16 DQ maps with the same shape as data_stack.

        Current DQ definition:

            bit 0 : BPM
            bit 1 : pixel directly saturated during the ramp
            bit 2 : saturated neighbor forced earlier ramp cutoff

        Bits may be combined.

        DQ does not participate in the numerical master combination.
        The output master DQ is the bitwise OR of the input DQ maps.

    method : {'ivw', 'mean', 'median'}
        Combination method.

        ivw
            Inverse-variance weighted mean.

        mean
            Unweighted mean.

        median
            Unweighted median.

    clip_sigma : float
        Sigma threshold for iterative outlier rejection along the
        frame axis. Set <= 0 or non-finite to disable clipping.

    iterations : int
        Maximum number of clipping iterations.

    min_valid : int
        Minimum number of surviving numerical samples required to
        produce a valid master pixel.

    frame_scales : array-like or None
        Optional length-N multiplicative scale applied to DATA.
        UNCERT is scaled by the corresponding absolute scale.
        CHISQ and DQ are not scaled.

    return_mask : bool
        If True, also return the final per-frame combination mask
        with shape (N,H,W).

    Returns
    -------
    master : ndarray, float32
        Master DATA image, shape (H,W).

    master_uncert : ndarray, float32
        Propagated 1-sigma uncertainty, shape (H,W).

    master_chisq : ndarray or None, float32
        Median CHISQ of samples surviving the DATA clipping.

    master_dq : ndarray or None, uint16
        Bitwise OR of the input L1 DQ maps.

    final_mask : ndarray, bool, optional
        Returned only when return_mask=True.
        True indicates that the corresponding L1 DATA sample
        contributed to the final master calculation.
    """

    # ============================================================
    # DATA
    # ============================================================

    data = np.asarray(data_stack, dtype=np.float64)

    if data.ndim == 2:
        data = data[None, :, :]

    if data.ndim != 3:
        raise ValueError(
            "data_stack must have shape (N,H,W) "
            "or be a single (H,W) frame."
        )

    N, H, W = data.shape

    if np.isnan(data).any():
        print("NaN in DATA stack while creating master.")


    # ============================================================
    # UNCERTAINTY
    # ============================================================

    if sigma_stack is None:

        sigma = None

        if method == "ivw":
            raise ValueError(
                "method='ivw' requires sigma_stack."
            )

    else:

        sigma = np.asarray(
            sigma_stack,
            dtype=np.float64
        )

        if sigma.ndim == 2:
            sigma = sigma[None, :, :]

        if sigma.shape != data.shape:
            raise ValueError(
                f"sigma_stack shape {sigma.shape} "
                f"must match data_stack shape {data.shape}."
            )

        if np.isnan(sigma).any():
            print("NaN in UNCERTAINTY stack while creating master.")


    # ============================================================
    # CHISQ
    # ============================================================

    if chisq_stack is None:

        chisq = None

    else:

        chisq = np.asarray(
            chisq_stack,
            dtype=np.float64
        )

        if chisq.ndim == 2:
            chisq = chisq[None, :, :]

        if chisq.shape != data.shape:
            raise ValueError(
                f"chisq_stack shape {chisq.shape} "
                f"must match data_stack shape {data.shape}."
            )


    # ============================================================
    # DQ / QUALITY MAP
    # ============================================================

    if quality_stack is None:

        quality = None
        master_dq = None

    else:

        quality = np.asarray(
            quality_stack,
            dtype=np.uint16
        )

        if quality.ndim == 2:
            quality = quality[None, :, :]

        if quality.shape != data.shape:
            raise ValueError(
                f"quality_stack shape {quality.shape} "
                f"must match data_stack shape {data.shape}."
            )

        # Preserve every DQ condition encountered in the L1 stack.
        #
        # Example:
        #     frame 1 : 000
        #     frame 2 : 010  SATURATED
        #     frame 3 : 100  SAT_NEIGHBOR
        #
        #     master  : 110
        #
        master_dq = np.bitwise_or.reduce(
            quality,
            axis=0
        ).astype(np.uint16)


    # ============================================================
    # OPTIONAL PER-FRAME SCALING
    # ============================================================

    if frame_scales is not None:

        scales = np.asarray(
            frame_scales,
            dtype=np.float64
        )

        if scales.shape != (N,):
            raise ValueError(
                f"frame_scales must have shape ({N},)."
            )

        data = (
            data *
            scales[:, None, None]
        )

        if sigma is not None:
            sigma = (
                sigma *
                np.abs(scales[:, None, None])
            )

        # CHISQ is diagnostic and is not scaled.
        # DQ is a bitmask and is not scaled.


    # ============================================================
    # INITIAL NUMERICAL VALIDITY MASK
    # ============================================================

    # IMPORTANT:
    # DQ is intentionally NOT included in this mask.
    #
    # At the L1 stage detector corrections have already been
    # performed. The DQ map is retained as observer-facing
    # information rather than being used to reject corrected
    # pixels from master construction.

    mask = np.isfinite(data)

    if sigma is not None:
        mask &= (
            np.isfinite(sigma)
            & (sigma > 0)
        )

    # Working mask for iterative clipping.
    m = mask.copy()


    # ============================================================
    # ITERATIVE SIGMA CLIPPING
    # ============================================================

    for _ in range(max(0, int(iterations))):

        old_m = m.copy()

        # --------------------------------------------------------
        # IVW
        # --------------------------------------------------------

        if method == "ivw":

            if sigma is None:
                raise ValueError(
                    "method='ivw' requires sigma_stack."
                )

            w = np.where(
                m,
                1.0 / np.maximum(
                    sigma,
                    1e-30
                )**2,
                0.0
            )

            wsum = np.sum(
                w,
                axis=0
            )

            numerator = np.sum(
                np.where(
                    m,
                    w * data,
                    0.0
                ),
                axis=0
            )

            center = np.divide(
                numerator,
                wsum,
                out=np.full(
                    (H, W),
                    np.nan,
                    dtype=np.float64
                ),
                where=wsum > 0
            )

            residual = (
                data -
                center[None, :, :]
            )

            var_numerator = np.sum(
                np.where(
                    m,
                    w * residual**2,
                    0.0
                ),
                axis=0
            )

            variance = np.divide(
                var_numerator,
                wsum,
                out=np.full(
                    (H, W),
                    np.nan,
                    dtype=np.float64
                ),
                where=wsum > 0
            )

            scatter = np.sqrt(
                variance
            )


        # --------------------------------------------------------
        # MEAN
        # --------------------------------------------------------

        elif method == "mean":

            valid = np.where(
                m,
                data,
                np.nan
            )

            center = np.nanmean(
                valid,
                axis=0
            )

            scatter = np.nanstd(
                valid,
                axis=0
            )


        # --------------------------------------------------------
        # MEDIAN
        # --------------------------------------------------------

        elif method == "median":

            valid = np.where(
                m,
                data,
                np.nan
            )

            center = np.nanmedian(
                valid,
                axis=0
            )

            mad = np.nanmedian(
                np.abs(
                    valid -
                    center[None, :, :]
                ),
                axis=0
            )

            scatter = (
                1.4826 * mad
            )


        else:

            raise ValueError(
                "method must be 'ivw', 'mean', or 'median'."
            )


        # --------------------------------------------------------
        # CLIPPING DISABLED
        # --------------------------------------------------------

        if (
            not np.isfinite(clip_sigma)
            or clip_sigma <= 0
        ):
            break


        # --------------------------------------------------------
        # UPDATE CLIPPING MASK
        # --------------------------------------------------------

        residual = np.abs(
            data -
            center[None, :, :]
        )

        threshold = (
            clip_sigma *
            scatter
        )

        keep = (
            residual <=
            threshold[None, :, :]
        )

        # A sample must have been numerically valid initially
        # and must pass the clipping criterion.
        m &= keep


        # --------------------------------------------------------
        # STOP WHEN NOTHING CHANGES
        # --------------------------------------------------------

        if np.array_equal(
            m,
            old_m
        ):
            break


    # ============================================================
    # NUMBER OF SURVIVING SAMPLES
    # ============================================================

    n_eff = np.sum(
        m,
        axis=0
    )

    # Never require more samples than there are frames: a stack of one
    # frame (e.g. a single monochromator exposure per wavelength) would
    # otherwise give an all-NaN master.
    n_required = max(1, min(int(min_valid), N))
    if n_required < int(min_valid):
        print(f"Master built from {N} frame(s), fewer than min_valid="
              f"{int(min_valid)}; requiring {n_required} valid sample(s) per pixel.")

    good_pix = (
        n_eff >= n_required
    )


    # ============================================================
    # INITIALIZE OUTPUT ARRAYS
    # ============================================================

    master = np.full(
        (H, W),
        np.nan,
        dtype=np.float64
    )

    master_unc = np.full(
        (H, W),
        np.nan,
        dtype=np.float64
    )


    # ============================================================
    # FINAL IVW COMBINATION
    # ============================================================

    if method == "ivw":

        w = np.where(
            m,
            1.0 / np.maximum(
                sigma,
                1e-30
            )**2,
            0.0
        )

        wsum = np.sum(
            w,
            axis=0
        )

        numerator = np.sum(
            np.where(
                m,
                w * data,
                0.0
            ),
            axis=0
        )

        value = np.divide(
            numerator,
            wsum,
            out=np.full(
                (H, W),
                np.nan,
                dtype=np.float64
            ),
            where=wsum > 0
        )

        uncertainty = np.divide(
            1.0,
            np.sqrt(wsum),
            out=np.full(
                (H, W),
                np.nan,
                dtype=np.float64
            ),
            where=wsum > 0
        )

        master[good_pix] = (
            value[good_pix]
        )

        master_unc[good_pix] = (
            uncertainty[good_pix]
        )


    # ============================================================
    # FINAL MEAN COMBINATION
    # ============================================================

    elif method == "mean":

        valid = np.where(
            m,
            data,
            np.nan
        )

        value = np.nanmean(
            valid,
            axis=0
        )

        scatter = np.nanstd(
            valid,
            axis=0
        )

        uncertainty = np.divide(
            scatter,
            np.sqrt(n_eff),
            out=np.full(
                (H, W),
                np.nan,
                dtype=np.float64
            ),
            where=n_eff > 0
        )

        master[good_pix] = (
            value[good_pix]
        )

        master_unc[good_pix] = (
            uncertainty[good_pix]
        )


    # ============================================================
    # FINAL MEDIAN COMBINATION
    # ============================================================

    elif method == "median":

        valid = np.where(
            m,
            data,
            np.nan
        )

        value = np.nanmedian(
            valid,
            axis=0
        )

        mad = np.nanmedian(
            np.abs(
                valid -
                value[None, :, :]
            ),
            axis=0
        )

        sigma_robust = (
            1.4826 * mad
        )

        uncertainty = np.divide(
            1.2533 * sigma_robust,
            np.sqrt(n_eff),
            out=np.full(
                (H, W),
                np.nan,
                dtype=np.float64
            ),
            where=n_eff > 0
        )

        master[good_pix] = (
            value[good_pix]
        )

        master_unc[good_pix] = (
            uncertainty[good_pix]
        )


    # ============================================================
    # PROPAGATE CHISQ
    # ============================================================

    if chisq is not None:

        # Use the same frame-selection mask that was determined
        # from the DATA combination.
        #
        # CHISQ itself does not control clipping.

        valid_chisq = np.where(
            m & np.isfinite(chisq),
            chisq,
            np.nan
        )

        master_chisq = np.nanmedian(
            valid_chisq,
            axis=0
        )

        # No valid master DATA -> no meaningful master CHISQ.
        master_chisq[
            ~good_pix
        ] = np.nan

        master_chisq = (
            master_chisq.astype(
                np.float32
            )
        )

    else:

        master_chisq = None


    # ============================================================
    # ENFORCE min_valid
    # ============================================================

    master[
        ~good_pix
    ] = np.nan

    master_unc[
        ~good_pix
    ] = np.nan


    # ============================================================
    # OUTPUT TYPES
    # ============================================================

    master = master.astype(
        np.float32
    )

    master_unc = master_unc.astype(
        np.float32
    )

    if master_dq is not None:
        master_dq = master_dq.astype(
            np.uint16
        )


    # ============================================================
    # RETURN
    # ============================================================

    if return_mask:

        return (
            master,
            master_unc,
            master_chisq,
            master_dq,
            m,
        )

    return (
        master,
        master_unc,
        master_chisq,
        master_dq,
    )

##################################################################################
# Diagnostics from the most recent ramp_fit call (see its docstring).
RAMP_FIT_LAST_INFO = {}


def ramp_fit1(
    input_read,
    total_exptime,
    SIG_map_scaled,
    *,
    return_pedestal=True,
    reset_prior_strength=3.0,
    use_sigma_clip=False,
    sigma_clip=3.0,
    max_iter=3,
    min_reads=5,
    tile=(128, 128),
    JUMP_THRESH_ONEOMIT=20.25,
    JUMP_THRESH_TWOOMIT=23.8,
    group_dq=None,
    gain=1.0,
):
    """
    Fit detector ramps and return slope, uncertainty, chi-square,
    and optionally pedestal.

    The preferred fit is fitramp with pedestal=True. If that fit
    cannot be performed for a pixel, a robust OLS fit is used as
    a fallback.

    Parameters
    ----------
    input_read : ndarray, shape (Nreads, H, W)
        Input detector ramp.

    total_exptime : float
        Total exposure time.

    SIG_map_scaled : ndarray, shape (H, W)
        Per-pixel noise estimate used by the ramp fitter.

    return_pedestal : bool, optional
        If True, return pedestal in addition to slope, uncertainty,
        and chi-square.

    reset_prior_strength : float, optional
        Reset prior sigma is:

            reset_prior_strength * SIG_map_scaled

    use_sigma_clip : bool, optional
        Apply an initial sigma-clipping mask to the reads.

    sigma_clip : float, optional
        Sigma threshold used by the optional clipping.

    max_iter : int, optional
        Maximum number of sigma-clipping iterations.

    min_reads : int, optional
        Minimum number of reads used during sigma clipping.

    tile : tuple, optional
        Tile size used for sigma clipping.

    JUMP_THRESH_ONEOMIT : float, optional
        fitramp threshold for one-omit jump detection.

    JUMP_THRESH_TWOOMIT : float, optional
        fitramp threshold for two-omit jump detection.

    group_dq : ndarray, bool, shape (Nreads, H, W), optional
        Dynamic read-validity mask.

        True  = use read
        False = reject read

        The dynamic mask is only applied to a pixel if at least one
        valid read difference remains. Otherwise the unmasked ramp is
        used for that pixel.

    gain : float or ndarray (H, W), optional
        Detector gain in e-/DN, scalar or per-pixel map. fitramp models
        photon noise in electrons, so reads and SIG_map_scaled are converted
        to electrons for the fit and the results converted back. It also sets
        the photon-noise term of the OLS fallback (rate_DN / gain). None fits
        as if 1 e-/DN and omits photon noise from the OLS fallback.

    Returns
    -------
    If return_pedestal=True:

        slope, pedestal, uncertainty, chisq

    otherwise:

        slope, uncertainty, chisq

    slope and uncertainty are in DN/s and the pedestal in DN, whatever the
    gain. chisq is fitramp's chi-square (not per degree of freedom); for
    pixels that fell back to OLS it includes read noise only. Fit
    diagnostics (OLS-fallback mask and fraction, jump counts, fitramp
    exceptions) are left in scales_basic.RAMP_FIT_LAST_INFO.
    """

    N, H, W = input_read.shape
    dt = float(total_exptime) / N
    t = (np.arange(N, dtype=float) + 0.5) * dt
    # Gain (e-/DN), scalar or (H, W) map. fitramp works in electrons, so reads
    # and read noise are converted for the fit and the outputs converted back:
    # slope, pedestal and uncertainty are returned in DN. gain=None keeps the
    # old behaviour (fit as if 1 e-/DN, no photon noise in the OLS fallback).
    if gain is None:
        gain_map = np.ones((H, W), dtype=float)
    else:
        gain_map = np.broadcast_to(np.asarray(gain, dtype=float), (H, W)).copy()
        okg = np.isfinite(gain_map) & (gain_map > 0)
        if not okg.all():
            gain_map[~okg] = np.median(gain_map[okg]) if okg.any() else 1.0
    t1 = time.time()
    # ================================================================
    # Helper: sigma clipping
    # ================================================================

    def _sigma_clip_reads(cube):

        from tqdm import tqdm
        keep = np.ones_like(cube,dtype=bool)
        Ty, Tx = tile

        for y0 in tqdm(range(0, H, Ty),desc="σ-clip tiles"):
            y1 = min(H,y0 + Ty)
            for x0 in range(0, W, Tx):
                x1 = min(W,x0 + Tx)
                sub = cube[:,y0:y1,x0:x1]
                n, ty, tx = sub.shape
                k = ty * tx
                Y = sub.reshape(n,k)
                mask = np.isfinite(Y)
                time_idx = np.arange(n,dtype=np.float32)
                for _ in range(max_iter):
                    cnt = mask.sum(axis=0)
                    if not np.any(cnt >= min_reads):
                        break
                    S0 = cnt
                    St = (time_idx @ mask)
                    Stt = ((time_idx ** 2) @ mask)
                    Wy = np.where(mask, Y, 0.0)
                    Sy = Wy.sum(axis=0)
                    Sty = (time_idx @ Wy)
                    Var_t = (Stt- (St * St) / np.maximum(S0, 1))
                    Cov_ty = (Sty- (St * Sy)/ np.maximum(S0, 1))
                    b = np.zeros(k,dtype=np.float32)
                    ok = Var_t > 0
                    b[ok] = (Cov_ty[ok]/ Var_t[ok])
                    a = (Sy - b * St) / np.maximum(S0, 1)
                    Yhat = (a+ np.outer(time_idx,b))
                    resid = Y - Yhat
                    resid[~mask] = np.nan
                    s = np.nanstd(resid,axis=0)
                    new_mask = ((np.abs(resid) < sigma_clip * s)& np.isfinite(Y))
                    if np.array_equal(new_mask,mask):
                        break
                    mask = new_mask
                keep[:,y0:y1,x0:x1] = mask.reshape(n,ty,tx)
        return keep

    # ================================================================
    # Helper: OLS chi-square
    # ================================================================

    def _ols_chisq_row(
        reads_row,
        valid_row,
        t,
        slope_row,
        sig_row,
    ):
        """
        Vectorized OLS chi-square for one detector row.

        Parameters
        ----------
        reads_row : ndarray, shape (N, W)
        valid_row : ndarray, bool, shape (N, W)
        t : ndarray, shape (N,)
        slope_row : ndarray, shape (W,)
        sig_row : ndarray, shape (W,)

        Returns
        -------
        chisq_row : ndarray, shape (W,)
        """

        # Valid points
        mask = (
            valid_row
            & np.isfinite(reads_row)
        )

        nvalid = mask.sum(axis=0)

        # --------------------------------------------------------------
        # OLS intercept corresponding to supplied slope
        #
        # intercept = mean(y - slope*t)
        # over valid reads
        # --------------------------------------------------------------

        model_without_intercept = (
            t[:, None] * slope_row[None, :]
        )

        residual0 = (
            reads_row
            - model_without_intercept
        )

        # Ignore invalid reads
        residual0_masked = np.where(
            mask,
            residual0,
            0.0
        )

        intercept = np.full(
            reads_row.shape[1],
            np.nan,
            dtype=float
        )

        good_count = nvalid > 0

        intercept[good_count] = (
            residual0_masked[:, good_count].sum(axis=0)
            / nvalid[good_count]
        )

        # --------------------------------------------------------------
        # Full model and residual
        # --------------------------------------------------------------

        model = (
            intercept[None, :]
            + model_without_intercept
        )

        residual = (
            reads_row - model
        )

        # --------------------------------------------------------------
        # Chi-square
        # --------------------------------------------------------------

        valid_sigma = (
            np.isfinite(sig_row)
            & (sig_row > 0)
        )

        good = (
            (nvalid >= 2)
            & np.isfinite(slope_row)
            & np.isfinite(intercept)
            & valid_sigma
        )

        chisq_row = np.full(
            reads_row.shape[1],
            np.nan,
            dtype=float
        )

        normalized_resid2 = (
            residual
            / sig_row[None, :]
        ) ** 2

        normalized_resid2 = np.where(
            mask,
            normalized_resid2,
            0.0
        )

        chisq_all = np.sum(
            normalized_resid2,
            axis=0
        )

        chisq_row[good] = (
            chisq_all[good]
        )

        return chisq_row

    # ================================================================
    # Initial read-validity mask
    # ================================================================

    base_valid_nomask = np.isfinite(
        input_read
    )

    if use_sigma_clip:

        base_valid_nomask &= (
            _sigma_clip_reads(
                input_read
            )
        )

    # ================================================================
    # Read differences
    # ================================================================

    diffs = (
        input_read[1:]
        - input_read[:-1]
    )

    # ================================================================
    # Dynamic saturation / group DQ mask
    # ================================================================

    n_fallback = 0

    if group_dq is not None:

        group_dq = np.asarray(
            group_dq,
            dtype=bool
        )

        if (
            group_dq.shape
            != input_read.shape
        ):
            raise ValueError(
                f"group_dq shape "
                f"{group_dq.shape} "
                f"!= input_read shape "
                f"{input_read.shape}"
            )

        # Apply the dynamic mask
        masked_valid = (
            base_valid_nomask
            & group_dq
        )

        # Valid differences after dynamic masking
        masked_pair = (
            masked_valid[1:]
            & masked_valid[:-1]
        )

        # Dynamic mask may only be applied where at least
        # one valid difference remains.
        can_apply_mask = np.any(
            masked_pair,
            axis=0
        )

        # Did group_dq actually remove anything?
        dq_changes_pixel = np.any(
            base_valid_nomask
            & ~group_dq,
            axis=0
        )

        # Pixels where applying group_dq would leave
        # no usable difference.
        fallback_pixels = (
            dq_changes_pixel
            & ~can_apply_mask
        )

        n_fallback = np.count_nonzero(
            fallback_pixels
        )

        # Apply group_dq only where it leaves a usable ramp.
        base_valid = np.where(
            can_apply_mask[None, :, :],
            masked_valid,
            base_valid_nomask
        )

    else:

        base_valid = (
            base_valid_nomask
        )

    # ================================================================
    # Physical difference mask
    # ================================================================

    pair_mask = (
        base_valid[1:]
        & base_valid[:-1]
    )

    if n_fallback > 0:

        print(
            f"Dynamic saturation mask ignored for "
            f"{n_fallback:,} pixels because it would "
            f"remove all valid read differences."
        )

    # ================================================================
    # Reset prior
    # ================================================================

    first_read = input_read[0]

    first_ok = (
        base_valid[0]
        & np.isfinite(first_read)
    )

    resetval_map = np.where(
        first_ok,
        first_read,
        0.0
    )

    resetsig_map = np.where(
        first_ok,
        reset_prior_strength
        * SIG_map_scaled,
        np.inf
    )

    # ================================================================
    # fitramp covariance objects
    # ================================================================

    C_no = fitramp.Covar(
        t,
        pedestal=False
    )

    C_ped = fitramp.Covar(
        t,
        pedestal=True
    )

    # ================================================================
    # Output arrays
    # ================================================================

    slope = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    ped = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    uncert = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    chisq = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    # ================================================================
    # Ramp fit row-by-row
    # ================================================================

    # fitramp (Brandt 2024; t-brandt/fitramp, "Fitramp Demonstration") works in
    # electrons and on rates: resultant differences divided by Cov.delta_t, and in
    # pedestal mode an extra first row, read0 / mean_t[0], so N rows for N reads.
    # Reads and read noise are converted to electrons with gain_map here; slope,
    # pedestal and uncertainty are converted back to DN.
    dtk = C_no.delta_t[:, None]
    t0 = C_ped.mean_t[0]
    n_exc = {'seed': 0, 'jump': 0, 'final': 0}
    jump_count = np.zeros((H, W), dtype=np.int32)
    jump_reverted = np.zeros((H, W), dtype=bool)
    ols_mask = np.zeros((H, W), dtype=bool)
    # Degrees of freedom of the returned chi-square: usable differences - 1
    # for the fitramp fit (validated on darks, RF-05), valid reads - 2 for OLS.
    dof_map = np.zeros((H, W), dtype=np.int16)

    for i in range(H):

        if i % 128 == 0:
            print(f"Fitting row {i}/{H}...")

        g_row = gain_map[i]
        sig_row = SIG_map_scaled[i, :]
        sig_e = sig_row * g_row
        d_e = diffs[:, i, :] * g_row[None, :] / dtk        # e-/s
        m_row = pair_mask[:, i, :]
        resetval = resetval_map[i, :]
        resetsig = resetsig_map[i, :]
        reads_row = input_read[:, i, :]
        valid_row = base_valid[:, i, :]

        row_slope = np.full(W, np.nan, dtype=float)
        row_ped = np.full(W, np.nan, dtype=float)
        row_uncert = np.full(W, np.nan, dtype=float)
        row_chisq = np.full(W, np.nan, dtype=float)

        usable0 = m_row.sum(axis=0)

        # ------------------------------------------------------------
        # 1) Initial slope seed (DN/s): fitramp without pedestal, OLS
        #    where that is not possible or fails
        # ------------------------------------------------------------
        seed = np.full(W, np.nan, dtype=float)
        idx = usable0 >= 2
        if np.any(idx):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    res = fitramp.fit_ramps(d_e[:, idx], C_no, sig_e[idx],
                                            diffs2use=m_row[:, idx],
                                            countrateguess=None, rescale=True)
                seed[idx] = res.countrate / g_row[idx]
            except Exception:
                n_exc['seed'] += 1
        bad_seed = ~np.isfinite(seed)
        if np.any(bad_seed):
            ols_row, _ = _ols_row_and_uncert(reads_row, valid_row, t, sig_row, gain=None)
            seed[bad_seed] = ols_row[bad_seed]

        # ------------------------------------------------------------
        # 2) Jump detection (no-pedestal covariance, as mask_jumps requires)
        # ------------------------------------------------------------
        # Needs >= 3 usable differences: with 2 the detector cannot tell
        # which one holds the jump and may reject both.
        m_row2 = m_row.copy()
        idx = usable0 >= 3
        if np.any(idx):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    m2_sub, _ = fitramp.mask_jumps(
                        d_e[:, idx], C_no, sig_e[idx],
                        threshold_oneomit=JUMP_THRESH_ONEOMIT,
                        threshold_twoomit=JUMP_THRESH_TWOOMIT,
                        diffs2use=m_row[:, idx].copy())
                m_row2[:, idx] = m2_sub.astype(bool)
            except Exception:
                n_exc['jump'] += 1
        # Never let jump masking remove every difference: keep the unmasked
        # ramp there and record it.
        emptied = (m_row2.sum(axis=0) == 0) & (usable0 > 0)
        if np.any(emptied):
            m_row2[:, emptied] = m_row[:, emptied]
            jump_reverted[i] = emptied
        jump_count[i] = (m_row & ~m_row2).sum(axis=0)
        usable_final = m_row2.sum(axis=0)
        dof_map[i] = usable_final - 1

        # Re-seed pixels with flagged jumps from the remaining differences,
        # so the jump does not inflate the count rate that sets the photon
        # noise in the final fit's covariance.
        idx = (jump_count[i] > 0) & (usable_final >= 2)
        if np.any(idx):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    res = fitramp.fit_ramps(d_e[:, idx], C_no, sig_e[idx],
                                            diffs2use=m_row2[:, idx],
                                            countrateguess=None, rescale=True)
                reseed = res.countrate / g_row[idx]
                ok = np.isfinite(reseed)
                seed[np.flatnonzero(idx)[ok]] = reseed[ok]
            except Exception:
                n_exc['seed'] += 1

        # ------------------------------------------------------------
        # 3) Final fitramp fit with pedestal: N rows, first = read0 / t0
        # ------------------------------------------------------------
        first_ok = valid_row[0] & np.isfinite(reads_row[0])
        idx = ((usable_final >= 1)
               & (np.isfinite(resetsig) | (usable_final >= 2))
               & first_ok)
        if np.any(idx):
            try:
                ge = g_row[idx]
                n_sub = int(idx.sum())
                d_ped = np.empty((N, n_sub), dtype=float)
                d_ped[0] = reads_row[0, idx] * ge / t0
                d_ped[1:] = d_e[:, idx]
                m_ped = np.vstack([np.ones((1, n_sub), dtype=bool), m_row2[:, idx]])
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    
                    res = fitramp.fit_ramps(
                        d_ped, C_ped, sig_e[idx], diffs2use=m_ped,
                        countrateguess=np.clip(seed[idx] * ge, 0.0, None),
                        resetval=resetval[idx] * ge,
                        resetsig=resetsig[idx] * ge,
                        rescale=True,
                        return_weights=return_covariance_info)
                row_slope[idx] = res.countrate / ge
                row_ped[idx] = res.pedestal / ge
                row_uncert[idx] = res.uncert / ge
                row_chisq[idx] = res.chisq

                if return_covariance_info:

                    # Convert normalized difference weights into
                    # effective weights on individual detector reads.
                    w = np.asarray(
                        res.weights,
                        dtype=np.float64)
                    w_read = np.zeros_like(w)

                    # Contribution from the first normalized read.
                    w_read[0] = w[0] / t0

                    # Contributions from consecutive read differences.
                    w_read[:-1] -= w[1:] / dtk
                    w_read[1:] += w[1:] / dtk

                    # The reset prior is derived from read0.
                    # Include its contribution to the same measurement.
                    w_read[0] += res.reset_weight

                    # Save the effective weights.
                    #read_weights[:, i, idx] = w_read
                    read_weights[:, i, :][:, idx] = w_read
                    # Save the photon-noise covariance seed in DN/s.
                    covariance_seed[i, idx] = np.clip(
                        seed[idx], 0.0, None)

            except Exception:
                n_exc['final'] += 1

        # ------------------------------------------------------------
        # 4) OLS fallback where the final fit is missing or non-finite.
        #    Only reads before the first jump-flagged difference are
        #    used, so detected jumps are not carried into the slope.
        #    Its chi-square includes read noise only.
        # ------------------------------------------------------------
        need = ~np.isfinite(row_slope) | ~np.isfinite(row_uncert)
        if np.any(need):
            rejected = m_row & ~m_row2
            after_jump = np.cumsum(
                np.vstack([np.zeros((1, W), dtype=int), rejected.astype(int)]),
                axis=0) > 0
            ols_valid = valid_row & ~after_jump
            ols_row, ols_unc = _ols_row_and_uncert(
                reads_row, ols_valid, t, sig_row,
                gain=None if gain is None else g_row)
            ols_chi = _ols_chisq_row(reads_row, ols_valid, t, ols_row, sig_row)
            row_slope[need] = ols_row[need]
            row_uncert[need] = ols_unc[need]
            row_ped[need] = resetval[need]
            row_chisq[need] = ols_chi[need]
            ols_mask[i] = need
            dof_map[i, need] = ols_valid.sum(axis=0)[need] - 2

        # ------------------------------------------------------------
        # Save row
        # ------------------------------------------------------------

        slope[i, :] = (
            row_slope
        )

        ped[i, :] = (
            row_ped
        )

        uncert[i, :] = (
            row_uncert
        )

        chisq[i, :] = (
            row_chisq
        )

    # ================================================================
    # Finished
    # ================================================================

    t2 = time.time()

    n_ols = int(ols_mask.sum())
    RAMP_FIT_LAST_INFO.clear()
    RAMP_FIT_LAST_INFO.update(
        ols_mask=ols_mask,              # pixels that fell back to OLS
        ols_frac=n_ols / ols_mask.size,
        jump_count=jump_count,          # jump-flagged differences per pixel
        jump_reverted=jump_reverted,    # every difference flagged: unmasked ramp kept
        n_exceptions=dict(n_exc),       # rows whose fitramp call raised, per step
        gain_median=float(np.median(gain_map)),
        dof=dof_map,                    # chi-square degrees of freedom per pixel
        n_reads=int(N),
        n_satmask_ignored=int(n_fallback))  # saturation mask ignored (no diffs left)
    if any(n_exc.values()):
        warnings.warn(f"ramp_fit: fitramp raised in {n_exc} rows; those pixels used "
                      f"the OLS fallback", RuntimeWarning)

    print(
        f"Ramp fitting completed in "
        f"{t2 - t1:.3f} seconds. OLS fallback: {n_ols:,} pixels "
        f"({100 * n_ols / ols_mask.size:.3f}%)."
    )

    if return_pedestal:

        return (
            slope,
            ped,
            uncert,
            chisq
        )

    return (
        slope,
        uncert,
        chisq
    )


def ramp_fit(
    input_read,
    total_exptime,
    SIG_map_scaled,
    *,
    return_pedestal=True,
    reset_prior_strength=3.0,
    use_sigma_clip=False,
    sigma_clip=3.0,
    max_iter=3,
    min_reads=5,
    tile=(128, 128),
    JUMP_THRESH_ONEOMIT=20.25,
    JUMP_THRESH_TWOOMIT=23.8,
    group_dq=None,
    gain=1.0,
    return_covariance_info=False,
):
    """
    Fit detector ramps and return slope, uncertainty, chi-square,
    and optionally pedestal.

    The preferred fit is fitramp with pedestal=True. If that fit
    cannot be performed for a pixel, a robust OLS fit is used as
    a fallback.

    Parameters
    ----------
    input_read : ndarray, shape (Nreads, H, W)
        Input detector ramp.

    total_exptime : float
        Total exposure time.

    SIG_map_scaled : ndarray, shape (H, W)
        Per-pixel noise estimate used by the ramp fitter.

    return_pedestal : bool, optional
        If True, return pedestal in addition to slope, uncertainty,
        and chi-square.

    reset_prior_strength : float, optional
        Reset prior sigma is:

            reset_prior_strength * SIG_map_scaled

    use_sigma_clip : bool, optional
        Apply an initial sigma-clipping mask to the reads.

    sigma_clip : float, optional
        Sigma threshold used by the optional clipping.

    max_iter : int, optional
        Maximum number of sigma-clipping iterations.

    min_reads : int, optional
        Minimum number of reads used during sigma clipping.

    tile : tuple, optional
        Tile size used for sigma clipping.

    JUMP_THRESH_ONEOMIT : float, optional
        fitramp threshold for one-omit jump detection.

    JUMP_THRESH_TWOOMIT : float, optional
        fitramp threshold for two-omit jump detection.

    group_dq : ndarray, bool, shape (Nreads, H, W), optional
        Dynamic read-validity mask.

        True  = use read
        False = reject read

        The dynamic mask is always respected. No accepted consecutive
        difference means a failed fit (0, 0, 1e30, -1).

    gain : float or ndarray (H, W), optional
        Detector gain in e-/DN, scalar or per-pixel map. fitramp models
        photon noise in electrons, so reads and SIG_map_scaled are converted
        to electrons for the fit and the results converted back. It also sets
        the photon-noise term of the OLS fallback (rate_DN / gain). None fits
        as if 1 e-/DN and omits photon noise from the OLS fallback.

    Returns
    -------
    If return_pedestal=True:

        slope, pedestal, uncertainty, chisq

    otherwise:

        slope, uncertainty, chisq

    slope and uncertainty are in DN/s and the pedestal in DN, whatever the
    gain. chisq is fitramp's chi-square (not per degree of freedom); for
    pixels that fell back to OLS it includes read noise only. Fit
    diagnostics (OLS-fallback mask and fraction, jump counts, fitramp
    exceptions) are left in scales_basic.RAMP_FIT_LAST_INFO.
    """

    RAMP_FIT_LAST_INFO.clear()
    input_read = np.asarray(input_read)
    if input_read.ndim != 3 or min(input_read.shape) < 1:
        raise ValueError("input_read must be a nonempty (N, H, W) cube")
    N, H, W = input_read.shape
    if not np.isfinite(total_exptime) or total_exptime <= 0:
        raise ValueError("total_exptime must be finite and positive")
    if not np.isfinite(reset_prior_strength) or reset_prior_strength <= 0:
        raise ValueError("reset_prior_strength must be finite and positive")
    SIG_map_scaled = np.asarray(SIG_map_scaled, dtype=float)
    if SIG_map_scaled.shape != (H, W):
        raise ValueError("SIG_map_scaled must have shape (H, W)")
    invalid_noise = ~np.isfinite(SIG_map_scaled) | (SIG_map_scaled <= 0)
    if group_dq is not None:
        group_dq = np.asarray(group_dq, dtype=bool)
        if group_dq.shape != input_read.shape:
            raise ValueError("group_dq must match input_read.shape")
    dt = float(total_exptime) / N
    t = (np.arange(N, dtype=float) + 0.5) * dt
    # Gain (e-/DN), scalar or (H, W) map. fitramp works in electrons, so reads
    # and read noise are converted for the fit and the outputs converted back:
    # slope, pedestal and uncertainty are returned in DN. gain=None keeps the
    # old behaviour (fit as if 1 e-/DN, no photon noise in the OLS fallback).
    if gain is None:
        gain_map = np.ones((H, W), dtype=float)
    else:
        gain_map = np.broadcast_to(np.asarray(gain, dtype=float), (H, W)).copy()
    invalid_gain = ~np.isfinite(gain_map) | (gain_map <= 0)
    valid_cal = ~(invalid_gain | invalid_noise)
    gain_median = float(np.median(gain_map[~invalid_gain])) if np.any(~invalid_gain) else np.nan
    # Safe arithmetic placeholders only; invalid calibration pixels cannot fit.
    gain_map[invalid_gain] = 1.0
    SIG_map_scaled = np.where(invalid_noise, 1.0, SIG_map_scaled)
    t1 = time.time()
    # ================================================================
    # Helper: sigma clipping
    # ================================================================

    def _sigma_clip_reads(cube, initial_mask):

        from tqdm import tqdm
        keep = np.ones_like(cube,dtype=bool)
        Ty, Tx = tile

        for y0 in tqdm(range(0, H, Ty),desc="σ-clip tiles"):
            y1 = min(H,y0 + Ty)
            for x0 in range(0, W, Tx):
                x1 = min(W,x0 + Tx)
                sub = cube[:,y0:y1,x0:x1]
                n, ty, tx = sub.shape
                k = ty * tx
                Y = sub.reshape(n,k)
                mask = initial_mask[:,y0:y1,x0:x1].reshape(n,k).copy()
                time_idx = np.arange(n,dtype=np.float32)
                for _ in range(max_iter):
                    cnt = mask.sum(axis=0)
                    if not np.any(cnt >= min_reads):
                        break
                    S0 = cnt
                    St = (time_idx @ mask)
                    Stt = ((time_idx ** 2) @ mask)
                    Wy = np.where(mask, Y, 0.0)
                    Sy = Wy.sum(axis=0)
                    Sty = (time_idx @ Wy)
                    Var_t = (Stt- (St * St) / np.maximum(S0, 1))
                    Cov_ty = (Sty- (St * Sy)/ np.maximum(S0, 1))
                    b = np.zeros(k,dtype=np.float32)
                    ok = Var_t > 0
                    b[ok] = (Cov_ty[ok]/ Var_t[ok])
                    a = (Sy - b * St) / np.maximum(S0, 1)
                    Yhat = (a+ np.outer(time_idx,b))
                    resid = Y - Yhat
                    resid[~mask] = np.nan
                    s = np.nanstd(resid,axis=0)
                    clip_ok = (cnt >= min_reads) & np.isfinite(s) & (s > 0)
                    new_mask = mask & (~clip_ok[None,:] | (np.abs(resid) <= sigma_clip * s))
                    if np.array_equal(new_mask,mask):
                        break
                    mask = new_mask
                keep[:,y0:y1,x0:x1] = mask.reshape(n,ty,tx)
        return keep

    # ================================================================
    # Helper: OLS chi-square
    # ================================================================

    def _ols_chisq_row(
        reads_row,
        valid_row,
        t,
        slope_row,
        sig_row,
    ):
        """
        Vectorized OLS chi-square for one detector row.

        Parameters
        ----------
        reads_row : ndarray, shape (N, W)
        valid_row : ndarray, bool, shape (N, W)
        t : ndarray, shape (N,)
        slope_row : ndarray, shape (W,)
        sig_row : ndarray, shape (W,)

        Returns
        -------
        chisq_row : ndarray, shape (W,)
        """

        # Valid points
        mask = (
            valid_row
            & np.isfinite(reads_row)
        )

        nvalid = mask.sum(axis=0)

        # --------------------------------------------------------------
        # OLS intercept corresponding to supplied slope
        #
        # intercept = mean(y - slope*t)
        # over valid reads
        # --------------------------------------------------------------

        model_without_intercept = (
            t[:, None] * slope_row[None, :]
        )

        residual0 = (
            reads_row
            - model_without_intercept
        )

        # Ignore invalid reads
        residual0_masked = np.where(
            mask,
            residual0,
            0.0
        )

        intercept = np.full(
            reads_row.shape[1],
            np.nan,
            dtype=float
        )

        good_count = nvalid > 0

        intercept[good_count] = (
            residual0_masked[:, good_count].sum(axis=0)
            / nvalid[good_count]
        )

        # --------------------------------------------------------------
        # Full model and residual
        # --------------------------------------------------------------

        model = (
            intercept[None, :]
            + model_without_intercept
        )

        residual = (
            reads_row - model
        )

        # --------------------------------------------------------------
        # Chi-square
        # --------------------------------------------------------------

        valid_sigma = (
            np.isfinite(sig_row)
            & (sig_row > 0)
        )

        good = (
            (nvalid >= 2)
            & np.isfinite(slope_row)
            & np.isfinite(intercept)
            & valid_sigma
        )

        chisq_row = np.full(
            reads_row.shape[1],
            np.nan,
            dtype=float
        )

        normalized_resid2 = (
            residual
            / sig_row[None, :]
        ) ** 2

        normalized_resid2 = np.where(
            mask,
            normalized_resid2,
            0.0
        )

        chisq_all = np.sum(
            normalized_resid2,
            axis=0
        )

        chisq_row[good] = (
            chisq_all[good]
        )

        return chisq_row

    # ================================================================
    # Initial read-validity mask
    # ================================================================

    base_valid = np.isfinite(input_read)
    if group_dq is not None:
        base_valid &= group_dq
    if use_sigma_clip:
        base_valid &= _sigma_clip_reads(input_read, base_valid)
    # Preserve vectorized subtraction; avoid unsigned integer wraparound.
    diffs = np.subtract(input_read[1:], input_read[:-1],
                        dtype=np.result_type(input_read.dtype, np.float32))
    pair_mask = base_valid[1:] & base_valid[:-1] & np.isfinite(diffs)
    n_good_reads = base_valid.sum(axis=0, dtype=np.int32)
    n_valid_pairs = pair_mask.sum(axis=0, dtype=np.int32)
    no_valid_pairs = n_valid_pairs == 0
    pair_mask &= valid_cal[None,:,:]
    base_valid &= valid_cal[None,:,:]

    # ================================================================
    # Reset prior
    # ================================================================

    first_read = input_read[0]

    first_ok = (
        base_valid[0]
        & np.isfinite(first_read)
    )

    resetval_map = np.where(
        first_ok,
        first_read,
        0.0
    )

    resetsig_map = np.where(
        first_ok,
        reset_prior_strength
        * SIG_map_scaled,
        np.inf
    )

    # ================================================================
    # fitramp covariance objects
    # ================================================================

    C_no = None if N < 2 else fitramp.Covar(
        t,
        pedestal=False
    )

    C_ped = None if N < 2 else fitramp.Covar(
        t,
        pedestal=True
    )

    # ================================================================
    # Output arrays
    # ================================================================

    slope = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    ped = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    uncert = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    chisq = np.full(
        (H, W),
        np.nan,
        dtype=float
    )

    # ================================================================
    # Ramp fit row-by-row
    # ================================================================

    # fitramp (Brandt 2024; t-brandt/fitramp, "Fitramp Demonstration") works in
    # electrons and on rates: resultant differences divided by Cov.delta_t, and in
    # pedestal mode an extra first row, read0 / mean_t[0], so N rows for N reads.
    # Reads and read noise are converted to electrons with gain_map here; slope,
    # pedestal and uncertainty are converted back to DN.
    dtk = C_no.delta_t[:, None] if N >= 2 else None
    t0 = C_ped.mean_t[0] if N >= 2 else None
    n_exc = {'seed': 0, 'jump': 0, 'final': 0}
    jump_count = np.zeros((H, W), dtype=np.int32)
    jump_reverted = np.zeros((H, W), dtype=bool)
    ols_mask = np.zeros((H, W), dtype=bool)
    # Degrees of freedom of the returned chi-square: usable differences - 1
    # for the fitramp fit (validated on darks, RF-05), valid reads - 2 for OLS.
    dof_map = np.zeros((H, W), dtype=np.int16)

    failed_mask = np.ones((H,W), dtype=bool)
    jump_emptied = np.zeros((H,W), dtype=bool)
    jump_failed = np.zeros((H,W), dtype=bool)
    jump_assessed = np.zeros((H,W), dtype=np.int32)
    n_final_pairs = np.zeros((H,W), dtype=np.int32)
    
    # Optional RF04 covariance diagnostics.
    if return_covariance_info:

        read_weights = np.full(
            (N, H, W),
            np.nan,
            dtype=np.float64)

        covariance_seed = np.full(
            (H, W),
            np.nan,
            dtype=np.float64)
    slope.fill(0.0)
    ped.fill(0.0)
    uncert.fill(1e30)
    chisq.fill(-1.0)

    for i in range(H if N >= 2 else 0):

        if i % 128 == 0:
            print(f"Fitting row {i}/{H}...", flush=True)

        g_row = gain_map[i]
        sig_row = SIG_map_scaled[i, :]
        sig_e = sig_row * g_row
        d_e = diffs[:, i, :] * g_row[None, :] / dtk        # e-/s
        m_row = pair_mask[:, i, :] & np.isfinite(d_e)
        d_e[~m_row] = 0.0
        if not np.any(m_row):
            continue
        resetval = resetval_map[i, :]
        resetsig = resetsig_map[i, :]
        reads_row = input_read[:, i, :]
        valid_row = base_valid[:, i, :]

        row_slope = np.full(W, np.nan, dtype=float)
        row_ped = np.full(W, np.nan, dtype=float)
        row_uncert = np.full(W, np.nan, dtype=float)
        row_chisq = np.full(W, np.nan, dtype=float)

        usable0 = m_row.sum(axis=0)

        # ------------------------------------------------------------
        # 1) Initial slope seed (DN/s): fitramp without pedestal, OLS
        #    where that is not possible or fails
        # ------------------------------------------------------------
        seed = np.full(W, np.nan, dtype=float)
        idx = usable0 >= 2
        if np.any(idx):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    res = fitramp.fit_ramps(d_e[:, idx], C_no, sig_e[idx],
                                            diffs2use=m_row[:, idx],
                                            countrateguess=None, rescale=True)
                seed[idx] = res.countrate / g_row[idx]
            except Exception:
                n_exc['seed'] += 1
        bad_seed = ~np.isfinite(seed) & (usable0 >= 1)
        if np.any(bad_seed):
            seed[bad_seed] = (np.sum(d_e[:,bad_seed], axis=0) / usable0[bad_seed] / g_row[bad_seed])

        # ------------------------------------------------------------
        # 2) Jump detection (no-pedestal covariance, as mask_jumps requires)
        # ------------------------------------------------------------
        # Needs >= 3 usable differences: with 2 the detector cannot tell
        # which one holds the jump and may reject both.
        m_row2 = m_row.copy()
        idx = usable0 >= 3
        if np.any(idx):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    m2_sub, _ = fitramp.mask_jumps(
                        d_e[:, idx], C_no, sig_e[idx],
                        threshold_oneomit=JUMP_THRESH_ONEOMIT,
                        threshold_twoomit=JUMP_THRESH_TWOOMIT,
                        diffs2use=m_row[:, idx].copy())
                m_row2[:, idx] = m2_sub.astype(bool) & m_row[:, idx]
                jump_assessed[i, idx] = usable0[idx]
            except Exception:
                n_exc['jump'] += 1
                jump_failed[i, idx] = True
                m_row2[:, idx] = False
        m_row2 &= m_row
        jump_emptied[i] = (m_row2.sum(axis=0) == 0) & (usable0 > 0) & ~jump_failed[i]
        jump_count[i] = (m_row & ~m_row2).sum(axis=0)
        jump_count[i, jump_failed[i]] = 0
        usable_final = m_row2.sum(axis=0)
        n_final_pairs[i] = usable_final
        dof_map[i] = np.maximum(usable_final - 1, 0)
        # Safe seed for all jump-affected pixels, including one remaining pair.
        affected = (jump_count[i] > 0) & (usable_final > 0)
        seed[affected] = (np.sum(np.where(m_row2[:,affected], d_e[:,affected], 0), axis=0)
                          / usable_final[affected] / g_row[affected])

        # Re-seed pixels with flagged jumps from the remaining differences,
        # so the jump does not inflate the count rate that sets the photon
        # noise in the final fit's covariance.
        idx = (jump_count[i] > 0) & (usable_final >= 2)
        if np.any(idx):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    res = fitramp.fit_ramps(d_e[:, idx], C_no, sig_e[idx],
                                            diffs2use=m_row2[:, idx],
                                            countrateguess=None, rescale=True)
                reseed = res.countrate / g_row[idx]
                ok = np.isfinite(reseed)
                seed[np.flatnonzero(idx)[ok]] = reseed[ok]
            except Exception:
                n_exc['seed'] += 1

        # ------------------------------------------------------------
        # 3) Final fitramp fit with pedestal: N rows, first = read0 / t0
        # ------------------------------------------------------------
        first_ok = valid_row[0] & np.isfinite(reads_row[0])
        idx = ((usable_final >= 1)
               & (np.isfinite(resetsig) | (usable_final >= 2))
               & first_ok)
        if np.any(idx):
            try:
                ge = g_row[idx]
                n_sub = int(idx.sum())
                d_ped = np.empty((N, n_sub), dtype=float)
                d_ped[0] = reads_row[0, idx] * ge / t0
                d_ped[1:] = np.where(m_row2[:, idx], d_e[:, idx], 0.0)
                m_ped = np.vstack([np.ones((1, n_sub), dtype=bool), m_row2[:, idx]])
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    res = fitramp.fit_ramps(
                        d_ped, C_ped, sig_e[idx], diffs2use=m_ped,
                        countrateguess=np.clip(seed[idx] * ge, 0.0, None),
                        resetval=resetval[idx] * ge,
                        resetsig=resetsig[idx] * ge,
                        rescale=True,
                        return_weights=return_covariance_info)
                row_slope[idx] = res.countrate / ge
                row_ped[idx] = res.pedestal / ge
                row_uncert[idx] = res.uncert / ge
                row_chisq[idx] = res.chisq
                if return_covariance_info:
                    if res.weights is None:
                        raise RuntimeError(
                            "fitramp did not return slope weights.")
                    if res.reset_weight is None:
                        raise RuntimeError(
                            "fitramp did not return reset weights.")
                    w = np.asarray(
                        res.weights,
                        dtype=np.float64)
                    reset_w = np.asarray(
                        res.reset_weight,
                        dtype=np.float64)

                    if w.shape != (N, n_sub):
                        raise ValueError(
                            f"Unexpected weight shape: {w.shape}; "
                            f"expected {(N, n_sub)}")
                    w_read = np.zeros_like(w)

                    # First normalized read.
                    w_read[0] = w[0] / t0

                    # Consecutive read differences.
                    w_read[:-1] -= w[1:] / dtk
                    w_read[1:] += w[1:] / dtk

                    # Reset prior derived from read0.
                    w_read[0] += reset_w

                    # Store weights using explicit row indexing.
                    read_weights[:, i, :][:, idx] = w_read

                    covariance_seed[i, idx] = np.maximum(
                        seed[idx],0.0)

            except Exception:
                n_exc['final'] += 1
                if return_covariance_info:
                    import traceback
                    print(
                        f"Final fit or covariance diagnostic "
                        f"failed at row {i}: {e}",
                        flush=True)
                    traceback.print_exc()
                    raise

        # ------------------------------------------------------------
        # 4) OLS fallback where the final fit is missing or non-finite.
        #    Only reads before the first jump-flagged difference are
        #    used, so detected jumps are not carried into the slope.
        #    Its chi-square includes read noise only.
        # ------------------------------------------------------------
        need = (~np.isfinite(row_slope) | ~np.isfinite(row_uncert)
                | (row_uncert <= 0)) & (usable_final >= 1)
        if np.any(need):
            # Select first contiguous accepted segment, never cross a rejected pair.
            cols = np.flatnonzero(need)
            accepted = m_row2[:, cols]
            start = np.argmax(accepted, axis=0)
            k = np.arange(N-1)[:,None]
            stop = np.min(np.where((k >= start) & ~accepted, k, N-1), axis=0)
            r = np.arange(N)[:,None]
            ols_valid = (r >= start) & (r <= stop) & valid_row[:,cols]
            y = reads_row[:,cols]
            ols_row, ols_unc = _ols_row_and_uncert(
                y, ols_valid, t, sig_row[cols],
                gain=None if gain is None else g_row[cols])
            ols_chi = _ols_chisq_row(y, ols_valid, t, ols_row, sig_row[cols])
            ok = np.isfinite(ols_row) & np.isfinite(ols_unc) & (ols_unc > 0)
            c = cols[ok]
            row_slope[c] = ols_row[ok]
            row_uncert[c] = ols_unc[ok]
            row_ped[c] = (np.sum(np.where(ols_valid, y - t[:,None]*ols_row, 0), axis=0)
                          / ols_valid.sum(axis=0))[ok]
            row_chisq[c] = ols_chi[ok]
            ols_mask[i,c] = True
            dof_map[i,c] = ols_valid.sum(axis=0)[ok] - 2

            if return_covariance_info:
                # Effective weights for the unweighted OLS slope.
                n_ols_reads = ols_valid.sum(axis=0)
                t_mean = (np.sum(np.where(ols_valid,t[:, None],0.0),axis=0) / n_ols_reads)
                t_centered = np.where(ols_valid,t[:, None] - t_mean[None, :],0.0)
                denominator = np.sum(
                    t_centered**2,axis=0)
                with np.errstate(
                    divide="ignore",
                    invalid="ignore"):
                    w_ols = (
                        t_centered/ denominator[None, :])
                #read_weights[:, i, c] = w_ols[:, ok]
                read_weights[:, i, :][:, c] = w_ols[:, ok]
                covariance_seed[i, c] = np.maximum(ols_row[ok],0.0)

        failed = (~np.isfinite(row_slope) | ~np.isfinite(row_uncert)
                  | (row_uncert <= 0) | (usable_final < 1))
        failed_mask[i] = failed
        row_slope[failed] = 0.0
        row_ped[failed] = 0.0
        row_uncert[failed] = 1e30
        row_chisq[failed | ~np.isfinite(row_chisq) | (row_chisq < 0)] = -1.0
        dof_map[i,failed] = 0
        if return_covariance_info:
            read_weights[:, i, failed] = np.nan
            covariance_seed[i, failed] = np.nan
        # ------------------------------------------------------------
        # Save row
        # ------------------------------------------------------------

        slope[i, :] = (
            row_slope
        )

        ped[i, :] = (
            row_ped
        )

        uncert[i, :] = (
            row_uncert
        )

        chisq[i, :] = (
            row_chisq
        )

    # ================================================================
    # Finished
    # ================================================================

    t2 = time.time()

    n_ols = int(ols_mask.sum())
    RAMP_FIT_LAST_INFO.clear()
    RAMP_FIT_LAST_INFO.update(
        ols_mask=ols_mask,              # pixels that fell back to OLS
        ols_frac=n_ols / ols_mask.size,
        jump_count=jump_count,          # jump-flagged differences per pixel
        jump_reverted=jump_reverted,    # legacy key; always False
        n_exceptions=dict(n_exc),       # rows whose fitramp call raised, per step
        gain_median=gain_median,
        dof=dof_map,                    # chi-square degrees of freedom per pixel
        n_reads=int(N),
        n_satmask_ignored=0,
        failed_mask=failed_mask, n_failed=int(failed_mask.sum()),
        failed_frac=float(failed_mask.mean()), gls_mask=~(failed_mask | ols_mask),
        n_good_reads=n_good_reads, n_valid_pairs=n_valid_pairs,
        n_final_pairs=n_final_pairs, no_valid_pairs=no_valid_pairs,
        n_no_valid_pairs=int(no_valid_pairs.sum()),
        jump_emptied=jump_emptied, jump_failed=jump_failed,
        jump_assessed=jump_assessed, invalid_gain_mask=invalid_gain,
        invalid_noise_mask=invalid_noise,
        chi_valid=~(failed_mask | ols_mask) & (dof_map > 0) & (chisq >= 0))
    
    if return_covariance_info:
        RAMP_FIT_LAST_INFO.update(
            read_weights=read_weights,
            covariance_seed=covariance_seed,
            read_times=t.copy(),
            covariance_info_available=True)
    if any(n_exc.values()):
        warnings.warn(f"ramp_fit: fitramp exceptions by stage: {n_exc}", RuntimeWarning)

    print(
        f"Ramp fitting completed in "
        f"{t2 - t1:.3f} seconds. OLS fallback: {n_ols:,} pixels "
        f"({100 * n_ols / ols_mask.size:.3f}%). "
        f"Failed: {failed_mask.sum():,} pixels."
    )

    if return_pedestal:

        return (
            slope,
            ped,
            uncert,
            chisq
        )

    return (
        slope,
        uncert,
        chisq
    )

##################################################################################

import time
import warnings
import numpy as np

FIT_DQ = {
    'NO_USABLE_PAIR': np.uint16(1 << 0),
    'OLS_USED': np.uint16(1 << 1),
    'FIT_FAILED': np.uint16(1 << 2),
    'INVALID_NOISE': np.uint16(1 << 3),
    'JUMP_REJECTION': np.uint16(1 << 4),
    'PLACEHOLDER': np.uint16(1 << 5),
    'JUMP_CHECK_FAILED': np.uint16(1 << 6),
}
# Pixels with these bits must be excluded from science extraction.
FIT_REJECT_BITS = int(FIT_DQ['NO_USABLE_PAIR'] | FIT_DQ['FIT_FAILED']
                      | FIT_DQ['INVALID_NOISE'] | FIT_DQ['PLACEHOLDER'])


def _ols_row_and_uncert(reads, valid, t, sig, gain=None):
    """OLS on accepted reads; uncertainty from read noise plus photon noise.

    Read noise: independent per read with 1-sigma `sig` (DN), giving
        Var_read = sig^2 / leverage.
    Photon noise: cumulative reads are a Poisson process, so
        Cov(y_i, y_j) = (rate / gain) * min(t_i, t_j)   [DN^2]
    and with OLS weights w_i = (t_i - tmean) / leverage (0 for masked reads)
        Var_phot = (rate / gain) * sum_k (t_k - t_{k-1}) * (sum_{i>=k} w_i)^2.
    For two reads this reduces to rate / (gain * dt). The fitted slope
    (clipped at 0) is used as the rate. Pass gain=None to omit photon noise.

    Units: reads and sig in DN, t in s, gain in e-/DN; slope and
    uncertainty are returned in DN/s.

    Returns NaN internally where fewer than two reads/time leverage remain.
    The public fitter converts those failures to flagged finite placeholders.
    """
    mask = np.asarray(valid, bool) & np.isfinite(reads)
    count = mask.sum(axis=0)
    safe_y = np.where(mask, reads, 0.)
    den = np.maximum(count, 1)
    tmean = np.sum(np.where(mask, t[:, None], 0.), axis=0) / den
    ymean = safe_y.sum(axis=0) / den
    tc = t[:, None] - tmean
    yc = np.where(mask, reads - ymean, 0.)
    leverage = np.sum(np.where(mask, tc * tc, 0.), axis=0)
    good = (count >= 2) & (leverage > 0) & np.isfinite(sig) & (sig > 0)
    slope = np.full(reads.shape[1], np.nan)
    uncertainty = slope.copy()
    slope[good] = np.sum(np.where(mask, tc * yc, 0.), axis=0)[good] / leverage[good]
    var = np.full(reads.shape[1], np.nan)
    var[good] = sig[good]**2 / leverage[good]

    if gain is not None:
        # scalar or per-pixel (W,) gain; pixels with a bad gain get no photon term
        g = np.broadcast_to(np.asarray(gain, dtype=float), slope.shape)
        okg = np.isfinite(g) & (g > 0)
    if gain is not None and okg.any() and len(t) > 1:
        w = np.zeros(reads.shape, dtype=float)
        w[:, good] = np.where(mask[:, good], tc[:, good], 0.) / leverage[good]
        # S_k = sum_{i>=k} w_i for k = 1..N-1 (S_0 = sum w = 0 drops out)
        tail = np.cumsum(w[::-1], axis=0)[::-1][1:]
        dt_k = np.diff(np.asarray(t, dtype=float))[:, None]
        phot_coeff = np.sum(dt_k * tail**2, axis=0)
        rate = np.clip(slope, 0., None)
        gp = good & okg
        var[gp] += rate[gp] / g[gp] * phot_coeff[gp]

    uncertainty[good] = np.sqrt(var[good])
    return slope, uncertainty

######################################################################################
GAIN_MODE_TAG = {'5.0 MHz': 'fast1', '9.0 MHz': 'fast0p6', '20.0 MHz': 'slow'}


def resolve_gain(instrument_config, calib_path, camera, mclock, scalar_gain, logger=None):
    """
    Detector gain (e-/DN) for ramp fitting: the scalar from the config by
    default, or a per-pixel map when the config names one.

    The optional map key is gain_map_{ifs|img}_{fast1|fast0p6|slow}, e.g.
    gain_map_ifs_fast0p6 = 'ifs_fast0.6_gain_cd5.fits' (a file in calib_path,
    primary HDU (2048, 2048) in e-/DN). Missing, None or '' means use the
    scalar. Non-finite or non-positive map pixels are replaced by the map
    median. Returns (gain, description) with gain a float or a 2-D array.
    """
    cam = 'ifs' if str(camera).strip() == 'IFS' else 'img'
    tag = GAIN_MODE_TAG.get(str(mclock).strip(), 'fast0p6')
    key = f'gain_map_{cam}_{tag}'
    fname = getattr(instrument_config, key, None) if instrument_config is not None else None
    if fname:
        path = os.path.join(str(calib_path), str(fname))
        gmap = np.asarray(fits.getdata(path), dtype=float)
        ok = np.isfinite(gmap) & (gmap > 0)
        if not ok.any():
            raise ValueError(f"gain map {path} has no positive finite pixels")
        gmap[~ok] = np.median(gmap[ok])
        desc = f"gain map {os.path.basename(path)} (median {np.median(gmap):.3f} e-/DN)"
        if logger is not None:
            logger.info(f"Ramp fitting with {desc}")
        return gmap, desc
    g = float(scalar_gain)
    desc = f"scalar gain {g:g} e-/DN"
    if logger is not None:
        logger.info(f"Ramp fitting with {desc}")
    return g, desc


def estimate_uncert_single_read(
    image_dn,
    readnoise_map_dn,
    gain=3.0,
):
    """
    Estimate uncertainty for a single-read image when image and read-noise map
    are both in DN.

    sigma_DN = sqrt(RN_DN^2 + signal_DN / gain)
    """

    image_dn = np.asarray(image_dn, dtype=float)
    readnoise_map_dn = np.asarray(readnoise_map_dn, dtype=float)

    if image_dn.shape != readnoise_map_dn.shape:
        raise ValueError(
            f"image shape {image_dn.shape} does not match "
            f"readnoise map shape {readnoise_map_dn.shape}"
        )

    shot_var_dn2 = np.maximum(image_dn, 0.0) / gain
    read_var_dn2 = readnoise_map_dn**2

    uncert_dn = np.sqrt(read_var_dn2 + shot_var_dn2)

    return uncert_dn.astype(np.float32)

##########################################################################################

def normalize_detector_flat(
    flat,                     # (H,W) master flat (same units as science)
    flat_sigma,               # (H,W) 1σ uncertainty of master flat (same units)
    mask=None,                # (H,W) bool, True = invalid pixel
    method='median',          # 'median' or 'mean' for normalization constant
    clip_sigma=7.0,
    iterations=3,
    eps=1e-12,
    return_norm_stats=False):
    """
    Normalize a master flat and propagate uncertainty.

    For each pixel i:
        f_i_norm = F_i / c
        σ_i_norm^2 ≈ (σ_Fi^2 / c^2) + (F_i^2 * σ_c^2 / c^4)

    where c is the robust central value (median or mean) of the valid pixels,
    estimated after sigma-clipping; σ_c is the standard error of c.

    Notes
    -----
    * Correlation between F_i and c is ignored (good approximation for large N).
    * For 'median':   σ_c ≈ 1.253 * σ_sample / sqrt(N_eff)
    For 'mean'  :   σ_c =      σ_sample / sqrt(N_eff)
    σ_sample is estimated robustly via MAD; falls back to std if needed.
    * Invalid pixels (mask | non-finite | <=0) return NaN in both outputs.
    """
    flat      = np.asarray(flat, dtype=np.float64)
    flat_sigma= np.asarray(flat_sigma, dtype=np.float64)
    if flat.shape != flat_sigma.shape:
        raise ValueError("flat and flat_sigma must have identical shapes")

    invalid = ~np.isfinite(flat) | ~np.isfinite(flat_sigma) | (flat <= 0)
    if mask is not None:
        invalid |= np.asarray(mask, dtype=bool)

    valid = ~invalid
    valid_data = flat[valid]
    if valid_data.size == 0:
        raise ValueError("No valid pixels found in flat for normalization.")

    # --- sigma clip the valid sample to define the normalization pool ---
    clipped = valid_data.copy()
    for _ in range(iterations):
        med = np.median(clipped)
        # robust scatter via MAD; fallback to std if MAD==0
        mad = np.median(np.abs(clipped - med))
        robust_sigma = mad / 0.67448975 if mad > 0 else np.std(clipped)
        if robust_sigma == 0 or not np.isfinite(robust_sigma):
            break
        low, high = med - clip_sigma * robust_sigma, med + clip_sigma * robust_sigma
        keep = (clipped > low) & (clipped < high)
        if np.all(keep):
            break
        clipped = clipped[keep]

    if clipped.size == 0:
        raise ValueError("All flat pixels rejected during clipping; cannot normalize.")

    # normalization constant (c) and its standard error (σ_c)
    if method.lower() == 'median':
        c = np.median(clipped)
        # recompute robust sigma on the final clipped set
        mad = np.median(np.abs(clipped - c))
        sig_sample = mad / 0.67448975 if mad > 0 else np.std(clipped)
        sigma_c = 1.2533141373155001 * sig_sample / np.sqrt(clipped.size)  # ≈ sqrt(pi/2)
    elif method.lower() == 'mean':
        c = np.mean(clipped)
        sig_sample = np.std(clipped, ddof=1) if clipped.size > 1 else 0.0
        sigma_c = sig_sample / np.sqrt(clipped.size) if clipped.size > 0 else np.inf
    else:
        raise ValueError("method must be 'median' or 'mean'")
    if not np.isfinite(c) or c <= 0:
        raise ValueError(f"Invalid normalization constant: {c}")

    # --- propagate uncertainties per pixel ---
    c_safe = float(c)
    c2 = c_safe**2
    c4 = c_safe**4
    # main formulas
    flat_norm = np.full_like(flat, np.nan, dtype=np.float64)
    sigma_norm= np.full_like(flat, np.nan, dtype=np.float64)

    # avoid division by zero / nan propagation; invalid already handled
    denom = np.where(valid, c_safe, np.nan)

    flat_norm[valid]  = flat[valid] / denom[valid]
    # Var(f/c) = Var(f)/c^2 + f^2 * Var(c)/c^4
    sigma_norm[valid] = np.sqrt( (flat_sigma[valid]**2) / c2 + (flat[valid]**2) * (sigma_c**2) / c4 )

    # cast to float32 for storage if desired
    flat_norm  = flat_norm.astype(np.float32)
    sigma_norm = sigma_norm.astype(np.float32)

    if return_norm_stats:
        return flat_norm, sigma_norm, (float(c), float(sigma_c), int(clipped.size))
    return flat_norm, sigma_norm

####################### calib correction #############################
def apply_calibration(
    data,                # (H,W) science data
    sigma_data,          # (H,W) 1σ of science data
    calib,               # (H,W) calibration frame: bias/dark/flat
    sigma_calib,         # (H,W) 1σ of calibration frame
    imtype,              # str from header, e.g. 'BIAS','DARK','FLAT'
    *,
    scale: float = 1.0,  # optional scale for bias/dark (e.g. exposure ratio)
    eps: float = 1e-10,  # avoid divide-by-zero for flats
    clip_nan: bool = True):
    """
    Return (corrected_data, corrected_sigma) with error propagation.

    If IMTYPE is 'BIAS' or 'DARK' (case-insensitive):
        out = data - scale * calib
        σ_out = sqrt( σ_data^2 + (scale^2) * σ_calib^2 )

    If IMTYPE is 'FLAT' (normalized flat):
        out = data / calib
        σ_out = sqrt( σ_data^2 / calib^2 + data^2 * σ_calib^2 / calib^4 )

    Notes:
    - All arrays must be same shape and numeric.
    - For subtraction, units of data & calib (and their σ) must match.
    - For flat-fielding, calib should be normalized (unitless, ~1.0 mean).
    - `scale` is applied only for BIAS/DARK (ignored for FLAT).
    """
    data        = np.asarray(data, dtype=float)
    sigma_data  = np.asarray(sigma_data, dtype=float)
    calib       = np.asarray(calib, dtype=float)
    sigma_calib = np.asarray(sigma_calib, dtype=float)

    kind = (imtype or "").strip().upper()

    if kind in ("BIAS", "DARK"):
        out = data - scale * calib
        sig = np.sqrt(sigma_data**2 + (scale**2) * sigma_calib**2)

    elif kind in ("FLATLAMP"):
        denom = np.where(np.isfinite(calib) & (np.abs(calib) > eps), calib, np.nan)
        out = data / denom
        sig = np.sqrt( (sigma_data**2) / (denom**2) + (data**2) * (sigma_calib**2) / (denom**4) )

    else:
        raise ValueError(f"Unrecognized IMTYPE='{imtype}'. Expected 'BIAS', 'DARK', or 'FLAT'.")

    if clip_nan:
        good = np.isfinite(out) & np.isfinite(sig)
        out = np.where(good, out, np.nan)
        sig = np.where(good, sig, np.nan)
    return out.astype(np.float32), sig.astype(np.float32)

############### load master files ##########################################

def load_single_master_file(expected_keywords, master_type):
    """
    Load one matching master calibration file from ./redux or calib/.

    Matching rules:
    - IMTYPE is determined from master_type.
    - CAMERA and MCLOCK must match for all master files.
    - EXPTIME must match only for DARK.
    - If no matching file is found, return (None, None).
    """

    master_type = master_type.upper()

    tail_map = {
        "DARK": "_mdark.fits",
        "BIAS": "_mbias.fits",
        "FLATLAMP": "_mflatlamp.fits",
    }

    tail = tail_map.get(master_type)
    if tail is None:
        return (None, None)

    # Search redux first, then package calib/
    search_dirs = [os.path.join(os.getcwd(), "redux")]
    package = __name__.split(".")[0]
    filepath = "calib/"
    calib_path = str(get_resource_path(package, filepath))
    search_dirs.append(calib_path)
    for base in search_dirs:
        if not os.path.isdir(base):
            continue

        candidates = [
            os.path.join(base, fname)
            for fname in os.listdir(base)
            if fname.lower().endswith(".fits") and fname.endswith(tail)
        ]

        for path in candidates:
            try:
                with fits.open(path) as hdul:
                    hdr = hdul[0].header
                    data = hdul[0].data
                    uncert = hdul["UNCERT"].data if "UNCERT" in hdul else None
            except Exception:
                continue

        # --------------------------------------------------
        # IMTYPE check comes from requested master_type
        # --------------------------------------------------
            file_imtype = (hdr.get("IMTYPE") or "").upper()

            expected_imtype = master_type

            if file_imtype != expected_imtype:
                continue

            mismatch = False

            for key, expected_value in expected_keywords.items():
                if expected_value is None:
                    continue

            # EXPTIME only matters for DARK
                if key == "EXPTIME" and master_type != "DARK":
                    continue

                actual_value = hdr.get(key)

                if key == "EXPTIME":
                    try:
                        if not np.isclose(
                            float(actual_value),
                            float(expected_value),
                            rtol=0,
                            atol=1e-6,
                        ):
                            mismatch = True
                            break
                    except Exception:
                        mismatch = True
                        break
                else:
                    if actual_value != expected_value:
                        mismatch = True
                        break

            if mismatch:
                continue

            return (data, uncert)
    return (None, None)
#################################################################################

def select_ifsmode(modslnam, dsprsnam, filtername=None):
    """
    Determine SCALES IFSMODE from MODSLNAM and DSPRSNAM.
    FILTER is used only for pol-prism configurations.

    Returns
    -------
    str or None
        IFS mode, or None for unknown/unsupported configurations.
    """

    ifsmode_map = {
        # Medium-resolution modes
        ("MedRes", "K-Grating"): "MedRes-K",
        ("MedRes", "L-Grating"): "MedRes-L",
        ("MedRes", "M-Grating"): "MedRes-M",

        # Low-resolution modes
        ("LowRes", "K-Prism"):   "LowRes-K",
        ("LowRes", "KL-Prism"):  "LowRes-KL",
        ("LowRes", "KLM-Prism"): "LowRes-KLM",
        ("LowRes", "Ls-Prism"):  "LowRes-Ls",
        ("LowRes", "L-Prism"):   "LowRes-L",
        ("LowRes", "M-Prism"):   "LowRes-M",
    }

    # Header values are matched case-insensitively (e.g. 'L-grating' and
    # 'L-Grating' are the same element).
    modslnam = str(modslnam).strip().upper()
    dsprsnam = str(dsprsnam).strip().upper()

    # Check only MODSLNAM and DSPRSNAM
    if modslnam == "UNKNOWN" or dsprsnam == "UNKNOWN":
        return None

    # FILTER is relevant only for polarimetric mode
    if dsprsnam == "POL-PRISM":
        if modslnam != "LOWRES":
            return None

        filtername = str(filtername).strip().upper()

        if filtername == "KL":
            return "LowRes-KL"
        elif filtername == "M":
            return "LowRes-M"

        return None

    # All other modes ignore FILTER
    ifsmode_map = {(m.upper(), d.upper()): mode
                   for (m, d), mode in ifsmode_map.items()}
    return ifsmode_map.get((modslnam, dsprsnam), None)


KNOWN_IFSMODES = ("LowRes-K", "LowRes-KL", "LowRes-KLM", "LowRes-Ls",
                  "LowRes-L", "LowRes-M", "MedRes-K", "MedRes-L", "MedRes-M")


def ifsmode_from_header(hdr, logger=None, name=""):
    """
    IFS mode of a header (or dataframe row): the IFSMODE keyword when it is a
    known mode, else derived from MODSLNAM / DSPRSNAM / FILTER with
    select_ifsmode. Warns when both are available and disagree.
    """
    raw = hdr.get("IFSMODE")
    raw = None if raw is None else str(raw).strip()
    from_kw = None
    if raw and raw.lower() not in ("nan", "none", "unknown"):
        from_kw = {m.upper(): m for m in KNOWN_IFSMODES}.get(
            raw.upper().replace("_", "-"))
        if from_kw is None and logger is not None:
            logger.warning(f"{name}: IFSMODE = {raw!r} is not a known mode; "
                           "using MODSLNAM/DSPRSNAM instead.")
    derived = select_ifsmode(
        hdr.get("MODSLNAM"), hdr.get("DSPRSNAM"), hdr.get("FILTER"))
    if from_kw is not None:
        if derived is not None and derived != from_kw and logger is not None:
            logger.warning(
                f"{name}: IFSMODE = {from_kw} but MODSLNAM/DSPRSNAM give "
                f"{derived}; using IFSMODE.")
        return from_kw
    return derived

############## lenslet flats ##################################################
def normalize_flat_slices(flat, uflat=None, *, clip_sigma=7.0, iterations=3,
                          method='median'):
    """
    Divide each (ny, nx) slice of a (nlam, ny, nx) lenslet flat by its sigma-clipped
    median (or mean) over the positive finite lenslets; non-positive / non-finite
    lenslets become NaN. uflat (same shape or None) is propagated, including the
    error of the normalization. Returns (flat_norm, flat_norm_uncert or None).
    """
    flat = np.asarray(flat, dtype=np.float64)
    uflat = None if uflat is None else np.asarray(uflat, dtype=np.float64)

    N, Y, X = flat.shape
    flat_norm = np.full_like(flat, np.nan, dtype=np.float64)
    flat_norm_uncert = None if uflat is None else np.full_like(uflat, np.nan, dtype=np.float64)

    for k in range(N):
        f = flat[k]
        invalid = ~np.isfinite(f) | (f <= 0)
        vals = f[~invalid]
        if vals.size == 0:
            continue

        # iterative sigma clip
        clipped = vals.copy()
        for _ in range(iterations):
            med = np.median(clipped); std = np.std(clipped)
            if not np.isfinite(med) or not np.isfinite(std) or std == 0:
                break
            keep = (clipped > med - clip_sigma*std) & (clipped < med + clip_sigma*std)
            if np.all(keep):
                break
            clipped = clipped[keep]
            if clipped.size == 0:
                break
        if clipped.size == 0:
            continue

        a = np.median(clipped) if method.lower() == 'median' else np.mean(clipped)
        if not np.isfinite(a) or a <= 0:
            continue

        # estimate σ_a from clipped scatter
        s = np.std(clipped); N_eff = max(1, clipped.size)
        sa = s / np.sqrt(N_eff)

        # normalize slice
        flat_norm[k] = f / a
        flat_norm[k, invalid] = np.nan

        # uncertainty propagation if available
        if uflat is not None:
            uf = uflat[k]
            if uf is not None and uf.shape == f.shape:
                term1 = (uf / a)**2
                term2 = ((f * sa) / (a**2))**2
                flat_norm_uncert[k] = np.sqrt(term1 + term2)
                flat_norm_uncert[k, invalid] = np.nan

    return flat_norm, flat_norm_uncert


############## per-rectmat lenslet flats and LSFs ##############################
# scales_calib_sa writes, next to each rectmat {stem}_rectmat{sfx}.npz, a lenslet
# flat {stem}_lflat{sfx}.fits (primary (ny,nx); 'CUBE' (nlam,ny,nx); 'LAMS') and,
# for the optimal-extraction rectmats, an LSF {stem}_lsf{sfx}.fits (primary
# (nlam,nlam,ny,nx); 'LAMS'). Shifted rectmats (RmatShift / rectmat_xshift:
# ..._dx2.00_dy4.00, ..._affine_dx.._dy.., ..._dx..-affine) have none of their own
# and use the unshifted rectmat's files.
_RMAT_SHIFT_TAG = re.compile(r'_(?:affine_)?dx[-+]?[\d.]+_dy[-+]?[\d.]+(?:-affine)?')


def _norm_ifsmode(s):
    return (s or "").strip().upper().replace("_", "-")


def rectmat_calib_names(rmat_name, kind):
    """
    Candidate file names of the `kind` ('lflat' or 'lsf') product for a rectmat,
    in the order to try: the rectmat's own, then (for a shifted rectmat) the
    unshifted one's. [] if the name has no '_rectmat'.
    """
    base = os.path.basename(str(rmat_name))
    if base.endswith('.npz'):
        base = base[:-4]
    if '_rectmat' not in base:
        return []
    names = [base.replace('_rectmat', f'_{kind}', 1) + '.fits']
    unshifted = _RMAT_SHIFT_TAG.sub('', base)
    if unshifted != base:
        names.append(unshifted.replace('_rectmat', f'_{kind}', 1) + '.fits')
    return names


def find_rectmat_calib(rmat_name, kind, ifsmode, search_dirs, nlam=None, logger=None):
    """
    Find the `kind` ('lflat' or 'lsf') file for rectmat `rmat_name`: each name from
    rectmat_calib_names, in each of search_dirs in turn. A file is used only if its
    IFSMODE matches and (when nlam is given) it has nlam channels.
    Returns (path, used_unshifted) or (None, False).
    """
    logger = logger or logging.getLogger(__name__)
    names = rectmat_calib_names(rmat_name, kind)
    want = _norm_ifsmode(ifsmode)
    for i, name in enumerate(names):
        for d in search_dirs:
            if not d:
                continue
            path = os.path.join(d, name)
            if not os.path.isfile(path):
                continue
            try:
                with fits.open(path, memmap=True) as hdul:
                    file_ifs = _norm_ifsmode(hdul[0].header.get("IFSMODE"))
                    if file_ifs and want and file_ifs != want:
                        logger.warning(f"Skipping {path}: IFSMODE {file_ifs} != {want}.")
                        continue
                    if nlam is not None:
                        if "LAMS" in hdul:
                            n = hdul["LAMS"].data.size
                        elif "CUBE" in hdul:
                            n = hdul["CUBE"].shape[0]
                        else:
                            n = hdul[0].shape[0] if hdul[0].header.get("NAXIS", 0) >= 3 else None
                        if n is not None and n != nlam:
                            logger.warning(f"Skipping {path}: {n} channels, rectmat has {nlam}.")
                            continue
            except Exception as e:
                logger.warning(f"Skipping {path}: could not read it ({e}).")
                continue
            return path, i > 0
    logger.info(f"No {kind} found for {os.path.basename(str(rmat_name))} "
                f"(tried {names} in {[d for d in search_dirs if d]}).")
    return None, False


def load_lenslet_flat_for_rectmat(rmat_name, ifsmode, cube_shape, search_dirs,
                                  *, clip_sigma=7.0, iterations=3, method='median',
                                  per_channel=False, logger=None):
    """
    Normalized lenslet flat for the cube extracted with rectmat `rmat_name`
    (cube_shape = (nlam, ny, nx)). Uses that rectmat's *_lflat file (or the
    unshifted rectmat's). By default its 2D primary (median over wavelength) is
    applied to every channel; with per_channel=True its 'CUBE' extension (one flat
    per channel) is used instead, or the 2D primary if there is no CUBE of the
    right shape.
    Returns (flat_norm (nlam,ny,nx), flat_norm_uncert or None, path) or (None, None, None).
    """
    logger = logger or logging.getLogger(__name__)
    nlam, ny, nx = (int(v) for v in cube_shape)
    path, unshifted = find_rectmat_calib(rmat_name, 'lflat', ifsmode, search_dirs,
                                         nlam=nlam, logger=logger)
    flat = None
    if path is not None:
        with fits.open(path) as hdul:
            have_cube = ("CUBE" in hdul and hdul["CUBE"].data is not None
                         and hdul["CUBE"].data.shape == (nlam, ny, nx))
            have_2d = hdul[0].data is not None and hdul[0].data.shape == (ny, nx)
            if per_channel and have_cube:
                flat = np.array(hdul["CUBE"].data, dtype=np.float64)
                kind = "per-channel CUBE"
            elif have_2d:
                flat = np.broadcast_to(np.asarray(hdul[0].data, dtype=np.float64),
                                       (nlam, ny, nx)).copy()
                kind = "2D median over wavelength"
                if per_channel:
                    logger.warning(f"{os.path.basename(path)} has no {(nlam, ny, nx)} CUBE; "
                                   "using its 2D flat for every channel.")
            else:
                logger.warning(f"{os.path.basename(path)} does not match the cube shape "
                               f"{(nlam, ny, nx)}; not using it.")
        if flat is not None:
            logger.info(f"Lenslet flat for {os.path.basename(str(rmat_name))}: {path} ({kind})"
                        + (" (unshifted rectmat's flat)" if unshifted else ""))
            fn, fu = normalize_flat_slices(flat, None, clip_sigma=clip_sigma,
                                           iterations=iterations, method=method)
            return fn, fu, path

    logger.warning(f"No usable lenslet flat for {os.path.basename(str(rmat_name))}; "
                   "skipping the lenslet-flat correction.")
    return None, None, None


_LSF_SUMMARY_CACHE = {}


def lsf_fwhm(prof, lam):
    """
    FWHM (units of lam) of each column of prof (nc, n): half the column maximum,
    crossings found by linear interpolation between channels on either side of the
    peak. NaN where the profile doesn't drop below half on both sides (peak at or
    next to the band edge) or has no positive maximum. A line narrower than a
    channel comes out about one channel spacing wide (linear interpolation of a
    sampled profile cannot give less).
    """
    prof = np.nan_to_num(np.asarray(prof, dtype=np.float64), nan=0.0)
    nc, n = prof.shape
    cols = np.arange(n)
    pk = np.argmax(prof, axis=0)
    half = 0.5 * prof[pk, cols]
    j = np.arange(nc)[:, None]
    below = prof < half[None, :]
    # left: last channel below half before the peak; right: first one after it
    jl = np.where(below & (j < pk[None, :]), j, -1).max(axis=0)
    jr = np.where(below & (j > pk[None, :]), j, nc).min(axis=0)
    ok = (half > 0) & (jl >= 0) & (jr < nc)
    out = np.full(n, np.nan)
    if not ok.any():
        return out
    c, l, r = cols[ok], jl[ok], jr[ok]
    h = half[ok]
    def cross(i0, i1):          # lam where the profile passes h between i0 and i1
        y0, y1 = prof[i0, c], prof[i1, c]
        return lam[i0] + (h - y0) / (y1 - y0) * (lam[i1] - lam[i0])
    out[ok] = cross(r - 1, r) - cross(l, l + 1)
    return out


def lsf_summary(path):
    """
    Per-channel summary of an LSF file (primary (nlam, nlam, ny, nx), lsf[k] = cube
    extracted from a monochromatic image at LAMS[k]): for each k, the median over
    lenslets of the FWHM in wavelength (nm) of the extracted line (lsf_fwhm, on the
    channel wavelengths LAMS), and of the fraction of its (positive) signal in
    channel k. Cached per file and mtime.
    Returns dict(lams (um), fwhm_nm (nlam,), own (nlam,)).
    """
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key in _LSF_SUMMARY_CACHE:
        return _LSF_SUMMARY_CACHE[key]
    with fits.open(path, memmap=True) as hdul:
        L = hdul[0].data
        if "LAMS" not in hdul:
            raise ValueError(f"{os.path.basename(path)} has no LAMS extension")
        lams = np.array(hdul["LAMS"].data, dtype=np.float64).ravel()
        nk, nc = L.shape[:2]
        if lams.size != nc:
            raise ValueError(f"{os.path.basename(path)}: {lams.size} LAMS for {nc} channels")
        lam_nm = 1e3 * lams
        fwhm = np.full(nk, np.nan)
        own = np.full(nk, np.nan)
        with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for k in range(nk):
                lk = np.asarray(L[k], dtype=np.float64).reshape(nc, -1)
                p = np.clip(np.nan_to_num(lk, nan=0.0), 0.0, None)
                tot = p.sum(axis=0)
                ok = (tot > 0) & np.isfinite(lk[k])
                if not ok.any():
                    continue
                fwhm[k] = np.nanmedian(lsf_fwhm(lk[:, ok], lam_nm))
                own[k] = np.median(lk[k, ok] / tot[ok])
    out = dict(lams=lams, fwhm_nm=fwhm, own=own)
    _LSF_SUMMARY_CACHE.clear()          # keep only the latest (files are 40-200+ MB to read)
    _LSF_SUMMARY_CACHE[key] = out
    return out


def lsf_header_cards(rmat_name, ifsmode, nlam, search_dirs, logger=None):
    """
    Header cards recording the LSF of rectmat `rmat_name` (or of the unshifted
    rectmat): file name, whether it is the unshifted one, the median / min / max
    over channels of the LSF FWHM (nm), and the median fraction of signal in the
    channel itself. {} if there is no matching LSF.
    """
    logger = logger or logging.getLogger(__name__)
    path, unshifted = find_rectmat_calib(rmat_name, 'lsf', ifsmode, search_dirs,
                                         nlam=nlam, logger=logger)
    if path is None:
        logger.warning(f"No LSF for {os.path.basename(str(rmat_name))}; "
                       "not recording one in the L2 header.")
        return {}
    try:
        s = lsf_summary(path)
    except Exception as e:
        logger.warning(f"Could not read LSF {path}: {e}")
        return {}
    w, o = s['fwhm_nm'], s['own']
    logger.info(f"LSF for {os.path.basename(str(rmat_name))}: {path}"
                + (" (unshifted rectmat's LSF)" if unshifted else "")
                + f"; FWHM {np.nanmedian(w):.2f} nm (median)")
    def r(v):
        return float(np.round(v, 4)) if np.isfinite(v) else 'NaN'
    return {
        'LSFFILE': (os.path.basename(path), 'LSF of the extraction rectmat'),
        'LSFUNSH': (bool(unshifted), 'LSF is the unshifted rectmat\'s'),
        'LSFFWMED': (r(np.nanmedian(w)), '[nm] median LSF FWHM'),
        'LSFFWMIN': (r(np.nanmin(w)), '[nm] min over channels of LSF FWHM'),
        'LSFFWMAX': (r(np.nanmax(w)), '[nm] max over channels of LSF FWHM'),
        'LSFOWN': (r(np.nanmedian(o)), 'median fraction of LSF signal in own chan'),
    }

##################### flat correction to the cube ##############################
def apply_flatlens(
    data,                # (H,W) or (N,H,W) science
    sigma_data,          # same shape as data (1σ)
    calib,               # (H,W) or (N,H,W) lenslet flat (prefer normalized)
    sigma_calib,         # same shape as calib (1σ); can be None
    imtype,              # should be 'FLATLENS'
    *,
    eps: float = 1e-10,  # guard for near-zero flats
    clip_nan: bool = True):
    """
    Divide science by lenslet-flat (supports 2D or 3D cubes) with uncertainty propagation:
        out = data / F
        σ_out^2 = (σ_data / F)^2 + (data * σ_F / F^2)^2
    Shapes:
        - data, sigma_data: (H,W) or (N,H,W)
        - calib, sigma_calib: (H,W) or (N,H,W)
        (Broadcasting is supported for (H,W) calib across N if needed.)
    """
    kind = (imtype or "").strip().upper()
    if kind != "FLATLENS":
        raise ValueError(f"IMTYPE='{imtype}' not supported here; expected 'FLATLENS'.")
        return data.astype(np.float32), sigma_data.astype(np.float32)

    if calib is None or (isinstance(calib, np.ndarray) and calib.size == 0):
        print("No flatlens data provided; skipping flat correction.")
        return data.astype(np.float32), sigma_data.astype(np.float32)

    # Cast to float arrays; allow sigma_calib=None (treated as zeros)
    data        = np.asarray(data, dtype=float)
    sigma_data  = np.asarray(sigma_data, dtype=float)
    calib       = np.asarray(calib, dtype=float)
    sigma_calib = np.zeros_like(calib, dtype=float) if sigma_calib is None else np.asarray(sigma_calib, dtype=float)

    try:
        if data.shape != sigma_data.shape:
            raise ValueError(f"sigma_data shape {sigma_data.shape} must match data {data.shape}.")
        if calib.shape != data.shape:
            # Allow (H,W) flat to apply to (N,H,W) science
            if calib.ndim == 2 and data.ndim == 3 and calib.shape == data.shape[-2:]:
                calib = np.broadcast_to(calib, data.shape)
                sigma_calib = np.broadcast_to(sigma_calib, data.shape) if sigma_calib.ndim == 2 else sigma_calib
            else:
                raise ValueError(f"calib shape {calib.shape} not compatible with data {data.shape}.")
        if sigma_calib.shape != calib.shape:
            # Allow (H,W) σ_flat to broadcast to (N,H,W)
            if sigma_calib.ndim == 2 and calib.ndim == 3 and sigma_calib.shape == calib.shape[-2:]:
                sigma_calib = np.broadcast_to(sigma_calib, calib.shape)
            else:
                raise ValueError(f"sigma_calib shape {sigma_calib.shape} not compatible with calib {calib.shape}.")
    except Exception as e:
        print(f"[apply_flatlens] Shape mismatch — skipping flat correction: {e}")
        return data.astype(np.float32), sigma_data.astype(np.float32)

    # Guard against invalid flat values
    finite_flat = np.isfinite(calib)
    if not np.any(finite_flat):
        print("Flatlens data invalid or all NaN; skipping correction.")
        return data.astype(np.float32), sigma_data.astype(np.float32)

    safe_flat = np.where(finite_flat & (np.abs(calib) > eps), calib, np.nan)

    # Division
    out = data / safe_flat

    # Uncertainty propagation
    # σ_out^2 = (σ_data / F)^2 + (data * σ_F / F^2)^2
    term1 = (sigma_data / safe_flat) ** 2
    term2 = ((data * sigma_calib) / (safe_flat ** 2)) ** 2
    sig = np.sqrt(term1 + term2)

    if clip_nan:
        good = np.isfinite(out) & np.isfinite(sig)
        out = np.where(good, out, np.nan)
        sig = np.where(good, sig, np.nan)

    print("Successfully applied lenslet flat correction.")
    return out.astype(np.float32), sig.astype(np.float32)

############################# WCS ###########################################################
def _parse_sky_coord(coord_val: [str, float], is_ra: bool = False) -> float:
    """
    Helper function to robustly parse a sky coordinate value.
    It can handle:
        - Floats or integers (assumed to be in degrees).
        - Strings in various formats recognized by astropy.coordinates.Angle
            (e.g., '17:45:40.04', '-29d00m28.1s').
    Args:
        coord_val (str or float): The coordinate value from the FITS header.
        is_ra (bool): Flag to indicate if this is Right Ascension, to give
        priority to hour-angle parsing for ambiguous strings.
    Returns:
        float: The coordinate value in degrees.
    """
    if isinstance(coord_val, (int, float)):
        return float(coord_val)
    if not isinstance(coord_val, str):
        raise TypeError(f"Coordinate must be a string or number, but got {type(coord_val)}.")

    try:
        if is_ra and ('h' in coord_val.lower() or ':' in coord_val):
            return Angle(coord_val, unit=u.hourangle).degree
        else:
            return Angle(coord_val, unit=u.deg).degree
    except (u.UnitsError, ValueError) as e:
        raise ValueError(f"Could not parse coordinate string '{coord_val}'. Error: {e}")


# Wavelength range [um] of each IFS mode for the L2 WCS. Modes not listed fall back
# to the WAVSTART/WAVEND header keys (flagged by the cube QC, CQWCS).
SCALES_WAVE_CONFIG_UM = {
    "LowRes-K": {"start": 1.95,  "end": 2.45},
    "LowRes-L":   {"start": 2.91157407, "end": 4.13842593},
    "LowRes-M":   {"start": 4.5,  "end": 5.2},
    "LowRes-SED":   {"start": 2.0,  "end": 5.0},
    "LowRes-KL": {"start": 2.0,  "end": 3.7},
    "LowRes-PAH": {"start": 3.1,  "end": 3.5},
    "MedRes-K":   {"start": 2.02,  "end": 2.38},
    "MedRes-L":   {"start": 2.9,  "end": 4.15},
    "MedRes-M":   {"start": 4.5,  "end": 5.2},
}


def create_scales_wcs(
    cube_shape: tuple,
    header: fits.Header,
    center_map_is_zero_indexed: bool = True):
    """
    Create PC + CDELT WCS for a SCALES IFS cube.

    Cube shape:
        cube_shape = (n_wave, ny, nx)

    WCS convention:
        Axis 1 = RA
        Axis 2 = DEC
        Axis 3 = wavelength

    Wavelength unit:
        CUNIT3 = 'um'

    Pipeline-readable wavelength keywords:
        WAVSTART = wavelength start in micron
        WAVEND   = wavelength end in micron
        DWAVE    = wavelength step in micron/pixel
    """
    SCALES_PLATE_SCALE_ARCSEC = 0.02

    #order (y,x)
    center_map = {
        "LowRes-K": (54, 54),
        "LowRes-L":   (50, 60),
        "LowRes-M":   (50, 60),
        "LowRes-SED":   (50, 60),
        "LowRes-KL": (50, 60),
        "LowRes-PAH": (50, 60),
        "MedRes-K":   (50, 60),
        "MedRes-L":   (50, 60),
        "MedRes-M":   (50, 60),
    }

    default_center_yx = (54, 54)

    # module-level table (also used by the cube QC, CQWCS)
    wave_config_um = SCALES_WAVE_CONFIG_UM

    n_wave, ny, nx = cube_shape

    # convertd ra and dec into degrees
    ra_str = header.get('RA', '00:00:00.0')
    dec_str = header.get('DEC', '00:00:00.0')

    crval_ra = _parse_sky_coord(ra_str, is_ra=True)
    crval_dec = _parse_sky_coord(dec_str, is_ra=False)

    # Spatial scale to degrees
    pixel_scale_deg = SCALES_PLATE_SCALE_ARCSEC / 3600.0

    # Position angle from degrees to radians
    pa_deg = float(header.get("PA", header.get("PARANG", 0.0)))
    pa_rad = np.deg2rad(pa_deg)

    cos_pa = np.cos(pa_rad)
    sin_pa = np.sin(pa_rad)

    # SCALES mode
    ifs_mode = header.get("IFSMODE", header.get("FILTER", "default")).strip()

    # Reference spatial pixel (IFSMODE name case insensitive)
    center_map_lower = {k.lower(): v for k, v in center_map.items()}
    crpix_y, crpix_x = center_map_lower.get(
        ifs_mode.lower(),
        default_center_yx,
    )

    # FITS CRPIX is 1-indexed
    if center_map_is_zero_indexed:
        crpix_x += 1
        crpix_y += 1

    # Wavelength range in microns
    wave_cfg = wave_config_um.get(ifs_mode)

    if wave_cfg is not None:
        wavstart_um = float(wave_cfg["start"])
        wavend_um = float(wave_cfg["end"])
    else:
        wavstart_um = float(header.get("WAVSTART", 2.0))
        wavend_um = float(header.get("WAVEND", wavstart_um + n_wave - 1))

    if n_wave > 1:
        dwave_um = (wavend_um - wavstart_um) / (n_wave - 1)
    else:
        dwave_um = 1.0
    crpix_wave = 1.0

    # --------------------------------------------------
    # PC + CDELT WCS
    # --------------------------------------------------
    # CDELT carries pixel scale.
    # PC carries rotation and axis coupling.
    #
    # Negative CDELT1 follows the usual astronomical convention:
    # increasing x corresponds to decreasing RA.
    # --------------------------------------------------

    wcs_dict = {
        "WCSAXES": 3,

        "CTYPE1": "RA---TAN",#Axis 1 is right ascension with tangent-plane projection.
        "CTYPE2": "DEC--TAN",#Axis 2 is declination with tangent-plane projection.
        "CTYPE3": "WAVE", #Axis 3 wavelength

        "CUNIT1": "deg",# RA in degrees
        "CUNIT2": "deg",# DEC in degrees
        "CUNIT3": "um", # wavelength in micro meters

        "CRVAL1": crval_ra,#these are the world coordinates of the reference pixel
        "CRVAL2": crval_dec,
        "CRVAL3": wavstart_um,

        "CRPIX1": crpix_x,#reference pixel coordinates corresponding to CRVAL
        "CRPIX2": crpix_y,
        "CRPIX3": crpix_wave,
        #The negative sign is standard for RA because increasing image
        #x usually corresponds to decreasing RA on the sky.
        "CDELT1": -pixel_scale_deg, #coordinate increment per pixel
        "CDELT2":  pixel_scale_deg, #dec increaes with y
        "CDELT3":  dwave_um, #wavelength increment

        "PC1_1": cos_pa, #rotation matrix for the spatial axis
        "PC1_2": -sin_pa,
        "PC1_3": 0.0,

        "PC2_1": sin_pa, #rotation matrix for the spatial axis
        "PC2_2": cos_pa,
        "PC2_3": 0.0,

        "PC3_1": 0.0, #Spectral PC term
        "PC3_2": 0.0,
        "PC3_3": 1.0,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)
        wcs = WCS(wcs_dict, naxis=3)

    wave_info = {
        "IFSMODE": ifs_mode,
        "WAVSTART": wavstart_um,
        "WAVEND": wavend_um,
        "DWAVE": dwave_um,
        "WAVEUNIT": "um",
    }

    return wcs, wave_info


def wcs_header_update(
    data_cube,
    input_header: fits.Header,
    wcs: WCS,
    wave_info: dict,
):
    """
    Write SCALES cube with clean WCS.

    Final written spectral WCS is forced to microns so DS9 displays
    wavelength slider values in um.
    """
    SCALES_PLATE_SCALE_ARCSEC =0.02
    output_header = input_header.copy()

    # Remove old/conflicting WCS first
    #output_header = remove_old_wcs_keywords(output_header)

    # Add WCS generated by Astropy
    output_header.update(wcs.to_header())

    # --------------------------------------------------
    # Force final spectral WCS to microns for DS9 display
    # --------------------------------------------------
    output_header["CTYPE3"] = ("WAVE", "Wavelength axis")
    output_header["CUNIT3"] = ("um", "Wavelength unit")
    output_header["CRVAL3"] = (
        float(wave_info["WAVSTART"]),
        "Reference wavelength in micron",
    )
    output_header["CRPIX3"] = (
        1.0,
        "Reference wavelength pixel",
    )
    output_header["CDELT3"] = (
        float(wave_info["DWAVE"]),
        "Wavelength step in micron/pixel",
    )

    # Stable spectral PC matrix for DS9
    output_header["PC3_3"] = (1.0, "Spectral axis scale")
    output_header["PC3_1"] = (0.0, "No spectral-spatial coupling")
    output_header["PC3_2"] = (0.0, "No spectral-spatial coupling")
    output_header["PC1_3"] = (0.0, "No spatial-spectral coupling")
    output_header["PC2_3"] = (0.0, "No spatial-spectral coupling")

    # Remove any CD spectral terms if Astropy added them
    for key in ["CD3_1", "CD3_2", "CD3_3", "CD1_3", "CD2_3"]:
        if key in output_header:
            del output_header[key]

    # --------------------------------------------------
    # Pipeline-readable metadata
    # --------------------------------------------------
    output_header["PIXSCALE"] = (
        SCALES_PLATE_SCALE_ARCSEC,
        "SCALES plate scale in arcsec/spaxel",
    )

    output_header["IFSMODE"] = (
        wave_info["IFSMODE"],
        "SCALES IFS observing mode",
    )

    output_header["WAVSTART"] = (
        float(wave_info["WAVSTART"]),
        "Wavelength start in micron",
    )

    output_header["WAVEND"] = (
        float(wave_info["WAVEND"]),
        "Wavelength end in micron",
    )

    output_header["DWAVE"] = (
        float(wave_info["DWAVE"]),
        "Wavelength step in micron/pixel",
    )

    output_header["WAVEUNIT"] = (
        "um",
        "Pipeline wavelength unit",
    )

    output_header["WCSCORR"] = (
        True,
        "WCS keywords written",
    )

    output_header["WCSTYPE"] = (
        "INITIAL",
        "Initial SCALES cube WCS",
    )
    print("WCS coordinates created")
    return output_header


################### GROUPING files for calib input ################################################
def group_files_by_header(dt):
    """
    Group L1 calibration products based on detector/instrument
    configuration.

    Grouping rules
    --------------
    Imager:
        CAMERA, IMGFW2N, IMTYPE, EXPTIME, MCLOCK

    IFS:
        CAMERA, DSPRSNAM, MODSLNAM, IMTYPE, EXPTIME, MCLOCK

    CALUNIT:
        MONOWAVE is additionally included in the grouping.

    Parameters
    ----------
    dt : pandas.DataFrame
        Processing-table subset containing L1 products.

    Returns
    -------
    file_groups : list of dict
        Each group has the form:

        {
            'params': {
                grouping keyword: value,
                ...
            },
            'filenames': [...]
        }
    """

    # ---------------------------------------------------------
    # Columns required for every file
    # ---------------------------------------------------------

    required_cols = [
        'filename',
        'CAMERA',
        'IMTYPE',
        'EXPTIME',
        'MCLOCK'
    ]

    missing = [
        col for col in required_cols
        if col not in dt.columns
    ]

    if missing:
        print(
            f"Missing required columns: {missing}"
        )
        return []

    # ---------------------------------------------------------
    # CALUNIT requires MONOWAVE
    # ---------------------------------------------------------

    imtype_upper = (
        dt['IMTYPE']
        .astype(str)
        .str.strip()
        .str.upper()
    )

    has_calunit = imtype_upper.eq('CALUNIT').any()

    if has_calunit and 'MONOWAVE' not in dt.columns:
        print(
            "Missing required column: ['MONOWAVE'] "
            "(needed for CALUNIT grouping)"
        )
        return []

    file_groups = []

    # ---------------------------------------------------------
    # Split by camera
    # ---------------------------------------------------------

    for cam, cam_df in dt.groupby(
        'CAMERA',
        dropna=False
    ):

        cam_name = str(cam).strip()
        cam_upper = cam_name.upper()

        # -----------------------------------------------------
        # Imager
        # -----------------------------------------------------

        if cam_upper == 'IM':

            camera_required = ['IMGFW2N']

            missing = [
                col for col in camera_required
                if col not in cam_df.columns
            ]

            if missing:
                print(
                    f"Missing Imager grouping columns: {missing}"
                )
                continue

            base_keys = [
                'CAMERA',
                'IMGFW2N',
                'IMTYPE',
                'EXPTIME',
                'MCLOCK'
            ]

            print(
                f"Grouping Imager data by {base_keys}"
            )

        # -----------------------------------------------------
        # IFS
        # -----------------------------------------------------

        elif cam_upper == 'IFS':

            camera_required = [
                'DSPRSNAM',
                'MODSLNAM'
            ]

            missing = [
                col for col in camera_required
                if col not in cam_df.columns
            ]

            if missing:
                print(
                    f"Missing IFS grouping columns: {missing}"
                )
                continue

            base_keys = [
                'CAMERA',
                'DSPRSNAM',
                'MODSLNAM',
                'IMTYPE',
                'EXPTIME',
                'MCLOCK'
            ]

            print(
                f"Grouping IFS data by {base_keys}"
            )

        else:

            print(
                f"Unknown CAMERA '{cam_name}', skipping."
            )
            continue

        # -----------------------------------------------------
        # Separate CALUNIT from other calibration types
        # -----------------------------------------------------

        imtype_upper = (
            cam_df['IMTYPE']
            .astype(str)
            .str.strip()
            .str.upper()
        )

        df_cal = cam_df[
            imtype_upper.eq('CALUNIT')
        ]

        df_non = cam_df[
            ~imtype_upper.eq('CALUNIT')
        ]

        # -----------------------------------------------------
        # DARK / FLATLAMP / BIAS etc.
        # -----------------------------------------------------

        if len(df_non) > 0:

            for group_params, sub_df in df_non.groupby(
                base_keys,
                dropna=False
            ):

                filenames = (
                    sub_df['filename']
                    .astype(str)
                    .str.strip()
                    .tolist()
                )

                file_groups.append({
                    'params': {
                        key.lower(): value
                        for key, value in zip(
                            base_keys,
                            group_params
                        )
                    },
                    'filenames': filenames
                })

        # -----------------------------------------------------
        # CALUNIT
        # -----------------------------------------------------

        if len(df_cal) > 0:

            cal_keys = base_keys + ['MONOWAVE']

            print(
                f"Grouping CALUNIT data by {cal_keys}"
            )

            for group_params, sub_df in df_cal.groupby(
                cal_keys,
                dropna=False
            ):

                filenames = (
                    sub_df['filename']
                    .astype(str)
                    .str.strip()
                    .tolist()
                )

                file_groups.append({
                    'params': {
                        key.lower(): value
                        for key, value in zip(
                            cal_keys,
                            group_params
                        )
                    },
                    'filenames': filenames
                })

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    if not file_groups:

        print(
            "No file groups were created."
        )

    else:

        print(
            f"Created {len(file_groups)} groups "
            "from data table."
        )

    return file_groups

def resolve_mean_func(name):
    if callable(name):
        return name

    funcs = {
        "mean": np.mean,
        "np.mean": np.mean,

        "nanmean": np.nanmean,
        "np.nanmean": np.nanmean,

        "median": np.median,
        "np.median": np.median,

        "nanmedian": np.nanmedian,
        "np.nanmedian": np.nanmedian,

        "robust_mean": robust.mean,
        "robust.mean": robust.mean,

        "robust_median": robust.median,
        "robust.median": robust.median,
    }

    try:
        return funcs[name]
    except KeyError:
        raise ValueError(
            f"Unknown mean function: {name}. "
            f"Valid choices are: {list(funcs.keys())}"
        )


def get_proc_entries(proctab, suffix, imtype=None):
    """
    Select entries from the processing table by suffix
    and optionally by IMTYPE.
    """

    required_cols = ["SUFF", "IMTYPE", "filename"]

    missing = [
        col for col in required_cols
        if col not in proctab.columns
    ]

    if missing:
        raise ValueError(
            f"Processing table is missing required columns: {missing}"
        )

    # Normalize requested suffix
    suffix = str(suffix).strip().upper()

    # Normalize proc-table suffix
    suff = (
        proctab["SUFF"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    print("Requested suffix:", repr(suffix))
    print("Available SUFF values:", suff.unique())

    mask = suff == suffix

    if imtype is not None:

        imtype = str(imtype).strip().upper()

        imtypes = (
            proctab["IMTYPE"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        mask &= imtypes == imtype

    result = proctab.loc[mask].copy()

    print(
        f"Found {len(result)} processing-table entries "
        f"for suffix={suffix}"
        + (
            f", IMTYPE={imtype}"
            if imtype is not None
            else ""
        )
    )

    return result


def validate_linearity_inputs(
    proctab,
    output_dir,
    min_files=5,
    min_reads=30,
    suffix="_L10",
):
    """
    Validate input files for creating detector linearity coefficients.

    Requirements
    ------------
    - IMTYPE must be FLATLAMP.
    - Processing suffix must be L10.
    - FITS data must be a 3-D ramp cube.
    - Each cube must contain at least `min_reads` reads.
    - Files must have matching:
          CAMERA
          MCLOCK
          EXPTIME
    - At least `min_files` valid cubes must exist within a matching group.

    Parameters
    ----------
    proctab : pandas.DataFrame
        SCALES processing table.

    output_dir : str
        Directory containing the processed FITS files.

    min_files : int, optional
        Minimum number of matching ramp cubes required.
        Default is 5.

    min_reads : int, optional
        Minimum number of reads required in each ramp cube.
        Default is 30.

    suffix : str, optional
        Processing suffix for linearity inputs.
        Default is '_L10'.

    Returns
    -------
    valid_groups : list of dict
        Each dictionary contains:

            {
                'params': {
                    'camera': ...,
                    'mclock': ...,
                    'exptime': ...
                },
                'filenames': [...],
                'paths': [...]
            }

        Only groups satisfying all requirements are returned.

    Raises
    ------
    RuntimeError
        If no valid group satisfies the requirements.
    """

    dt = get_proc_entries(
        proctab,
        suffix=suffix,
        imtype="FLATLAMP",
    )

    if len(dt) == 0:
        raise RuntimeError(
            f"Cannot create linearity coefficients: "
            f"no FLATLAMP {suffix} entries were found."
        )

    required_cols = [
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    ]

    missing = [col for col in required_cols if col not in dt.columns]

    if missing:
        raise ValueError(
            f"Processing table is missing columns required "
            f"for linearity grouping: {missing}"
        )

    valid_rows = []

    for idx, row in dt.iterrows():

        filename = str(row["filename"]).strip()
        path = os.path.join(output_dir, filename)

        if not os.path.isfile(path):
            print(
                f"WARNING: skipping linearity input; "
                f"file does not exist: {path}"
            )
            continue

        try:
            with fits.open(path, memmap=True) as hdul:

                data = hdul[0].data

                if data is None:
                    print(
                        f"WARNING: skipping {filename}; "
                        "FITS data is empty."
                    )
                    continue

                if data.ndim != 3:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"expected 3-D cube, got shape={data.shape}."
                    )
                    continue

                nreads = data.shape[0]

                if nreads < min_reads:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"{nreads} reads found, "
                        f"minimum required is {min_reads}."
                    )
                    continue

        except Exception as exc:
            print(
                f"WARNING: could not validate {filename}: {exc}"
            )
            continue

        valid_rows.append(idx)

    if not valid_rows:
        raise RuntimeError(
            "Cannot create linearity coefficients: "
            "no valid 3-D FLATLAMP ramp cubes were found."
        )

    valid_dt = dt.loc[valid_rows].copy()

    group_keys = [
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    ]

    valid_groups = []

    for group_params, sub_df in valid_dt.groupby(
        group_keys,
        dropna=False,
    ):

        nfiles = len(sub_df)

        if nfiles < min_files:
            print(
                f"WARNING: skipping linearity group "
                f"{group_params}: {nfiles} valid cubes found; "
                f"minimum required is {min_files}."
            )
            continue

        filenames = (
            sub_df["filename"]
            .astype(str)
            .str.strip()
            .tolist()
        )

        paths = [
            os.path.join(output_dir, filename)
            for filename in filenames
        ]

        valid_groups.append(
            {
                "params": {
                    key.lower(): value
                    for key, value in zip(
                        group_keys,
                        group_params,
                    )
                },
                "filenames": filenames,
                "paths": paths,
            }
        )

    if not valid_groups:
        raise RuntimeError(
            "Cannot create linearity coefficients. "
            "No CAMERA/MCLOCK/EXPTIME group contains "
            f"at least {min_files} valid FLATLAMP "
            f"{suffix} cubes with at least "
            f"{min_reads} reads each."
        )

    return valid_groups


def validate_saturation_inputs(
    proctab,
    output_dir,
    min_files=5,
    min_reads=30,
    suffix="_L11",
):
    """
    Validate and group input files for creating saturation maps.

    Requirements
    ------------
    - IMTYPE must be FLATLAMP.
    - Processing suffix must be L11.
    - FITS data must be a 3-D ramp cube.
    - Each cube must contain at least `min_reads` reads.
    - Valid cubes are grouped by exact:
          CAMERA, MCLOCK, EXPTIME
    - Each group must contain at least `min_files` valid cubes.

    Parameters
    ----------
    proctab : pandas.DataFrame
        SCALES processing table.

    output_dir : str
        Directory containing the processed FITS files.

    min_files : int, optional
        Minimum number of valid ramp cubes required per group.
        Default is 5.

    min_reads : int, optional
        Minimum number of reads required in each ramp cube.
        Default is 30.

    suffix : str, optional
        Processing suffix.
        Default is '_L11'.

    Returns
    -------
    valid_groups : list of dict
        Valid saturation-map groups:

            [
                {
                    "params": {
                        "camera": ...,
                        "mclock": ...,
                        "exptime": ...
                    },
                    "filenames": [...],
                    "paths": [...]
                },
                ...
            ]

    Raises
    ------
    RuntimeError
        If no valid saturation-map group exists.
    """

    # ---------------------------------------------------------
    # Find FLATLAMP L11 products
    # ---------------------------------------------------------

    dt = get_proc_entries(
        proctab,
        suffix=suffix,
        imtype="FLATLAMP",
    )

    if len(dt) == 0:
        raise RuntimeError(
            f"Cannot create saturation map: "
            f"no FLATLAMP {suffix} entries were found."
        )

    # ---------------------------------------------------------
    # Check required grouping columns
    # ---------------------------------------------------------

    group_keys = [
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    ]

    missing = [
        col for col in group_keys
        if col not in dt.columns
    ]

    if missing:
        raise RuntimeError(
            "Cannot create saturation map: "
            f"processing table is missing required "
            f"grouping columns: {missing}"
        )

    # ---------------------------------------------------------
    # Validate individual L11 ramp cubes
    # ---------------------------------------------------------

    valid_indices = []

    for idx, row in dt.iterrows():

        filename = str(
            row["filename"]
        ).strip()

        path = os.path.join(
            output_dir,
            filename
        )

        if not os.path.isfile(path):
            print(
                f"WARNING: skipping saturation input; "
                f"file does not exist: {path}"
            )
            continue

        try:

            with fits.open(
                path,
                memmap=True
            ) as hdul:

                data = hdul[0].data

                if data is None:
                    print(
                        f"WARNING: skipping {filename}; "
                        "FITS data is empty."
                    )
                    continue

                if data.ndim != 3:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"expected 3-D cube, "
                        f"got shape={data.shape}."
                    )
                    continue

                nreads = data.shape[0]

                if nreads < min_reads:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"{nreads} reads found, "
                        f"minimum required is "
                        f"{min_reads}."
                    )
                    continue

        except Exception as exc:

            print(
                f"WARNING: could not validate "
                f"{filename}: {exc}"
            )
            continue

        # File passed validation
        valid_indices.append(idx)

    # ---------------------------------------------------------
    # Make table containing only valid L11 cubes
    # ---------------------------------------------------------

    if not valid_indices:
        raise RuntimeError(
            "Cannot create saturation map. "
            f"No valid FLATLAMP {suffix} 3-D cubes "
            f"with at least {min_reads} reads were found."
        )

    valid_dt = dt.loc[
        valid_indices
    ].copy()

    # ---------------------------------------------------------
    # Group by CAMERA + MCLOCK + EXPTIME
    # ---------------------------------------------------------

    valid_groups = []

    for group_params, sub_df in valid_dt.groupby(
        group_keys,
        dropna=False
    ):

        camera, mclock, exptime = group_params

        nfiles = len(sub_df)

        # -----------------------------------------------------
        # Require enough ramps in this configuration
        # -----------------------------------------------------

        if nfiles < min_files:

            print(
                "WARNING: skipping saturation-map group "
                f"CAMERA={camera}, "
                f"MCLOCK={mclock}, "
                f"EXPTIME={exptime}; "
                f"found {nfiles} valid ramps, "
                f"minimum required is {min_files}."
            )

            continue

        filenames = (
            sub_df["filename"]
            .astype(str)
            .str.strip()
            .tolist()
        )

        paths = [
            os.path.join(
                output_dir,
                filename
            )
            for filename in filenames
        ]

        valid_groups.append(
            {
                "params": {
                    "camera": camera,
                    "mclock": mclock,
                    "exptime": exptime,
                },
                "filenames": filenames,
                "paths": paths,
            }
        )

    # ---------------------------------------------------------
    # Make sure at least one valid group exists
    # ---------------------------------------------------------

    if not valid_groups:
        raise RuntimeError(
            "Cannot create saturation map. "
            "No valid CAMERA/MCLOCK/EXPTIME group "
            f"contains at least {min_files} FLATLAMP "
            f"{suffix} ramp cubes with at least "
            f"{min_reads} reads each."
        )

    return valid_groups


def validate_bpm_inputs(
    proctab,
    output_dir,
    mclock_input,
    min_darks=5,
    min_flats=5,
    suffix="_L12",
):
    """
    Validate slope images for creating a bad-pixel map (BPM).

    Requirements
    ------------
    - Processing suffix must be L12.
    - Only DARK and FLATLAMP inputs are used.
    - Each FITS input must contain a 2-D slope image.
    - CAMERA and MCLOCK must match.
    - Each valid group must contain at least:
          `min_darks` DARK slopes
          `min_flats` FLATLAMP slopes

    Parameters
    ----------
    proctab : pandas.DataFrame
        SCALES processing table.

    output_dir : str
        Directory containing processed FITS files.

    min_darks : int, optional
        Minimum DARK slopes required per CAMERA/MCLOCK group.
        Default is 5.

    min_flats : int, optional
        Minimum FLATLAMP slopes required per CAMERA/MCLOCK group.
        Default is 5.

    suffix : str, optional
        Processing suffix.
        Default is '_L12'.

    Returns
    -------
    valid_groups : list of dict
        Each valid group has the form:

            {
                'params': {
                    'camera': ...,
                    'mclock': ...
                },

                'dark_files': [...],
                'dark_paths': [...],

                'flat_files': [...],
                'flat_paths': [...]
            }

    Raises
    ------
    RuntimeError
        If no CAMERA/MCLOCK group contains enough valid
        DARK and FLATLAMP slopes.
    """

    dt = get_proc_entries(
        proctab,
        suffix=suffix,
    )

    if len(dt) == 0:
        raise RuntimeError(
            f"Cannot create BPM: "
            f"no {suffix} entries were found."
        )

    required_cols = [
        "CAMERA",
        "MCLOCK",
        "IMTYPE",
        "filename",
    ]
    missing = [col for col in required_cols if col not in dt.columns]

    if missing:
        raise ValueError(
            f"Processing table is missing columns required "
            f"for BPM grouping: {missing}"
        )

    requested_mclock = str(mclock_input).strip().upper()

    dt = dt[
        dt["MCLOCK"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq(requested_mclock)].copy()

    if len(dt) == 0:
        raise RuntimeError(
            f"Cannot create BPM: no {suffix} entries "
            f"found for MCLOCK={mclock}.")

    # Keep only DARK and FLATLAMP
    imtype_upper = (
        dt["IMTYPE"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    dt = dt[
        imtype_upper.isin(
            ["DARK", "FLATLAMP"]
        )
    ].copy()

    if len(dt) == 0:
        raise RuntimeError(
            "Cannot create BPM: no DARK or FLATLAMP "
            f"{suffix} entries were found."
        )

    valid_rows = []

    for idx, row in dt.iterrows():

        filename = str(row["filename"]).strip()
        path = os.path.join(output_dir, filename)

        if not os.path.isfile(path):
            print(
                f"WARNING: skipping BPM input; "
                f"file does not exist: {path}"
            )
            continue

        valid_rows.append(idx)

    if not valid_rows:
        raise RuntimeError(
            "Cannot create BPM: no valid 2-D "
            "DARK/FLATLAMP slopes were found."
        )

    valid_dt = dt.loc[valid_rows].copy()

    group_keys = [
        "CAMERA",
        "MCLOCK",
    ]

    valid_groups = []

    for group_params, sub_df in valid_dt.groupby(
        group_keys,
        dropna=False,
    ):

        imtype_upper = (
            sub_df["IMTYPE"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        dark_df = sub_df[
            imtype_upper == "DARK"
        ]

        flat_df = sub_df[
            imtype_upper == "FLATLAMP"
        ]

        n_dark = len(dark_df)
        n_flat = len(flat_df)

        if n_dark < min_darks or n_flat < min_flats:

            print(
                f"WARNING: skipping BPM group {group_params}: "
                f"{n_dark} DARK and {n_flat} FLATLAMP "
                f"slopes found; require at least "
                f"{min_darks} DARK and {min_flats} FLATLAMP."
            )

            continue

        dark_files = (
            dark_df["filename"]
            .astype(str)
            .str.strip()
            .tolist()
        )

        flat_files = (
            flat_df["filename"]
            .astype(str)
            .str.strip()
            .tolist()
        )

        valid_groups.append(
            {
                "params": {
                    key.lower(): value
                    for key, value in zip(
                        group_keys,
                        group_params,
                    )
                },

                "dark_files": dark_files,

                "dark_paths": [
                    os.path.join(output_dir, filename)
                    for filename in dark_files
                ],

                "flat_files": flat_files,

                "flat_paths": [
                    os.path.join(output_dir, filename)
                    for filename in flat_files
                ],
            }
        )

    if not valid_groups:
        raise RuntimeError(
            "Cannot create BPM. "
            "No CAMERA/MCLOCK group contains at least "
            f"{min_darks} valid DARK {suffix} slopes and "
            f"{min_flats} valid FLATLAMP {suffix} slopes."
        )

    return valid_groups

def validate_rn_inputs(
    proctab,
    output_dir,
    min_files=5,
    min_reads=2,
    suffix="_L13",
):
    """
    Validate and group input files for creating readnoise maps.

    Requirements
    ------------
    - IMTYPE must be DARK.
    - Processing suffix must be L13.
    - FITS data must be a 3-D ramp cube.
    - Each cube must contain at least `min_reads` reads.
    - Valid cubes are grouped by exact:
          CAMERA, MCLOCK, EXPTIME
    - Each group must contain at least `min_files` valid cubes.

    Parameters
    ----------
    proctab : pandas.DataFrame
        SCALES processing table.

    output_dir : str
        Directory containing the processed FITS files.

    min_files : int, optional
        Minimum number of valid ramp cubes required per group.
        Default is 2.

    min_reads : int, optional
        Minimum number of reads required in each ramp cube.
        Default is 30.

    suffix : str, optional
        Processing suffix.
        Default is '_L11'.

    Returns
    -------
    valid_groups : list of dict
        Valid saturation-map groups:

            [
                {
                    "params": {
                        "camera": ...,
                        "mclock": ...,
                        "exptime": ...
                    },
                    "filenames": [...],
                    "paths": [...]
                },
                ...
            ]

    Raises
    ------
    RuntimeError
        If no valid saturation-map group exists.
    """

    # ---------------------------------------------------------
    # Find FLATLAMP L11 products
    # ---------------------------------------------------------

    dt = get_proc_entries(
        proctab,
        suffix=suffix,
        imtype="DARK",
    )

    if len(dt) == 0:
        raise RuntimeError(
            f"Cannot create saturation map: "
            f"no DARK {suffix} entries were found."
        )

    # ---------------------------------------------------------
    # Check required grouping columns
    # ---------------------------------------------------------

    group_keys = [
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    ]

    missing = [
        col for col in group_keys
        if col not in dt.columns
    ]

    if missing:
        raise RuntimeError(
            "Cannot create saturation map: "
            f"processing table is missing required "
            f"grouping columns: {missing}"
        )

    # ---------------------------------------------------------
    # Validate individual L11 ramp cubes
    # ---------------------------------------------------------

    valid_indices = []

    for idx, row in dt.iterrows():

        filename = str(
            row["filename"]
        ).strip()

        path = os.path.join(
            output_dir,
            filename
        )

        if not os.path.isfile(path):
            print(
                f"WARNING: skipping saturation input; "
                f"file does not exist: {path}"
            )
            continue

        try:

            with fits.open(
                path,
                memmap=True
            ) as hdul:

                data = hdul[0].data

                if data is None:
                    print(
                        f"WARNING: skipping {filename}; "
                        "FITS data is empty."
                    )
                    continue

                if data.ndim != 3:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"expected 3-D cube, "
                        f"got shape={data.shape}."
                    )
                    continue

                nreads = data.shape[0]

                if nreads < min_reads:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"{nreads} reads found, "
                        f"minimum required is "
                        f"{min_reads}."
                    )
                    continue

        except Exception as exc:

            print(
                f"WARNING: could not validate "
                f"{filename}: {exc}"
            )
            continue

        # File passed validation
        valid_indices.append(idx)

    # ---------------------------------------------------------
    # Make table containing only valid L11 cubes
    # ---------------------------------------------------------

    if not valid_indices:
        raise RuntimeError(
            "Cannot create saturation map. "
            f"No valid FLATLAMP {suffix} 3-D cubes "
            f"with at least {min_reads} reads were found."
        )

    valid_dt = dt.loc[
        valid_indices
    ].copy()

    # ---------------------------------------------------------
    # Group by CAMERA + MCLOCK + EXPTIME
    # ---------------------------------------------------------

    valid_groups = []

    for group_params, sub_df in valid_dt.groupby(
        group_keys,
        dropna=False
    ):

        camera, mclock, exptime = group_params

        nfiles = len(sub_df)

        # -----------------------------------------------------
        # Require enough ramps in this configuration
        # -----------------------------------------------------

        if nfiles < min_files:

            print(
                "WARNING: skipping rn-map group "
                f"CAMERA={camera}, "
                f"MCLOCK={mclock}, "
                f"EXPTIME={exptime}; "
                f"found {nfiles} valid ramps, "
                f"minimum required is {min_files}."
            )

            continue

        filenames = (
            sub_df["filename"]
            .astype(str)
            .str.strip()
            .tolist()
        )

        paths = [
            os.path.join(
                output_dir,
                filename
            )
            for filename in filenames
        ]

        valid_groups.append(
            {
                "params": {
                    "camera": camera,
                    "mclock": mclock,
                    "exptime": exptime,
                },
                "filenames": filenames,
                "paths": paths,
            }
        )
    # ---------------------------------------------------------
    # Make sure at least one valid group exists
    # ---------------------------------------------------------

    if not valid_groups:
        raise RuntimeError(
            "Cannot create readnoise map. "
            "No valid CAMERA/MCLOCK/EXPTIME group "
            f"contains at least {min_files} DARK "
            f"{suffix} ramp cubes with at least "
            f"{min_reads} reads each."
        )

    return valid_groups

def find_existing_master_for_l1_group(
    l1_filenames,
    redux_dir,
    master_type=None,
    check_ncombine=True,
):
    """
    Find an existing master calibration corresponding to a group
    of L1 calibration files.

    Parameters
    ----------
    l1_filenames : list of str
        L1 filenames belonging to one calibration group.

    redux_dir : str or Path
        Directory containing scales.proc and calibration products.

    master_type : str or None
        One of 'DARK', 'FLATLAMP', 'CALUNIT', or 'BIAS'.
        If None, determine from the L1 entries' IMTYPE.

    check_ncombine : bool
        If True, compare the master's NCOMBINE keyword with
        the number of L1 files, when that keyword exists.

    Returns
    -------
    str or None
        Existing master calibration FITS path, or None.

    Notes
    -----
    Matches by calibration type, detector configuration,
    exposure time, and relevant instrument settings.

    For CALUNIT, also matches MONOWAVE.

    This checks calibration-group compatibility. Exact input-file
    provenance requires storing the contributing L1 filenames
    in the master product.
    """

    redux_dir = Path(redux_dir)
    proctab_path = redux_dir / "scales.proc"

    if not proctab_path.is_file():
        return None

    if not l1_filenames:
        return None

    # ---------------------------------------------------------
    # Read processing table
    # ---------------------------------------------------------

    try:
        proc = pd.read_csv(
            proctab_path,
            sep="|",
            engine="python",
            skipinitialspace=True,
        )
    except Exception as exc:
        print(f"Could not read {proctab_path}: {exc}")
        return None

    proc.columns = proc.columns.astype(str).str.strip()

    proc = proc.loc[
        :,
        ~proc.columns.str.startswith("Unnamed:")
    ].copy()

    required = {
        "filename",
        "SUFF",
        "IMTYPE",
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    }

    if not required.issubset(proc.columns):
        raise ValueError(
            f"Missing proctab columns: "
            f"{sorted(required - set(proc.columns))}"
        )

    proc["filename"] = (
        proc["filename"].fillna("").astype(str).str.strip()
    )

    proc["SUFF"] = (
        proc["SUFF"].fillna("").astype(str).str.strip()
    )

    proc["IMTYPE"] = (
        proc["IMTYPE"].fillna("").astype(str).str.strip().str.upper()
    )

    # ---------------------------------------------------------
    # Identify the requested L1 files
    # ---------------------------------------------------------

    l1_names = {
        Path(name).name
        for name in l1_filenames
    }

    l1_rows = proc.loc[
        proc["filename"].map(
            lambda name: Path(name).name in l1_names
        )
        & proc["SUFF"].str.upper().eq("_L1")
    ].copy()

    found_names = set(l1_rows["filename"].map(
        lambda name: Path(name).name
    ))

    if found_names != l1_names:
        missing = sorted(l1_names - found_names)
        print(f"L1 files missing from proctab: {missing}")
        return None

    # ---------------------------------------------------------
    # Determine master type
    # ---------------------------------------------------------

    imtypes = l1_rows["IMTYPE"].unique()

    if len(imtypes) != 1:
        raise ValueError(
            f"Mixed IMTYPE values in L1 group: {imtypes}"
        )

    imtype = imtypes[0]

    if master_type is None:
        master_type = imtype
    else:
        master_type = str(master_type).strip().upper()

    if master_type != imtype:
        raise ValueError(
            f"Requested {master_type} master for "
            f"{imtype} L1 files."
        )

    suffix_map = {
        "DARK": "_mdark",
        "FLATLAMP": "_mflatlamp",
        "CALUNIT": "_mcalunit",
        "BIAS": "_mbias",
    }

    if master_type not in suffix_map:
        raise ValueError(
            f"Unsupported master type: {master_type}"
        )

    master_suffix = suffix_map[master_type]

    # ---------------------------------------------------------
    # Determine calibration matching keys
    # ---------------------------------------------------------

    # Required detector configuration
    group_keys = [
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    ]

    # Include instrument configuration for illuminated products.
    if master_type in ("FLATLAMP", "CALUNIT"):
        group_keys.extend([
            "MODSLNAM",
            "DSPRSNAM",
        ])

    # Each CALUNIT wavelength requires its own master.
    if master_type == "CALUNIT":
        group_keys.append("MONOWAVE")

    # Verify columns exist
    missing_keys = [
        key for key in group_keys
        if key not in proc.columns
    ]

    if missing_keys:
        raise ValueError(
            f"Missing calibration keys: {missing_keys}"
        )

    # Verify all input L1 files have the same configuration
    for key in group_keys:

        values = l1_rows[key]

        if values.isna().any():
            print(f"Missing {key} in L1 group.")
            return None

        if key in ("EXPTIME", "MONOWAVE"):
            numeric = pd.to_numeric(values, errors="coerce")

            if (
                numeric.isna().any()
                or not np.allclose(
                    numeric,
                    numeric.iloc[0],
                    rtol=0,
                    atol=1e-5,
                )
            ):
                raise ValueError(
                    f"Inconsistent {key} in L1 group."
                )

        else:
            normalized = values.astype(str).str.strip()

            if normalized.nunique() != 1:
                raise ValueError(
                    f"Inconsistent {key} in L1 group: "
                    f"{normalized.unique().tolist()}"
                )

    # ---------------------------------------------------------
    # Select existing master entries
    # ---------------------------------------------------------

    # Accept both:
    #    _mdark
    #    _2370.25_mcalunit
    #
    # Avoid confusing L1 files with master products.

    master_rows = proc.loc[
        proc["IMTYPE"].eq(master_type)
        & proc["SUFF"].str.lower().str.endswith(master_suffix)
    ].copy()

    if master_rows.empty:
        return None

    # ---------------------------------------------------------
    # Match configuration
    # ---------------------------------------------------------

    for key in group_keys:

        expected = l1_rows[key].iloc[0]

        if key in ("EXPTIME", "MONOWAVE"):

            values = pd.to_numeric(
                master_rows[key],
                errors="coerce",
            )

            mask = np.isclose(
                values.to_numpy(dtype=float),
                float(expected),
                rtol=0,
                atol=1e-5,
            )

        else:

            mask = (
                master_rows[key]
                .astype(str)
                .str.strip()
                .eq(str(expected).strip())
            )

        master_rows = master_rows.loc[mask]

        if master_rows.empty:
            return None

    # ---------------------------------------------------------
    # Verify the actual master FITS file
    # ---------------------------------------------------------

    for _, row in master_rows.iloc[::-1].iterrows():

        filename = str(row["filename"]).strip()
        path = Path(filename)

        if not path.is_absolute():
            path = redux_dir / path

        if not path.is_file():
            continue

        if check_ncombine:

            try:
                with fits.open(path, memmap=False) as hdul:
                    ncombine = hdul[0].header.get(
                        "NCOMBINE"
                    )

                if (
                    ncombine is not None
                    and int(ncombine) != len(l1_names)
                ):
                    continue

            except Exception as exc:
                print(
                    f"Could not validate master {path}: {exc}"
                )
                continue

        return str(path)

    return None

def validate_master_inputs(
    proctab,
    output_dir,
    imtype=None,
    min_files=1,
    suffix="_L1",
):
    """
    Validate and group L1 calibration products for master creation.

    Parameters
    ----------
    proctab : pandas.DataFrame
        SCALES processing table.

    output_dir : str
        Directory containing L1 FITS files.

    imtype : str or None, optional
        Calibration type to select, e.g. 'DARK', 'FLATLAMP',
        'CALUNIT', or 'BIAS'.

        If None, include all IMTYPE values, grouped separately.

    min_files : int, optional
        Minimum number of valid L1 files per group.

    suffix : str, optional
        Processing suffix. Default is '_L1'.

    Returns
    -------
    valid_groups : list of dict
        Each group contains:

        {
            "params": {
                "imtype": ...,
                "camera": ...,
                "mclock": ...,
                "exptime": ...,
                ...
            },
            "filenames": [...],
            "paths": [...]
        }

    Notes
    -----
    - Only existing 2D FITS images are accepted.
    - Groups are separated by IMTYPE, CAMERA, MCLOCK,
      and EXPTIME.
    - FLATLAMP and CALUNIT are additionally grouped by
      MODSLNAM, DSPRSNAM, and FILTER.
    - CALUNIT is additionally grouped by MONOWAVE.
    """

    # ---------------------------------------------------------
    # Select L1 processing entries
    # ---------------------------------------------------------

    dt = get_proc_entries(
        proctab,
        suffix=suffix,
        imtype=imtype,
    )

    if len(dt) == 0:
        raise RuntimeError(
            f"No {imtype or 'any IMTYPE'} {suffix} "
            "processing entries were found."
        )

    dt = dt.copy()

    dt["IMTYPE"] = (
        dt["IMTYPE"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # ---------------------------------------------------------
    # Required columns
    # ---------------------------------------------------------

    required_columns = [
        "filename",
        "IMTYPE",
        "CAMERA",
        "MCLOCK",
        "EXPTIME",
    ]

    missing = [
        col for col in required_columns
        if col not in dt.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required proctab columns: {missing}"
        )

    # ---------------------------------------------------------
    # Validate individual L1 images
    # ---------------------------------------------------------

    valid_indices = []

    for idx, row in dt.iterrows():

        filename = str(row["filename"]).strip()

        path = os.path.join(
            output_dir,
            filename
        )

        if not os.path.isfile(path):
            print(
                f"WARNING: L1 file does not exist: {path}"
            )
            continue

        try:
            with fits.open(path, memmap=True) as hdul:

                data = hdul[0].data

                if data is None:
                    print(
                        f"WARNING: empty L1 file: {filename}"
                    )
                    continue

                if data.ndim != 2:
                    print(
                        f"WARNING: skipping {filename}; "
                        f"expected 2D L1 image, "
                        f"got shape={data.shape}"
                    )
                    continue

                if not np.any(np.isfinite(data)):
                    print(
                        f"WARNING: skipping {filename}; "
                        "no finite pixels."
                    )
                    continue

        except Exception as exc:
            print(
                f"WARNING: cannot validate "
                f"{filename}: {exc}"
            )
            continue

        valid_indices.append(idx)

    if not valid_indices:
        raise RuntimeError(
            f"No valid 2D {suffix} images found."
        )

    valid_dt = dt.loc[valid_indices].copy()

    # ---------------------------------------------------------
    # Group by IMTYPE and configuration
    # ---------------------------------------------------------

    valid_groups = []

    for current_imtype, type_df in valid_dt.groupby(
        "IMTYPE",
        dropna=False,
    ):

        group_keys = [
            "CAMERA",
            "MCLOCK",
            "EXPTIME",
        ]

        if current_imtype in ("FLATLAMP", "CALUNIT"):
            group_keys.extend([
                "MODSLNAM",
                "DSPRSNAM",
                "FILTER",
            ])

        if current_imtype == "CALUNIT":
            group_keys.append("MONOWAVE")

        missing_keys = [
            key for key in group_keys
            if key not in type_df.columns
        ]

        if missing_keys:
            raise RuntimeError(
                f"Missing grouping columns for "
                f"{current_imtype}: {missing_keys}"
            )

        # -----------------------------------------------------
        # Create groups
        # -----------------------------------------------------

        for group_values, sub_df in type_df.groupby(
            group_keys,
            dropna=False,
            sort=False,
        ):

            if not isinstance(group_values, tuple):
                group_values = (group_values,)

            nfiles = len(sub_df)

            if nfiles < min_files:
                print(
                    f"WARNING: skipping {current_imtype} "
                    f"group {group_values}; "
                    f"found {nfiles} L1 files, "
                    f"minimum required is {min_files}."
                )
                continue

            filenames = (
                sub_df["filename"]
                .astype(str)
                .str.strip()
                .tolist()
            )

            paths = [
                os.path.join(output_dir, name)
                for name in filenames
            ]

            params = {
                "imtype": current_imtype,
            }

            for key, value in zip(
                group_keys,
                group_values,
            ):
                params[key.lower()] = value

            valid_groups.append(
                {
                    "params": params,
                    "filenames": filenames,
                    "paths": paths,
                }
            )

    # ---------------------------------------------------------
    # Ensure valid groups exist
    # ---------------------------------------------------------

    if not valid_groups:
        raise RuntimeError(
            f"No valid {suffix} calibration groups "
            f"with at least {min_files} files."
        )

    return valid_groups
################plotting###########################################################
def plot_master_calib(
    master,
    output_dir,
    *,
    master_dq=None,
    filename="master_calibration.png",
    title="Master Calibration",
    unit="DN/s",
    exclude_bad=True,
    percentile_range=(1, 99),
    bins=100,
    dpi=200,
    show=False,
):
    """
    Plot a master calibration image and its pixel-value distribution.

    Parameters
    ----------
    master : ndarray
        2D master calibration image.

    output_dir : str or Path
        Directory where the figure will be saved.

    master_dq : ndarray, optional
        2D data-quality mask.
        Pixels with nonzero DQ are excluded from statistics
        when exclude_bad=True.

    filename : str
        Output PNG filename.

    title : str
        Figure title.

    unit : str
        Physical unit of the master calibration image.

    exclude_bad : bool
        Exclude DQ-flagged pixels from the histogram and
        percentile calculations.

    percentile_range : tuple
        Percentiles used for image color scaling.

    bins : int
        Number of histogram bins.

    dpi : int
        Figure resolution.

    show : bool
        Display the figure interactively.

    Returns
    -------
    pathlib.Path
        Path to the saved diagnostic figure.
    """

    master = np.asarray(master, dtype=np.float64)

    if master.ndim != 2:
        raise ValueError(
            f"master must be a 2D image. Got {master.shape}."
        )

    # ---------------------------------------------------------
    # Construct valid-pixel mask
    # ---------------------------------------------------------

    valid = np.isfinite(master)

    if master_dq is not None:

        master_dq = np.asarray(master_dq)

        if master_dq.shape != master.shape:
            raise ValueError(
                "master_dq must have the same shape as master."
            )

        if exclude_bad:
            valid &= (master_dq == 0)

    if not np.any(valid):
        raise ValueError(
            "No valid pixels available for plotting."
        )

    values = master[valid]

    # ---------------------------------------------------------
    # Compute statistics
    # ---------------------------------------------------------

    median = float(np.median(values))
    mean = float(np.mean(values))
    std = float(np.std(values))

    p5, p95 = np.percentile(values, [5, 95])

    vmin, vmax = np.percentile(
        values, percentile_range
    )

    if vmax <= vmin:
        delta = max(abs(vmin) * 0.01, 1e-6)
        vmin -= delta
        vmax += delta

    # ---------------------------------------------------------
    # Create figure
    # ---------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5.5),
        constrained_layout=True,
    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    # ---------------------------------------------------------
    # Panel 1: Master calibration map
    # ---------------------------------------------------------

    ax = axes[0]

    im = ax.imshow(
        master,
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    cbar.set_label(unit)

    ax.set_title("Master Calibration Map")
    ax.set_xlabel("Detector X (pixel)")
    ax.set_ylabel("Detector Y (pixel)")

    # ---------------------------------------------------------
    # Panel 2: Histogram
    # ---------------------------------------------------------

    ax = axes[1]

    ax.hist(
        values,
        bins=bins,
        range=(vmin, vmax),
        color="steelblue",
        alpha=0.75,
        edgecolor="none",
    )

    ax.axvline(
        median,
        color="red",
        linestyle="--",
        linewidth=1.8,
        label=f"Median = {median:.3g} {unit}",
    )

    ax.axvline(
        p5,
        color="black",
        linestyle=":",
        linewidth=1.3,
        label=f"P5 = {p5:.3g}",
    )

    ax.axvline(
        p95,
        color="black",
        linestyle=":",
        linewidth=1.3,
        label=f"P95 = {p95:.3g}",
    )

    ax.set_title("Pixel-Value Distribution")
    ax.set_xlabel(f"Pixel value ({unit})")
    ax.set_ylabel("Number of pixels")

    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    ax.text(
        0.98, 0.97,
        f"Mean = {mean:.3g}\n"
        f"Std = {std:.3g}\n"
        f"Valid = {np.count_nonzero(valid):,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(
            facecolor="white",
            alpha=0.85,
            edgecolor="lightgray",
        ),
    )

    # ---------------------------------------------------------
    # Save figure
    # ---------------------------------------------------------

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    savepath = output_dir / filename

    fig.savefig(
        savepath,
        dpi=dpi,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return savepath

def plot_bad_pixel_correction_comparison(
    slope_before,
    slope_after,
    output_dir,
    *,
    filename="bad_pixel_correction_comparison.png",
    title="SCALES Bad-Pixel Correction",
    unit="DN/s",
    percentile_range=(1, 99),
    dpi=200,
    show=False,
):
    """
    Compare 2D slope images before and after bad-pixel correction.

    Parameters
    ----------
    slope_before : ndarray
        2D slope image before bad-pixel correction.

    slope_after : ndarray
        2D slope image after bad-pixel correction.

    output_dir : str or Path
        Directory where the diagnostic figure is saved.

    filename : str
        Output PNG filename.

    title : str
        Figure title.

    unit : str
        Slope image unit, normally DN/s.

    percentile_range : tuple
        Percentiles used to determine the common color limits.

    dpi : int
        Output figure resolution.

    show : bool
        Display the figure interactively.

    Returns
    -------
    pathlib.Path
        Path to the saved figure.
    """

    # ---------------------------------------------------------
    # 1. Validate input images
    # ---------------------------------------------------------

    slope_before = np.asarray(
        slope_before, dtype=np.float64
    )

    slope_after = np.asarray(
        slope_after, dtype=np.float64
    )

    if slope_before.ndim != 2 or slope_after.ndim != 2:
        raise ValueError(
            "Both slope images must be 2D."
        )

    if slope_before.shape != slope_after.shape:
        raise ValueError(
            "Slope image shapes do not match: "
            f"{slope_before.shape} vs {slope_after.shape}"
        )

    p_low, p_high = percentile_range

    if not (0 <= p_low < p_high <= 100):
        raise ValueError(
            "Invalid percentile_range."
        )

    # ---------------------------------------------------------
    # 2. Determine common display limits
    # ---------------------------------------------------------

    valid_before = slope_before[
        np.isfinite(slope_before)
    ]

    valid_after = slope_after[
        np.isfinite(slope_after)
    ]

    if valid_before.size == 0 or valid_after.size == 0:
        raise ValueError(
            "Both slope images must contain finite pixels."
        )

    combined = np.concatenate(
        [valid_before, valid_after]
    )

    vmin, vmax = np.percentile(
        combined, [p_low, p_high]
    )

    if vmax <= vmin:
        delta = max(abs(vmin) * 0.01, 1e-6)
        vmin -= delta
        vmax += delta

    # ---------------------------------------------------------
    # 3. Create two-panel figure
    # ---------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6),
        constrained_layout=True,
    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    # ---------------------------------------------------------
    # Panel 1: Before bad-pixel correction
    # ---------------------------------------------------------

    im0 = axes[0].imshow(
        slope_before,
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    axes[0].set_title(
        "Before Bad-Pixel Correction"
    )

    axes[0].set_xlabel("Detector X (pixel)")
    axes[0].set_ylabel("Detector Y (pixel)")

    # ---------------------------------------------------------
    # Panel 2: After bad-pixel correction
    # ---------------------------------------------------------

    im1 = axes[1].imshow(
        slope_after,
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    axes[1].set_title(
        "After Bad-Pixel Correction"
    )

    axes[1].set_xlabel("Detector X (pixel)")
    axes[1].set_ylabel("Detector Y (pixel)")

    # ---------------------------------------------------------
    # 4. Shared colorbar
    # ---------------------------------------------------------

    cbar = fig.colorbar(
        im1,
        ax=axes,
        fraction=0.035,
        pad=0.02,
        shrink=0.85,
    )

    cbar.set_label(unit)

    # ---------------------------------------------------------
    # 5. Save figure
    # ---------------------------------------------------------

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    savepath = output_dir / filename

    fig.savefig(
        savepath,
        dpi=dpi,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return savepath



def plot_read_correction_comparison(
    cube_before,
    cube_after,
    output_dir,
    *,
    filename="read_correction_comparison.png",
    title="SCALES Detector Noise Correction",
    unit="DN",
    percentile_range=(1, 99),
    difference_percentile=99,
    dpi=200,
    show=False,
):
    """
    Compare detector reads before and after ACN / 1/f correction.

    Figure layout
    -------------
    Row 1: Before correction
        First read | Last read | First read - Last read

    Row 2: After correction
        First read | Last read | First read - Last read

    Each column uses identical color limits for the before
    and after correction images.

    Parameters
    ----------
    cube_before : ndarray
        Raw detector cube with shape (n_reads, ny, nx).

    cube_after : ndarray
        Corrected detector cube with identical shape.

    output_dir : str or Path
        Directory for saving the diagnostic figure.

    filename : str
        Output figure filename.

    title : str
        Figure title.

    unit : str
        Detector signal units.

    percentile_range : tuple
        Common display percentiles for first and last reads.

    difference_percentile : float
        Percentile of absolute deviations from the pooled
        median used for displaying the difference images.

    dpi : int
        Output figure resolution.

    show : bool
        Display the figure interactively.

    Returns
    -------
    pathlib.Path
        Path to the saved diagnostic figure.

    Notes
    -----
    Difference images are defined as:

        difference = first_read - last_read

    The function does not modify either input cube.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # ---------------------------------------------------------
    # 1. Validate input cubes
    # ---------------------------------------------------------

    cube_before = np.asarray(cube_before)
    cube_after = np.asarray(cube_after)

    if cube_before.ndim != 3 or cube_after.ndim != 3:
        raise ValueError(
            "Both inputs must be 3D cubes with shape "
            "(n_reads, ny, nx)."
        )

    if cube_before.shape != cube_after.shape:
        raise ValueError(
            f"Input cube shapes do not match: "
            f"{cube_before.shape} vs {cube_after.shape}"
        )

    n_reads, ny, nx = cube_before.shape

    if n_reads < 2:
        raise ValueError("At least two reads are required.")

    p_low, p_high = percentile_range

    if not (0 <= p_low < p_high <= 100):
        raise ValueError("Invalid percentile_range.")

    if not (0 < difference_percentile <= 100):
        raise ValueError(
            "difference_percentile must be in (0, 100]."
        )

    # ---------------------------------------------------------
    # 2. Extract first and last reads
    # ---------------------------------------------------------

    first_before = np.asarray(
        cube_before[0],
        dtype=np.float64,
    )

    last_before = np.asarray(
        cube_before[-1],
        dtype=np.float64,
    )

    first_after = np.asarray(
        cube_after[0],
        dtype=np.float64,
    )

    last_after = np.asarray(
        cube_after[-1],
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # 3. Calculate first-last difference images
    # ---------------------------------------------------------

    diff_before =  last_before - first_before
    diff_after =   last_after - first_after

    images = [
        [first_before, last_before, diff_before],
        [first_after, last_after, diff_after],
    ]

    # ---------------------------------------------------------
    # 4. Estimate common color limits
    # ---------------------------------------------------------

    def get_common_limits(image1, image2, difference=False):

        combined = np.concatenate([
            image1[np.isfinite(image1)],
            image2[np.isfinite(image2)],
        ])

        if combined.size == 0:
            raise ValueError(
                "No finite values available for plotting."
            )

        if difference:

            # Center the display around the common median
            # of the difference images.
            center = np.median(combined)

            delta = np.percentile(
                np.abs(combined - center),
                difference_percentile,
            )

            if not np.isfinite(delta) or delta <= 0:
                delta = max(abs(center) * 0.01, 1e-6)

            vmin = center - delta
            vmax = center + delta

        else:

            vmin, vmax = np.percentile(
                combined,
                [p_low, p_high],
            )

            if vmax <= vmin:
                delta = max(abs(vmin) * 0.01, 1e-6)
                vmin -= delta
                vmax += delta

        return vmin, vmax

    first_limits = get_common_limits(
        first_before,
        first_after,
    )

    last_limits = get_common_limits(
        last_before,
        last_after,
    )

    diff_limits = get_common_limits(
        diff_before,
        diff_after,
        difference=True,
    )

    color_limits = [
        first_limits,
        last_limits,
        diff_limits,
    ]

    # ---------------------------------------------------------
    # 5. Create diagnostic figure
    # ---------------------------------------------------------

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 12),
        constrained_layout=True,
    )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    column_titles = [
        f"First Read (Read 0)",
        f"Last Read (Read {n_reads - 1})",
        " Last Read - First Read",
    ]

    row_labels = [
        "Before Correction",
        "After Correction",
    ]

    # ---------------------------------------------------------
    # 6. Plot detector images
    # ---------------------------------------------------------

    for row in range(2):

        for col in range(3):

            ax = axes[row, col]

            vmin, vmax = color_limits[col]

            im = ax.imshow(
                images[row][col],
                origin="lower",
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
                aspect="equal",
            )

            ax.set_title(
                f"{row_labels[row]}\n"
                f"{column_titles[col]}",
                fontsize=12,
            )

            fig.colorbar(
                im,
                ax=ax,
                label=unit,
                fraction=0.046,
                pad=0.04,
            )

            ax.set_xlabel("Detector X (pixel)")
            ax.set_ylabel("Detector Y (pixel)")

            ax.set_xlim(-0.5, nx - 0.5)
            ax.set_ylim(-0.5, ny - 0.5)

    # ---------------------------------------------------------
    # 7. Save figure
    # ---------------------------------------------------------

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    savepath = output_dir / filename

    fig.savefig(
        savepath,
        dpi=dpi,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return savepath


def plot_linearity_saturation_diagnostics(
    raw_cube, corrected_cube, saturation_mask, applied_mask, good_read_mask,
    *, output_dir="linearity_plots", save_prefix="linearity_diagnostic",
    skip_initial_reads=0, minimum_signal_dn=0.0, dpi=180, show=False,
):
    """Plot 2x2 detector maps of correction and ramp-fitting read availability.

    Inputs are the arrays returned by apply_brandt_linearity_reference(...,
    return_aux=True) and make_ramp_quality_mask(...). Shapes are (N,H,W)
    for cubes/read masks and (H,W) for applied_mask.

    Fractional correction uses 100*(corrected-raw)/(raw-pedestal), only on
    pre-saturation reads with abs(signal)>=minimum_signal_dn, where the
    pedestal is estimated from the first two reads (matching the shown call).
    Saturated/raw-preserved reads are excluded from correction statistics.

    Read availability comes from good_read_mask, which includes BPM,
    saturation, neighbor rejection, and nonfinite read exclusions. The lost
    read count is measured relative to finite raw reads, after the initial
    excluded reads; it is not exclusively attributable to saturation.
    """
    raw = np.asarray(raw_cube)
    corrected = np.asarray(corrected_cube)
    sat = np.asarray(saturation_mask, dtype=bool)
    applied = np.asarray(applied_mask, dtype=bool)
    good = np.asarray(good_read_mask, dtype=bool)
    if raw.ndim != 3 or corrected.shape != raw.shape or sat.shape != raw.shape or good.shape != raw.shape:
        raise ValueError("raw_cube, corrected_cube, saturation_mask and good_read_mask must all have shape (Nreads,H,W)")
    nreads, h, w = raw.shape
    if applied.shape != (h, w):
        raise ValueError("applied_mask must have shape (H,W)")
    if not (0 <= skip_initial_reads < nreads):
        raise ValueError("skip_initial_reads must be in [0, nreads)")
    if minimum_signal_dn < 0:
        raise ValueError("minimum_signal_dn must be non-negative")

    # Pedestal convention matches n_pedestal_reads=2, pedestal_start_read=0.
    with np.errstate(invalid="ignore"):
        pedestal = np.nanmedian(raw[:2].astype(np.float64), axis=0)

    # Streaming accumulators avoid constructing a full float64 difference cube.
    frac_sum = np.zeros((h, w), dtype=np.float64)
    frac_count = np.zeros((h, w), dtype=np.int32)
    max_abs_dn = np.full((h, w), np.nan, dtype=np.float32)
    n_finite = np.zeros((h, w), dtype=np.int32)
    n_good = np.zeros((h, w), dtype=np.int32)

    for i in range(skip_initial_reads, nreads):
        r = raw[i].astype(np.float64)
        c = corrected[i].astype(np.float64)
        finite = np.isfinite(r)
        n_finite += finite
        n_good += good[i] & finite & np.isfinite(c)
        signal = r - pedestal
        eligible = (applied & ~sat[i] & finite & np.isfinite(c)
                    & np.isfinite(signal) & (np.abs(signal) >= minimum_signal_dn))
        if not np.any(eligible):
            continue
        delta = c - r
        frac = np.zeros((h, w), dtype=np.float64)
        np.divide(100.0 * delta, signal, out=frac, where=eligible)
        frac_sum[eligible] += frac[eligible]
        frac_count[eligible] += 1
        abs_delta = np.abs(delta[eligible]).astype(np.float32)
        existing = max_abs_dn[eligible]
        max_abs_dn[eligible] = np.where(np.isfinite(existing), np.maximum(existing, abs_delta), abs_delta)

    median_label = "Mean fractional correction [%]"
    mean_frac = np.full((h, w), np.nan, dtype=np.float32)
    np.divide(frac_sum, frac_count, out=mean_frac, where=frac_count > 0)
    # Lost reads include BPM, nonfinite reads, and neighbor-induced masking.
    n_lost = np.maximum(n_finite - n_good, 0)
    n_good = n_good.astype(np.float32)
    n_lost = n_lost.astype(np.float32)
    n_good[~np.any(np.isfinite(raw[skip_initial_reads:]), axis=0)] = np.nan

    print(f"Linearity diagnostics: applied pixels={np.count_nonzero(applied):,}/{h*w:,}, "
          f"pixels with eligible reads={np.count_nonzero(frac_count):,}, "
          f"nonzero corrections={np.count_nonzero(np.isfinite(max_abs_dn) & (max_abs_dn > 0)):,}")

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    def display(ax, data, title, label, *, cmap="viridis", center_zero=False, vmax=None):
        finite = np.asarray(data)[np.isfinite(data)]
        kw = {}
        if center_zero and finite.size:
            limit = float(np.percentile(np.abs(finite), 99))
            if limit > 0:
                kw["norm"] = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        elif vmax is not None:
            kw.update(vmin=0, vmax=vmax)
        elif finite.size and np.nanmin(finite) >= 0:
            hi = float(np.percentile(finite, 99.5))
            kw.update(vmin=0, vmax=hi if hi > 0 else 1.0)
        elif finite.size:
            lo, hi = np.percentile(finite, [1, 99])
            if hi > lo:
                kw.update(vmin=float(lo), vmax=float(hi))
        if not finite.size:
            im = ax.imshow(np.zeros_like(data), origin="lower", interpolation="nearest", cmap="Greys", vmin=0, vmax=1)
            ax.text(0.5, 0.5, "NO ELIGIBLE DATA\nCheck applied_mask, saturation_mask,\nand minimum_signal_dn", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11, bbox=dict(facecolor="white", alpha=.9))
        else:
            im = ax.imshow(np.ma.masked_invalid(data), origin="lower", interpolation="nearest", cmap=cmap, **kw)
            fig.colorbar(im, ax=ax, label=label, shrink=0.82)
        ax.set(title=title, xlabel="Column", ylabel="Row")

    display(axes[0, 0], mean_frac, median_label, "%", cmap="coolwarm", center_zero=True)
    display(axes[0, 1], max_abs_dn, "Maximum |corrected - raw| (pre-saturation)", "DN", cmap="magma")
    display(axes[1, 0], n_good, "Usable reads for ramp fitting", "Number of reads", vmax=nreads-skip_initial_reads)
    display(axes[1, 1], n_lost, "Finite reads rejected by ramp-quality mask", "Number of reads", vmax=nreads-skip_initial_reads)
    fig.suptitle(f"Linearity correction and ramp-quality diagnostics ({nreads} reads)", fontsize=15)

    if save_prefix is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        prefix = Path(str(save_prefix)).stem
        path = destination / f"{prefix}_linearity_saturation_maps.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"Saved diagnostic: {path}")
    if show:
        plt.show()
    return fig, axes


def plot_linearity_correction_diagnostics(
    raw_cube,
    corrected_cube,
    saturation_mask,
    applied_mask,
    output_dir="plots",
    save_prefix="linearity",
    skip_initial_reads=0,
    minimum_signal_dn=0.0,
    show=False,
):
    """
    Three-panel diagnostic for applied linearity correction.

    Panels
    ------
    1. Mean fractional correction [%]
    2. Maximum absolute correction [DN]
    3. Number of corrected reads per pixel

    Does not require a ramp-quality mask.

    Fractional correction is calculated relative to the
    pedestal-subtracted signal estimated from the first
    two reads. The diagnostic excludes saturated reads.

    Parameters
    ----------
    raw_cube, corrected_cube : ndarray
        Input and linearity-corrected cubes (N, H, W).
    saturation_mask : ndarray
        Boolean saturation mask (N, H, W).
    applied_mask : ndarray
        Boolean map (H, W) indicating pixels where
        linearity coefficients were applied.
    output_dir : str or Path
        Directory for the saved figure.
    save_prefix : str
        Output filename prefix.
    skip_initial_reads : int
        Number of initial reads excluded from diagnostics.
    minimum_signal_dn : float
        Minimum absolute pedestal-subtracted signal used
        for fractional correction.
    show : bool
        Display figure interactively.

    Returns
    -------
    fig, axes
        Matplotlib figure and three axes.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    from matplotlib.colors import TwoSlopeNorm

    raw = np.asarray(raw_cube)
    corrected = np.asarray(corrected_cube)

    if raw.ndim != 3 or corrected.shape != raw.shape:
        raise ValueError(
            "raw_cube and corrected_cube must have "
            "identical 3D shapes."
        )

    nreads, ny, nx = raw.shape

    if not 0 <= skip_initial_reads < nreads:
        raise ValueError("Invalid skip_initial_reads.")

    sat = np.asarray(saturation_mask, dtype=bool)
    applied = np.asarray(applied_mask, dtype=bool)

    if sat.shape != raw.shape:
        raise ValueError("saturation_mask shape mismatch.")

    if applied.shape != (ny, nx):
        raise ValueError("applied_mask shape mismatch.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the same pedestal convention as the correction
    # routine: mean of the first two raw reads.
    pedestal = np.mean(
        raw[:2].astype(np.float64), axis=0
    )

    fraction_sum = np.zeros((ny, nx), dtype=np.float64)
    fraction_count = np.zeros((ny, nx), dtype=np.int32)

    maximum_correction = np.zeros(
        (ny, nx), dtype=np.float64
    )

    corrected_read_count = np.zeros(
        (ny, nx), dtype=np.int32
    )

    # Process one read at a time to avoid large temporary
    # arrays for a 2048 x 2048 detector.
    for i in range(skip_initial_reads, nreads):

        signal = raw[i].astype(np.float64) - pedestal
        delta = (
            corrected[i].astype(np.float64)
            - raw[i].astype(np.float64)
        )

        valid = (
            applied
            & ~sat[i]
            & np.isfinite(signal)
            & np.isfinite(delta)
        )

        corrected_read_count += valid.astype(np.int32)

        maximum_correction = np.maximum(
            maximum_correction,
            np.where(valid, np.abs(delta), 0.0)
        )

        valid_fraction = (
            valid
            & (np.abs(signal) > minimum_signal_dn)
            & (signal != 0)
        )

        fraction = np.zeros((ny, nx), dtype=np.float64)

        np.divide(
            100.0 * delta,
            signal,
            out=fraction,
            where=valid_fraction
        )

        fraction_sum += np.where(
            valid_fraction, fraction, 0.0
        )

        fraction_count += valid_fraction.astype(np.int32)

    mean_fraction = np.full(
        (ny, nx), np.nan, dtype=np.float64
    )

    np.divide(
        fraction_sum,
        fraction_count,
        out=mean_fraction,
        where=fraction_count > 0
    )

    maximum_correction = np.where(
        corrected_read_count > 0,
        maximum_correction,
        np.nan
    )

    # Robust color limits
    finite_fraction = mean_fraction[
        np.isfinite(mean_fraction)
    ]

    if finite_fraction.size:
        frac_limit = np.percentile(
            np.abs(finite_fraction), 99
        )
        frac_limit = max(frac_limit, 1e-12)
    else:
        frac_limit = 1.0

    finite_maximum = maximum_correction[
        np.isfinite(maximum_correction)
    ]

    if finite_maximum.size:
        max_limit = np.percentile(
            finite_maximum, 99
        )
        max_limit = max(max_limit, 1e-12)
    else:
        max_limit = 1.0

    fig, axes = plt.subplots(
        1, 3, figsize=(19, 6), constrained_layout=True
    )

    im0 = axes[0].imshow(
        mean_fraction,
        origin="lower",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-frac_limit,
            vcenter=0.0,
            vmax=frac_limit
        ),
        interpolation="nearest"
    )

    axes[0].set_title("Mean fractional correction [%]")
    fig.colorbar(im0, ax=axes[0], label="%")

    im1 = axes[1].imshow(
        maximum_correction,
        origin="lower",
        cmap="magma",
        vmin=0,
        vmax=max_limit,
        interpolation="nearest"
    )

    axes[1].set_title(
        "Maximum |corrected - raw| (pre-saturation)"
    )
    fig.colorbar(im1, ax=axes[1], label="DN")

    im2 = axes[2].imshow(
        corrected_read_count,
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=nreads - skip_initial_reads,
        interpolation="nearest"
    )

    axes[2].set_title("Reads eligible for linearity correction")
    fig.colorbar(
        im2, ax=axes[2], label="Number of reads"
    )

    for ax in axes:
        ax.set_xlabel("Detector column")
        ax.set_ylabel("Detector row")

    fig.suptitle(
        f"Linearity correction diagnostics ({nreads} reads)",
        fontsize=15
    )

    output_file = (
        output_dir / f"{save_prefix}_linearity_diagnostics.png"
    )

    fig.savefig(output_file, dpi=150)

    print(f"Saved linearity diagnostic: {output_file}")
    print(f"Applied pixels: {np.count_nonzero(applied):,}")
    print(
        "Pixels with eligible reads: "
        f"{np.count_nonzero(corrected_read_count):,}"
    )

    if not show:
        plt.close(fig)
    else:
        plt.show()

    return fig, axes


def plot_good_reads_for_ramp_fitting(
    good_read_mask,
    output_dir="plots",
    save_prefix="ramp_quality",
    skip_initial_reads=0,
    show=False,
):
    """
    Plot the number of usable reads per detector pixel
    after applying the ramp-quality mask.

    Parameters
    ----------
    good_read_mask : ndarray of bool
        Boolean cube (N, H, W). True means usable.
    output_dir : str or Path
        Output directory.
    save_prefix : str
        Output filename prefix.
    skip_initial_reads : int
        Number of initial reads excluded.
    show : bool
        Display the figure.

    Returns
    -------
    fig, ax
        Matplotlib figure and axis.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    good = np.asarray(good_read_mask, dtype=bool)

    if good.ndim != 3:
        raise ValueError(
            "good_read_mask must be a 3D boolean cube."
        )

    nreads = good.shape[0]

    if not 0 <= skip_initial_reads < nreads:
        raise ValueError("Invalid skip_initial_reads.")

    usable_reads = np.count_nonzero(
        good[skip_initial_reads:], axis=0
    )

    maximum_reads = nreads - skip_initial_reads

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(9, 8), constrained_layout=True
    )

    im = ax.imshow(
        usable_reads,
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=maximum_reads,
        interpolation="nearest"
    )

    ax.set_title(
        f"Usable reads for ramp fitting "
        f"(maximum {maximum_reads})"
    )

    ax.set_xlabel("Detector column")
    ax.set_ylabel("Detector row")

    fig.colorbar(
        im,
        ax=ax,
        label="Number of usable reads"
    )

    output_file = (
        output_dir / f"{save_prefix}_good_reads.png"
    )

    fig.savefig(output_file, dpi=150)

    print(f"Saved good-read map: {output_file}")
    print(
        f"Median usable reads: "
        f"{np.median(usable_reads):.1f}"
    )
    print(
        f"Pixels with zero usable reads: "
        f"{np.count_nonzero(usable_reads == 0):,}"
    )

    if not show:
        plt.close(fig)
    else:
        plt.show()

    return fig, ax

def plot_extracted_cube_diagnostic(
    cube, output_directory, *, wavelength=None, combine="median",
    box_size=5, detection_sigma=4.0, min_component_pixels=3,
    persistence_fraction=0.15, dilation_iterations=1,
    spectral_sigma=6.0, save_prefix="extracted_cube", show=False,
    subtract_column_median=False,
):
    """Plot collapsed IFS image and robust aperture-median spectrum.

    Assumes cube shape (n_wave, ny, nx), with no spectral reordering.
    Wavelength, if supplied, must be a 1D array of length n_wave.
    Returns (fig, axes, info).  info includes source center and aperture.

    subtract_column_median: if True, subtract each channel's per-column
    (along ny) median before detection and plotting. This removes the
    thermal background and column stripes that otherwise swamp a point
    source in the small MedRes cubes (17x18 spaxels). The plotted image and
    spectrum are then background-subtracted.

    Source finding uses robust channel-by-channel spatial contrast and
    wavelength persistence, then connected-component filtering. The
    spectrum is the median of valid aperture spaxels at each channel;
    strong spatial outliers are rejected separately in each channel.
    """
    data = np.asarray(cube)
    if data.ndim != 3:
        raise ValueError("cube must have shape (n_wave, ny, nx)")
    nw, ny, nx = data.shape
    if subtract_column_median:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
            data = data - np.nanmedian(data, axis=1, keepdims=True)
    if nw < 3 or ny < 3 or nx < 3:
        raise ValueError("cube dimensions must each be at least 3")
    if combine not in ("median", "sum"):
        raise ValueError("combine must be 'median' or 'sum'")
    if box_size < 3 or box_size % 2 != 1:
        raise ValueError("box_size must be odd and >= 3")
    if wavelength is None:
        wave = np.arange(nw)
        xlabel = "Wavelength channel"
    else:
        wave = np.asarray(wavelength, dtype=float)
        if wave.shape != (nw,) or not np.all(np.isfinite(wave)):
            raise ValueError("wavelength must be finite and length n_wave")
        xlabel = "Wavelength (input units)"

    # A channel must contain enough valid spaxels to contribute to detection.
    finite = np.isfinite(data)
    channel_good = finite.sum(axis=(1, 2)) >= max(9, int(0.1 * ny * nx))
    if not channel_good.any():
        raise ValueError("Insufficient finite cube samples")

    # Per-channel robust spatial background and scale. Avoid full-cube
    # temporary allocations by accumulating a 2D persistence map.
    persistence = np.zeros((ny, nx), dtype=np.int32)
    for k in np.flatnonzero(channel_good):
        plane = np.asarray(data[k], dtype=float)
        values = plane[np.isfinite(plane)]
        center = np.median(values)
        sigma = 1.4826 * np.median(np.abs(values - center))
        if not np.isfinite(sigma) or sigma <= 0:
            continue
        # Smooth each channel to suppress isolated single-spaxel hits.
        filled = np.where(np.isfinite(plane), plane, center)
        smooth = median_filter(filled, size=3, mode="nearest")
        persistence += (smooth > center + detection_sigma * sigma)

    required = max(2, int(np.ceil(persistence_fraction * channel_good.sum())))
    detected = persistence >= required
    components, ncomponents = label(detected)
    candidates = []
    for cid in range(1, ncomponents + 1):
        mask = components == cid
        count = int(mask.sum())
        if count >= min_component_pixels:
            candidates.append((int(persistence[mask].sum()), count, cid))
    if not candidates:
        raise ValueError(
            "No persistent spatially extended source detected. "
            "Try lowering detection_sigma/persistence_fraction, or inspect "
            "the cube and bad-spaxel mask; no peak was selected blindly."
        )
    _, _, best_id = max(candidates)
    component = components == best_id
    yy, xx = np.nonzero(component)
    weights = persistence[component].astype(float)
    cy = int(np.rint(np.average(yy, weights=weights)))
    cx = int(np.rint(np.average(xx, weights=weights)))

    # Restrict extraction to a compact box, dilating the persistent source
    # within it. This avoids pulling in unrelated nearby bright regions.
    half = box_size // 2
    y0, y1 = max(0, cy-half), min(ny, cy+half+1)
    x0, x1 = max(0, cx-half), min(nx, cx+half+1)
    box = np.zeros((ny, nx), dtype=bool)
    box[y0:y1, x0:x1] = True
    aperture = binary_dilation(component, iterations=dilation_iterations) & box
    if aperture.sum() < 3:
        aperture = box

    # Collapse the cube for the display only (sum is not background-subtracted).
    with np.errstate(invalid="ignore"):
        if combine == "median":
            collapsed = np.nanmedian(data, axis=0)
        else:
            collapsed = np.nansum(data, axis=0).astype(float)
            collapsed[finite.sum(axis=0) == 0] = np.nan

    spectrum = np.full(nw, np.nan)
    n_used = np.zeros(nw, dtype=int)
    for k in range(nw):
        vals = np.asarray(data[k][aperture], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        med = np.median(vals)
        mad = 1.4826 * np.median(np.abs(vals-med))
        if mad > 0 and vals.size >= 5:
            vals = vals[np.abs(vals-med) <= spectral_sigma*mad]
        if vals.size:
            spectrum[k] = np.median(vals)
            n_used[k] = vals.size

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    valid_image = collapsed[np.isfinite(collapsed)]
    vmin, vmax = np.percentile(valid_image, [2, 99.5])
    if vmax <= vmin:
        vmax = vmin + 1
    im = axes[0].imshow(collapsed, origin="lower", cmap="viridis",
                        vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[0].contour(aperture.astype(float), levels=[0.5], colors=["red"],
                    linewidths=1.5)
    axes[0].plot(cx, cy, "+", color="white", markersize=12, mew=2)
    axes[0].set(title=f"Wavelength-{combine} image", xlabel="X spaxel",
                ylabel="Y spaxel")
    fig.colorbar(im, ax=axes[0], label="Flux (cube units)")
    axes[1].plot(wave, spectrum, color="black", lw=1.1)
    axes[1].set(title=f"Aperture-median spectrum ({int(aperture.sum())} spaxels)",
                xlabel=xlabel, ylabel="Median flux (cube units)")
    axes[1].grid(alpha=0.25)
    fig.suptitle(f"Extracted IFS cube diagnostic | center=({cy}, {cx})")
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{save_prefix}_cube_diagnostic.png"
    fig.savefig(path, dpi=160)
    if show:
        plt.show()
    info = dict(center_row=cy, center_col=cx, aperture_mask=aperture,
                spectrum=spectrum, wavelength=wave, valid_spaxels=n_used,
                persistence_map=persistence, filename=str(path))
    if not show:
        plt.close(fig)
    return fig, axes, info


def plot_l1_diagnostics(
    slope=None,
    uncertainty=None,
    chisq=None,
    dq=None,
    *,
    output_dir="L1_diagnostics",
    filename="l1_diagnostics.png",
    title=None,
    unit="DN/s",
    percentiles=(1, 99),
    exclude_reference_pixels=True,
    reference_width=4,
    uncertainty_max=1e6,
    dof=None,
    chisq_is_reduced=False,
    dq_marker_size=2.0,
    dpi=300,
    show=False,
    show_statistics=False,
    verbose=True,
):
    """Plot available L1 detector maps directly from arrays (no FITS I/O).

    Each of slope, uncertainty, chisq and dq may be a 2D array or None.
    An uncertainty object exposing .array is also accepted; its values
    must represent standard deviations, not variances. DQ must contain
    nonnegative integer bit flags. At least one map must be supplied.
    All supplied detector maps must have the same shape.

    dof is a scalar or 2D array giving actual fit degrees of freedom.
    Raw chi-square is divided by DOF only for finite, positive DOF.
    Set chisq_is_reduced=True if chisq has already been normalized.
    If DOF is unavailable, raw chi-square is explicitly labelled.
    A nonpositive per-pixel DOF invalidates only the reduced-chi-square
    panel, not the slope. Reference pixels and failed-fit sentinels
    are excluded from continuous-image statistics; DQ shows all active
    pixels, including those excluded from the continuous maps.

    Returns (fig, axes, results). axes is a 2D array whose shape depends
    on the number of supplied maps. results contains input maps,
    diagnostics, statistics, and output_path. Missing maps/associated
    statistics are None. The caller owns the figure and should close it
    after use. Input arrays are not modified.
    """
    import warnings
    from pathlib import Path

    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import numpy as np

    if len(percentiles) != 2 or not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError("Invalid percentile limits.")
    if not isinstance(reference_width, (int, np.integer)) or reference_width < 0:
        raise ValueError("reference_width must be a nonnegative integer.")
    if uncertainty_max is not None and (
        not np.isfinite(uncertainty_max) or uncertainty_max <= 0
    ):
        raise ValueError("uncertainty_max must be positive or None.")
    if not np.isfinite(dq_marker_size) or dq_marker_size <= 0:
        raise ValueError("dq_marker_size must be positive.")
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be positive.")

    def float_map(value):
        if value is None:
            return None
        return np.asarray(value, dtype=np.float64)

    if uncertainty is not None and hasattr(uncertainty, "array"):
        uncertainty_kind = getattr(uncertainty, "uncertainty_type", "std")
        if uncertainty_kind != "std":
            raise ValueError("uncertainty must be a standard deviation, not a variance.")
        uncertainty = uncertainty.array

    slope = float_map(slope)
    uncertainty = float_map(uncertainty)
    chisq = float_map(chisq)
    if dq is not None:
        dq = np.asarray(dq)
        if not np.issubdtype(dq.dtype, np.integer) and dq.dtype != np.bool_:
            raise ValueError("DQ must contain integer bit flags.")
        if np.any(dq < 0) or np.any(dq > np.iinfo(np.uint32).max):
            raise ValueError("DQ flags are outside the uint32 range.")
        dq = dq.astype(np.uint32, copy=False)

    supplied = [
        (name, data) for name, data in [
            ("slope", slope), ("uncertainty", uncertainty),
            ("chisq", chisq), ("dq", dq),
        ] if data is not None
    ]
    if not supplied:
        raise ValueError("Provide at least one detector map.")
    shape = supplied[0][1].shape
    if len(shape) != 2 or min(shape) == 0:
        raise ValueError("Detector maps must be nonempty 2D arrays.")
    for name, data in supplied:
        if data.shape != shape:
            raise ValueError(f"{name} shape {data.shape} does not match {shape}.")
    ny, nx = shape

    active = np.ones(shape, dtype=bool)
    if exclude_reference_pixels and reference_width:
        b = reference_width
        if 2 * b >= min(shape):
            raise ValueError("Reference border leaves no active detector pixels.")
        active[:b, :] = False
        active[-b:, :] = False
        active[:, :b] = False
        active[:, -b:] = False
    n_active = int(active.sum())

    # Use only available diagnostics to identify invalid fits.
    # A zero slope alone is not evidence of a failed fit.
    continuous_available = any(x is not None for x in (slope, uncertainty, chisq))
    failed = np.zeros(shape, dtype=bool)
    if slope is not None:
        failed |= ~np.isfinite(slope)
    if uncertainty is not None:
        failed |= (
            ~np.isfinite(uncertainty)
            | (uncertainty <= 0)
            | (uncertainty >= 1e29)
        )
    if chisq is not None:
        failed |= ~np.isfinite(chisq) | (chisq < 0)

    valid = active & ~failed
    extreme = np.zeros(shape, dtype=bool)
    if uncertainty is not None and uncertainty_max is not None:
        extreme = active & np.isfinite(uncertainty) & (uncertainty >= uncertainty_max)
    additional = valid & extreme
    plot_valid = valid & ~extreme

    # Reduced chi-square is computed only when the normalization is known.
    fit_dof = None
    reduced_chisq = None
    chi_data = chisq
    chi_kind = "missing" if chisq is None else "raw"
    chi_title = r"Reduced chi-square ($\chi^2$)"
    chi_unit = r"$\chi^2$"
    if chisq is not None:
        if chisq_is_reduced:
            reduced_chisq = chisq.copy()
            reduced_chisq[~np.isfinite(reduced_chisq) | (reduced_chisq < 0)] = np.nan
        elif dof is not None:
            fit_dof = np.asarray(dof, dtype=np.float64)
            if fit_dof.ndim == 0:
                if not np.isfinite(fit_dof) or fit_dof <= 0:
                    raise ValueError("Scalar DOF must be finite and positive.")
            elif fit_dof.shape != shape:
                raise ValueError("DOF map shape must match the detector maps.")
            reduced_chisq = np.full(shape, np.nan, dtype=np.float64)
            np.divide(
                chisq, fit_dof, out=reduced_chisq,
                where=np.isfinite(chisq) & (chisq >= 0)
                & np.isfinite(fit_dof) & (fit_dof > 0),
            )
        else:
            warnings.warn(
                "DOF is unavailable: plotting raw chi-square, not reduced chi-square.",
                RuntimeWarning, stacklevel=2,
            )
        if reduced_chisq is not None:
            chi_data = reduced_chisq
            chi_kind = "reduced"
            chi_title = r"Reduced chi-square ($\chi^2_\nu$)"
            chi_unit = r"$\chi^2_\nu$"

    def statistics(data):
        if data is None:
            return None
        values = data[plot_valid & np.isfinite(data)]
        keys = ("median", "mean", "std", "robust_std", "mad",
                "p16", "p84", "minimum", "maximum")
        if not values.size:
            return {"n_pixels": 0, **{key: np.nan for key in keys}}
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        p16, p84 = np.percentile(values, [16, 84])
        return {
            "n_pixels": int(values.size), "median": float(median),
            "mean": float(np.mean(values)), "std": float(np.std(values)),
            "robust_std": float(1.4826 * mad), "mad": float(mad),
            "p16": float(p16), "p84": float(p84),
            "minimum": float(values.min()), "maximum": float(values.max()),
        }

    slope_stats = statistics(slope)
    uncertainty_stats = statistics(uncertainty)
    chisq_stats = statistics(chi_data)
    raw_chisq_stats = None if chisq_is_reduced else statistics(chisq)
    reduced_chisq_stats = statistics(reduced_chisq)

    n_failed = int(np.count_nonzero(active & failed)) if continuous_available else None
    n_valid = int(valid.sum()) if continuous_available else None
    n_plot_valid = int(plot_valid.sum()) if continuous_available else None
    n_excluded = n_active - n_plot_valid if continuous_available else None
    n_extreme = int(extreme.sum()) if uncertainty is not None else None
    n_additional = int(additional.sum()) if uncertainty is not None else None

    def percent(n):
        return None if n is None else 100.0 * n / n_active

    # Preserve existing SCALES DQ interpretation and fixed colors.
    dq_bits = {
        "Master bad pixel": 1, "Saturation": 2,
        "Neighbor saturation": 4, "Invalid saturation map": 8,
    }
    dq_colors = {
        0: "#D9D9D9", 1: "#FF7F0E", 2: "#2CA02C", 3: "#D62728",
        4: "#9467BD", 5: "#E377C2", 6: "#1F77B4", 7: "#8C564B",
        8: "#17BECF", 9: "#BCBD22", 10: "#393B79", 11: "#637939",
        12: "#8C6D31", 13: "#843C39", 14: "#7B4173", 15: "#000000",
    }
    dq_statistics = dq_bit_statistics = None
    flagged_fraction = None
    saturated_fraction = bpm_fraction = neighbor_fraction = None
    n_flagged = None
    if dq is not None:
        dq_statistics = {}
        for flag in np.unique(dq[active]):
            count = int(np.count_nonzero(active & (dq == flag)))
            dq_statistics[int(flag)] = {"count": count, "fraction_percent": percent(count)}
        dq_bit_statistics = {}
        for name, bit in dq_bits.items():
            count = int(np.count_nonzero(active & ((dq & bit) != 0)))
            dq_bit_statistics[name] = {
                "bit": bit, "count": count, "fraction_percent": percent(count),
            }
        n_flagged = int(np.count_nonzero(active & (dq != 0)))
        flagged_fraction = percent(n_flagged)
        saturated_fraction = dq_bit_statistics["Saturation"]["fraction_percent"]
        bpm_fraction = dq_bit_statistics["Master bad pixel"]["fraction_percent"]
        neighbor_fraction = dq_bit_statistics["Neighbor saturation"]["fraction_percent"]

    # Only allocate panels for supplied arrays.
    panels = []
    if slope is not None:
        panels.append(("Slope image", slope, f"Slope ({unit})", "viridis", slope_stats))
    if uncertainty is not None:
        panels.append(("Slope uncertainty", uncertainty, f"Uncertainty ({unit})",
                       "magma", uncertainty_stats))
    if chisq is not None:
        panels.append((chi_title, chi_data, chi_unit, "inferno", chisq_stats))
    if dq is not None:
        panels.append(("Data quality flags", dq, "DQ flag value", None, None))

    n_panels = len(panels)
    ncols = 1 if n_panels == 1 else 2
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7.5 * ncols, 6.5 * nrows),
        squeeze=False, constrained_layout=True,
    )
    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold")

    def annotate(ax, message):
        ax.text(
            0.03, 0.97, message, transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88),
        )

    def draw_dq(ax):
        # Gray background for science region; white reference border.
        ax.imshow(active, cmap=ListedColormap(["white", dq_colors[0]]),
                  origin="lower", interpolation="nearest", vmin=0, vmax=1)
        flags = np.array(sorted(dq_statistics), dtype=np.uint32)
        cmap = ListedColormap([dq_colors.get(int(flag), "#555555") for flag in flags])
        norm = BoundaryNorm(np.arange(len(flags) + 1) - 0.5, cmap.N)
        flagged = active & (dq != 0)
        yy, xx = np.nonzero(flagged)
        ax.scatter(
            xx, yy, c=np.searchsorted(flags, dq[flagged]),
            s=dq_marker_size, marker="o", cmap=cmap, norm=norm,
            linewidths=0, rasterized=True,
        )
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax, ticks=np.arange(len(flags)),
                            fraction=0.046, pad=0.04)
        cbar.set_ticklabels([str(int(flag)) for flag in flags])
        cbar.set_label("DQ flag value", fontsize=12)
        message = (
            f"DQ flagged: {flagged_fraction:.3f}%\n"
            f"Master BPM: {bpm_fraction:.3f}%\n"
            f"Saturated: {saturated_fraction:.3f}%\n"
            f"Neighbor saturation: {neighbor_fraction:.3f}%"
        )
        if n_failed is not None:
            message += f"\nFailed/invalid (available tests): {percent(n_failed):.3f}%"
        annotate(ax, message)

    try:
        for i, (panel_title, data, label, cmap_name, stats) in enumerate(panels):
            ax = axes.flat[i]
            ax.set_title(f"({chr(97 + i)}) {panel_title}", fontsize=14)
            if cmap_name is None:
                draw_dq(ax)
            else:
                mask = plot_valid & np.isfinite(data)
                values = data[mask]
                if values.size:
                    vmin, vmax = np.percentile(values, percentiles)
                    if vmin == vmax:
                        padding = max(abs(vmin) * 0.01, 1e-8)
                        vmin, vmax = vmin - padding, vmax + padding
                else:
                    vmin, vmax = 0.0, 1.0
                cmap = plt.get_cmap(cmap_name).copy()
                cmap.set_bad("lightgray")
                im = ax.imshow(
                    np.ma.masked_where(~mask, data), origin="lower",
                    interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax,
                )
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                                    extend="both")
                cbar.set_label(label, fontsize=12)
                if not values.size:
                    ax.text(0.5, 0.5, "No valid pixels", transform=ax.transAxes,
                            ha="center", va="center")
                elif show_statistics:
                    annotate(ax, f"Median = {stats['median']:.4g}\n"
                                 f"Robust std = {stats['robust_std']:.4g}")
            ax.set_xlabel("Detector column (x)", fontsize=12)
            ax.set_ylabel("Detector row (y)", fontsize=12)
            ax.set_xlim(-0.5, nx - 0.5)
            ax.set_ylim(-0.5, ny - 0.5)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=11)

        for ax in list(axes.flat)[n_panels:]:
            ax.set_visible(False)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / (filename or "l1_diagnostics.png")
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")

        if verbose:
            print("\n===== L1 DETECTOR DIAGNOSTICS =====")
            print(f"Detector shape: {shape}; science pixels: {n_active:,}")
            if n_failed is not None:
                print(f"Failed/invalid (available tests): {n_failed:,} ({percent(n_failed):.4f}%)")
            if n_flagged is not None:
                print(f"DQ flagged: {n_flagged:,} ({flagged_fraction:.4f}%)")
                for name, info in dq_bit_statistics.items():
                    print(f"  {name}: {info['count']:,} ({info['fraction_percent']:.4f}%)")
            for name, data in (("Slope", slope_stats), ("Uncertainty", uncertainty_stats),
                               (f"{chi_kind} chi-square", chisq_stats)):
                if data is not None:
                    print(f"{name}: N={data['n_pixels']:,}, median={data['median']:.6g}, "
                          f"robust std={data['robust_std']:.6g}")
            print(f"Saved figure: {output_path}")

        results = {
            "slope": slope, "uncertainty": uncertainty, "chisq": chisq, "dq": dq,
            "reduced_chisq": reduced_chisq, "chisq_kind": chi_kind, "dof": fit_dof,
            "active_mask": active,
            "valid_mask": valid if continuous_available else None,
            "failed_mask": failed if continuous_available else None,
            "extreme_uncertainty_mask": extreme if uncertainty is not None else None,
            "additional_outlier_mask": additional if uncertainty is not None else None,
            "plot_valid_mask": plot_valid if continuous_available else None,
            "slope_stats": slope_stats, "uncertainty_stats": uncertainty_stats,
            "chisq_stats": chisq_stats, "raw_chisq_stats": raw_chisq_stats,
            "reduced_chisq_stats": reduced_chisq_stats,
            "dq_statistics": dq_statistics, "dq_bit_statistics": dq_bit_statistics,
            "n_active": n_active, "n_valid": n_valid, "n_failed": n_failed,
            "n_extreme_uncertainty": n_extreme,
            "n_additional_outliers": n_additional,
            "n_excluded": n_excluded, "n_plot_valid": n_plot_valid,
            "n_flagged": n_flagged,
            "failed_fraction_percent": percent(n_failed),
            "flagged_fraction_percent": flagged_fraction,
            "excluded_fraction_percent": percent(n_excluded),
            "bpm_fraction_percent": bpm_fraction,
            "saturated_fraction_percent": saturated_fraction,
            "neighbor_saturation_fraction_percent": neighbor_fraction,
            "uncertainty_max": uncertainty_max, "output_path": output_path,
        }
        if show:
            plt.show()
        return fig, axes, results
    except Exception:
        plt.close(fig)
        raise

def calculate_reduced_chisq(
    chisq=None,
    dof=None,
    failed_mask=None,
    chi_valid=None,
):
    """
    Calculate the reduced chi-square map from the raw
    chi-square and actual degrees of freedom.

    Parameters
    ----------
    chisq : ndarray or None
        Raw chi-square map.

    dof : ndarray, scalar or None
        Actual degrees of freedom for each pixel.

    failed_mask : ndarray or None
        Boolean mask identifying failed ramp fits.

    chi_valid : ndarray or None
        Boolean mask identifying valid chi-square estimates.

    Returns
    -------
    reduced_chisq : ndarray or None
        Reduced chi-square map.

        Invalid pixels and pixels with DOF <= 0 are
        assigned NaN.

        Returns None if chisq or dof is unavailable.

    Notes
    -----
    reduced_chisq = chisq / dof

    Input arrays are not modified.
    """

    import numpy as np

    # --------------------------------------------------
    # Handle unavailable inputs
    # --------------------------------------------------

    if chisq is None or dof is None:
        return None

    chisq = np.asarray(
        chisq,
        dtype=np.float64,
    )

    dof = np.asarray(
        dof,
        dtype=np.float64,
    )

    if chisq.ndim != 2:
        raise ValueError("CHISQ must be a 2D array.")

    if dof.ndim != 0 and dof.shape != chisq.shape:
        raise ValueError(
            f"CHISQ and DOF shape mismatch: "
            f"{chisq.shape} vs {dof.shape}"
        )

    # --------------------------------------------------
    # Identify valid chi-square estimates
    # --------------------------------------------------

    valid = (
        np.isfinite(chisq)
        & np.isfinite(dof)
        & (chisq >= 0)
        & (dof > 0)
    )

    # Exclude failed ramp fits.

    if failed_mask is not None:

        failed_mask = np.asarray(
            failed_mask,
            dtype=bool,
        )

        if failed_mask.shape != chisq.shape:
            raise ValueError("Failed mask shape mismatch.")

        valid &= ~failed_mask

    # Apply the ramp-fitting chi-square validity mask.

    if chi_valid is not None:

        chi_valid = np.asarray(
            chi_valid,
            dtype=bool,
        )

        if chi_valid.shape != chisq.shape:
            raise ValueError("Chi-square valid mask shape mismatch.")

        valid &= chi_valid

    # --------------------------------------------------
    # Calculate reduced chi-square
    # --------------------------------------------------

    reduced_chisq = np.full(
        chisq.shape,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        chisq,
        dof,
        out=reduced_chisq,
        where=valid,
    )

    return reduced_chisq
