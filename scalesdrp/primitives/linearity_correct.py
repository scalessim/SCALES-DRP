#from __future__ import annotations
#from scalesdrp.core.scales_pkg_resources import get_resource_path
from pathlib import Path
import numpy as np
from astropy.io import fits
import os

def _evaluate_coefficient_cube(
    signal: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:
    """
    Evaluate one ascending-power polynomial per detector pixel.

    Parameters
    ----------
    signal : ndarray, shape (N, H, W)
        Pedestal-subtracted measured signal.

    coefficients : ndarray, shape (Ncoeff, H, W)
        Polynomial coefficients in ascending order:

            corrected = c0 + c1*M + c2*M**2 + ...

    Returns
    -------
    corrected_signal : ndarray, shape (N, H, W)
    """
    signal = np.asarray(signal, dtype=np.float32)
    coefficients = np.asarray(coefficients, dtype=np.float64)

    if coefficients.ndim != 3:
        raise ValueError(
            "coefficients must have shape (Ncoeff, H, W)"
        )

    if signal.ndim != 3:
        raise ValueError(
            "signal must have shape (Nreads, H, W)"
        )

    if signal.shape[1:] != coefficients.shape[1:]:
        raise ValueError(
            "Signal and coefficient spatial shapes do not match: "
            f"{signal.shape[1:]} versus {coefficients.shape[1:]}"
        )

    # Horner evaluation for ascending coefficients:
    # Start from highest order and work downward.
    output = np.zeros(signal.shape, dtype=np.float64)

    for order in range(coefficients.shape[0] - 1, -1, -1):
        output *= signal
        output += coefficients[order][None, :, :]

    return output


def apply_brandt_linearity_reference(
    input_cube: np.ndarray,
    coefficient_file: str | Path,
    *,
    n_pedestal_reads: int = 2,
    pedestal_start_read: int = 0,
    saturation_fraction: float = 0.95,
    saturated_read_behavior: str = "raw",
    apply_only_successful: bool = False,
    return_aux: bool = False,
):
    """
    Apply a Brandt-style nonlinearity reference file to one detector ramp.

    The reference coefficients use ascending powers:

        corrected_signal =
            c0 + c1*M + c2*M**2 + ...

    where M is the pedestal-subtracted measured signal.

    Processing steps
    ----------------
    1. Estimate a per-pixel pedestal from the first pedestal reads.
    2. Subtract that pedestal from every read.
    3. Apply the per-pixel polynomial to pre-saturation signal.
    4. Add the pedestal back.
    5. Leave rejected/identity pixels unchanged.
    6. Leave saturated reads raw by default.

    Parameters
    ----------
    input_cube : ndarray, shape (Nreads, H, W)
        Input ramp in absolute measured DN.

    coefficient_file : str or pathlib.Path
        Reference FITS produced by write_linearity_reference_fits().

    n_pedestal_reads : int, optional
        Number of reads used to estimate the input-ramp pedestal.

    pedestal_start_read : int, optional
        First read included in the pedestal estimate.

    saturation_fraction : float, optional
        Fraction of the reference saturation level treated as usable.
        This should normally match the fraction used during coefficient
        generation.

    saturated_read_behavior : {"raw", "nan", "flat_last_valid"}
        Treatment of reads at or above the usable saturation signal.

        "raw"
            Preserve the original input values. Recommended when saturation
            is masked later during ramp fitting.

        "nan"
            Set saturated reads to NaN.

        "flat_last_valid"
            Replace saturated reads with the last valid corrected read.

    apply_only_successful : bool, optional
        If True, apply fitted coefficients only where SUCCESS is true.
        Other pixels remain exactly equal to the input.

        If False, all coefficient vectors are evaluated. This is normally
        safe because failed pixels in the supplied calibration code receive
        identity coefficients.

    return_aux : bool, optional
        If True, also return the pedestal, saturation mask, and applied mask.

    Returns
    -------
    corrected_cube : ndarray, shape (Nreads, H, W), float32

    If return_aux=True:
        corrected_cube, pedestal, saturation_mask, applied_mask
    """

    cube = np.asarray(input_cube, dtype=np.float32)

    if cube.ndim != 3:
        raise ValueError(
            "input_cube must have shape (Nreads, H, W)"
        )

    n_reads, height, width = cube.shape

    n_pedestal_reads = int(n_pedestal_reads)
    pedestal_start_read = int(pedestal_start_read)

    if n_pedestal_reads < 1:
        raise ValueError("n_pedestal_reads must be at least 1")

    if pedestal_start_read < 0:
        raise ValueError("pedestal_start_read must be non-negative")

    pedestal_stop = min(
        pedestal_start_read + n_pedestal_reads,
        n_reads,
    )

    if pedestal_start_read >= pedestal_stop:
        raise ValueError(
            "No reads are available for pedestal estimation"
        )

    if not 0 < saturation_fraction <= 1:
        raise ValueError(
            "saturation_fraction must be in the interval (0, 1]"
        )

    if saturated_read_behavior not in {
        "raw",
        "nan",
        "flat_last_valid",
    }:
        raise ValueError(
            "saturated_read_behavior must be 'raw', 'nan', "
            "or 'flat_last_valid'"
        )

    coefficient_file = Path(coefficient_file)
    print("Coefficient file:", coefficient_file)
    print("Exists:", os.path.exists(coefficient_file))
    print("Absolute path:", os.path.abspath(coefficient_file))
    with fits.open(coefficient_file, memmap=False) as hdul:
        required = ("COEFF", "SATURATION")

        missing = [name for name in required if name not in hdul]
        if missing:
            raise KeyError(
                f"Missing required extensions in {coefficient_file}: "
                f"{missing}"
            )

        coefficients = np.asarray(
            hdul["COEFF"].data,
            dtype=np.float64,
        )

        saturation = np.asarray(
            hdul["SATURATION"].data,
            dtype=np.float64,
        )

        bpm = (
            np.asarray(hdul["BPM"].data, dtype=bool)
            if "BPM" in hdul
            else np.zeros((height, width), dtype=bool)
        )

        success = (
            np.asarray(hdul["SUCCESS"].data, dtype=bool)
            if "SUCCESS" in hdul
            else np.ones((height, width), dtype=bool)
        )

        coefficient_order = str(
            hdul[0].header.get("COEFORD", "ASCENDING")
        ).upper()

    if coefficient_order != "ASCENDING":
        raise ValueError(
            f"Unsupported coefficient ordering {coefficient_order!r}; "
            "this function expects ascending-power coefficients"
        )

    detector_shape = (height, width)

    if coefficients.ndim != 3:
        raise ValueError(
            "COEFF must have shape (Ncoeff, H, W)"
        )

    if coefficients.shape[1:] != detector_shape:
        raise ValueError(
            "COEFF spatial shape does not match input cube: "
            f"{coefficients.shape[1:]} versus {detector_shape}"
        )

    for name, array in {
        "SATURATION": saturation,
        "BPM": bpm,
        "SUCCESS": success,
    }.items():
        if array.shape != detector_shape:
            raise ValueError(
                f"{name} has shape {array.shape}; expected "
                f"{detector_shape}"
            )

    # ------------------------------------------------------------
    # Estimate the input-ramp pedestal
    # ------------------------------------------------------------
    pedestal_region = cube[
        pedestal_start_read:pedestal_stop
    ]

    with np.errstate(invalid="ignore"):
        pedestal = np.nanmedian(
            pedestal_region,
            axis=0,
        )

    pedestal_finite = np.isfinite(pedestal)

    # The coefficients were derived from pedestal-subtracted ramps.
    signal = (
        cube.astype(np.float64)
        - pedestal[None, :, :]
    )

    # Convert absolute saturation DN to pedestal-subtracted signal,
    # following the convention used during calibration.
    usable_saturation_signal = (
        saturation - pedestal
    ) * float(saturation_fraction)

    valid_saturation = (
        np.isfinite(usable_saturation_signal)
        & (usable_saturation_signal > 0)
    )

    saturation_mask = (
        ~np.isfinite(signal)
        | ~valid_saturation[None, :, :]
        | (
            signal
            >= usable_saturation_signal[None, :, :]
        )
    )

    coefficient_finite = np.all(
        np.isfinite(coefficients),
        axis=0,
    )

    applied_mask = (
        ~bpm
        & pedestal_finite
        & coefficient_finite
        & valid_saturation
    )

    if apply_only_successful:
        applied_mask &= success

    # ------------------------------------------------------------
    # Evaluate coefficients
    # ------------------------------------------------------------
    corrected_signal = _evaluate_coefficient_cube(
        signal,
        coefficients,
    )

    mapped_finite = np.all(
        (~np.isfinite(signal))
        | np.isfinite(corrected_signal),
        axis=0,
    )

    # All-or-nothing pixel policy:
    # if the polynomial produces a nonfinite value for a pixel,
    # leave the complete pixel ramp unchanged.
    applied_mask &= mapped_finite

    pre_saturation = (
        ~saturation_mask
        & applied_mask[None, :, :]
    )

    # Start from the original cube so every failed or skipped pixel
    # remains exactly unchanged.
    corrected_cube = cube.copy()

    corrected_absolute = (
        corrected_signal
        + pedestal[None, :, :]
    )

    corrected_cube[pre_saturation] = (
        corrected_absolute[pre_saturation]
        .astype(np.float32)
    )

    # ------------------------------------------------------------
    # Handle saturated reads
    # ------------------------------------------------------------
    saturated_applied = (
        saturation_mask
        & applied_mask[None, :, :]
    )

    if saturated_read_behavior == "raw":
        # Nothing to do: corrected_cube began as a copy of cube.
        pass

    elif saturated_read_behavior == "nan":
        corrected_cube[saturated_applied] = np.nan

    elif saturated_read_behavior == "flat_last_valid":
        for row, col in np.argwhere(applied_mask):
            valid_reads = np.flatnonzero(
                pre_saturation[:, row, col]
            )

            if valid_reads.size == 0:
                continue

            last_valid_read = int(valid_reads[-1])

            later_saturated = (
                np.arange(n_reads) > last_valid_read
            ) & saturation_mask[:, row, col]

            corrected_cube[
                later_saturated,
                row,
                col,
            ] = corrected_cube[
                last_valid_read,
                row,
                col,
            ]

    # Safety check: raw mode must not introduce new NaNs.
    if saturated_read_behavior == "raw":
        new_nonfinite = (
            ~np.isfinite(corrected_cube)
            & np.isfinite(cube)
        )

        if np.any(new_nonfinite):
            raise RuntimeError(
                "Linearity correction introduced new nonfinite values"
            )

    if return_aux:
        return (
            corrected_cube.astype(np.float32, copy=False),
            pedestal.astype(np.float32),
            saturation_mask,
            applied_mask,
        )

    return corrected_cube.astype(np.float32, copy=False)


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_pixel_linearity_comparison(
    raw_cube,
    corrected_cube,
    pixels=None,
    saturation_mask=None,
    applied_mask=None,
    subtract_pedestal=False,
    n_pedestal_reads=2,
    output_dir="linearity_diagnostics",
    filename="pixel_linearity_comparison.png",
    random_seed=42,
    dpi=300,
    show=False,
    saturation_map=None,
    saturation_fraction=0.95,
):
    """
    Plot six individual pixel ramps before and after
    detector linearity correction, including pixel-specific
    saturation and linearity correction cutoffs.

    Parameters
    ----------
    raw_cube : ndarray
        Ramp before linearity correction, shape (N, H, W).

    corrected_cube : ndarray
        Ramp after linearity correction, shape (N, H, W).

    pixels : list of tuples, optional
        Six pixel coordinates in (x, y) format.
        If None, six valid pixels are selected randomly.

    saturation_mask : ndarray, optional
        Boolean mask of shape (N, H, W).
        True indicates reads excluded from linearity correction.

    applied_mask : ndarray, optional
        Boolean mask of shape (H, W).
        True indicates pixels eligible for correction.

    subtract_pedestal : bool
        If True, plot pedestal-subtracted signal.

    n_pedestal_reads : int
        Number of initial reads used to estimate the pedestal.

    output_dir : str or Path
        Directory for saving the plot.

    filename : str
        Output plot filename.

    random_seed : int
        Seed for reproducible random pixel selection.

    dpi : int
        Output figure resolution.

    show : bool
        Display the figure if True.

    saturation_map : ndarray, optional
        Pixel-specific absolute saturation levels in DN,
        with shape (H, W).

    saturation_fraction : float
        Fraction of the pedestal-subtracted saturation level
        used as the upper limit for linearity correction.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Generated figure.

    axes : ndarray
        Array of subplot axes.

    pixels : list
        Selected pixel coordinates in (x, y) format.
    """

    # --------------------------------------------------------
    # Validate input cubes
    # --------------------------------------------------------
    raw_cube = np.asarray(raw_cube)
    corrected_cube = np.asarray(corrected_cube)

    if raw_cube.ndim != 3:
        raise ValueError(
            "Input cubes must have shape (N, H, W)."
        )

    if raw_cube.shape != corrected_cube.shape:
        raise ValueError(
            "Raw and corrected cube shapes must match."
        )

    n_reads, height, width = raw_cube.shape

    if not 1 <= n_pedestal_reads <= n_reads:
        raise ValueError(
            "Invalid number of pedestal reads."
        )

    # --------------------------------------------------------
    # Validate masks and saturation map
    # --------------------------------------------------------
    if saturation_mask is not None:

        saturation_mask = np.asarray(
            saturation_mask,
            dtype=bool,
        )

        if saturation_mask.shape != raw_cube.shape:
            raise ValueError(
                "Invalid saturation_mask shape."
            )

    if applied_mask is not None:

        applied_mask = np.asarray(
            applied_mask,
            dtype=bool,
        )

        if applied_mask.shape != (height, width):
            raise ValueError(
                "Invalid applied_mask shape."
            )

    if saturation_map is not None:

        saturation_map = np.asarray(
            saturation_map,
            dtype=np.float64,
        )

        if saturation_map.shape != (height, width):
            raise ValueError(
                "Invalid saturation_map shape."
            )

    if not 0 < saturation_fraction <= 1:
        raise ValueError(
            "saturation_fraction must be between 0 and 1."
        )

    # --------------------------------------------------------
    # Select six detector pixels
    # --------------------------------------------------------
    if pixels is None:

        valid = np.ones(
            (height, width),
            dtype=bool,
        )

        # Check one read at a time to avoid allocating
        # additional full-size 3D Boolean arrays.
        for i in range(n_reads):

            valid &= np.isfinite(raw_cube[i])
            valid &= np.isfinite(corrected_cube[i])

        if applied_mask is not None:
            valid &= applied_mask

        if saturation_map is not None:

            valid &= np.isfinite(saturation_map)
            valid &= saturation_map > 0

        # Exclude the four-pixel reference border.
        valid[:4, :] = False
        valid[-4:, :] = False
        valid[:, :4] = False
        valid[:, -4:] = False

        candidates = np.flatnonzero(valid)

        if candidates.size < 6:
            raise ValueError(
                "Fewer than six valid pixels available."
            )

        rng = np.random.default_rng(random_seed)

        selected = rng.choice(
            candidates,
            size=6,
            replace=False,
        )

        yy, xx = np.unravel_index(
            selected,
            (height, width),
        )

        pixels = [
            (int(x), int(y))
            for x, y in zip(xx, yy)
        ]

    else:

        pixels = list(pixels)

        if len(pixels) != 6:
            raise ValueError(
                "Exactly six pixel coordinates required."
            )

    for x, y in pixels:

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                f"Invalid pixel coordinate: ({x}, {y})"
            )

    # --------------------------------------------------------
    # Create six-panel figure
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8),
        sharex=True,
        constrained_layout=True,
    )

    read_numbers = np.arange(n_reads)

    # --------------------------------------------------------
    # Plot individual pixel ramps
    # --------------------------------------------------------
    for i, (ax, (x, y)) in enumerate(
        zip(axes.flat, pixels)
    ):

        raw = raw_cube[:, y, x].astype(np.float64)

        corrected = corrected_cube[:, y, x].astype(
            np.float64
        )

        # Estimate pedestal from the original ramp.
        pedestal = np.nanmedian(
            raw[:n_pedestal_reads]
        )

        if subtract_pedestal:

            raw -= pedestal
            corrected -= pedestal

        # ----------------------------------------------------
        # Before linearity correction
        # ----------------------------------------------------
        ax.plot(
            read_numbers,
            raw,
            color="tab:blue",
            linewidth=1.8,
            label="Before correction",
        )

        ax.scatter(
            read_numbers,
            raw,
            color="tab:blue",
            s=12,
            alpha=0.8,
            zorder=3,
        )

        # ----------------------------------------------------
        # After linearity correction
        # ----------------------------------------------------
        ax.plot(
            read_numbers,
            corrected,
            color="tab:orange",
            linewidth=1.8,
            linestyle="--",
            label="After correction",
        )

        ax.scatter(
            read_numbers,
            corrected,
            color="tab:orange",
            s=12,
            alpha=0.8,
            zorder=3,
        )

        # ----------------------------------------------------
        # Pixel-specific saturation and correction cutoffs
        # ----------------------------------------------------
        if saturation_map is not None:

            sat_dn = saturation_map[y, x]

            if (
                np.isfinite(sat_dn)
                and np.isfinite(pedestal)
                and sat_dn > pedestal
            ):

                # Pedestal-subtracted saturation level.
                sat_signal = sat_dn - pedestal

                # Upper limit for linearity correction.
                lin_limit = (
                    saturation_fraction * sat_signal
                )

                # Match the units of the plotted ramps.
                if subtract_pedestal:

                    sat_plot = sat_signal
                    lin_plot = lin_limit

                else:

                    sat_plot = sat_dn
                    lin_plot = pedestal + lin_limit

                # Actual saturation cutoff.
                ax.axhline(
                    y=sat_plot,
                    color="tab:red",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.9,
                    label="Saturation cutoff",
                )

                # Upper limit for linearity correction.
                ax.axhline(
                    y=lin_plot,
                    color="tab:purple",
                    linestyle=":",
                    linewidth=1.5,
                    alpha=0.9,
                    label="Linearity correction cutoff",
                )

                # Display the cutoff values.
                ax.text(
                    0.03,
                    0.97,
                    f"Saturation: {sat_plot:.1f} DN\n"
                    f"Correction limit: {lin_plot:.1f} DN",
                    transform=ax.transAxes,
                    fontsize=9,
                    verticalalignment="top",
                    horizontalalignment="left",
                    bbox=dict(
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.8,
                    ),
                )

            else:

                ax.text(
                    0.03,
                    0.97,
                    "Invalid saturation cutoff",
                    transform=ax.transAxes,
                    fontsize=9,
                    color="tab:red",
                    verticalalignment="top",
                )

        # ----------------------------------------------------
        # Mark reads excluded from linearity correction
        # ----------------------------------------------------
        if saturation_mask is not None:

            sat = saturation_mask[:, y, x]

            if np.any(sat):

                ax.scatter(
                    read_numbers[sat],
                    raw[sat],
                    color="tab:red",
                    marker="x",
                    s=28,
                    linewidths=1.2,
                    zorder=5,
                    label="Excluded reads",
                )

                # First read excluded from correction.
                first_sat = np.flatnonzero(sat)[0]

                ax.axvline(
                    first_sat,
                    color="tab:red",
                    linestyle=":",
                    linewidth=1.2,
                    alpha=0.8,
                )

        # ----------------------------------------------------
        # Maximum absolute correction
        # ----------------------------------------------------
        delta = corrected - raw

        valid_reads = np.isfinite(delta)

        if saturation_mask is not None:

            valid_reads &= ~saturation_mask[:, y, x]

        if applied_mask is not None:

            valid_reads &= applied_mask[y, x]

        if np.any(valid_reads):

            max_delta = np.max(
                np.abs(delta[valid_reads])
            )

        else:

            max_delta = np.nan

        # Optional annotation.
        # Uncomment if required.
        #
        # ax.text(
        #     0.03,
        #     0.75,
        #     f"Max. correction = {max_delta:.2f} DN",
        #     transform=ax.transAxes,
        #     fontsize=9,
        #     verticalalignment="top",
        # )

        # ----------------------------------------------------
        # Panel title
        # ----------------------------------------------------
        title = (
            f"({chr(97 + i)}) Pixel (x={x}, y={y})"
        )

        if applied_mask is not None:

            if not applied_mask[y, x]:

                title += "\nCorrection not applied"

        ax.set_title(
            title,
            fontsize=12,
        )

        ax.grid(
            alpha=0.2,
            linestyle="--",
        )

        ax.tick_params(
            labelsize=10,
        )

    # --------------------------------------------------------
    # Common axis labels
    # --------------------------------------------------------
    fig.supxlabel(
        "Read number",
        fontsize=13,
    )

    ylabel = (
        "Pedestal-subtracted signal (DN)"
        if subtract_pedestal
        else "Signal (DN)"
    )

    fig.supylabel(
        ylabel,
        fontsize=13,
    )

    fig.suptitle(
        "Detector Response Before and After "
        "Linearity Correction",
        fontsize=16,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # Collect unique legend entries
    # --------------------------------------------------------
    legend_entries = {}

    for ax in axes.flat:

        handles, labels = ax.get_legend_handles_labels()

        legend_entries.update(
            zip(labels, handles)
        )

    axes[0, 0].legend(
        legend_entries.values(),
        legend_entries.keys(),
        loc="lower right",
        fontsize=9,
        frameon=False,
    )

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / filename

    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    print(f"Saved plot: {output_path}")

    print(
        f"Selected pixels (x, y): {pixels}"
    )

    if show:
        plt.show()

    return fig, axes, pixels









