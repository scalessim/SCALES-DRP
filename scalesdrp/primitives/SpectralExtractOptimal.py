from keckdrpframework.primitives.base_primitive import BasePrimitive
from scalesdrp.primitives.scales_file_primitives import scales_fits_writer

import numpy as np
import pickle
from astropy.io import fits
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
from scipy.optimize import minimize
import scipy.sparse as sp
from astropy.nddata import CCDData
import astropy.units as u
import time
from astropy.nddata import StdDevUncertainty
from astropy.coordinates import Angle
from astropy.wcs import WCS
import os
import scalesdrp.primitives.scales_basic as scbasic
import scalesdrp.primitives.qc as qc
from scalesdrp.core.scales_proctab import Proctab
from scalesdrp.core.scales_pkg_resources import get_resource_path
import logging
log = logging.getLogger("SCALES")
pt = Proctab(logger=log)
import matplotlib.pyplot as plt

class SpectralExtractOptimal(BasePrimitive):
    """
	This primitive will perform spectral cube extraction using Optimal extraction and
    optional chi square extraction method. A linear WCS informations are updated to the
    the final output header.
    Args:
        data_image: The (H,W) input slope image & uncertainty.

    Returns:
        A 3D cube with two spatial and one spectral dimension
        A 3D uncertainty cube
    """

    def __init__(self, action, context):
        BasePrimitive.__init__(self, action, context)
        self.logger = context.pipeline_logger

        if not hasattr(self, "proctab") or self.proctab is None:
            self.proctab = Proctab(logger=self.logger if hasattr(self, "logger") else logging.getLogger("SCALES"))


    def _perform(self):

        obsmode = self.action.args.ccddata.header['CAMERA']
        plot_dir = self.config.instrument.plot_directory

        if obsmode=='IFS':
            SCALES_CENTER_MAP = {
                'LowRes-KLM': (54, 54),
                'LowRes-K': (50, 60),
                'LowRes-L': (50, 60),
                'LowRes-M': (50, 60),
                'LowRes-KL': (50, 60),
                'LowRes-Ls': (50, 60),
                'MedRes-K': (50, 60),
                'MedRes-L': (50, 60),
                'MedRes-M': (50, 60),}

            SCALES_DEFAULT_CENTER = (54, 54)
            package = __name__.split('.')[0]
            calibfilepath = self.context.calib_file_path
            calib_path = str(get_resource_path(package, calibfilepath))+'/'
            modslnam = self.action.args.ccddata.header['MODSLNAM']
            dsprsnam = self.action.args.ccddata.header['DSPRSNAM']
            filter = self.action.args.ccddata.header['FILTER']
            filename = self.action.args.ccddata.header.get("OFNAME")
            ifsmode = scbasic.ifsmode_from_header(
                self.action.args.ccddata.header, self.logger, filename)

            # L1 UNCERT is the total per-pixel 1-sigma (read + photon noise);
            # optimal_extract_horne uses it directly, nothing is added here.
            sigma_image = self.action.args.ccddata.uncertainty
            data_image = self.action.args.ccddata.data

            if ifsmode is None:
                self.logger.info(
                    "IFSMODE is None (unknown or unsupported configuration). "
                    "Skipping spectral extraction.")
                return self.action.args

            elif ifsmode=='LowRes-K':
                rmat_opt = self.context.OPT_rmat_LowRes_K
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-L':
                rmat_opt = self.context.OPT_rmat_LowRes_L
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-M':
                rmat_opt = self.context.OPT_rmat_LowRes_M
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-KLM':
                rmat_opt = self.context.OPT_rmat_LowRes_KLM
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-KL':
                rmat_opt = self.context.OPT_rmat_LowRes_KL
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-Ls':
                rmat_opt = self.context.OPT_rmat_LowRes_Ls
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='MedRes-K':
                rmat_opt = self.context.OPT_rmat_MedRes_K
                lenslet_grid = self.context.medres_lenslet_grid
            elif ifsmode=='MedRes-L':
                rmat_opt = self.context.OPT_rmat_MedRes_L
                lenslet_grid = self.context.medres_lenslet_grid
            elif ifsmode=='MedRes-M':
                rmat_opt =self.context.OPT_rmat_MedRes_M
                lenslet_grid = self.context.medres_lenslet_grid

            # Cube shape (nlam, ny, nx) comes from the rectmat itself: stored
            # in it if it was written by save_rectmat, otherwise nlam is
            # derived from its size and the lenslet grid.
            R_matrix, FLUX_SHAPE_3D = scbasic.load_rectmat(
                calib_path+rmat_opt, lenslet_grid=lenslet_grid)
            self.logger.info(f"Cube shape {FLUX_SHAPE_3D} from {rmat_opt}")

            existing_l1_name = scbasic.find_existing_proc_file(
                input_filename=filename,
                suffix="_opt_L2",
                redux_dir=self.config.instrument.output_directory)

            if existing_l1_name is not None:
                l1_path = os.path.join(
                    self.config.instrument.output_directory,
                    os.path.basename(existing_l1_name))
            else:
                l1_path = scbasic.get_l2_path_from_raw(
                    input_filename = filename,
                    output_dir = self.config.instrument.output_directory)

            if self.config.instrument.clobber==False:
                if os.path.exists(l1_path):
                    self.logger.info(f"Found existing L2 file: {l1_path}")
                    try:
                        # Check the L2 is readable, but leave the L1 frame in
                        # ccddata untouched: later steps (SpectralExtractChi)
                        # extract from the L1 image, not this cube.
                        scbasic.read_existing_l2(l1_path)

                        self.logger.info(f"Reusing existing L2 for {filename}. Skipping raw processing.")

                        return self.action.args

                    except Exception as e:
                        self.logger.warning(
                                    f"Existing L2 file could not be used: {l1_path}. "
                                    f"Reason: {e}. Reprocessing from raw file.")

            A_guess_cube,A_guess_cube_err = scbasic.optimal_extract_horne(
                R_matrix,
                data_image,
                sigma_image)

            A_opt = A_guess_cube.reshape(FLUX_SHAPE_3D)
            A_opt_err = A_guess_cube_err.reshape(FLUX_SHAPE_3D)


            # Lenslet flat and LSF made by scales_calib_sa for this rectmat (or, for a
            # shifted rectmat, for the unshifted one): output directory, then calib.
            calib_dirs = [self.config.instrument.output_directory, calib_path]
            lflat_path = None
            if self.config.instrument.apply_lens_flat == True:

                norm_flatlens, norm_flatlens_uncert, lflat_path = \
                    scbasic.load_lenslet_flat_for_rectmat(
                        rmat_opt, ifsmode, FLUX_SHAPE_3D, calib_dirs,
                        per_channel=bool(getattr(self.config.instrument,
                                                 'lens_flat_per_channel', False)),
                        logger=self.logger)
                A_opt, A_opt_err = scbasic.apply_flatlens(
                    A_opt,
                    A_opt_err,
                    norm_flatlens,
                    norm_flatlens_uncert,
                    imtype='FLATLENS')

            wcs, wave_info = scbasic.create_scales_wcs(
                cube_shape=A_opt.shape,
                header=self.action.args.ccddata.header)

            header_copy = self.action.args.ccddata.header.copy()

            # record the lenslet flat and the LSF (header_copy, which the chi-square
            # step gets back, is left without them)
            if lflat_path is not None:
                self.action.args.ccddata.header['LFLATFIL'] = (
                    os.path.basename(lflat_path), 'lenslet flat applied')
                self.action.args.ccddata.header.add_history('Lenslet flat correction applied.')
            for key, card in scbasic.lsf_header_cards(
                    rmat_opt, ifsmode, FLUX_SHAPE_3D[0], calib_dirs,
                    logger=self.logger).items():
                self.action.args.ccddata.header[key] = card

            final_header = scbasic.wcs_header_update(
                data_cube=A_opt,
                input_header=self.action.args.ccddata.header,
                wcs=wcs,
                wave_info=wave_info)

            # L2 cube QC cards (CQ*, QCFLAG; section C of QC_indicators_proposal.md).
            # The forward model uses the cube before the lenslet flat.
            try:
                cq_cards, cq_failed, cq_warned = qc.cube_qc(
                    R_det=R_matrix.T, cube=A_guess_cube, cube_err=A_guess_cube_err,
                    data=data_image, sigma=sigma_image, path='opt',
                    ifsmode=ifsmode, wave_modes=scbasic.SCALES_WAVE_CONFIG_UM,
                    l1_header=self.action.args.ccddata.header, rmat_name=rmat_opt,
                    rmat_path=calib_path+rmat_opt)
                qc.set_cards(self.action.args.ccddata.header, cq_cards)
                self.logger.info(
                    f"Optimal cube QC: {cq_cards['QCFLAG'][0]}"
                    + (f", failed {cq_failed}" if cq_failed else "")
                    + (f", warnings {cq_warned}" if cq_warned else ""))
            except Exception as e:
                self.logger.warning(f"Cube QC cards not written: {e}")
                self.action.args.ccddata.header['QCFLAG'] = ('BAD', 'QC failed to run')

            opt_rslt = CCDData(
                data=A_opt,
                uncertainty=StdDevUncertainty(A_opt_err),
                meta=self.action.args.ccddata.header,
                unit='adu')
            
            # The diagnostic plot is optional: if it cannot find a source
            # (or fails otherwise), warn and still save the extracted cube.
            try:
                fig, axes, info = (
                    scbasic.plot_extracted_cube_diagnostic(
                        cube=A_opt,
                        output_directory=plot_dir,
                        wavelength=None,
                        combine="median",
                        box_size=5,
                        detection_sigma=4.0,
                        min_component_pixels=3,
                        persistence_fraction=0.15,
                        dilation_iterations=1,
                        save_prefix=f"{self.action.args.name}_cube",
                        show=False,
                        # MedRes cubes are small and dominated by thermal
                        # background / column stripes; remove them first.
                        subtract_column_median=ifsmode.startswith("MedRes")))
            except ValueError as err:
                self.logger.warning(
                    f"{filename}: cube diagnostic plot skipped (expected "
                    f"for sky/off-source frames): {err}")

            self.action.args.ccddata.data = A_opt
            self.action.args.ccddata.header.update(final_header)
            self.action.args.ccddata.header['SPECEXT'] = (True, 'Spectral extraction performed')
            self.action.args.ccddata.header['EXTMETH'] = ('OPT', 'Spectral extraction method')
            self.action.args.ccddata.header['WCSUPDAT'] = (True, 'WCS keywords updated')
            self.action.args.ccddata.header['WCSTYPE'] = ('LINEAR', 'WCS transformation type')
            self.action.args.ccddata.header.add_history('Optimal extraction completed.')
            if rmat_opt is not None:
                self.action.args.ccddata.header['EXTFILE'] = (os.path.basename(rmat_opt),'Spectral extraction calibration file')
            scales_fits_writer(ccddata = opt_rslt,
                table=self.action.args.table,
                output_file=self.action.args.name,
                output_dir=self.config.instrument.output_directory,
                suffix="opt_L2")

            scbasic.proctab_update(
                header=self.action.args.ccddata.header,
                output_dir=self.config.instrument.output_directory,
                input_filename=self.action.args.name,
                suffix="_opt_L2",
                frame=None,
                proctab=self.proctab)
            
            self.action.args.ccddata.data = data_image
            self.action.args.ccddata.header = header_copy
            self.action.args.ccddata.uncertainty = sigma_image

            log_string = SpectralExtractOptimal.__module__
            self.action.args.ccddata.header['HISTORY'] = log_string
            self.logger.info(log_string)


        return self.action.args
    # END: class SpectralExtractOptimal()
