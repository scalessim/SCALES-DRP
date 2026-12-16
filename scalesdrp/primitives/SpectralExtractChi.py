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
from scipy.optimize import lsq_linear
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

class SpectralExtractChi(BasePrimitive):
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
            det_config = self.action.args.ccddata.header['MCLOCK']
            package = __name__.split('.')[0]
            det_config = str(det_config).strip()
            modslnam = self.action.args.ccddata.header['MODSLNAM']
            dsprsnam = self.action.args.ccddata.header['DSPRSNAM']
            filter = self.action.args.ccddata.header['FILTER']
            filename = self.action.args.ccddata.header.get("OFNAME")
            ifsmode = scbasic.ifsmode_from_header(
                self.action.args.ccddata.header, self.logger, filename)

            if det_config =='5.0 MHz':  #fast1.0
                readnoise = fits.getdata(calib_path+self.context.sig_map_ifs_fast1)

            elif det_config =='9.0 MHz': #fast1.0
                readnoise  = fits.getdata(calib_path+self.context.sig_map_ifs_fast0p6)

            elif det_config =='20.0 MHz': #slow
                readnoise = fits.getdata(calib_path+self.context.sig_map_ifs_slow)

            else: #default
                readnoise = fits.getdata(calib_path+self.context.sig_map_ifs_fast0p6)

            sigma_image = self.action.args.ccddata.uncertainty
            # L1 UNCERT already includes read + photon noise, so its square is
            # the total per-pixel variance; nothing else is added downstream.
            var_total_vector = (sigma_image.array.flatten().astype(np.float64))**2
            GAIN = 1.0#self.action.args.ccddata.header['GAIN']
            data_image = self.action.args.ccddata.data
            data_vector_d = data_image.flatten().astype(np.float64)

            if ifsmode is None:
                self.logger.info(
                    "IFSMODE is None (unknown or unsupported configuration). "
                    "Skipping spectral extraction.")
                return self.action.args

            elif ifsmode=='LowRes-K':
                rmat_opt = self.context.OPT_rmat_LowRes_K
                rmat_chi = self.context.C2_rmat_LowRes_K
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-L':
                rmat_opt = self.context.OPT_rmat_LowRes_L
                rmat_chi = self.context.C2_rmat_LowRes_L
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-M':
                rmat_chi = self.context.C2_rmat_LowRes_M
                rmat_opt = self.context.OPT_rmat_LowRes_M
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-KLM':
                rmat_opt = self.context.OPT_rmat_LowRes_KLM
                rmat_chi = self.context.C2_rmat_LowRes_KLM
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-KL':
                rmat_opt = self.context.OPT_rmat_LowRes_KL
                rmat_chi = self.context.C2_rmat_LowRes_KL
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='LowRes-Ls':
                rmat_opt = self.context.OPT_rmat_LowRes_Ls
                rmat_chi = self.context.C2_rmat_LowRes_Ls
                lenslet_grid = self.context.lowres_lenslet_grid
            elif ifsmode=='MedRes-K':
                rmat_opt = self.context.OPT_rmat_MedRes_K
                rmat_chi = self.context.C2_rmat_MedRes_K
                lenslet_grid = self.context.medres_lenslet_grid
            elif ifsmode=='MedRes-L':
                rmat_opt = self.context.OPT_rmat_MedRes_L
                rmat_chi =self.context.C2_rmat_MedRes_L
                lenslet_grid = self.context.medres_lenslet_grid
            elif ifsmode=='MedRes-M':
                rmat_opt =self.context.OPT_rmat_MedRes_M
                rmat_chi = self.context.C2_rmat_MedRes_M
                lenslet_grid = self.context.medres_lenslet_grid

            # Cube shape (nlam, ny, nx) comes from the rectmats themselves:
            # stored in them if written by save_rectmat, otherwise nlam is
            # derived from their size and the lenslet grid.
            R_for_extract, FLUX_SHAPE_3D = scbasic.load_rectmat(
                calib_path+rmat_chi, lenslet_grid=lenslet_grid)
            R_matrix, opt_shape = scbasic.load_rectmat(
                calib_path+rmat_opt, lenslet_grid=lenslet_grid)
            if opt_shape != FLUX_SHAPE_3D:
                raise ValueError(
                    f"{rmat_opt} implies cube shape {opt_shape} but {rmat_chi} "
                    f"implies {FLUX_SHAPE_3D}; the OPT and C2 rectmats must "
                    f"come from the same calibration.")
            self.logger.info(f"Cube shape {FLUX_SHAPE_3D} from {rmat_chi}")

            existing_l1_name = scbasic.find_existing_proc_file(
                input_filename=filename,
                suffix="_chi_L2",
                redux_dir=self.config.instrument.output_directory)

            if existing_l1_name is not None:
                l1_path = os.path.join(
                    self.config.instrument.output_directory,
                    os.path.basename(existing_l1_name))
            else:
                l1_path = scbasic.get_l2_path_from_raw(
                    suffix = "_chi_L2",
                    input_filename = filename,
                    output_dir = self.config.instrument.output_directory)

            if self.config.instrument.clobber==False:
                if os.path.exists(l1_path):
                    self.logger.info(f"Found existing L2 file: {l1_path}")
                    try:
                        l1_slope, l1_uncert, l1_header = scbasic.read_existing_l2(l1_path)
                        self.action.args.ccddata.data = l1_slope
                        self.action.args.ccddata.header = l1_header
                        self.action.args.ccddata.uncertainty = StdDevUncertainty(l1_uncert)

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

            if self.config.instrument.do_chi2_full == True:

                A_guess_vector = A_guess_cube.flatten()
                A_opt = A_guess_cube.reshape(FLUX_SHAPE_3D)
                A_opt_err = A_guess_cube_err.reshape(FLUX_SHAPE_3D)

                A_optimal_nnls, lsq_diag = scbasic.solve_weighted_lsq_per_lenslet(
                    R_for_extract,
                    data_vector_d,
                    var_total_vector,
                    A_guess_vector,
                    FLUX_SHAPE_3D,
                    return_diagnostics=True,
                    logger=self.logger)

                Amp_chi_square = A_optimal_nnls.reshape(FLUX_SHAPE_3D)

                cov_result = scbasic.calculate_lsq_covariance_per_lenslet(
                    R_matrix=R_for_extract,
                    variance_vector=var_total_vector,
                    flux_shape_3d=FLUX_SHAPE_3D,
                    data_vector=data_vector_d,
                    rcond=1e-10,
                    logger=self.logger)

                Amp_chi_square_err = cov_result["uncertainty"]

                # L2 cube QC cards (CQ*, QCFLAG; section C of QC_indicators_proposal.md).
                # The forward model uses the cube before the lenslet flat.
                try:
                    cq_cards, cq_failed, cq_warned = qc.cube_qc(
                        R_det=R_for_extract, cube=Amp_chi_square,
                        cube_err=Amp_chi_square_err,
                        data=data_vector_d, sigma=np.sqrt(var_total_vector), path='chi',
                        ifsmode=ifsmode, wave_modes=scbasic.SCALES_WAVE_CONFIG_UM,
                        l1_header=self.action.args.ccddata.header, rmat_name=rmat_chi, rmat_path=calib_path+rmat_chi,
                        lsq_diag=lsq_diag)
                except Exception as e:
                    self.logger.warning(f"Cube QC cards not computed: {e}")
                    cq_cards = None

                if self.config.instrument.apply_lens_flat == True:

                    # lenslet flat made by scales_calib_sa for the C2 rectmat (or, for
                    # a shifted rectmat, the unshifted one): output dir, then calib
                    norm_flatlens, norm_flatlens_uncert, lflat_path = \
                        scbasic.load_lenslet_flat_for_rectmat(
                            rmat_chi, ifsmode, FLUX_SHAPE_3D,
                            [self.config.instrument.output_directory, calib_path],
                            per_channel=bool(getattr(self.config.instrument,
                                                     'lens_flat_per_channel', False)),
                            logger=self.logger)
                    if lflat_path is not None:
                        self.action.args.ccddata.header['LFLATFIL'] = (
                            os.path.basename(lflat_path), 'lenslet flat applied')
                    Amp_chi_square, Amp_chi_square_err = scbasic.apply_flatlens(
                        Amp_chi_square,
                        Amp_chi_square_err,
                        norm_flatlens,
                        norm_flatlens_uncert,
                        imtype='FLATLENS')

                wcs, wave_info = scbasic.create_scales_wcs(
                    cube_shape=Amp_chi_square.shape,
                    header=self.action.args.ccddata.header)

                final_header = scbasic.wcs_header_update(
                    data_cube=Amp_chi_square,
                    input_header=self.action.args.ccddata.header,
                    wcs=wcs,
                    wave_info=wave_info)

                if cq_cards is not None:
                    qc.set_cards(self.action.args.ccddata.header, cq_cards)
                    self.logger.info(
                        f"Chi-square cube QC: {cq_cards['QCFLAG'][0]}"
                        + (f", failed {cq_failed}" if cq_failed else "")
                        + (f", warnings {cq_warned}" if cq_warned else ""))
                else:
                    self.action.args.ccddata.header['QCFLAG'] = ('BAD', 'QC failed to run')

                self.action.args.ccddata.header['SPECEXT'] = (True, 'Spectral extraction performed')
                self.action.args.ccddata.header['EXTMETH'] = ('CHI2', 'Spectral extraction method')
                self.action.args.ccddata.header['WCSUPDAT'] = (True, 'WCS keywords updated')
                self.action.args.ccddata.header['WCSTYPE'] = ('LINEAR', 'WCS transformation type')
                self.action.args.ccddata.header.add_history('Chi-square based extraction completed.')
                if rmat_chi is not None:
                    self.action.args.ccddata.header['EXTFILE'] = (os.path.basename(rmat_chi),'Spectral extraction calibration file')

                chi_rslt = CCDData(
                    data=Amp_chi_square,
                    uncertainty=StdDevUncertainty(Amp_chi_square_err),
                    meta=self.action.args.ccddata.header,
                    unit='adu')

                scales_fits_writer(ccddata = chi_rslt,
                    table=self.action.args.table,
                    output_file=self.action.args.name,
                    output_dir=self.config.instrument.output_directory,
                    suffix="chi_L2")

                scbasic.proctab_update(
                    header=self.action.args.ccddata.header,
                    output_dir=self.config.instrument.output_directory,
                    input_filename=self.action.args.name,
                    suffix="_chi_L2",
                    frame=None,
                    proctab=self.proctab)


            log_string = SpectralExtractChi.__module__
            self.action.args.ccddata.header['HISTORY'] = log_string
            self.logger.info(log_string)


        return self.action.args
    # END: class SpectralExtractChi()
