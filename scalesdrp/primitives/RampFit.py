from keckdrpframework.primitives.base_primitive import BasePrimitive
from scalesdrp.primitives.scales_file_primitives import scales_fits_writer
import scalesdrp.primitives.fitramp as fitramp
import scalesdrp.primitives.scales_basic as scbasic
import scalesdrp.primitives.qc as qc
import numpy as np
from astropy.io import fits
import time
import os
from scipy import sparse
import scalesdrp.primitives.saturation_correct as saturation_correct
import scalesdrp.primitives.bpm_correction as bpm #bpm correction
from tqdm import tqdm
from astropy.nddata import StdDevUncertainty
from scalesdrp.core.scales_proctab import Proctab
from scalesdrp.core.scales_pkg_resources import get_resource_path
import logging
log = logging.getLogger("SCALES")
pt = Proctab(logger=log)
from multiprocessing import Pool
import matplotlib.pyplot as plt

class RampFit(BasePrimitive):

    """
    This function starts with a linearity corrected cube. Then first perform
        1. Masking the pixels and nesrest neighbours get saturated using the
           saturation map externally provided. You can turn on/off the step using the
           config file. Major module involved is 
           `import scalesdrp.primitives.saturation_correct as saturation_correct`

        2. Ramp fitting:We adopt the ramp fitting method of Brandt et. al. 2024.
           This method perform an optimal fit to a pixel’s count rate nondestructively in the
           presence of both read and photon noise. The method construct a covarience matrix by
           estimating the difference in the read in a ramp, propagation of the read noise,
           photon noise and their corelation. And Performs a generalized least squares fit
           to the differences, using the inverse of the covariance matrix as weights.
           This gives optimal weight to each difference. The jumps are detected iteratively
           checking the goodness of fit at each possible jump location. Major module involved is
           `import scalesdrp.primitives.fitramp as fitramp` and 
           `import scalesdrp.primitives.scales_basic as scbasic`.

        3. Bad pixel correction using existing bad pixel map. You can turn on/off the step using the
           config file.

        Args:
            data_image: The (N,H,W) input ramp cube (linearity corrected).

        Returns:
            A 2D image of ramp fitted slope
            A 2D image of uncetainty of the ramp fitted slope
            A 2D image of best-fit chi-square values of ramp fitting
            A 2D map of Data Quality Flag
    """

    def __init__(self, action, context):
        BasePrimitive.__init__(self, action, context)
        self.logger = context.pipeline_logger

        if not hasattr(self, "proctab") or self.proctab is None:
            self.proctab = Proctab(logger=self.logger if hasattr(self, "logger") else logging.getLogger("SCALES"))

    def _perform(self):
        imtype = self.action.args.ccddata.header['IMTYPE']
        if imtype =='OBJECT':
            total_exptime = self.action.args.ccddata.header['REXPTIME']
            obsmode = self.action.args.ccddata.header['CAMERA']
            det_config = self.action.args.ccddata.header['MCLOCK']
            filename = self.action.args.ccddata.header.get("OFNAME")
            package = __name__.split('.')[0]
            det_config = str(det_config).strip()
            plot_dir = self.config.instrument.plot_directory
            calibfilepath = self.context.calib_file_path
            calib_path = str(get_resource_path(package, calibfilepath))+'/'
            if obsmode =='Im':
                rmat1 = sparse.load_npz(calib_path+self.context.bpmat_img)
                bpm = self.context.bpm_img
                master_bpm = fits.getdata(calib_path+bpm)

                if det_config =='5.0 MHz':  #fast1.0
                    readnoise = self.context.sig_map_img_fast1
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_img_fast1)
                    #bpm = self.context.bpm_img_fast1
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_img_fast1
                    sat_map_file = self.context.sat_map_img_fast1
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

                elif det_config =='9.0 MHz': #fast0.6
                    readnoise = self.context.sig_map_img_fast0p6
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    SIG_map_scaled[np.where(np.isnan(SIG_map_scaled)==True)] = np.nanmedian(SIG_map_scaled)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_img_fast0p6)
                    #bpm = self.context.bpm_img_fast0p6
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_img_fast0p6
                    sat_map_file = self.context.sat_map_img_fast0p6
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

                elif det_config =='20.0 MHz': #slow
                    readnoise = self.context.sig_map_img_slow
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_img_slow)
                    #bpm = self.context.bpm_img_slow
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_img_slow
                    sat_map_file = self.context.sat_map_img_slow
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

                else: #default if MCLCOCK is not one of those specified above
                    readnoise = self.context.sig_map_img_fast0p6
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_img_fast0p6)
                    #bpm = self.context.bpm_img_fast0p6
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_img_fast0p6
                    sat_map_file = self.context.sat_map_img_fast0p6
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

            elif obsmode =='IFS':
                rmat1 = sparse.load_npz(calib_path+self.context.bpmat_ifs)
                bpm = self.context.bpm_ifs
                master_bpm = fits.getdata(calib_path+bpm)

                if det_config =='5.0 MHz':  #fast1.0
                    readnoise = self.context.sig_map_ifs_fast1
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_ifs_fast1)
                    #bpm = self.context.bpm_ifs_fast1
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_ifs_fast1
                    sat_map_file = self.context.sat_map_ifs_fast1
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

                elif det_config =='9.0 MHz': #fast1.0
                    readnoise = self.context.sig_map_ifs_fast0p6
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_ifs_fast0p6)
                    #bpm = self.context.bpm_ifs_fast0p6
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_ifs_fast0p6
                    sat_map_file = self.context.sat_map_ifs_fast0p6
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

                elif det_config =='20.0 MHz': #slow
                    readnoise = self.context.sig_map_ifs_slow
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_ifs_slow)
                    #bpm = self.context.bpm_ifs_slow
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_ifs_slow
                    sat_map_file = self.context.sat_map_ifs_slow
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

                else: #default
                    readnoise = self.context.sig_map_ifs_fast0p6
                    SIG_map_scaled = fits.getdata(calib_path+readnoise)
                    #rmat1 = sparse.load_npz(calib_path+self.context.bpmat_ifs_fast0p6)
                    #bpm = self.context.bpm_ifs_fast0p6
                    #master_bpm = fits.getdata(calib_path+bpm)
                    gain = self.context.gain_ifs_fast0p6
                    sat_map_file = self.context.sat_map_ifs_fast0p6
                    with fits.open(calib_path+sat_map_file) as hdul:
                        sat_map = np.asarray(hdul["SATURATION"].data, dtype=float)

            # Gain (e-/DN): the scalar above, or a map if gain_map_{cam}_{mode} is
            # set in the config. ramp_fit uses it for the photon noise and returns
            # slope and uncertainty in DN/s.
            gain, gain_desc = scbasic.resolve_gain(
                self.config.instrument, calib_path, obsmode, det_config, gain,
                logger=self.logger)
            self.action.args.ccddata.header['HISTORY'] = f'Ramp fit gain: {gain_desc}'

            sci_im_full_original = self.action.args.ccddata.data

            existing_l1_name = scbasic.find_existing_proc_file(
                input_filename=filename,
                suffix="_L1",
                redux_dir=self.config.instrument.output_directory)

            if existing_l1_name is not None:
                l1_path = existing_l1_name
            else:
                l1_path = scbasic.get_l1_path_from_raw(
                    input_filename = filename,
                    output_dir = self.config.instrument.output_directory)

            if self.context.clobber==False:
                if os.path.exists(l1_path):
                    self.logger.info(f"Found existing L1 file: {l1_path}")
                    try:
                        l1_slope, l1_uncert,l1_dq, l1_chisq,l1_header = scbasic.read_existing_l1(l1_path)
                        self.action.args.ccddata.data = l1_slope
                        self.action.args.ccddata.header = l1_header
                        if l1_uncert is not None:
                            self.action.args.ccddata.uncertainty = (StdDevUncertainty(l1_uncert.astype(np.float32)))
                        else:
                            self.action.args.ccddata.uncertainty = None

                        self.action.args.ccddata.dq = l1_dq
                        self.action.args.ccddata.chisq = l1_chisq

                        self.logger.info(f"Reusing existing L1 for {filename}. Skipping raw processing.")
                        return self.action.args

                    except Exception as e:
                        self.logger.warning(
                                    f"Existing L1 file could not be used: {l1_path}. "
                                    f"Reason: {e}. Reprocessing from raw file.")
            
            # for the QC cards (section D of QC_indicators_proposal.md)
            quality_map = good_read_mask = final_reset = chisq = None
            n_reads = 1 if sci_im_full_original.ndim == 2 else sci_im_full_original.shape[0]

            if sci_im_full_original.ndim ==2:
                final_slope = sci_im_full_original
                uncert = scbasic.estimate_uncert_single_read(
                    image_dn=final_slope,
                    readnoise_map_dn=SIG_map_scaled,
                    gain=gain)        # DN

                self.action.args.ccddata.dq = None
                self.action.args.ccddata.chisq = None

            elif sci_im_full_original.ndim ==3:
                if self.config.instrument.apply_sat_mask == True:
                    self.logger.info("+++++++++++ Masking saturated neighbours started +++++++++++")
                    quality_map, good_read_mask = saturation_correct.make_ramp_quality_mask(
                        sci_im_full_original,
                        sat_map,
                        bpm=master_bpm,
                        neighbor_radius=1)
                    self.action.args.ccddata.dq = quality_map.astype(np.uint32)
                    
                    fig, ax = scbasic.plot_good_reads_for_ramp_fitting(
                        good_read_mask=good_read_mask,
                        output_dir=plot_dir,
                        save_prefix=f"{self.action.args.name}_ramp",
                        skip_initial_reads=0,
                        show=False)
                    plt.close(fig)

                    #fullwell_fraction = qc.calculate_fullwell_fraction(
                    #    raw_cube=raw_before_linearity,
                    #    sat_map=sat_map,
                    #    pedestal=pedestal)

                    #linearity_qc = qc.update_linearity_improvement_header(
                    #    header=self.action.args.ccddata.header,
                    #    raw_cube=raw_before_linearity,
                    #    corrected_cube=corrected_cube,
                    #    fullwell_fraction=fullwell_fraction,
                    #    good_read_mask=good_read_mask,
                    #    bpm=master_bpm,
                    #    linearity_file=lin_coeff,
                    #    reference_range=(0.10, 0.30),
                    #    assessment_range=(0.60, 0.90),
                    #    min_pairs=3,
                    #    tolerance=0.01,
                    #    min_assessed_pixels=100,
                    #    border=4,
                    #    block_rows=32,
                    #    print_summary=False)
                    self.action.args.ccddata.header['SATCORR'] = (True,'Saturation mask correction applied')
                    self.action.args.ccddata.header['SATFILE'] = (os.path.basename(sat_map_file),'Saturation map used')
                    self.action.args.ccddata.header.add_history('Saturation mask applied.')
                    self.logger.info("+++++++++++ ramp fitting started +++++++++++")
                    final_slope,final_reset,uncert,chisq = scbasic.ramp_fit(
                        sci_im_full_original,
                        total_exptime,
                        SIG_map_scaled,
                        group_dq = good_read_mask,
                        gain = gain)      # slope, uncert in DN/s; reset in DN

                elif self.config.instrument.apply_sat_mask == False:

                    self.action.args.ccddata.dq = None
                    self.action.args.ccddata.header['SATCORR'] = (False,'Saturation mask correction applied')
                    self.action.args.ccddata.header['SATFILE'] = ('NONE','Saturation map used')
                    
                    self.logger.info("+++++++++++ ramp fitting started +++++++++++")
                    final_slope,final_reset,uncert,chisq = scbasic.ramp_fit(
                        sci_im_full_original,
                        total_exptime,
                        SIG_map_scaled,
                        group_dq = None,
                        gain = gain)      # slope, uncert in DN/s; reset in DN

                self.action.args.ccddata.header['RNFILE'] = (os.path.basename(readnoise),'Readnoise map used')
                info = scbasic.RAMP_FIT_LAST_INFO
                self.logger.info(f"Ramp fit: OLS fallback for {100 * info.get('ols_frac', np.nan):.3f}% of pixels")
                self.action.args.ccddata.header.add_history('Ramp fitting completed.')
                #print('NaNs in the slope data=',np.isnan(final_slope).sum())
                self.action.args.ccddata.chisq = chisq

            if self.config.instrument.apply_bpm == True:
                self.logger.info("+++++++++++ Bad pixel correction started +++++++++++")
                final_ramp1 = rmat1*np.matrix(final_slope.flatten().reshape([np.prod(final_slope.shape),1]))
                final_ramp = np.array(final_ramp1).reshape(final_slope.shape)

                final_ramp1_uncert = rmat1*np.matrix(uncert.flatten().reshape([np.prod(uncert.shape),1]))
                final_uncert = np.array(final_ramp1_uncert).reshape(uncert.shape)
                self.action.args.ccddata.header['BPMCORR'] = (True,'Bad pixel map applied')
                self.action.args.ccddata.header['BPMFILE'] = (os.path.basename(bpm),'Bad pixel map used')
                self.action.args.ccddata.header.add_history('Bad pixel correction applied.')
                self.logger.info("+++++++++++ Bad pixel correction completed +++++++++++")
                plot_path = scbasic.plot_bad_pixel_correction_comparison(
                    slope_before=final_slope,
                    slope_after=final_ramp,
                    output_dir=plot_dir,
                    filename=f"{self.action.args.name}_bpm_comp.png",
                    title="SCALES — Bad-Pixel Correction",
                    unit="DN/s",
                    show=False)
            else:
                self.logger.info("+++++++++++ Bad pixel correction is turned off +++++++++++")
                final_ramp = final_slope
                final_uncert = uncert
                self.action.args.ccddata.header['BPMCORR'] = (False,'Bad pixel map applied')
                self.action.args.ccddata.header['BPMFILE'] = ('NONE','Bad pixel map used')
            
            #print('NaNs in the bpm corrected slope data=',np.isnan(final_ramp).sum())

            self.action.args.ccddata.data = final_ramp
            self.action.args.ccddata.uncertainty = final_uncert

            # L1 ramp-fit QC cards (RQ*, QCFLAG)
            try:
                rq_cards, rq_failed, rq_warned = qc.ramp_qc(
                    final_ramp, n_reads=n_reads, chisq=chisq,
                    info=scbasic.RAMP_FIT_LAST_INFO if n_reads > 1 else None,
                    dq=quality_map,
                    n_good_reads=(good_read_mask.sum(axis=0)
                                  if good_read_mask is not None else None),
                    pedestal=final_reset,
                    sat_applied=bool(self.config.instrument.apply_sat_mask) and n_reads > 1,
                    bpm_applied=bool(self.config.instrument.apply_bpm),
                    lin_applied=getattr(self.config.instrument, 'do_linearity', None),
                    bpm=master_bpm)
                qc.set_cards(self.action.args.ccddata.header, rq_cards)
                self.logger.info(
                    f"L1 QC: {rq_cards['QCFLAG'][0]}"
                    + (f", failed {rq_failed}" if rq_failed else "")
                    + (f", warnings {rq_warned}" if rq_warned else ""))
            except Exception as e:
                self.logger.warning(f"L1 QC cards not written: {e}")
                self.action.args.ccddata.header['QCFLAG'] = ('BAD', 'QC failed to run')

                # Single-fit recovery diagnostics (before interpolation).
        # RF-03/RF-04 scientific verification is performed independently.
            if n_reads > 1:
                try:
                    info = scbasic.RAMP_FIT_LAST_INFO
                    shape = final_ramp.shape
                    active = np.zeros(shape, dtype=bool)
                    active[4:-4, 4:-4] = True
                    n_active = int(active.sum())
                    if not n_active:
                        raise ValueError("No active detector pixels")

                    def diagnostic_mask(key):
                        mask = np.asarray(info[key], dtype=bool)
                        if mask.shape != shape:
                            raise ValueError(f"Invalid diagnostic shape: {key}")
                        return mask

                    failed = diagnostic_mask("failed_mask")
                    no_pairs = diagnostic_mask("no_valid_pairs")
                    emptied = diagnostic_mask("jump_emptied")
                    jump_failed = diagnostic_mask("jump_failed")
                    n_failed = int(np.count_nonzero(active & failed))
                    n_no_pairs = int(np.count_nonzero(active & no_pairs))
                    n_with_pairs = int(np.count_nonzero(active & failed & ~no_pairs))
                    n_corrected = int(np.count_nonzero(active & failed & corrected_mask))
                    recovery_cards = {
                        "RQNACT": (n_active, "Active pixels, excluding reference border"),
                        "RQNFIT": (n_active - n_failed, "Successful original ramp fits"),
                        "RQFITFR": (1.0 - n_failed / n_active, "Successful original fit fraction"),
                        "RQNFAIL": (n_failed, "Failed original ramp fits"),
                        "RQFAILFR": (n_failed / n_active, "Failed original fit fraction"),
                        "RQNNPAIR": (n_no_pairs, "Pixels without valid input read pairs"),
                        "RQFPAIR": (n_with_pairs, "Failed fits despite valid input pairs"),
                        "RQJEMPTY": (int(np.count_nonzero(active & emptied)), "Pixels with all pairs rejected by jumps"),
                        "RQJFAIL": (int(np.count_nonzero(active & jump_failed)), "Pixels with jump detection exceptions"),
                        "RQNCORR": (n_corrected, "Failed slope pixels interpolated"),
                        "RQNCLEFT": (n_failed - n_corrected, "Failed slopes not locally interpolated"),
                    }
                    qc.set_cards(self.action.args.ccddata.header, recovery_cards)
                except Exception as e:
                    self.logger.warning(f"Ramp recovery QC cards not written: {e}")

            log_string = RampFit.__module__
            self.action.args.ccddata.header['HISTORY'] = log_string
            self.logger.info(log_string)
        else:
            self.logger.info("+++++++++++ No science files detected to process +++++++++++")
        return self.action.args
    # END: class RampFit()
