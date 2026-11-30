"""
Class definition for the SCALES Pipeline

The event_table defines the recipes with each type of image having a unique
entry point and trajectory in the table.

The action_planner sets up the parameters for each image type before the event
queue in the KeckDRPFramework gets started.

"""

from keckdrpframework.pipelines.base_pipeline import BasePipeline
from keckdrpframework.models.processing_context import ProcessingContext
from scalesdrp.primitives.scales_file_primitives import *


class Scales_pipeline(BasePipeline):
    """
    Pipeline to process SCALES data

    """
    name = 'SCALES-DRP'

    event_table = {
        # this method is used with the "group" option,
        # to ingest the data without triggering any processing.
        # it is defined lower in this file
        "add_only":                  ("add_to_dataframe_only", None, None),

        # For every file do this
        "next_file":                 ("ingest_file",
                                      "ingest_file_started",
                                      "file_ingested"),
        "file_ingested":             ("action_planner", None, None),
       

        # OBJECT PROCESSING
        "process_object":            ("ProcessObject",
                                      "object_processing_started",
                                      "acn_onef"),
        "acn_onef":                  ("AcnOnef",
                                      "detector_level_correction_started",
                                      "linearity_correct"),
        "linearity_correct":         ("LinearityCorrect",
                                      "non-linearity_correction_started",
                                      "ramp_fit"),
        "ramp_fit":                  ("RampFit",
                                      "science_ramp_fitting",
                                      "dark_flat_correct"),
        "dark_flat_correct":         ("CalibCorrect",
                                      "dark_flat_correction_started",
                                      "spectral_extract_optimal"),
        "spectral_extract_optimal":  ("SpectralExtractOptimal",
                                      "Optimal Extraction started",
                                      "spectral_extract_chi"),
        "spectral_extract_chi":      ("SpectralExtractChi",
                                      "Chi square extraction started",
                                       None),

        "next_file_stop":            ("ingest_file", "file_ingested", None)
    }

    # event_table = scales_event_table

    def __init__(self, context: ProcessingContext):
        """
        Constructor
        """
        BasePipeline.__init__(self, context)
        self.cnt = 0

    def add_to_dataframe_only(self, action, context):
        self.context.pipeline_logger.info("******* ADD to DATAFRAME ONLY: %s" % action.args.name)
        return action.args

    def action_planner(self, action, context):
        try:
            self.context.pipeline_logger.info(
                "******* FILE TYPE DETERMINED AS %s"
                % action.args.imtype
            )

        except (AttributeError, TypeError, ValueError):
            self.context.pipeline_logger.warning(
                "******* FILE TYPE is NOT determined. "
                "No processing is possible."
            )
            return False

        camera = action.args.ccddata.header['CAMERA'].upper()

        self.context.pipeline_logger.info(
            "******* Observing MODE is %s " % camera
        )

        if action.args.in_proctab:
            self.context.pipeline_logger.info(
                "File already in proctab. "
                "Checking requested science products."
            )

        # Process OBJECT frames regardless of their
        # presence in the processing table.
        if "OBJECT" in action.args.imtype:

            object_args = action.args
            object_args.new_type = "MOBJ"
            #object_args.min_files = (
            #    context.config.instrument.object_min_nframes
            #)
            object_args.in_directory = (
                context.config.instrument.output_directory
            )

            self.context.pipeline_logger.info(
                "Pushing process_object event for %s",
                action.args.name
            )

            context.push_event("process_object", object_args)

        return True


if __name__ == "__main__":
    """
    Standalone test
    """
    pass
