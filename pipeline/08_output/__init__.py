"""
pipeline/08_output
========================
Step 8: Final result assembly and export.

Provides
--------
Assembler (``assembler``)
    assemble_output_b          : merge reflectance B + VI B + QC.
    assemble_output_c          : merge reflectance C + VI C + image QC.
    assemble_output_d          : merge reflectance D + VI D + QC.
    export_csv                 : save DataFrame to CSV.
    export_geopackage          : save DataFrame + geometry to GeoPackage.
    assemble_and_export_all    : high-level all-in-one export.

Run Logger (``run_logger``)
    PipelineRunLog             : structured pipeline execution logger.
    StepRecord                 : single step execution record.
"""

from pipeline.output.assembler import (
    assemble_and_export_all,
    assemble_output_b,
    assemble_output_c,
    assemble_output_d,
    export_csv,
    export_geopackage,
)
from pipeline.output.run_logger import (
    PipelineRunLog,
    StepRecord,
)

__all__ = [
    "assemble_output_b",
    "assemble_output_c",
    "assemble_output_d",
    "export_csv",
    "export_geopackage",
    "assemble_and_export_all",
    "PipelineRunLog",
    "StepRecord",
]
