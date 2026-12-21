"""
pipeline/09_report
========================
Step 11.4: Quality Report generation.

Produces a self-contained HTML quality report (and optional PDF) that
combines pipeline figures, QC summaries, reflectance/VI statistics,
and ortho-comparison results into a single human-readable document.

Provides
--------
``report_builder``
    ReportData              : frozen dataclass holding all report inputs.
    collect_report_data     : scan results directory and assemble ReportData.
    generate_quality_report : render HTML (+ optional PDF) from ReportData.
"""

from pipeline.report.report_builder import (
    ReportData,
    collect_report_data,
    generate_quality_report,
)

__all__ = [
    "ReportData",
    "collect_report_data",
    "generate_quality_report",
]
