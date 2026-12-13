"""Exploratory follow-up (December 2026) on previously explored development data only.

Not part of protocol-v1. Nothing here changes a registered estimate. Every entry point reads the input directory
(apc-input/1) through `devdata.load_development`, which reads no field other than the view time of any row at or after
the first assessment block (b9, 2018-11-01T18:00:00Z), so no assessment-block label, weight or feature input is ever
held in memory. See
docs/followup/experiment-plan-2026-12-13.md.
"""
