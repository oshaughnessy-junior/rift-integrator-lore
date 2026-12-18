---
name: rift-job-timing
description: Forecast RIFT and IR1 completion from DAGMan history, queue state, and comparable phases. Use for ETA updates and stalled-workflow diagnosis across heterogeneous ILE, CIP, GPU or CPU pools, and calibration.
---

# Forecast a RIFT workflow finish

1. Identify the current parent, submit host, run directory, and live nested DAGs. Check native metrics, event history, worker ads, rescue records, and final files. Mark inaccessible queues as unknown. Use the [forecasting guide](references/forecasting.md) for timing and job accounting.
2. Lay out the remaining dependency chain. Separate main and puff likelihood waves, fits and convergence tests, final extrinsic ILE, conversion, calibration, and combine. Identify any outstanding job or convergence decision blocking the next stage.
3. Measure batch wall time and throughput over the longest comparable windows. Include admission from ready to submitted, matching, transfer, execution, retries, and the tail through verified node completion. Match the pinned code, science settings, and actual resource eligibility before borrowing an analogue. Use conditional estimates when comparable measurements are unavailable.
4. Sum serial stages and take the maximum across parallel branches. Give the assumptions about convergence rounds and resource allocation that can move the forecast. Avoid extrapolating whole-DAG jobs per day into a later phase with a different workload.
5. Report timestamped status and ETAs per run. Distinguish likelihood finish, calibrated artifact availability, and scientific validation. Verify scheduler completion and the expected artifact before calling a run complete.

An ETA or status request covers observation. Obtain separate authorization for scheduler changes.
