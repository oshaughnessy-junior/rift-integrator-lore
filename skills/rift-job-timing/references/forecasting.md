# Projecting RIFT DAG completion

## Read the workflow and scheduler together

Bind the forecast to the current scheduler, submit host, native DAG arguments, and exact run directory. Inspect active sub-DAGs directly. Parent progress can stay fixed throughout a nested fit. The generated size of a convergence loop is its maximum extent. Budget the remainder of the current round first. Until there is a verified verdict, show separate scenarios for zero, one, or several additional rounds as the observed round times warrant.

Distinguish scheduler job IDs, DAG nodes, procs within a node, and physical likelihood points per proc. Map scheduler identity, cluster and proc, and retry attempt back to the logical DAG node and required proc index. Use DAGMan DONE as the node completion boundary and check any required POST script or validation gate. If native DONE timing is unavailable, use the latest required proc success only when the successful attempt has no additional completion gate and all its required procs are accounted for. Keep partial successes from failed attempts separate from the evidence for a successful retry. Reconcile normal, rotated, and rescue logs against DAGMan completion records. When a rescue file establishes completed work without timestamps, use it for remaining counts and exclude it from completion-rate measurements. Verify expected output files when logs are incomplete.

Where available, collect times for submit, match, transfer in, payload start, transfer out, and success. Check timestamp fields against live ads on the installed Condor version. A running ad can describe a worker still transferring or disconnected. Include evictions, holds, reconnects, and rematches in wall-clock throughput. Execution time can separately help compare scientific cost.

## Match workload and resources before borrowing timings

| Stage | Measurements and matching evidence |
|---|---|
| Ordinary or puff ILE | Points per proc and procs per node, wall time of comparable waves, transfer overhead, and late point groups |
| CIP, PUFF generation, and convergence | Fit and sampler settings, time per round, convergence verdict, worker tails, and the number of additional rounds assumed |
| Final extrinsic ILE | Draw budget and workload per proc, requested resources, actual eligible concurrency, bulk completions, and time to drain |
| Calibration and combine | Payload and draw budget per batch, transfer route, memory and disk, last successful worker, conversion and combine duration, and the final artifact |

Compare the release or commit and container, waveform and modes, sampling and bandwidth, time interpolation and Q pregrid, sampler and adaptation, effective-sample and draw limits, and worker chunk sizes. Compare CPU or GPU mode, GPU model and memory, requested cores, RAM and disk, eligible pools, transport, and concurrency caps. Larger requests in the final likelihood stage can invalidate an early-stage slot count. A different waveform can change worker costs even on the same pool.

## Forecast the remaining dependency chain

Estimate a parallel wave from measured successful throughput at comparable concurrency and allow for its drain. Express work and throughput in the same units. When final-stage allocation is unobserved, use comparable execution duration as a service-time input and show explicit effective-concurrency scenarios. Cap concurrent branches at the shared pool capacity. Give no firm date if a credible slot range is unavailable. When only a handful of jobs gate the next phase, inspect their ages and progress and use comparable tail behavior. A worker median is a weak estimate of a large batch's last completion. Give the ETA after the gate clears if current recovery timing is unknown.

Use long baselines within comparable work and resource groups, with quiet periods included. Whole-run rates help describe historical progress but blend stages and are unreliable for remaining mixed work. Measure from the time the wave became ready until its required nodes were done, including time for ready nodes to be submitted under admission limits. If the ready time is unavailable, label submit-to-DONE as a partial measurement and account separately for possible delays before submission. When modeling delays separately, include each interval once.

Add serial stages and take the maximum across branches that can execute concurrently. For a convergence loop give the assumed round count and the time another round could add. For a final batch state the capacity needed to reproduce an analogue and how lower capacity or stalls change the date. Treat ranges as planning scenarios unless they come from a calibrated predictive distribution.

Report the timestamp and timezone, current blocker, measured rates by phase and their baseline, analogue differences, and finish conditions. Forecast likelihood completion, calibrated artifacts, and scientific readiness separately. When a project tracks historic forecasts, compare projected gates with actual gate times to improve later estimates.
