"""The performance harness: workloads, the benchmark and the output equivalence check.

    python -m tools.perf.bench --label before          # time every workload, stage by stage
    python -m tools.perf.bench --compare before after  # the same table, before against after
    python -m tools.perf.equivalence --record DIR      # the outputs of every workload, kept
    python -m tools.perf.equivalence --compare DIR     # the outputs now, sample for sample against DIR

Nothing here runs in the application. The workloads are tiny synthetic models
(and the real models of a models folder when one is given), on the 6 second test clip or a
generated song, through the same ``run_separation`` and ``run_audio_tool`` the window calls.
"""
