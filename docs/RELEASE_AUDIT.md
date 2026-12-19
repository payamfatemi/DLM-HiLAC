# Release audit — candidate, not verified reproduction

The supplied manuscript and source archive were compared on 2026-12-19. Original algorithms and configurations were preserved. No original experimental outputs were fabricated.

## Checks performed
- Seven supplied tests passed using `PYTHONPATH=src python -m pytest -q`.
- Synthetic training (256 steps) and one evaluation episode completed successfully. These are smoke tests, not manuscript experiments.
- Added the missing README.md referenced by pyproject.toml and draft citation metadata based on manuscript authorship. Confirm software contributors before release.

## Author verification required
- Manuscript bandwidth sweep: 2, 4, 6, 8, 10 Mbps; supplied YAML: 10, 25, 50, 75, 100 Mbps.
- Manuscript latency sweep: 10, 20, 30, 40, 50 ms; supplied YAML: 5, 10, 20, 40, 80 ms.
- Storage values use 1024 MB per nominal GB in supplied configuration; confirm units.
- BRPS and LYADRL classes in agents/baselines.py are simplified rule-based adaptations, not trained DDQN/DRL agents. Confirm the provenance of the manuscript comparisons and describe accurately.
- Simulator delay is in seconds; manuscript plots are in milliseconds. Confirm conversion and aggregation against original logs.
- Training config specifies 20,000 steps; manuscript reward chart displays 5,000 indices. Original logs and checkpoint are absent.
- No raw trace, processed trace, original results or trained checkpoint supplied. Obtain authorized data and original run artifacts, verify exact configuration and reproduce results before claiming reproducibility.
- Confirm author rights, license, journal policy, software authorship and metadata. No license selected; no permission to reuse is granted by this draft.

## Metric definitions in supplied code (not independently verified as historical run definitions)
`envs/iot_edge_cloud.py` computes mean freshness of active batches and fraction below target; delay is averaged over executed actions, energy is interval total. `experiments/runner.py` averages recorded interval metrics and runs one episode per configured seed for each scenario. See source for details.
