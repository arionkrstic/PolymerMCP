# Changelog

## Unreleased

- Check rounded material balances, solve for initial feed, estimate sequence statistics, calculate molar mass averages and interpolate times from conversion samples. These calculations work without a saved project in Python and the CLI and are available over MCP.

- Find past imports and fits with `history`, replay and compare related fits with `compare`, and test predictions against whole groups with `holdout`.
- Save a report directly from `demo --out`. Inspect residuals by conversion and see why a bootstrap interval was withheld.
- Check table coverage and weighting with `describe`, `poly_describe` and `poly_history`. MCP reports the invalid field without repeating private values.
- Rank the next measurement using all accepted bootstrap draws. Reject oversized calculations explicitly instead of silently keeping only the first 100.
- Keep exported reports separate from the project database and handle Unicode destinations on Windows.
- Clearer terminal summaries and CSV errors, stronger checks on campaign reservations, screening splits and recovery of interrupted jobs.

- Local CLI, Python functions and stdio tools for terminal-model analysis, diagnostics, experiment ranking and replay.
- Validated CSV profiles, immutable project revisions, backup and restore, scoped artifacts and durable fit jobs.
- Native packaging checks, offline examples and a managed updater under test.

## Roadmap and limitations

Before a preview: independent scientific and update review, redistribution audit for every platform bundle, verified publisher and clean-install tests. Then prioritize persisted endpoint campaigns and screen registries, external holdouts with authorized measurements, verified optional BayBE integration and bounded simulations. No quantitative physical-property, reaction time, molecular mass or synthesis-success claim follows from the fitted ratios.
