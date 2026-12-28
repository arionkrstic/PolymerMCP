"""Keep uncertainty guidance consistent without changing pinned scientific results."""


def fit_warnings(fit: dict) -> list[str]:
    # Keep stored fits replayable. Flag limits at the presentation boundary, including MCP.
    warnings = list(fit["warnings"])
    accepted = len(fit["draws"])
    requested = fit["diagnostics"]["bootstrap_requested"]
    if requested and (accepted < 100 or 2 * accepted < requested):
        warnings.append("few_bootstrap_draws")
    bounds = fit["joint_uncertainty"]["percentiles_95"]
    if any(hi - lo <= 1e-8 or f"{lo:.5g}" == f"{hi:.5g}" for lo, hi in bounds or []):
        warnings.append("collapsed_bootstrap")
    return warnings
