"""Plain terminal summaries of CLI dispatch results."""

_WARNINGS = {
    "few_bootstrap_draws": "Too few draws for reliable bootstrap intervals.",
    "collapsed_bootstrap": "No clear bootstrap spread. This doesn't establish exact ratios.",
    "weak_identification": "Weak identification: the data do not pin down both ratios.",
    "model_mismatch": "Model mismatch: residuals are larger than expected.",
    "boundary": "A ratio is at or near the zero boundary.",
    "bootstrap_incomplete": "Bootstrap incomplete: not all draws were accepted.",
    "nonconvergence": "The fit did not converge.",
}


def _ratios(result: dict) -> str:
    if result["r1"] is None or result["r2"] is None:
        return "No ratio estimates."
    return f"r1 = {result['r1']:.6g}, r2 = {result['r2']:.6g}"


def _summary(name: str, result: dict) -> list[str]:
    if name == "ingest":
        return [
            f"Rows imported: {result['accepted']}",
            f"Table ID: {result['table_id']}",
            "For kinetic data, use this table ID with fit.",
        ]
    if name == "job" or (name == "fit" and "status" not in result):
        state = result["state"]
        lines = [f"Job {result['job_id']}: {state}.", *result.get("messages", [])]
        if state == "succeeded":
            lines.append("Use result to review the fit.")
        elif name == "fit":
            lines.append("Use job to check the details.")
        return lines
    if name in ("fit", "result"):
        status = result["status"]
        if status == "inconclusive":
            status = "inconclusive (exploratory only)"
        lines = [f"Fit status: {status}. {_ratios(result)}"]
        if name == "fit":
            lines.extend([f"Job ID: {result['job_id']}", "Use result to review diagnostics."])
        elif (d := result.get("diagnostics")) and d["rmse"] is not None:
            evidence = result["inputs"]["evidence"]
            lines.append(f"Cumulative M1 RMSE: {d['rmse']:.4g} ({evidence} data).")
            accepted = d["bootstrap_accepted"]
            lines.append(f"Bootstrap draws accepted: {accepted} of {d['bootstrap_requested']}.")
            if accepted < 100:
                lines.append("Too few draws for dependable intervals.")
        return lines
    if name == "balance":
        verdict = (
            "Consistent within the supplied bounds."
            if result["compatible"]
            else "Outside the supplied bounds. Check feed basis, units and measurement errors."
        )
        return [
            verdict,
            (
                f"M1 balance residual: {result['residual']:.6g}. "
                f"Minimum gap: {result['minimum_gap']:.6g}."
            ),
        ]
    if name == "target":
        return [
            f"Model estimate for initial M1 feed: {result['f0']:.6g} mole fraction.",
            (
                f"At X = {result['X']:.6g}: cumulative M1 {result['F1_cumulative']:.6g}, "
                f"instantaneous M1 {result['F1']:.6g}, remaining feed M1 {result['f1']:.6g}."
            ),
        ]
    if name == "sequences":
        first, second = result["mean_run"]
        return [
            f"Fixed feed model. Mean run lengths: M1 {first:.6g}, M2 {second:.6g} units.",
            "Ordered dyads: " + ", ".join(f"{k}: {v:.5g}" for k, v in result["dyads"].items()),
            "Use --json for transition probabilities and triads.",
        ]
    if name == "moments":
        return [
            f"Mn {result['Mn']:.6g}, Mw {result['Mw']:.6g}, Mz {result['Mz']:.6g} g/mol.",
            f"Dispersity: {result['dispersity']:.6g}.",
        ]
    if name == "timecourse":
        if result["exact"]:
            return [f"Conversion matches the sample at {result['minutes']:.6g} min."]
        return [
            (
                f"Interpolated time: {result['minutes']:.6g} min "
                f"(samples at {result['lower_minutes']:.6g} and {result['upper_minutes']:.6g} min)."
            )
        ]
    if name == "instant":
        return [f"Instantaneous M1 mole fraction: {result['F1']:.6g}"]
    if name in ("predict", "drift"):
        points = [result] if name == "predict" else result["points"]
        lines = ["Predicted M1 mole fractions:"]
        for p in points[:5]:
            lines.append(
                f"X = {p['X']:.6g}: feed {p['f1']:.6g}, instantaneous {p['F1']:.6g}, "
                f"cumulative {p['F1_cumulative']:.6g}"
            )
        if len(points) > 5:
            lines.append(f"Use --json for all {len(points)} points.")
        return lines
    if name == "suggest":
        top = result["ranked"][0]
        lines = [
            f"Top candidate of {len(result['ranked'])}. Review required.",
            f"f0 = {top['f0']}, X = {top['X']}, dF = {top['dF']}",
            f"Predicted cumulative M1 mole fraction: {top['prediction']:.6g}",
        ]
        if top.get("singular"):
            lines.append("Current data cannot resolve both ratios. Information gain unavailable.")
        return lines
    if name == "export" and "report.html" in result["artifacts"]:
        return ["Report exported. Open report.html locally."]
    if name == "replay":
        verdict = "matched" if result["matched"] else "did not match"
        return [f"Replay {verdict} the recorded fit. {_ratios(result)}"]
    return []


def summarize(name: str, data: dict) -> str | None:
    """Return None when the caller should fall back to the original output."""
    if name == "ingest" and "preview" in data and "accepted" in data:
        return (
            f"Dry run. Rows accepted: {data['accepted']} (not saved).\n"
            "To import, omit --dry-run and set --evidence."
        )
    result = data.get("result")
    if not isinstance(result, dict):
        return None
    try:
        lines = _summary(name, result)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not lines:
        return None
    if name in ("result", "predict", "suggest", "export", "replay") and data.get("run_id"):
        lines.append(f"Run ID: {data['run_id']}")
    lines.extend(warning_lines(data.get("warnings", [])))
    return "\n".join(ascii(line)[1:-1] for line in lines)


def warning_lines(codes) -> list[str]:
    return [
        "Warning: " + _WARNINGS.get(code, code.replace("_", " ")) for code in dict.fromkeys(codes)
    ]
