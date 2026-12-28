"""Offline report: no remote assets, scripts or embedded user markup."""

import csv
import io
import json
from html import escape
from math import isclose


def _bootstrap(fit):
    requested = fit["diagnostics"]["bootstrap_requested"]
    if not requested:
        return "Bootstrap was not requested."
    accepted = len(fit["draws"])
    summary = f"Bootstrap: {accepted} of {requested} draw{'s' if requested != 1 else ''} accepted. "
    bounds = fit["joint_uncertainty"]["percentiles_95"]
    flat = [
        f"r{i}"
        for i, (lo, hi) in enumerate(bounds or [], 1)
        if isclose(lo, hi, abs_tol=1e-8) or f"{lo:.5g}" == f"{hi:.5g}"
    ]
    if flat:
        summary += f"No clear spread in {' or '.join(flat)}. "
    if accepted < 100 or 2 * accepted < requested:
        return summary + "Too few draws for reliable intervals."
    if flat or not bounds or fit["status"] != "ok":
        return summary + "Intervals omitted."
    ranges = ", ".join(f"r{i} from {lo:.5g} to {hi:.5g}" for i, (lo, hi) in enumerate(bounds, 1))
    return summary + f"Marginal 95% bootstrap ranges: {ranges}."


def _chart(points, *, residual_peak=None):
    if residual_peak is not None:
        title = "Residuals by conversion"
        x_label, y_label = "Conversion", "Observed − fitted"
        # Keep zero centered and avoid magnifying floating-point noise in exact fits.
        scales = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)
        limit = next(v for v in scales if v >= residual_peak)
        ticks = (f"+{limit}", "0", f"−{limit}")
        guide = "M76 148H340"
        xy = ((p["X"], 0.5 + p["residual"] / (2 * limit)) for p in points)
    else:
        title = "Fitted vs observed"
        x_label, y_label = "Observed cumulative M1", "Fitted cumulative M1"
        ticks = ("1", "0.5", "0")
        guide = "M76 280L340 16"
        xy = ((p["F"], p["predicted"]) for p in points)
    dots = "".join(
        f'<rect x="{73 + 264 * x:.3f}" y="{277 - 264 * y:.3f}" width="6" height="6"/>'
        for x, y in xy
    )
    return f"""<figure><figcaption>{title}</figcaption>
<svg viewBox="0 0 360 332" role="img" aria-label="{y_label} versus {x_label}, in mole fractions">
<path d="M76 16V280H340 M71 16H76 M71 148H76 M208 280V285 M340 280V285" fill="none" stroke="#283742"/>
<path d="{guide}" stroke="#656e76" stroke-dasharray="5 5"/>
<g fill="#006d78">{dots}</g>
<g text-anchor="end"><text x="67" y="21">{ticks[0]}</text><text x="67" y="153">{ticks[1]}</text><text x="67" y="285">{ticks[2]}</text></g>
<g text-anchor="middle"><text x="76" y="300">0</text><text x="208" y="300">0.5</text><text x="340" y="300">1</text>
<text x="208" y="324">{x_label} (mole fraction)</text>
<text transform="translate(15 148) rotate(-90)">{y_label} (mole fraction)</text></g></svg></figure>"""


def _error(value):
    return "&lt; 0.000001" if 0 < value < 1e-6 else f"{value:.3g}"


def render(manifest: dict) -> dict[str, bytes]:
    data = manifest["data"]
    args = data["inputs"]
    fit = data["fit"]
    points = fit["points"]
    stream = io.StringIO(newline="")
    columns = ["run_id", "group", "f0", "X", "F", "dF", "predicted", "residual"]
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(points)

    def safe(x):
        return escape(str(x))

    pair = args["pair"]
    diag = fit["diagnostics"]
    n, groups = diag["n"], diag["n_groups"]
    counts = f"{n} observation{'s' if n != 1 else ''} in {groups} group{'s' if groups != 1 else ''}"
    if points:
        explanations = {
            "weak_identification": "The data don’t pin down both ratios reliably.",
            "model_mismatch": "Errors are larger than expected. Check the model and measurement uncertainties.",
            "boundary": "A ratio is at or near zero.",
            "bootstrap_incomplete": "Not all requested bootstrap draws were usable.",
        }
        notes = [explanations.get(w, w.replace("_", " ")) for w in fit["warnings"]]
        if fit["status"] == "inconclusive":
            notes.insert(0, "Treat these ratios as exploratory.")
        maximum = max(abs(p["residual"]) for p in points)
        results = f"""<div class="fit"><h2>r1 = {fit["r1"]:.5g}, r2 = {fit["r2"]:.5g}</h2>
<span>Fit status: {safe(fit["status"])}</span></div>
<p>{safe(" ".join(notes))}</p>
<p>{safe(counts)}. RMSE {_error(diag["rmse"])}, maximum absolute error {_error(maximum)} (mole fraction).</p>
<p>{safe(_bootstrap(fit))}</p>
<div class="charts">{_chart(points)}{_chart(points, residual_peak=maximum)}</div>
<p>The dashed lines mark exact agreement. Points can overlap.</p>"""
    else:
        results = f"<h2>The fit did not converge</h2><p>{safe(counts)}. No ratios or fitted points are available.</p>"
    replay = "polymermcp replay " + data["job_id"] + " --project ."
    # Leave raw percentile endpoints in the manifest, even when intervals are withheld.
    joint = fit["joint_uncertainty"]
    details = {"diagnostics": diag, "method": joint["method"], "covariance": joint["covariance"]}
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Copolymer composition</title>
<style>
body{{font:17px/1.45 system-ui;color:#142a38;background:white;max-width:54rem;margin:4vh auto;padding:0 5%;overflow-wrap:anywhere}}
h1{{font-size:1.7em;margin:0}}h2{{margin:0}}p{{margin:.5em 0;text-wrap:pretty}}p:empty{{display:none}}
.fit{{display:flex;flex-wrap:wrap;align-items:baseline;gap:0 1.5em;margin-top:1em}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:1.5em;margin:1.5em 0 1em}}
@media(max-width:48rem){{.charts{{grid-template-columns:1fr}}}}
figure{{margin:0;min-width:0}}figcaption{{font-size:1.12em;font-weight:600;text-align:center}}
svg{{display:block;width:100%;max-width:25rem;margin:.5em auto;fill:currentColor;font-size:14px}}
pre{{font-size:.92em;white-space:pre-wrap}}code{{word-break:keep-all;hyphens:none;font-size:clamp(13px,3.45vw,1em)}}summary{{cursor:pointer;color:#006d78;padding:.75em 0}}
</style>
<h1>Copolymer composition</h1><p>Fit to {safe(args["evidence"])} data for {safe(pair["m1_id"])} (M1) and {safe(pair["m2_id"])} (M2). Conditions: {safe(args["conditions"])}.</p>
{results}
<p>Closed binary batch with constant terminal ratios. Resampling whole groups adds no measurement noise and cannot rule out bias or model error.</p>
<details><summary>Diagnostics and joint uncertainty</summary><pre>{safe(json.dumps(details, indent=2))}</pre></details>
<p>Run from your project directory:</p><pre><code>{safe(replay)}</code></pre></html>"""
    return {
        "manifest.json": json.dumps(
            {**manifest, "replay": replay}, indent=2, allow_nan=False
        ).encode(),
        "points.csv": stream.getvalue().encode(),
        "report.html": page.encode(),
    }
