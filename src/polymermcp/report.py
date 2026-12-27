"""Offline report: no remote assets, scripts or embedded user markup."""

import csv
import io
import json
from html import escape


def render(manifest: dict) -> dict[str, bytes]:
    data = manifest["data"]
    args = data["inputs"]
    fit = data["fit"]
    stream = io.StringIO(newline="")
    columns = ["run_id", "group", "f0", "X", "F", "dF", "predicted", "residual"]
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(fit["points"])

    def val(x):
        return "Unresolved" if x is None else f"{x:.5g}"

    def safe(x):
        return escape(str(x))

    pair = args["pair"]
    dots = "".join(
        f'<rect x="{39 + 280 * r["F"]:.3f}" y="{301 - 280 * r["predicted"]:.3f}" width="6" height="6"/>'
        for r in fit["points"]
    )
    bounds = fit["joint_uncertainty"]["percentiles_95"]
    interval = (
        ""
        if not bounds
        else "<p>Marginal 95% bootstrap ranges: "
        + ", ".join(f"r{i + 1} from {val(b[0])} to {val(b[1])}" for i, b in enumerate(bounds))
        + ".</p>"
    )
    notes = [*fit["warnings"]]
    if len(fit["draws"]) < 100:
        notes.append("Too few bootstrap draws for dependable interval estimates.")
    notes_html = "".join(f"<li>{safe(n.replace('_', ' '))}</li>" for n in notes)
    replay = "polymermcp replay " + data["job_id"] + " --project ."
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Copolymer composition</title>
<style>body{{font:17px/1.45 system-ui;color:#142a38;background:white;max-width:46rem;margin:4vh auto;padding:0 5%;overflow-wrap:anywhere}}h1{{font-size:1.7em}}svg{{display:block;width:100%;max-width:25rem;margin:auto}}code{{font-size:.92em}}pre{{white-space:pre-wrap}}details{{margin:1em 0}}</style>
<h1>Copolymer composition</h1><p>Fit to {safe(args["evidence"])} observations of {safe(pair["m1_id"])} (M1) and {safe(pair["m2_id"])} (M2). Conditions: {safe(args["conditions"])}.</p>
<h2>r1 = {val(fit["r1"])}, r2 = {val(fit["r2"])}</h2><p>Fit status: {safe(fit["status"])}. Closed binary batch with constant terminal ratios. Composition and conversion are mole fractions.</p><ul>{notes_html}</ul>{interval}
<svg viewBox="0 0 350 364" role="img" aria-label="Fitted versus observed cumulative M1 fraction. The diagonal marks perfect agreement."><path d="M42 24V304H322" fill="none" stroke="#283742"/><path d="M42 304L322 24" stroke="#656e76" stroke-dasharray="5 5"/><g fill="#006d78">{dots}</g><g text-anchor="middle" font-size="14"><text x="30" y="319">0</text><text x="30" y="29">1</text><text x="322" y="322">1</text><text x="182" y="349">Observed cumulative M1</text><text transform="translate(17 160) rotate(-90)">Fitted cumulative M1</text></g></svg>
<p>The diagonal shows exact agreement. Group resampling measures sensitivity to the observed runs. It cannot rule out bias or model error.</p>
<details><summary>Diagnostics and joint uncertainty</summary><pre>{safe(json.dumps([fit["diagnostics"], fit["joint_uncertainty"]], indent=2))}</pre></details>
<p>Run from your project directory:</p><code>{safe(replay)}</code></html>"""
    return {
        "manifest.json": json.dumps(
            {**manifest, "replay": replay}, indent=2, allow_nan=False
        ).encode(),
        "points.csv": stream.getvalue().encode(),
        "report.html": page.encode(),
    }
