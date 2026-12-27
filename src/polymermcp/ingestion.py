"""Parse bounded UTF-8 CSV before writing a single project record."""

import csv
import io
import math
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .domain import Identifier, Observation, Pair, Problem

COLUMNS = {
    "iupac_v1": "run_id,group,m1_id,m2_id,conditions,f0,X,F,dF",
    "sec_v1": "sample_id,Mn,Mw,units,method,calibration,standard",
    "dsc_v1": "sample_id,Tg,units,cycle,rate,criterion,history",
    "campaign_v1": "candidate_id,run_id,status,group,factors,responses,units,reason",
}
MAX_BYTES = 4 * 1024**2
ID = TypeAdapter(Identifier)


def number(s: str) -> float:
    x = float(s)
    if not math.isfinite(x):
        raise ValueError("Expected a finite number")
    return x


def measurement(fmt: str, row: dict[str, Any]) -> dict:
    if fmt == "sec_v1":
        factor = {"g/mol": 1, "kg/mol": 1000, "Da": 1, "kDa": 1000}.get(row["units"])
        if not factor or row["calibration"] not in {"conventional", "absolute"}:
            raise ValueError(
                "Use g/mol, kg/mol, Da or kDa and conventional or absolute calibration"
            )
        mn, mw = (number(row[k]) * factor for k in ("Mn", "Mw"))
        if not 0 < mn <= mw or not math.isfinite(mw / mn):
            raise ValueError("Require Mw >= Mn > 0 and finite dispersity")
        return {**row, "Mn": mn, "Mw": mw, "units": "g/mol", "dispersity": mw / mn}
    if fmt == "dsc_v1":
        if row["units"] not in ("K", "degC", "°C") or row["criterion"] not in ("midpoint", "onset"):
            raise ValueError("Use K or degC and midpoint or onset")
        tg = number(row["Tg"]) + (0 if row["units"] == "K" else 273.15)
        rate, cycle = number(row["rate"]), int(row["cycle"])
        if min(tg, cycle, rate) <= 0:
            raise ValueError("Require positive Kelvin, heating rate (K/min) and cycle number")
        return {**row, "Tg": tg, "units": "K", "rate": rate, "cycle": cycle}
    if row["status"] not in {"pending", "failed", "completed", "censored"}:
        raise ValueError("Unknown campaign status")
    if row["status"] == "failed" and not row["reason"]:
        raise ValueError("Include the failure reason")
    if row["status"] == "completed" and not row["responses"]:
        raise ValueError("Include the observed response")
    if row["status"] == "censored" and not row.get("detection_limit"):
        raise ValueError("Include detection_limit for censored observations")
    return row


def parse_csv(raw: bytes, fmt: str, *, standard: bool = False) -> dict:
    if fmt not in COLUMNS or not 0 < len(raw) <= MAX_BYTES or b"\x00" in raw:
        raise Problem(
            "validation", "Choose a supported profile and a nonempty UTF-8 CSV up to 4 MiB"
        )
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        fields = reader.fieldnames or []
        required = set(COLUMNS[fmt].split(","))
        if len(set(fields)) != len(fields) or not required.issubset(fields) or "" in fields:
            raise Problem("validation", "Check duplicate or missing headers: " + COLUMNS[fmt])
        errors: list[str] = []
        rows: list[dict] = []
        context: dict[str, Any] = {"format": fmt}
        seen: dict[str, tuple] = {}
        for line in reader:
            try:
                if None in line or None in line.values():
                    raise ValueError("Column count differs from header")
                row = {k: v.strip() for k, v in line.items()}
                missing = [
                    k for k in sorted(required - {"dF", "responses", "reason"}) if not row[k]
                ]
                if missing:
                    raise ValueError("Missing " + ", ".join(missing))
                for k in required & {"run_id", "group", "candidate_id", "sample_id"}:
                    ID.validate_python(row[k])
                if fmt == "iupac_v1":
                    pair = Pair(m1_id=row["m1_id"], m2_id=row["m2_id"]).model_dump()
                    observation = Observation(
                        run_id=row["run_id"],
                        group=row["group"],
                        f0=number(row["f0"]),
                        X=number(row["X"]),
                        F=number(row["F"]),
                        dF=number(row["dF"]) if row["dF"] else None,
                    )
                    if not rows:
                        context.update(pair=pair, conditions=row["conditions"], standard=standard)
                    if (pair, row["conditions"]) != (context["pair"], context["conditions"]):
                        raise ValueError("Ordered monomers or conditions differ from first run")
                    key = (observation.group, observation.f0)
                    if seen.setdefault(observation.run_id, key) != key:
                        raise ValueError("Group or initial feed changed within a run")
                    rows.append(observation.model_dump())
                else:
                    rows.append(measurement(fmt, row))
            except ValidationError as exc:
                errors.append(f"{reader.line_num}: {exc.errors()[0]['msg']}")
            except (ValueError, OverflowError) as exc:
                errors.append(f"{reader.line_num}: {str(exc)[:120]}")
        if errors:
            raise Problem(
                "validation",
                f"Fix {len(errors)} invalid rows (line numbers include header)",
                errors[:100],
            )
        if not rows:
            raise Problem("validation", "CSV contains no observations")
        return {**context, "rows": rows}
    except (UnicodeDecodeError, csv.Error) as exc:
        raise Problem("validation", "Malformed UTF-8 CSV: " + str(exc)) from exc
