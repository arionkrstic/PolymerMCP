"""Parse bounded UTF-8 CSV before writing a single project record."""

import csv
import io
import math
from decimal import Decimal, InvalidOperation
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


def observation_number(row: dict[str, str], field: str) -> float:
    try:
        value = number(row[field])
        # Rounding to an inclusive endpoint can hide an out-of-range CSV fraction.
        if field not in ("f0", "F") or value not in (0, 1):
            return value
        exact = Decimal(row[field])
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"{field}: Expected a finite number") from exc
    if not 0 <= exact <= 1:
        raise ValueError(f"{field}: Expected a fraction between 0 and 1")
    return value


def measurement(fmt: str, row: dict[str, Any]) -> dict:
    if fmt == "sec_v1":
        factor = {"g/mol": 1, "kg/mol": 1000, "Da": 1, "kDa": 1000}.get(row["units"])
        if not factor or row["calibration"] not in {"conventional", "absolute"}:
            raise ValueError(
                "Use g/mol, kg/mol, Da or kDa and conventional or absolute calibration"
            )
        mn, mw = (observation_number(row, k) * factor for k in ("Mn", "Mw"))
        if not 0 < mn <= mw or not math.isfinite(mw / mn):
            raise ValueError("Require Mw >= Mn > 0 and finite dispersity")
        return {**row, "Mn": mn, "Mw": mw, "units": "g/mol", "dispersity": mw / mn}
    if fmt == "dsc_v1":
        if row["units"] not in ("K", "degC", "°C") or row["criterion"] not in ("midpoint", "onset"):
            raise ValueError("Use K or degC and midpoint or onset")
        tg = observation_number(row, "Tg") + (0 if row["units"] == "K" else 273.15)
        rate = observation_number(row, "rate")
        try:
            cycle = int(row["cycle"])
        except ValueError:
            raise ValueError("cycle: Expected a positive integer") from None
        if cycle <= 0:
            raise ValueError("cycle: Expected a positive integer")
        if tg <= 0:
            raise ValueError("Tg: Use a temperature above 0 K")
        if rate <= 0:
            raise ValueError("rate: Use a positive heating rate in K/min")
        return {**row, "Tg": tg, "units": "K", "rate": rate, "cycle": cycle}
    if row["status"] not in {"pending", "failed", "completed", "censored"}:
        raise ValueError("status: Use pending, failed, completed or censored")
    if row["status"] == "failed" and not row["reason"]:
        raise ValueError("Include the failure reason")
    if row["status"] == "completed" and not row["responses"]:
        raise ValueError("Include the observed response")
    if row["status"] == "censored" and not row.get("detection_limit"):
        raise ValueError("Include detection_limit for censored observations")
    return row


# Preserve named diagnostics for known labels without printing arbitrary CSV headers.
_HEADER_LABELS = {name for header in COLUMNS.values() for name in header.split(",")} | {
    "detection_limit",
    "unit",
    "dispersity",
    "Mn_units",
    "Mw_units",
    "Tg_units",
    "rate_units",
}


def _check_header(fields: list[str], fmt: str, required: set[str]) -> None:
    allowed = required | ({"detection_limit"} if fmt == "campaign_v1" else set())
    missing = sorted(required.difference(fields))
    detail = "1: Duplicate or missing headers"
    positions: dict[str, int] = {}
    unexpected = None
    for i, name in enumerate(fields, 1):
        if name in positions:
            label = f" {name}" if name in allowed else ""
            message = f"Duplicate header{label} in columns {positions[name]} and {i}."
            message += " Use each header once."
            if missing:
                message += " Missing: " + ", ".join(missing)
            raise Problem("validation", message, [detail])
        positions[name] = i
        if name not in allowed and unexpected is None:
            unexpected = name

    if len(fields) == 1 and any(d in fields[0] for d in (";", "\t", "|")):
        message = "Use commas between columns: " + COLUMNS[fmt]
    elif missing:
        message = "Missing: " + ", ".join(missing) + ". Match header spelling and case."
        if unexpected is not None:
            message = f"Check column {positions[unexpected]}. " + message
    elif "" in positions:
        message = f"Check the empty header in column {positions['']}. Look for an extra comma."
    elif unexpected is not None:
        label = f" {unexpected!r}" if unexpected.removeprefix(" ") in _HEADER_LABELS else ""
        detail = f"1: Unexpected column{label} for {fmt}"
        message = f"Check column {positions[unexpected]} against the {fmt} template."
    else:
        return
    raise Problem("validation", message, [detail])


def parse_csv(raw: bytes, fmt: str, *, standard: bool = False) -> dict:
    if fmt not in COLUMNS or not 0 < len(raw) <= MAX_BYTES or b"\x00" in raw:
        raise Problem(
            "validation", "Choose a supported profile and a nonempty UTF-8 CSV up to 4 MiB"
        )
    errors: list[str] = []
    start = 1
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        fields = next(reader, [])
        required = set(COLUMNS[fmt].split(","))
        _check_header(fields, fmt, required)
        rows: list[dict] = []
        context: dict[str, Any] = {"format": fmt}
        seen: dict[str, tuple] = {}
        aliquots: dict[tuple[str, float], int] = {}
        campaign_runs: dict[str, int] = {}
        while True:
            # csv.reader counts physical lines consumed, including quoted newlines.
            start = reader.line_num + 1
            values = next(reader, None)
            if values is None:
                break
            if not values:
                continue
            try:
                if len(values) != len(fields):
                    hint = (
                        "Quote text containing commas and use a period for decimals."
                        if len(values) > len(fields)
                        else "Check for missing commas."
                    )
                    raise ValueError(f"Expected {len(fields)} columns, found {len(values)}. {hint}")
                row = {k: v.strip() for k, v in zip(fields, values, strict=True)}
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
                        f0=observation_number(row, "f0"),
                        X=observation_number(row, "X"),
                        F=observation_number(row, "F"),
                        dF=observation_number(row, "dF") if row["dF"] else None,
                    )
                    if not rows:
                        context.update(pair=pair, conditions=row["conditions"], standard=standard)
                    if (pair, row["conditions"]) != (context["pair"], context["conditions"]):
                        raise ValueError("Ordered monomers or conditions differ from first run")
                    key = (observation.group, observation.f0)
                    if seen.setdefault(observation.run_id, key) != key:
                        raise ValueError("Group or initial feed changed within a run")
                    aliquot = (observation.run_id, observation.X)
                    if aliquot in aliquots:
                        raise ValueError(
                            f"Duplicate run_id and X from row {aliquots[aliquot]}. Give independent runs distinct IDs."
                        )
                    aliquots[aliquot] = start
                    rows.append(observation.model_dump())
                else:
                    if fmt == "campaign_v1":
                        first = campaign_runs.setdefault(row["run_id"], start)
                        if first != start:
                            raise ValueError(f"Duplicate run_id from row {first}")
                    rows.append(measurement(fmt, row))
            except ValidationError as exc:
                error = exc.errors()[0]
                field = f"{error['loc'][0]}: " if error["loc"] else ""
                errors.append(f"{start}: {field}{error['msg']}")
            except (ValueError, OverflowError) as exc:
                errors.append(f"{start}: {str(exc)[:120]}")
        if errors:
            raise Problem(
                "validation",
                f"Fix {len(errors)} invalid row{'s' if len(errors) != 1 else ''} "
                "(line numbers include header)",
                errors[:100],
            )
        if not rows:
            raise Problem("validation", "CSV contains no observations")
        return {**context, "rows": rows}
    except csv.Error as exc:
        errors.append(f"{start}: {exc}")
        raise Problem("validation", "Malformed UTF-8 CSV: " + str(exc), errors[:100]) from exc
    except UnicodeDecodeError as exc:
        raise Problem("validation", "Malformed UTF-8 CSV: " + str(exc)) from exc
