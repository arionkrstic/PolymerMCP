"""Descriptive coverage of validated CSV tables."""

from collections import Counter

_CONDITIONS_LIMIT = 256


def table_summary(data: dict) -> dict:
    """Summarize nonempty parse_csv output without assessing fit quality or feasibility."""
    fmt, rows = data["format"], data["rows"]
    summary = {"format": fmt, "rows": len(rows)}

    def distinct(field: str) -> int:
        return len({row[field] for row in rows})

    def bounds(field: str) -> list[float]:
        return [min(row[field] for row in rows), max(row[field] for row in rows)]

    if fmt == "iupac_v1":
        missing = sum(row["dF"] is None for row in rows)
        conditions = data["conditions"]
        summary.update(
            pair=data["pair"].copy(),
            conditions=conditions[:_CONDITIONS_LIMIT],
            groups=distinct("group"),
            runs=distinct("run_id"),
            f0_range=bounds("f0"),
            X_range=bounds("X"),
            standard=data["standard"],
            missing_dF=missing,
            eligible_inverse_variance=data["standard"] and missing == 0,
        )
        if len(conditions) > _CONDITIONS_LIMIT:
            summary["conditions_truncated"] = True
    elif fmt == "sec_v1":
        summary.update(samples=distinct("sample_id"), methods=distinct("method"))
    elif fmt == "dsc_v1":
        summary.update(samples=distinct("sample_id"), criteria=distinct("criterion"))
    elif fmt == "campaign_v1":
        summary["status_counts"] = dict(Counter(row["status"] for row in rows))
    else:
        raise ValueError("Unsupported table format")
    return summary
