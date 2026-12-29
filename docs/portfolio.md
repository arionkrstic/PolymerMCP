# Compare imported SEC and DSC measurements

Use `summarize(root, table_ids)` to check how much repeated observations of a
sample vary under the same recorded protocol. Pass an existing project `Path`
and the `table_id` values from [CSV imports](data.md), not file names, artifact
IDs or source manifests. You can select both profiles in one call. There is no
combined SEC/DSC score.

## Try two synthetic observations

This example creates and populates a temporary project. Only the setup writes;
`summarize` neither saves a result nor initializes or migrates a catalog.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from polymermcp.measurement_summary import summarize
from polymermcp.service import call
from polymermcp.store import Project

with TemporaryDirectory() as directory:
    root = Project(Path(directory), create=True).root
    csv = (
        "sample_id,Tg,units,cycle,rate,criterion,history\n"
        "p,25,degC,2,10,midpoint,quenched\n"
        "p,300.15,K,2,10,midpoint,quenched\n"
    )
    source = call(root, "stage", {"csv": csv, "evidence": "synthetic", "standard": False})
    table = call(root, "ingest", {**source["result"], "format": "dsc_v1"})
    (group,) = summarize(root, [table["result"]["table_id"]])["groups"]
    assert group["replicate_count"] == 2
    assert group["statistics"]["Tg"]["range"] == 2.0
```

The first temperature is 298.15 K. The mean is 299.15 K and the range is 2 K.
Change the second history to `annealed` and you get **two groups**, each with
one observation and a `null` range, not a 2 K estimate of repeatability.

## Decide which rows belong together

Every group requires the same profile, `sample_id` and declared evidence
(`synthetic`, `simulated` or `measured`). Labels match exactly after CSV trimming.
The caller must ensure sample IDs refer to the same material across imports.

| Profile | Additional matching fields | `statistics` and `observations[].values` |
| --- | --- | --- |
| `sec_v1` | Method, calibration (`conventional` or `absolute`), standard | Number-average Mn and weight-average Mw in g/mol; dimensionless dispersity (`1`) calculated as Mw/Mn **per row**. |
| `dsc_v1` | Cycle, heating rate in K/min, criterion (`onset` or `midpoint`), thermal history | Glass transition temperature Tg in K. |

The importer treats Da as g/mol and kDa as kg/mol numerically, and adds 273.15
to `degC` or `°C`. Comparison uses the stored normalized numbers, never a second
conversion. Each endpoint gives its basis, units, arithmetic mean, minimum,
maximum and range (maximum minus minimum for two or more observations).
`replicate_count` counts observations, **not independent batches**. A zero
range means repeated equal values, not zero uncertainty. These profiles do not
record batch independence. SEC has no separate sample history field. Check
conditioning, solvent, instrument settings and other unrecorded differences
before interpreting a group.

Required blank fields fail ingestion. Recognized missing labels (`-`, `?`,
`unknown`, `missing`, `unspecified`, `not reported`, `not recorded`, `NA`,
`N/A`, `none`, `not applicable`, case-insensitive) give isolated observations
with `missing_metadata` naming the fields. The last four labels are allowed for
an absolute SEC standard where no reference standard applies. Other free text
is literal; review it rather than assuming equivalent terminology.

## Trace observations and review warnings

`tables` links each selected table to its source manifest, artifact and previous
revision. Each observation's `sources` gives `table_id`, original `units` and
`row` (one-based data position in that table, excluding the header and blank
lines, not a physical line number). Review `warnings` before using the counts:

- `duplicate_import`: repeated IDs, byte-identical imports or shared append
  prefixes count once within an evidence class. Distinct table links remain.
- `possible_duplicate_import`: different files produced identical normalized
  tables. Both are retained. Check for reformatted exports; partial overlap in
  unrelated files cannot reliably be detected.
- `conflicting_evidence`: selected tables use the same file under different
  evidence labels, directly or through rows inherited from earlier revisions.
  Groups stay separate. Resolve the declaration before interpreting the counts.
- `missing_metadata`: review the flagged fields before comparing those rows.

The read checks run and artifact digests, source declarations and CSV replay,
including earlier revisions. This verifies consistency, not experimental origin.
The comparison uses one read-only snapshot. If SQLite cannot open a closed WAL
catalog without creating sidecar files, retry while the project is open.
Unknown, unsupported, stale or malformed inputs raise `Problem` rather than
returning a partial comparison. Select 1–32 IDs. Including ancestry, replay is
limited to 64 distinct tables, 5,000 stored rows and 8 MiB of CSV (4 MiB per
file). The SQLite record limit is 5 MiB. Protocol text is limited to 256
characters per field and cycle to 2,147,483,647. Select fewer revisions or
smaller imports if a limit is exceeded.
