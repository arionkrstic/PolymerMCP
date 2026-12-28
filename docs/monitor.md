# Audit a campaign journal

Pass an open `CampaignJournal` to `summarize`. It reads the committed events once. It does not ask for a candidate, reserve one, execute an experiment or write a report to disk. For an existing journal, reopen it with the original configuration before calling `summarize`.

## Synthetic example

This example creates a temporary journal and records one synthetic response. Only the setup writes to the journal.

```pycon
>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> from polymermcp.journal import CampaignJournal
>>> from polymermcp.campaign_audit import summarize
>>> with TemporaryDirectory() as directory:
...     journal = CampaignJournal(
...         Path(directory) / "demo.sqlite", "demo",
...         [{"id": "A", "values": {"x": 1}, "cost": 1}],
...         parameters={"x": {"lower": 0, "upper": 2, "decimals": 0, "unit": "g"}},
...         objective="strength", direction="maximize", unit="MPa", cost_unit="credits", seed=1,
...     )
...     offer = journal.propose(expected_revision=0, request_id="offer")
...     approval = journal.pending(offer, reviewer="sam", expected_revision=1, request_id="ok")
...     receipt = journal.record(
...         "A", 4.5, unit="MPa", reviewer="sam", reservation_revision=approval,
...         expected_revision=approval, request_id="result",
...     )
...     report = summarize(journal)
>>> report["best_observed"], report["unit"], report["pending_ids"]
({'revision': 3, 'candidate_id': 'A', 'value': 4.5}, 'MPa', [])

```

## Read the report

- `revision` and `digest` identify the last receipt in this read. `provenance` includes the journal and campaign IDs, header digest, format, version pins and constraint ID. Keep these with the report. An empty history has revision zero and no visible provenance, digest or objective metadata (`None`).
- `trails` groups receipts as `proposed`, `pending`, `recorded`, `released` and `rejected`. Merge by `revision` for the full order. `counts` counts receipts: two separately requested offers can name the same candidate. An exact retry after a lost reply returns the original receipt. Failed and stale requests leave no event.
- `pending` counts **approvals over time**. `pending_ids` lists **currently open** reservations in approval order. A release makes a candidate available again; a rejection excludes it. Neither supplies a result. Review rows link to `proposal_revision`. Record and release rows identify the active `reservation_revision` at replay; `explicit_binding: false` means the receipt did not itself specify that revision.
- `best_before` is the best recorded response strictly before that row. `best_so_far` has one entry **after each record**, even without improvement. The outer revision is the record just processed; the inner revision identifies the winning observation. Ties keep the earliest winner. `best_observed` is the final winner, or `None` without observations. All values share the reported `objective`, `unit` and `direction`; no conversions or estimates are made.

## Assumptions and limits

Order is journal order, not laboratory time. A recorded value is a reviewer-supplied claim, not proof of an experiment, a prediction or an optimum. The journal validates its pinned configuration and checksum chain on read. Checksums do not authenticate the reviewer or prove that a later receipt never existed. A concurrent append appears only on a subsequent read.

The audit supports journal format 1 and at most 10,000 events per report. The journal loads the history before the size check. Inconsistent histories, incompatible metadata and oversized reports raise `Problem` rather than returning partial results. Keep the journal and reports private.
