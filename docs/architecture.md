# Architecture

The CLI and stdio server share a service layer over one project. A project owns its SQLite
catalog, content-addressed bytes and durable jobs. A stable launcher selects a versioned
environment outside the project. Updates are local CLI actions only. A rollback must not
replace a project. Only the operator supplies filesystem paths.

The computation layer uses ordered monomers and cumulative observations. `f0` denotes the
initial fraction of M1, `X` total molar conversion and `F` cumulative M1. The reference CSV
uses synthetic dimensionless fractions, independent groups g1 through g5 and three aliquots
per group. Its dF values are assumed standard uncertainties, not observed errors. A single
matched condition is labeled standard. No physical experiments are performed.
