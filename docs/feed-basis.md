# Which initial feed belongs in a material balance?

A lab spreadsheet can contain two plausible starting compositions: the recipe and an initial NMR measurement. If a later column was calculated from one of them, swapping in the other changes the meaning of the row.

## A published example

Alexander, Jafari and Junkers, [*A robotic approach to polymerisation kinetics: a case study on copolymerisation parameter estimation*](https://doi.org/10.1039/D6SC02232D), Table 1, report experiments with BMA (M1) and BA (M2). Footnotes b–e distinguish the recipe, initial and residual NMR feed fractions and overall conversion. **Footnote g says the reported copolymer fraction was calculated using the recipe feed.** It is not an independent observation for validating the balance.

Taking overall conversion as total molar conversion, we checked whether `f0 = (1 − X) f1 + X F` could hold within ±0.005 of each displayed fraction, bounded by 0 and 1. Each variable enters linearly when the others are fixed, so evaluating the corners gives the exact range under these bounds. This is a rounding sensitivity exercise. It does not estimate instrument uncertainty or assume statistically independent errors.

| Initial fraction used with the published F | Outside these rounding bounds |
| --- | --- |
| Recipe, as specified in the paper | None of 20 |
| Substitute initial NMR without recalculating F | 7 of 20: variants 1, 3, 4, 6, 8, 9 and 12 |

The second row deliberately mixes bases. It does **not** show seven experimental errors. Retain both initial fractions, label the one used for derived composition, and propagate shared uncertainty if recomputing F. Neither result tests the predictive accuracy of a kinetic model.

## Reproduce the comparison

Download the [Europe PMC article XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13103962/fullTextXML) separately as `article.xml` outside the checkout, respecting the article's license. From the checkout after setup:

```sh
uv run --no-sync python benchmarks/feed_basis.py ../article.xml
```

The [script](../benchmarks/feed_basis.py) reads the local file, checks the DOI, table layout, composition footnote and decimal precision, and prints the source digest and flagged variants. The XML used here had SHA-256 `57c1ec428e3e8029ef372a2b24383bc1531a0bf274b6b6b2bb66505ab3ce4092`. The article and its data are not bundled. For a single sample use the [balance calculator](calculators.md).
