# Source availability and reproducibility boundaries

Release version: v1.0.0, 2026-12-24.

The original experiment outputs are retained separately. This collection contains
selected historical source files, exact function excerpts, aggregate five-seed
results and an independently runnable aggregate verification program.

| Component | Availability |
|---|---|
| V1/V2 model, evidence alignment, loss, selected training and evaluation modules | Historical source available |
| V1/V2 evidence-length and matched-budget descriptive analysis | Original script available; exact source-manifest digest and length match |
| Original E11 inferential-statistics generator | Not recovered |
| CTRL-R model, alignment, formal training entry and selected shared modules | Historical source available |
| CTRL-R development, gate and runtime modules | Not recovered in the searched archives |
| CTRL-R five formal test launchers, five evaluation modules and five evaluation gate modules | Not recovered in the searched archives |
| CTRL-R receipts module | Not recovered; expected digest not available in the specified manifest |
| Original data-build pipeline, private controlled artifacts and complete launch infrastructure | Not distributed in this scoped archive |
| Aggregate numerical verification | Independently runnable from the four published-scope CSV files |
 
These limitations do not establish that the missing files have been destroyed;
they were not recovered in the inspected archives. No source has been
reconstructed and presented as original. The archived source is provided for
inspection, independently of the new aggregate-verification program. Full
end-to-end training, prediction and evaluation have not been re-executed or
validated from this release. The source code and aggregate results are licensed separately as described in README.md.
