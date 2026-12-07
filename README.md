# Three checks for reanalysing citizen-science claims across four platforms — Replication Package

Reproducible diagnostic pipeline powered by the open-source Python package [`csaudit` (`v1.0.0`)](https://github.com/chengqing198-lang/csaudit), 11 audited summary tables (`Tables S1–S11`, 5,562 rows across 4.85 million archived observations), verified 33-reference bibliography (`1:1` BibTeX/Crossref parity), and unified Times New Roman 159.20 mm pure-vector figures accompanying:

> **Chenchen Wang** (2026). *Three checks for reanalysing citizen-science claims across four platforms*.
> Preprint Concept DOI: [10.5281/zenodo.24909129](https://doi.org/10.5281/zenodo.24909129) · Software Concept DOI: [10.5281/zenodo.24909377](https://doi.org/10.5281/zenodo.24909377)

## What Changed in v1.2.0 (2026-12-07)

- **Protocol-first manuscript & sequential exhibits**: Updated title and reading order around the reusable three-check diagnostic protocol and [`csaudit`](https://github.com/chengqing198-lang/csaudit) software workflow — opening with the seven-design specification (`Table 1`) and controlled eBird ablation validation (`Fig1`) before replaying the China solar-policy panel (`Fig2`), California neighborhood rarefaction (`Fig3`), global protected-area record thresholds (`Fig4`), and paired baseline-vs-audited outcomes (`Table 3`).
- **Publication-grade figure unification**: Upgraded all four 159.20 mm pure-vector PDFs (`Fig1.pdf`–`Fig4.pdf`, zero embedded raster bitmaps) and 600 DPI PNGs to unified TrueType Times New Roman typography (`pdf.fonttype = 42`), standardized `#2B3236` `0.75 pt` axes, and sequential reading order (`figures/EXHIBIT_REMAP.json`).
- **100% frozen empirical data & `csaudit v1.0.0` parity**: All 11 audited CSV tables (`5,562` rows), `csaudit`-backed analysis script (`step1_run_4study_diagnostic_stress_test.py`), and 33 Crossref/DataCite-verified bibliography DOIs remain exact to `v1.1.0`.

## Repository Structure

- `scripts/step1_run_4study_diagnostic_stress_test.py` — End-to-end deterministic diagnostic runner (`seed = 20261206`) built on `csaudit`.
- `scripts/step2_render_figures.py` & `scripts/step3_compile_deliverables.py` — Vector figure and document synthesis scripts.
- `tables/` — All 11 audited empirical summary CSV tables (`table1a` through `table5_three_gate_diagnostic_scorecard.csv`, 5,562 rows) and `summary_key_metrics.json`.
- `figures/` — Final 159.20 mm pure-vector ISO A4 main figures (`Fig1.pdf`–`Fig4.pdf`, Times New Roman TrueType, zero embedded rasters) with 600 DPI PNG previews, exhibit order map (`EXHIBIT_REMAP.json`), and style provenance.
- `bibliography/` — Verified 33-entry BibTeX bibliography (`references.bib`), Crossref receipt (`verified_references_crossref.json`), and 1:1 parity audit (`bib_audit_report.json`).
- `verify_replication_package.py` & `SHA256SUMS.json` — Offline integrity verifier checking every tracked SHA-256 digest, 11 tables, 33/33 BibTeX DOIs, `csaudit` integration, headline metrics, and pure-vector figure hygiene.

## Offline Verification

```bash
python verify_replication_package.py
```

Expected final line: `ALL_REPLICATION_CHECKS_PASS`.

## License

MIT License (see `LICENSE`). All four underlying public replication archives retain their original publisher/repository licenses (Zenodo, OSF, Kuper/eBird, Dryad/GBIF/WDPA).
