# Cross-Platform Citizen-Science Diagnostic Stress-Test — Replication Package

Replication code, audited empirical tables (`Tables S1–S11`), verified 33-reference bibliography, and pure-vector figures (`Figs. 1–4`) for:

> **When Do Citizen-Science Ecological Claims Survive Effort, Attention, and Sparsity Auditing? A Cross-Platform Diagnostic Stress-Test Across Four Flagship Studies**  
> Chenchen Wang (ORCID: [0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861))

## Overview

This repository implements a pre-registered three-gate diagnostic stress-test—**Gate 1 (Effort and Denominator Separability)**, **Gate 2 (Exposure Integrity and Spatial Balance)**, and **Gate 3 (Minimum Observation Density / Safe Operating Space)**—across four flagship publications spanning four citizen-science platforms (`4,854,096` pooled observational units, deterministic `seed = 20261206`):

1. **T1 (Zhang et al., 2026, *Science*, DOI `10.1126/science.aee0747`)** — China Birdwatching Record Centre (`46,528` county-months, `2,501` counties): separating `ln(1 + BT)` and `ln(1 + BN)` removes statistically significant baseline policy slopes across main TWFE (`p = 0.00062` to `0.300`), six alternative indices `PI1–PI6` (`p = 0.366–0.577`), installed PV capacity (`p = 0.596`), and 2SLS IV (`Sun_ccpu`, `F = 30.2 / 27.8`, `p = 0.00028` to `0.901`); non-missing `PI` (`p = 0.487`) and `BN >= 10` (`p = 0.471`) independently collapse significance; 31-province LOPO improves RMSE in `31/31` provinces (`+0.1333`).
2. **T2 (Estien et al., 2024, *PNAS*, DOI `10.1073/pnas.2321441121`)** — California iNaturalist (`114,716` observations, `708` HOLC polygons, `4` cities): equal-effort rarefaction (`k = 100`) removes pooled species-density deficits for total (`p = 0.296`) and native (`p = 0.694`) richness while area-and-effort fits remove vertebrate clade gaps (`p >= 0.180`), yet standardized sampling exposes a persistent `−6.31 pp` native-species share deficit (`p = 2.0e-5`, attenuated `96.0%` by `NDVI + IMP`, `p = 0.901`) and a `−6.0%` area-and-effort insect gap (`p = 0.012`).
3. **T3 (Schrimpf et al., 2021, *Science Advances*, DOI `10.1126/sciadv.abf5073`)** — North American eBird (`4,456,007` raw rows, `88,606` complete checklists, `82` species): exact NB2 replication (`M0`) matches published posteriors (`r = 0.9994`) and retains `19/22` (`86.4%`, `r = 0.982`) CR1 county-clustered detections under extended nonlinear effort and phenology (`M1`), whereas counterfactual ablations removing effort (`M2`: `22 -> 34` hits), density (`M3`: `r = 0.254`, `4/22` retained), or spatial balance (`M4`: `land SMD = -0.339`, `15/22` retained) reproduce breakdown.
4. **T4 (Mandeville et al., 2023, *Communications Earth & Environment*, DOI `10.1038/s43247-023-00906-2`)** — GBIF × terrestrial WDPA (`236,845` reserves, `949,478` species-by-source rows): top `5%` of reserves hold `91.7%` of volunteer records (`Gini = 0.9681`), birds generate `85.2%` of volume, citizen-science-only reserve coverage drops `4.5`-fold at `>=100` records (`24.8%` to `5.52%`), and professional surveys still detect `2.10`-fold more IUCN Threatened (`81.3%` vs. `38.7%`) and `2.09`-fold more Critically Endangered (`78.2%` vs. `37.4%`) species.

## Repository Contents

- `scripts/step1_run_4study_diagnostic_stress_test.py` — End-to-end deterministic re-analysis of all four archived datasets (`seed = 20261206`). Point `CS_STRESSTEST_DATA_DIR` to a folder containing the four public author replication archives (`t1_zhang2026_science`, `t2_estien2024_pnas`, `t3_schrimpf2021_sciadv`, `t4_mandeville2023_cee`).
- `scripts/step2_render_figures.py` — Pure-vector (`pdf.fonttype = 42`, `0` embedded rasters, exact `159.20 mm` ISO A4 width) figure generator and PyMuPDF technical QA validator.
- `scripts/step3_compile_deliverables.py` — Deterministic publication artifact compiler.
- `tables/` — All 11 frozen empirical CSV tables (`table1a`–`table5`) plus `summary_key_metrics.json`.
- `figures/` — Final selected pure-vector figures (`Fig1`–`Fig4`, PDF + 600 DPI RGB PNG), visual style provenance (`STYLE_PROVENANCE.md`, `mined_replication_repos.json`), selection log (`HUMAN_SELECTION_RECORD.md`), and technical QA receipt (`technical_qa_report.json`).
- `bibliography/` — `references.bib` and live-verified Crossref/DataCite DOI registry (`verified_references_crossref.json`, `33/33` HTTP 200).
- `verify_replication_package.py` & `SHA256SUMS.json` — Offline SHA-256, headline metric, bibliography, and pure-vector PDF verifier.

## Quick Verification (Offline, Zero External Downloads)

```bash
pip install -r requirements.txt
python verify_replication_package.py
```

Expected final line: `ALL_REPLICATION_CHECKS_PASS`.

## Source Data Archives

Raw author archives are not redistributed here due to upstream licensing and size; download them directly from their permanent repositories:
- **T1**: Zhang et al. (2026), *Science*, `https://doi.org/10.1126/science.aee0747`
- **T2**: Estien (2023), Zenodo, `https://doi.org/10.5281/zenodo.10823314`
- **T3**: Koper (2021), Borealis, `https://doi.org/10.34990/FK2/BR3PVB`
- **T4**: Mandeville et al. (2023), *Communications Earth & Environment*, `https://doi.org/10.1038/s43247-023-00906-2`

## License

Released under the [MIT License](LICENSE).
