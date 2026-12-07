# Cross-Platform Citizen-Science Diagnostic Stress-Test — Replication Package (v1.1.0)

Replication code powered directly by [`csaudit`](https://github.com/chengqing198-lang/csaudit) (`v1.0.0`), audited empirical tables (`Tables S1–S11`), live-verified `33/33` 1:1 BibTeX bibliography, and pure-vector figures (`Figs. 1–4`) for:

> **When Do Citizen-Science Ecological Claims Survive Effort, Attention, and Sparsity Auditing? A Cross-Platform Diagnostic Stress-Test Across Four Flagship Studies**  
> Chenchen Wang (ORCID: [0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861))

## What's New in v1.1.0

- **Powered Directly by `csaudit` (`v1.0.0`)**: `scripts/step1_run_4study_diagnostic_stress_test.py` imports and calls the standalone MIT-licensed diagnostic package [`csaudit`](https://github.com/chengqing198-lang/csaudit) (`fit_twfe_iv`, `lopo_effort_cv`, `concentration_metrics`, `lorenz_curve`, `standardized_mean_differences`, `fixed_k_rarefaction`, `coverage_rarefaction`, `fit_hc3_ols`, `fit_profiled_nb2_cr1`, and `build_scorecard`), reproducing all `11/11` frozen CSV tables (`5,562` rows) from `v1.0.0` byte-for-byte (`max_abs_diff == 0.0`).
- **100% 1:1 BibTeX / LaTeX Hygiene**: Every one of the `33` live-verified Crossref/DataCite references (including dataset archives `Estien, 2023` and `Koper, 2021`) is cited via native `\citep{}` / `\citet{}` / `\citealp{}` commands (`33/33` cited, `0` unused, `0` undefined).

## Empirical Scope (`4,854,096` Pooled Observational Units, `seed = 20261206`)

1. **T1 (Zhang et al., 2026, *Science*, DOI `10.1126/science.aee0747`)** — China Birdwatching Record Centre (`46,528` county-months, `2,501` counties): separating `ln(1 + BT)` and `ln(1 + BN)` removes statistically significant baseline policy slopes across main TWFE (`p = 0.00062` to `0.300`), six alternative indices `PI1–PI6` (`p = 0.366–0.577`), installed PV capacity (`p = 0.596`), and 2SLS IV (`Sun_ccpu`, `F = 30.2 / 27.8`, `p = 0.00028` to `0.901`); non-missing `PI` (`p = 0.487`) and `BN >= 10` (`p = 0.471`) independently collapse significance; 31-province LOPO improves RMSE in `31/31` provinces (`+0.1333`).
2. **T2 (Estien et al., 2024, *PNAS*, DOI `10.1073/pnas.2321441121`)** — California iNaturalist (`114,716` observations, `708` HOLC polygons, `4` cities): equal-effort rarefaction (`k = 100`) removes pooled species-density deficits for total (`p = 0.296`) and native (`p = 0.694`) richness while area-and-effort fits remove vertebrate clade gaps (`p >= 0.180`), yet standardized sampling exposes a persistent `−6.31 pp` native-species share deficit (`p = 2.0e-5`, attenuated `96.0%` by `NDVI + IMP`, `p = 0.901`) and a `−6.0%` area-and-effort insect gap (`p = 0.012`).
3. **T3 (Schrimpf et al., 2021, *Science Advances*, DOI `10.1126/sciadv.abf5073`)** — North American eBird (`4,456,007` raw rows, `88,606` complete checklists, `82` species): exact NB2 replication (`M0`) matches published posteriors (`r = 0.9994`) and retains `19/22` (`86.4%`, `r = 0.982`) CR1 county-clustered detections under extended nonlinear effort and phenology (`M1`), whereas counterfactual ablations removing effort (`M2`: `22 -> 34` hits), density (`M3`: `r = 0.254`, `4/22` retained), or spatial balance (`M4`: `land SMD = -0.339`, `15/22` retained) reproduce breakdown.
4. **T4 (Mandeville et al., 2023, *Communications Earth & Environment*, DOI `10.1038/s43247-023-00906-2`)** — GBIF × terrestrial WDPA (`236,845` reserves, `949,478` species-by-source rows): top `5%` of reserves hold `91.7%` of volunteer records (`Gini = 0.9681`), birds generate `85.2%` of volume, citizen-science-only reserve coverage drops `4.5`-fold at `>=100` records (`24.8%` to `5.52%`), and professional surveys still detect `2.10`-fold more IUCN Threatened (`81.3%` vs. `38.7%`) and `2.09`-fold more Critically Endangered (`78.2%` vs. `37.4%`) species.

## Quick Verification (Offline, Zero External Downloads)

```bash
pip install -r requirements.txt
python verify_replication_package.py
```

Expected final line: `ALL_REPLICATION_CHECKS_PASS`.

## Full Re-Execution from Archived Raw Data

Install `csaudit` from https://github.com/chengqing198-lang/csaudit, point `CS_STRESSTEST_DATA_DIR` to the local folder holding the four public author archives, and run:

```bash
python scripts/step1_run_4study_diagnostic_stress_test.py
```

## Source Data Archives

- **T1**: Zhang et al. (2026), *Science*, `https://doi.org/10.1126/science.aee0747`
- **T2**: Estien (2023), Zenodo, `https://doi.org/10.5281/zenodo.10823314`
- **T3**: Koper (2021), Borealis, `https://doi.org/10.34990/FK2/BR3PVB`
- **T4**: Mandeville et al. (2023), *Communications Earth & Environment*, `https://doi.org/10.1038/s43247-023-00906-2`

## License

Released under the [MIT License](LICENSE).
