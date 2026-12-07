# Visual Grammar Provenance Log (Cross-Platform Citizen-Science Diagnostic Stress-Test)

All three visual variants (`Variant A`, `Variant B`, `Variant C`) generated for Figures 1–4 derive their typography, axis geometry, uncertainty encoding, and restrained palettes exclusively from real, open-license scientific plotting packages and published journal replication repositories recorded in [`mined_replication_repos.json`](./mined_replication_repos.json). No copyrighted artwork or raster imagery is copied; every figure is compiled deterministically in pure TrueType vector code (`pdf.fonttype = 42`, `0` embedded bitmaps, exact `159.20 mm` ISO A4 text-column width).

## Mined Open-License Reference Sources

| Variant | Target Journal Grammar | Open-License Inspiration Source | License (SPDX) | Extracted Visual Idioms |
|---|---|---|---|---|
| **Variant A** | *Econometrics / JEEM–Science Minimalist* | [`aeturrell/specification_curve`](https://github.com/aeturrell/specification_curve) & Zenodo [`10.5281/zenodo.23883156`](https://zenodo.org/records/23883156) (*Dynamic Nonlinear Panel Decomposition Model*) | `MIT` / `CC-BY-4.0` | Pure white canvas (`#FFFFFF`), top/right spines removed (`0.75 pt` `#1F2937`), zero vertical gridlines, thin `0.85 pt` dashed zero reference line, hollow vs. filled circle/diamond estimates distinguishing null vs. significant specs, slate/navy/burgundy restrained palette (`#1E3A5F`, `#9B2C2C`, `#4A5568`), frameless upper-left legend, bold `(a)`/`(b)` tags. |
| **Variant B** | *Nature / PNAS Editorial Precision* | Zenodo [`10.5281/zenodo.7589542`](https://zenodo.org/records/7589542) (*Callaghan et al., Citizen Science Behavioral Nudges*) & [`10.5281/zenodo.18186230`](https://zenodo.org/records/18186230) (*mecoda-minka*) | `CC-BY-4.0` / Open | Colorblind-safe Okabe–Ito / editorial muted palette (deep teal `#1B6B63`, muted terracotta `#C45A3B`, slate blue `#3B6E9C`, warm gray `#7A8694`), soft shaded 95% confidence ribbons (`alpha = 0.18`), direct inline curve/point annotations minimizing boxed legends, crisp `0.70 pt` outward ticks, bold lowercase `a`/`b` margin panel tags. |
| **Variant C** | *Methods in Ecology & Evolution / WRR Multi-Scale Classic* | Zenodo [`10.5281/zenodo.14991285`](https://zenodo.org/records/14991285) (*Thresholding SDMs in Multifunctional Landscapes*) & [`10.5281/zenodo.24474148`](https://zenodo.org/records/24474148) (*Integrated Population Model*) | `CC-BY-4.0` / `Apache-2.0` | Clean light-gray facet header strips (`#F3F4F6`, borderless), horizontal dotted threshold guides (`#CBD5E1`, `0.55 pt`), dual dot-interval and stepped threshold shading for Safe Operating Space regimes, muted forest/ochre/indigo triad (`#2E6B5E`, `#B7791F`, `#3C5488`), crisp scientific notation and unit labels. |

## Hard Technical Hygiene Contract (Enforced Across All 12 Candidates)
- **Exact Physical Print Column**: `159.20 mm` (`6.2677 in`, `451.276 pt`) at `1.000x` zero-scaling (no implicit `bbox_inches="tight"` rescaling).
- **Print Font Ladder**: Panel tags `12.0 pt` bold; axis labels & subplot titles `10.0–10.5 pt`; tick labels `8.5–9.0 pt`; direct annotations `8.0–8.5 pt`.
- **Vector Purity**: `pdf.fonttype = 42`, `ps.fonttype = 42`, `0` embedded raster bitmaps (`get_images(full=True) == 0`, `get_image_info() == 0`), companion `600 DPI` RGB PNGs.
- **Human-First Selection Rule**: All 3 variants (`A`, `B`, `C`) for all 4 figures (`12` total) are verified for technical hygiene only and presented side-by-side to the user for human visual selection.

## Release v1.2.0 Typography & Order Alignment (2026-12-07)

- Unified all 4 pure-vector 159.20 mm figures to embedded TrueType Times New Roman (`pdf.fonttype = 42`, zero raster bitmaps, `#2B3236` `0.75 pt` spines) and ordered sequentially to match *Three checks for reanalysing citizen-science claims across four platforms* (`EXHIBIT_REMAP.json`).
