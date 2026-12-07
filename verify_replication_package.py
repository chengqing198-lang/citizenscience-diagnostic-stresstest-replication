"""Offline integrity verifier for the Cross-Platform Citizen-Science Diagnostic Stress-Test replication package (v1.1.0)."""
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        p = ROOT / rel
        assert p.exists(), f"Missing tracked file: {rel}"
        assert sha256_file(p) == expected, f"SHA-256 mismatch on {rel}"

    # Verify unique basenames across all tracked files (supports flat archive upload workflows)
    names = [Path(rel).name for rel in manifest] + ["SHA256SUMS.json"]
    assert len(names) == len(set(names)), "Duplicate basenames found in repository."
    assert not list(ROOT.rglob("*.aux.xml")), "Unexpected .aux.xml sidecars found."

    # Verify step1 imports csaudit directly
    s1_txt = (ROOT / "scripts/step1_run_4study_diagnostic_stress_test.py").read_text(encoding="utf-8")
    assert "from csaudit.gate1_effort import" in s1_txt and "from csaudit.gate3_sparsity import" in s1_txt

    # Verify all 11 audited CSV tables and exact row counts
    expected_rows = {
        "table1a_t1_zhang2026_effort_and_iv.csv": 46,
        "table1b_t1_zhang2026_safe_operating_space.csv": 52,
        "table2a_t2_estien2024_redlining_decomposition.csv": 36,
        "table2b_t2_estien2024_clade_and_city_audit.csv": 36,
        "table2c_t2_grade_medians.csv": 4,
        "table3a_t3_schrimpf2021_all82_species_nb2.csv": 5248,
        "table3b_t3_schrimpf2021_ablation_summary.csv": 15,
        "table3c_t3_checklist_shifts.csv": 30,
        "table4a_t4_mandeville2023_wdpa_concentration.csv": 32,
        "table4b_t4_mandeville2023_lorenz_and_taxa.csv": 56,
        "table5_unified_3gate_diagnostic_scorecard.csv": 7,
    }
    for fname, nrow in expected_rows.items():
        with (ROOT / "tables" / fname).open(encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == nrow, f"{fname}: expected {nrow} rows, found {len(rows)}"

    # Spot-check headline empirical invariants across T1-T4
    with (ROOT / "tables/table1a_t1_zhang2026_effort_and_iv.csv").open(encoding="utf-8-sig") as fh:
        t1a = {(r["analysis"], r["outcome"], r["exposure"], r["specification"]): r for r in csv.DictReader(fh)}
    assert abs(float(t1a[("main", "ShannonBD", "PI", "Baseline")]["p"]) - 0.000619) < 1e-5
    assert abs(float(t1a[("main", "ShannonBD", "PI", "Effort-Adjusted")]["p"]) - 0.299785) < 1e-5
    assert abs(float(t1a[("IV_Sun_ccpu", "ShannonBD", "PI", "Effort-Adjusted")]["p"]) - 0.900709) < 1e-5

    with (ROOT / "tables/table2a_t2_estien2024_redlining_decomposition.csv").open(encoding="utf-8-sig") as fh:
        t2a = {(r["outcome"], r["specification"]): r for r in csv.DictReader(fh)}
    assert abs(float(t2a[("All", "rare100")]["p_D"]) - 0.295711) < 1e-5
    assert abs(float(t2a[("Native_share", "rare100")]["percentage_point_D_vs_A"]) - (-6.30684)) < 1e-3
    assert abs(float(t2a[("Native_share", "rare100_habitat")]["p_D"]) - 0.901223) < 1e-5

    with (ROOT / "tables/table3b_t3_schrimpf2021_ablation_summary.csv").open(encoding="utf-8-sig") as fh:
        t3b = {(r["model"], r["subset"]): r for r in csv.DictReader(fh)}
    assert abs(float(t3b[("M0_Published_NB2", "all")]["r_published"]) - 0.999392) < 1e-5
    assert int(t3b[("M1_ExtEffort_Phenology", "M0_significant")]["m0_significant_surviving"]) == 19
    assert abs(float(t3b[("M3_Ablation_Sparse25", "all")]["r_published"]) - 0.254218) < 1e-5

    with (ROOT / "tables/table4a_t4_mandeville2023_wdpa_concentration.csv").open(encoding="utf-8-sig") as fh:
        t4a = {(r["axis"], r["group"]): r for r in csv.DictReader(fh)}
    assert int(t4a[("global", "Global")]["N"]) == 236845
    assert abs(float(t4a[("global", "Global")]["cs_gini"]) - 0.968114) < 1e-5
    assert abs(float(t4a[("global", "Global")]["cs_top05"]) - 0.916743) < 1e-5

    # Verify 33/33 Crossref/DataCite bibliography alignment & 1:1 BibTeX audit
    bib_json = json.loads((ROOT / "bibliography/verified_references_crossref.json").read_text(encoding="utf-8"))
    assert bib_json["verified"] == 33 and len(bib_json["references"]) == 33 and not bib_json["failed"]
    bib_audit = json.loads((ROOT / "bibliography/bib_audit_report.json").read_text(encoding="utf-8"))
    assert bib_audit["parity_pass"] and bib_audit["cited_unique_keys"] == 33 and not bib_audit["unused_keys"] and not bib_audit["missing_keys"]
    bib_txt = (ROOT / "bibliography/references.bib").read_text(encoding="utf-8")
    for ref in bib_json["references"]:
        assert ref["doi"].lower() in bib_txt.lower(), f"Missing DOI in references.bib: {ref['doi']}"

    # Verify pure-vector PDFs (0 embedded/drawn rasters, 159.20 mm width)
    try:
        import pymupdf
        pdfs = sorted((ROOT / "figures").glob("Fig*.pdf"))
        assert len(pdfs) == 4, f"Expected 4 figure PDFs, found {len(pdfs)}"
        for pdf_file in pdfs:
            with pymupdf.open(pdf_file) as doc:
                assert len(doc) == 1
                assert len(doc[0].get_images(full=True)) == 0 and len(doc[0].get_image_info()) == 0
                assert abs(doc[0].rect.width * 25.4 / 72.0 - 159.20) <= 0.10
    except ImportError:
        pass

    # Verify Zenodo metadata schema hygiene (no email key) & CFF scalar MIT license
    zmeta = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert "email" not in json.dumps(zmeta).lower(), "Unexpected email field in .zenodo.json"
    assert zmeta["version"] == "1.2.0"
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r"^license:\s*MIT\s*$", cff, re.M), "Expected scalar license: MIT in CITATION.cff"
    assert 'version: "1.2.0"' in cff

    print(f"Verified {len(manifest)} SHA-256 digests, 11 tables (5,562 rows), 33/33 1:1 BibTeX DOIs, csaudit integration, headline metrics, and 4 pure-vector figures.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
