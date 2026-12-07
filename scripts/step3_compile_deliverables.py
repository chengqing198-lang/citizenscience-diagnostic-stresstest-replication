"""Compile the frozen manuscript bundle without re-running any analysis.

Run with Python 3.10+ and PyMuPDF, ReportLab, python-docx, and Pillow installed.
Run-to-run byte reproducibility assumes the same Python and library versions.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "04_results_tables"
FIGURES = ROOT / "05_figures"
MANUSCRIPT = ROOT / "06_manuscript_and_si"
AUDIT = ROOT / "07_audit_and_replication"
STEM = "manuscript_cs_diagnostic_stress_test"
SOURCE = MANUSCRIPT / f"{STEM}.md"
OUTPUTS = (
    "Preprint_A4.pdf", "Supplementary_Information_A4.pdf", "Manuscript_Submission.docx",
    f"{STEM}.tex", "references_cs_diagnostic_stress_test.bib",
)
AUTHOR = "Chenchen Wang"
DATE = datetime(2026, 12, 7, tzinfo=timezone.utc)
PDF_DATE = "D:20261207000000Z"
PAGE_WIDTH, PAGE_HEIGHT = (mm * 72 / 25.4 for mm in (210, 297))
MARGIN = 72
WIDTH = PAGE_WIDTH - 2 * MARGIN
FIGURE_HEIGHT = 316.8
FORBIDDEN = re.compile(
    r"\b(?:TODO_PLACEHOLDER|TBD_PLACEHOLDER)\b", re.IGNORECASE
)
FIGURE_LINK = re.compile(r"!\[Figure ([1-4])\]\(([^\n()]+)\)")
DOI = re.compile(r"10\.\d{4,9}/[-A-Za-z0-9._;()/:]+")
SPAN = re.compile(
    r"(?P<code>`[^`\n]+`)|(?P<bold>\*\*.+?\*\*)|(?P<sup><sup>.+?</sup>)"
    r"|(?P<link>\[[^\]]+\]\(https?://[^\s)]+\))|(?P<italic>\*[^*\n]+\*)"
    r"|(?P<math>\$[^$\n]+\$)|(?P<url>https?://[^\s<>]+)"
)
TABLE_WIDTHS = {
    1: (0.05, 0.13, 0.19, 0.13, 0.20, 0.30),
    2: (0.12, 0.20, 0.20, 0.22, 0.26),
    3: (0.13, 0.15, 0.17, 0.17, 0.08, 0.30),
}


@dataclass
class Block:
    kind: str
    text: str = ""
    number: int = 0
    rows: tuple[tuple[str, ...], ...] = ()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_text(path, text):
    path.write_bytes(text.encode("utf-8"))


def check_text(text, label):
    matches = sorted(set(FORBIDDEN.findall(text)), key=lambda word: (word.lower(), word))
    require(not matches, f"{label} contains forbidden strings: {', '.join(matches)}")


def manuscript_source():
    raw = SOURCE.read_text(encoding="utf-8-sig")

    def relative_link(match):
        number, target = match.groups()
        relative = f"../05_figures/Fig{number}.png"
        require(target in (relative, (FIGURES / f"Fig{number}.png").as_uri())
                or target == f"file:///{(FIGURES / f'Fig{number}.png').as_posix()}",
                f"Unexpected Figure {number} source link: {target}")
        return f"![Figure {number}]({relative})"

    source = FIGURE_LINK.sub(relative_link, raw)
    check_text(source, f"{SOURCE.name} with relative figure targets")
    return source, len(FORBIDDEN.findall(raw))


def parse_manuscript(source):
    chunks = iter(re.split(r"\n[ \t]*\n", source.strip()))
    blocks = []
    for chunk in chunks:
        chunk = chunk.strip()
        heading = re.fullmatch(r"(#{1,3}) (.+)", chunk)
        table = re.fullmatch(r"\*\*Table (\d)\.\*\* (.+)", chunk)
        figure = FIGURE_LINK.fullmatch(chunk)
        if heading:
            level, label = heading.groups()
            blocks.append(Block("heading", label, len(level)))
        elif chunk == "---":
            continue
        elif table:
            rows = tuple(
                tuple(cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip()[1:-1]))
                for line in next(chunks).splitlines()
            )
            number = int(table[1])
            require(all(len(row) == len(TABLE_WIDTHS[number]) for row in rows)
                    and all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]),
                    f"Malformed Markdown table {number}")
            blocks.append(Block("table", chunk, number, (rows[0], *rows[2:])))
        elif figure:
            number = int(figure[1])
            caption = next(chunks).strip()
            require(caption.startswith(f"**Figure {number}.** "), f"Missing Figure {number} caption")
            blocks.append(Block("figure", caption, number))
        elif chunk.startswith("**" + AUTHOR):
            blocks.append(Block("author", chunk))
        elif chunk.startswith("<sup>"):
            blocks.extend(Block("affiliation", line.strip()) for line in chunk.splitlines())
        else:
            for line in chunk.splitlines():
                item = re.fullmatch(r"(-|\d+\.) (.+)", line)
                if item:
                    blocks.append(Block("item", item[2], 0 if item[1] == "-" else int(item[1][:-1])))
                else:
                    blocks.append(Block("prose", line))
    for kind, expected in (("table", [1, 2, 3]), ("figure", [1, 2, 3, 4])):
        require([b.number for b in blocks if b.kind == kind] == expected, f"Unexpected {kind} sequence")
    require([b.text.split(". ", 1)[0] for b in blocks
             if b.kind == "heading" and b.number == 2 and re.match(r"\d+\. ", b.text)]
            == list("123456"), "Expected numbered sections 1–6")
    require(sum(b.kind == "affiliation" for b in blocks) == 4, "Expected affiliations and contact line")
    return blocks


def read_references(blocks):
    data = json.loads((MANUSCRIPT / "verified_references_crossref.json").read_text(encoding="utf-8-sig"))
    references = data["references"]
    require(data["verified"] == len(references) == 33 and not data["failed"],
            "Expected 33 verified bibliography records")
    require(len({r["key"] for r in references}) == 33 and all(
        re.fullmatch(r"[a-zA-Z0-9_-]+", r["key"]) and DOI.fullmatch(r["doi"])
        and r["http_status"] == 200 and r["registry"] in {"Crossref", "DataCite"}
        for r in references
    ), "Invalid or duplicate bibliography record")
    start = next(i for i, b in enumerate(blocks) if b.kind == "heading" and b.text == "References")
    entries = blocks[start + 1:]
    doi_lists = [DOI.findall(b.text) for b in entries]
    require(len(entries) == 33 and all(b.kind == "item" for b in entries)
            and all(len(dois) == 1 for dois in doi_lists)
            and {dois[0].lower() for dois in doi_lists} == {r["doi"].lower() for r in references},
            "Markdown references must match the verified bibliography by DOI")
    for entry in entries:
        entry.kind = "reference"
    return references


def spans(text):
    """Yield text, nested formatting, and URL for the manuscript's inline syntax."""
    pos = 0
    for match in SPAN.finditer(text):
        yield from plain_spans(text[pos:match.start()])
        token, kind = match[0], match.lastgroup
        if kind == "link":
            label, url = token[1:-1].split("](", 1)
            yield label, (), url
        elif kind == "url":
            url = token.rstrip(".,;")
            yield url, (), url
            if url != token:
                yield token[len(url):], (), None
        elif kind == "math":
            yield token[1:-1], ("math",), None
        else:
            opening, closing = {"bold": (2, 2), "italic": (1, 1), "sup": (5, 6), "code": (1, 1)}[kind]
            inner = token[opening:-closing]
            parts = spans(inner) if kind != "code" else plain_spans(inner)
            for value, styles, url in parts:
                yield value, (kind, *styles), url
        pos = match.end()
    yield from plain_spans(text[pos:])


def plain_spans(text):
    text = text.replace(r"\|", "|")
    pos = 0
    for match in DOI.finditer(text):
        value = match[0].rstrip(".,;)")
        if match.start() > pos:
            yield text[pos:match.start()], (), None
        yield value, (), "https://doi.org/" + value
        pos = match.start() + len(value)
    if pos < len(text):
        yield text[pos:], (), None


def math_runs(tex):
    text = tex.replace(r"\mathrm{Cov}", "Cov").replace(r"\mid", "|").replace(r"\neq", "≠")
    for position, part in enumerate(re.split(r"_\{([^}]+)\}", text)):
        if part:
            yield part, position % 2 == 1


def pdf_inline(text):
    result = []
    for value, styles, url in spans(text):
        if "math" in styles:
            markup = "".join(f"<sub>{escape(part)}</sub>" if sub else escape(part)
                             for part, sub in math_runs(value))
            markup = f"<i>{markup}</i>"
        else:
            markup = escape(value)
            for style in styles:
                tag = {"bold": "b", "italic": "i", "sup": "super"}.get(style)
                if tag:
                    markup = f"<{tag}>{markup}</{tag}>"
        if url:
            markup = f'<link href="{escape(url, quote=True)}" color="#234E68">{markup}</link>'
        result.append(markup)
    return "".join(result)


SUPPLEMENT = (
    ("table1a_t1_zhang2026_effort_and_iv", 46, "Effort controls and instrumental-variable estimates"),
    ("table1b_t1_zhang2026_safe_operating_space", 52, "Observer strata and held-out province validation"),
    ("table2a_t2_estien2024_redlining_decomposition", 36, "Redlining and richness decomposition"),
    ("table2b_t2_estien2024_clade_and_city_audit", 36, "Clade and city audit"),
    ("table2c_t2_grade_medians", 4, "Biological and sampling medians by HOLC grade"),
    ("table3a_t3_schrimpf2021_all82_species_nb2", 5248, "Species-level NB2 focal interactions"),
    ("table3b_t3_schrimpf2021_ablation_summary", 15, "NB2 replication and ablation summary"),
    ("table3c_t3_checklist_shifts", 30, "Checklist covariate balance and shifts"),
    ("table4a_t4_mandeville2023_wdpa_concentration", 32, "Protected-area coverage and concentration"),
    ("table4b_t4_mandeville2023_lorenz_and_taxa", 56, "Lorenz curves and taxonomic detection"),
    ("table5_unified_3gate_diagnostic_scorecard", 7, "Three-gate diagnostic scorecard"),
)

# Each wide table uses adjacent column panels keyed to the same frozen CSV row.
REGRESSION = (
    ("Estimates", "beta se t p within_R2"),
    ("Sample & controls", "N counties year_months controls omitted_absorbed"),
)
GRADE_ESTIMATES = (
    ("Grade contrasts", "beta_B se_B p_B beta_C se_C p_C beta_D se_D p_D"),
    ("Back-transformed contrasts", "pct_D_vs_A pct_D_vs_A_original_scale percentage_point_D_vs_A adjusted_A adjusted_D"),
)


def display(value, numeric=False):
    if not value:
        return "—"
    if not numeric:
        return value
    number = Decimal(value)
    if not number.is_finite():
        return value
    if number == 0:
        return "0"
    if number == number.to_integral_value():
        return f"{int(number):,}"
    return format(number.normalize(), ".5g")


def pivot_species(rows):
    terms = ("pandemic:land", "pandemic:road", "pandemic:air")
    models = (
        "M0_Published_NB2", "M1_ExtEffort_Phenology", "M2_Ablation_NoEffort",
        "M3_Ablation_Sparse25", "M4_Ablation_SpatialShift",
    )
    focal = [r for r in rows if r["term"] in terms]
    index = {(r["sp"], r["term"], r["model"]): r for r in focal}
    species = sorted({r["sp"] for r in rows})
    keys = [(sp, term, model) for sp in species for term in terms for model in models]
    require(len(species) == 82 and len(focal) == len(index) == len(keys)
            and index.keys() == set(keys), "Incomplete or duplicate focal NB2 records in S6")
    result = [("sp", "Term", "Pub β", "M0 β (p)", "M1 β (p)", "M2 β", "M3 β", "M4 β")]
    for sp in species:
        for term in terms:
            fits = [index[sp, term, model] for model in models]
            require(len({fit["published"] for fit in fits}) == 1, f"Inconsistent published β for {sp}, {term}")
            betas = [display(fit["beta"], True) for fit in fits]
            for i in (0, 1):
                if fits[i]["p"]:
                    betas[i] += f" ({display(fits[i]['p'], True)})"
            result.append((sp, term, display(fits[0]["published"], True), *betas))
    return result


def supplement_panels(number, rows):
    """Select column panels and retain each row's original CSV position."""
    numbered = [dict(row, Row=str(i)) for i, row in enumerate(rows, 1)]
    if number == 6:
        return [("", pivot_species(rows))]
    if number == 2:
        folds = [r for r in numbered if r["analysis"] == "LOPO_fold"]
        summary = [r for r in numbered if r["analysis"] == "LOPO_summary"]
        strata = [r for r in numbered if r["analysis"].startswith(("BirdDrop", "BN"))]
        require((len(strata), len(folds), len(summary)) == (20, 31, 1)
                and len({r["province"] for r in folds}) == 31, "Unexpected S2 strata or LOPO records")
        return (
            make_panels(strata, "analysis outcome exposure specification", REGRESSION)
            + make_panels(folds, "province", (
                ("Leave-one-province-out folds", "N rmse_baseline rmse_adjusted gain label_flip_drift"),
            ))
            + make_panels(summary, "analysis", (
                ("Leave-one-province-out summary", "provinces gain ci_low ci_high wins ties losses label_flip_drift"),
            ))
        )
    if number == 10:
        curve = [r for r in numbered if r["axis"] == "lorenz"]
        taxa = [r for r in numbered if r["axis"] != "lorenz"]
        require((len(curve), len(taxa)) == (20, 36), "Unexpected S10 Lorenz or taxonomic rows")
        return make_panels(curve, "pa_fraction", (
            ("Lorenz points", "cs_cumulative_share noncs_cumulative_share"),
        )) + make_panels(taxa, "axis group", (
            ("Taxonomic detection", "species_union cs_species noncs_species shared_species"),
            ("Occurrence records", "cs_records noncs_records cs_record_fraction records_without_taxon_key"),
        ))
    layouts = {
        1: ("analysis outcome exposure specification", (*REGRESSION, (
            "IV first stage", "first_stage_beta first_stage_se first_stage_t first_stage_p first_stage_F"))),
        3: ("outcome specification", (
            ("Model definitions", "response effort_pool response_scale controls N n_A n_D R2 status"),
            *GRADE_ESTIMATES)),
        4: ("axis group specification", (
            ("Model definitions", "response_scale controls N n_A n_D R2 status"),
            *GRADE_ESTIMATES, ("Observation concentration", "gini top01 top05"))),
        5: ("holc_grade", (
            ("Survey and richness medians", "polygons area obs_km2 spp_km2 n_spp native_spp rare100 native_rare100"),
            ("Coverage and habitat medians", "coverage_C80 NDVI IMP"),
            ("Survey and richness sample sizes", "N_area N_obs_km2 N_spp_km2 N_n_spp N_native_spp N_rare100 N_native_rare100"),
            ("Coverage and habitat sample sizes", "N_coverage_C80 N_NDVI N_IMP"))),
        7: ("model subset", (
            ("Fit and sign counts", "planned estimated failed same_sign_published same_sign_significant same_sign_significant_fraction"),
            ("Retention and coefficient shifts", "m0_significant m0_significant_surviving median_abs_shift_vs_m0 median_relative_shift_vs_m0"),
            ("Published coefficient correlations", "r_published r_land r_road r_air r_gt_090"))),
        8: ("model variable", (("", "n_pre n_2020 mean_pre mean_2020 difference standardized_difference welch_p"),)),
        9: ("axis group", (
            ("Reserve and record counts", "N valid_area cs_records noncs_records global_cs_share"),
            ("Coverage by record threshold", "cs_any noncs_any cs_only neither cs_ge10 cs_ge100 cs_only_ge100"),
            ("Record density", "cs_gt10_km2 total_gt10_km2 cs_only_gt10_km2 median_cs median_cs_km2"),
            ("Record concentration", "cs_gini cs_top01 cs_top05 noncs_gini noncs_top01 noncs_top05"))),
        11: ("study", (
            ("Empirical comparisons", "empirical_endpoint reference comparison difference reference_p comparison_p"),
            ("Gate 1", "gate1_measure gate1_value gate1_rule gate1_pass"),
            ("Gate 2", "gate2_measure gate2_value gate2_rule gate2_pass"),
            ("Gate 3", "gate3_measure gate3_value gate3_rule gate3_pass"),
            ("Retention denominators", "comparison_survived denominator estimated"))),
    }
    keys, panels = layouts[number]
    covered = set(keys.split()).union(*(set(fields.split()) for _, fields in panels))
    require(covered == rows[0].keys(), f"S{number} column panels must cover the frozen CSV schema")
    return make_panels(numbered, keys, panels)


def make_panels(rows, keys, panels):
    labels = {
        "beta": "β", "se": "SE", "within_R2": "Within R²", "R2": "R²",
        "rmse_baseline": "Baseline RMSE", "rmse_adjusted": "Adjusted RMSE",
        "standardized_difference": "SMD", "pct_D_vs_A_original_scale": "D vs. A, original scale (%)",
        "percentage_point_D_vs_A": "D vs. A (pp)", "pct_D_vs_A": "D vs. A (%)",
        "obs_km2": "Obs. / km²", "spp_km2": "Species / km²", "n_spp": "Species",
        "first_stage_F": "First-stage F", "first_stage_beta": "First-stage β",
    }
    output = []
    for title, measures in panels:
        columns = ("Row", *keys.split(), *measures.split())
        headings = tuple(labels.get(c, c.replace("beta_", "β ").replace("_", " ")) for c in columns)
        is_number = [
            any(row[c] for row in rows) and all(
                not row[c] or re.fullmatch(r"[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", row[c])
                for row in rows
            )
            for c in columns
        ]
        output.append((title, [headings, *(
            tuple(display(row[c], numeric) for c, numeric in zip(columns, is_number))
            for row in rows
        )]))
    return output


def read_supplement():
    counts = json.loads((TABLES / "summary_key_metrics.json").read_text(encoding="utf-8-sig"))["table_rows"]
    require(counts == {name: count for name, count, _ in SUPPLEMENT}, "Unexpected frozen table counts")
    require({p.stem for p in TABLES.glob("*.csv")} == counts.keys(), "Unexpected frozen CSV inventory")
    for number, (name, count, title) in enumerate(SUPPLEMENT, 1):
        with (TABLES / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        require(len(rows) == count and all(None not in r and None not in r.values() for r in rows),
                f"S{number}: malformed CSV or expected {count} rows")
        yield number, title, supplement_panels(number, rows)


def build_pdf(path, title, blocks=None, supplement=None):
    import fitz
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import (
        BaseDocTemplate, Flowable, Frame, KeepTogether, LongTable, PageBreak,
        PageTemplate, Paragraph, Spacer, TableStyle,
    )
    from reportlab.platypus.tableofcontents import TableOfContents

    ink = colors.HexColor("#172630")
    muted = colors.HexColor("#435661")
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=10.75, leading=14.2,
                          textColor=ink, spaceAfter=7, allowWidows=0, allowOrphans=0)
    styles = {
        "prose": body,
        "title": ParagraphStyle("Title", parent=body, fontName="Times-Bold", fontSize=22,
                                leading=24.5, spaceAfter=13, keepWithNext=True),
        "author": ParagraphStyle("Author", parent=body, fontSize=12, leading=15, keepWithNext=True),
        "affiliation": ParagraphStyle("Affiliation", parent=body, fontSize=9, leading=11.7,
                                      spaceAfter=3, keepWithNext=True),
        "heading": ParagraphStyle("Heading", parent=body, fontName="Times-Bold", fontSize=14,
                                   leading=17, spaceBefore=12, spaceAfter=6, keepWithNext=True),
        "subheading": ParagraphStyle("Subheading", parent=body, fontName="Times-Bold", fontSize=11.5,
                                      leading=14, spaceBefore=8, spaceAfter=5, keepWithNext=True),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=9, leading=11.25,
                                  spaceBefore=5, spaceAfter=5),
        "table_caption": ParagraphStyle("TableCaption", parent=body, fontSize=9, leading=11.25,
                                        spaceBefore=6, spaceAfter=5, keepWithNext=True),
        "item": ParagraphStyle("Item", parent=body, leftIndent=16, firstLineIndent=-16),
        "reference": ParagraphStyle("Reference", parent=body, leftIndent=14, firstLineIndent=-14,
                                    fontSize=9.5, leading=12.2, spaceAfter=5),
        "note": ParagraphStyle("Note", parent=body, fontSize=9.5, leading=12.2, textColor=muted),
    }
    figure_positions = []

    class FigureSpace(Flowable):
        def __init__(self, number):
            super().__init__()
            self.width, self.height = WIDTH, FIGURE_HEIGHT
            self.number = number
            self.hAlign = "LEFT"

        def draw(self):
            x, y = self.canv.absolutePosition(0, 0)
            figure_positions.append((self.canv.getPageNumber() - 1, x, y, self.number))

    class Article(BaseDocTemplate):
        def afterFlowable(self, flowable):
            toc_entry = getattr(flowable, "toc_entry", None)
            if toc_entry:
                key, label = toc_entry
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(label, key)
                self.notify("TOCEntry", (0, escape(label), self.page, key))

    def running_marks(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 9)
        canvas.setFillColor(muted)
        canvas.setStrokeColor(colors.HexColor("#9BA9B0"))
        canvas.setLineWidth(0.4)
        if doc.page > 1:
            canvas.drawString(MARGIN, PAGE_HEIGHT - 49, "Chenchen Wang")
            canvas.drawRightString(PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 49,
                                   "Supplementary information" if supplement is not None else "Preprint")
            canvas.line(MARGIN, PAGE_HEIGHT - 55, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 55)
        canvas.drawCentredString(PAGE_WIDTH / 2, 40, str(doc.page))
        canvas.restoreState()

    def table(rows, fractions=None):
        # Allocate room for the widest typical values while allowing every cell to wrap.
        size = 7 if fractions is None else 8.25
        cell = ParagraphStyle("Cell", parent=body, fontSize=size, leading=size + 1.65,
                              spaceAfter=0, allowWidows=1, allowOrphans=1, splitLongWords=True)
        header = ParagraphStyle("Header", parent=cell, fontName="Times-Bold")
        if fractions is None:
            weights = []
            for column in zip(*rows):
                widths = sorted(pdfmetrics.stringWidth(value, "Times-Roman", size) for value in column[1:])
                typical = widths[(len(widths) - 1) * 9 // 10]
                weight = max(typical, min(60, pdfmetrics.stringWidth(column[0], "Times-Bold", size)))
                weights.append(max(18, min(135, weight)) + 8)
            fractions = [weight / sum(weights) for weight in weights]
        cells = []
        for i, row in enumerate(rows):
            converted = []
            for value in row:
                if re.search(r"[\u3400-\u9fff]", value):
                    markup = f'<font name="STSong-Light">{escape(value)}</font>'
                else:
                    markup = pdf_inline(value)
                converted.append(Paragraph(markup, header if i == 0 else cell))
            cells.append(converted)
        result = LongTable(cells, colWidths=[WIDTH * frac for frac in fractions], repeatRows=1,
                           hAlign="LEFT", spaceAfter=7)
        result.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LINEABOVE", (0, 0), (-1, 0), .8, ink),
            ("LINEBELOW", (0, 0), (-1, 0), .45, ink),
            ("LINEBELOW", (0, -1), (-1, -1), .8, ink),
        ]))
        return result

    def paragraph(value, style):
        return Paragraph(pdf_inline(value), styles[style])

    story = []
    if supplement is not None:
        toc = TableOfContents(dotsMinLevel=0)
        toc.levelStyles = [ParagraphStyle("ContentsEntry", parent=body, leftIndent=0, leading=19)]
        story.extend([
            Spacer(1, 105), paragraph("Supplementary Information", "title"),
            paragraph(title, "heading"), paragraph(AUTHOR, "author"),
            paragraph(
                "Tables S1–S11 report the frozen results. Row numbers identify records in the "
                "source CSV across column panels. Numbers are displayed to five significant "
                "digits where needed, and a dash denotes a blank source cell.", "note"),
            PageBreak(), paragraph("Contents", "title"), toc,
        ])
        for number, heading, panels in supplement:
            label = f"Table S{number}. {heading}"
            heading_flowable = paragraph(label, "heading")
            heading_flowable.toc_entry = (f"S{number}", label)
            story.extend([PageBreak(), heading_flowable])
            if number == 6:
                story.append(paragraph(
                    "All 82 species × three focal interactions (246 rows). β denotes the coefficient "
                    "and p denotes the CR1 p-value. The full 5,248-row coefficient archive is in "
                    "04_results_tables/table3a_t3_schrimpf2021_all82_species_nb2.csv.", "note"))
            for heading, rows in panels:
                if heading:
                    story.append(paragraph(heading, "subheading"))
                story.append(table(rows))
    else:
        for block in blocks:
            kind = block.kind
            if kind == "figure":
                story.append(KeepTogether([
                    FigureSpace(block.number), paragraph(block.text, "caption"),
                ]))
            elif kind == "table":
                story.extend([paragraph(block.text, "table_caption"),
                              table(block.rows, TABLE_WIDTHS[block.number])])
            elif kind == "heading":
                story.append(paragraph(block.text, {1: "title", 2: "heading", 3: "subheading"}[block.number]))
            elif kind == "item":
                marker = f"{block.number}." if block.number else "•"
                story.append(paragraph(f"{marker} {block.text}", kind))
            else:
                story.append(paragraph(block.text, kind))

    def invariant_canvas(*args, **kwargs):
        kwargs.update(invariant=1, pageCompression=1)
        return Canvas(*args, **kwargs)

    stream = io.BytesIO()
    doc = Article(stream, pagesize=(PAGE_WIDTH, PAGE_HEIGHT), title=title, author=AUTHOR,
                  allowSplitting=True)
    frame = Frame(MARGIN, MARGIN, WIDTH, PAGE_HEIGHT - 2 * MARGIN,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates(PageTemplate("A4", [frame], onPage=running_marks))
    if supplement is None:
        doc.build(story, canvasmaker=invariant_canvas)
        require([item[3] for item in figure_positions] == [1, 2, 3, 4],
                "Expected one reserved rectangle for each of the four figures")
    else:
        doc.multiBuild(story, canvasmaker=invariant_canvas)
    with fitz.open(stream=stream.getvalue(), filetype="pdf") as pdf:
        for page_index, x, y, number in figure_positions:
            # Canvas coordinates are bottom-up. PyMuPDF uses a top-left origin.
            require(abs(x - MARGIN) < .001 and y >= MARGIN - .001
                    and y + FIGURE_HEIGHT <= PAGE_HEIGHT - MARGIN + .001,
                    f"Figure {number} reservation exceeds the printable frame")
            target = fitz.Rect(x, PAGE_HEIGHT - y - FIGURE_HEIGHT, x + WIDTH, PAGE_HEIGHT - y)
            with fitz.open(str(FIGURES / f"Fig{number}.pdf")) as figure:
                pdf[page_index].show_pdf_page(target, figure, 0, keep_proportion=False)
        pdf.set_metadata({
            "title": title if supplement is None else "Supplementary Information",
            "author": AUTHOR, "creator": AUTHOR, "producer": "Deterministic A4 Compiler",
            "creationDate": PDF_DATE, "modDate": PDF_DATE,
        })
        # Set both trailer identifiers explicitly and prevent MuPDF from refreshing them.
        identifier = hashlib.sha256(path.name.encode("ascii")).hexdigest()[:32].upper()
        pdf.xref_set_key(-1, "ID", f"[<{identifier}> <{identifier}>]")
        pdf.save(str(path), garbage=4, deflate=True, clean=True, no_new_id=True)
    return {0, *(entry[0] for entry in figure_positions)}


def build_docx(path, blocks):
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.shared import Mm, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Mm(25.4)
    properties = doc.core_properties
    properties.author = properties.last_modified_by = AUTHOR
    properties.title = blocks[0].text
    properties.created = properties.modified = DATE
    properties.comments = ""
    properties.revision = 1

    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            style.font.name = "Times New Roman"
            fonts = style.element.get_or_add_rPr().rFonts
            for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                fonts.attrib.pop(qn(f"w:{attribute}"), None)
    for name, size in (("Normal", 11), ("Title", 21), ("Heading 1", 14), ("Heading 2", 12), ("Caption", 9)):
        style = doc.styles[name]
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("172630")
        style.paragraph_format.keep_with_next = name in {"Title", "Heading 1", "Heading 2"}
    normal = doc.styles["Normal"].paragraph_format
    normal.space_after = Pt(6)
    normal.line_spacing = 1.1
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)

    def rich_text(paragraph, text):
        for value, kinds, url in spans(text):
            parts = math_runs(value) if "math" in kinds else [(value, False)]
            for part, subscript in parts:
                run = paragraph.add_run(part)
                run.bold = True if "bold" in kinds else None
                run.italic = True if "italic" in kinds or "math" in kinds else None
                if subscript:
                    run.font.subscript = True
                if "sup" in kinds:
                    run.font.superscript = True
                if url:
                    run.font.color.rgb = RGBColor.from_string("234E68")
                    run.underline = True
                    link = OxmlElement("w:hyperlink")
                    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK,
                                                                 is_external=True))
                    link.append(run._element)
                    paragraph._p.append(link)

    def border(parent, edge, weight):
        line = OxmlElement(f"w:{edge}")
        for attribute, value in (("val", "single"), ("sz", str(weight)), ("color", "172630")):
            line.set(qn(f"w:{attribute}"), value)
        parent.append(line)

    for block in blocks:
        kind = block.kind
        if kind == "table":
            caption = doc.add_paragraph(style="Caption")
            rich_text(caption, block.text)
            caption.paragraph_format.keep_with_next = True
            table = doc.add_table(rows=len(block.rows), cols=len(block.rows[0]))
            table.autofit = False
            widths = [Mm(159.2 * f) for f in TABLE_WIDTHS[block.number]]
            for col, width in zip(table.columns, widths):
                col.width = width
            borders = OxmlElement("w:tblBorders")
            border(borders, "top", 8)
            border(borders, "bottom", 8)
            table._tbl.tblPr.insert_element_before(
                borders, "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook")
            for i, (row, values) in enumerate(zip(table.rows, block.rows)):
                row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                if i == 0:
                    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for cell, width, value in zip(row.cells, widths, values):
                    cell.width = width
                    paragraph = cell.paragraphs[0]
                    paragraph.paragraph_format.space_after = Pt(3)
                    paragraph.paragraph_format.space_before = Pt(3)
                    paragraph.paragraph_format.keep_with_next = i == 0
                    rich_text(paragraph, value)
                    for run in paragraph.runs:
                        run.font.size = Pt(8.25)
                        if i == 0:
                            run.bold = True
                    if i == 0:
                        cell_borders = OxmlElement("w:tcBorders")
                        border(cell_borders, "bottom", 4)
                        cell._tc.get_or_add_tcPr().append(cell_borders)
        elif kind == "figure":
            picture = doc.add_paragraph()
            picture.paragraph_format.keep_with_next = True
            picture.add_run().add_picture(str(FIGURES / f"Fig{block.number}.png"), width=Mm(159.2))
            caption = doc.add_paragraph(style="Caption")
            caption.paragraph_format.keep_together = True
            rich_text(caption, block.text)
        else:
            style = {1: "Title", 2: "Heading 1", 3: "Heading 2"}[block.number] if kind == "heading" else "Normal"
            paragraph = doc.add_paragraph(style=style)
            if kind in {"author", "affiliation"}:
                paragraph.paragraph_format.keep_with_next = True
                if kind == "affiliation":
                    paragraph.paragraph_format.space_after = Pt(2)
            value = block.text
            if kind in {"reference", "item"}:
                paragraph.paragraph_format.left_indent = Pt(14)
                paragraph.paragraph_format.first_line_indent = Pt(-14)
                if kind == "item":
                    marker = f"{block.number}." if block.number else "•"
                    value = f"{marker} {value}"
            rich_text(paragraph, value)

    original = io.BytesIO()
    doc.save(original)
    with ZipFile(original) as source, ZipFile(path, "w", ZIP_DEFLATED, compresslevel=9) as target:
        for name in sorted(source.namelist()):
            info = ZipInfo(name, (2026, 12, 7, 0, 0, 0))
            info.create_system = 0
            target.writestr(info, source.read(name), compress_type=ZIP_DEFLATED, compresslevel=9)


TEX_CHARS = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "_": r"\_",
    "&": r"\&", "#": r"\#", "$": r"\$", "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}", "|": r"\textbar{}", "<": r"\textless{}", ">": r"\textgreater{}",
    "–": "--", "—": "---", "−": r"\ensuremath{-}", "×": r"\ensuremath{\times}",
    "²": r"\textsuperscript{2}", "β": r"\ensuremath{\beta}", "’": "'",
    "“": r"\textquotedblleft{}", "”": r"\textquotedblright{}",
}


def tex_escape(text):
    return "".join(TEX_CHARS.get(char, char) for char in text)


def build_citation_lookup(references):
    lookup = {}
    for record in references:
        surnames = [author.split(",", 1)[0].strip() for author in record["authors"]]
        if len(surnames) == 1:
            label = surnames[0]
        elif len(surnames) == 2:
            label = f"{surnames[0]} & {surnames[1]}"
        else:
            label = f"{surnames[0]} et al."
        lookup[(label, str(record["year"]))] = record["key"]
    return lookup


def inject_latex_citations(text, lookup):
    if not lookup:
        return text, {}
    tokens = {}

    def stash(cmd):
        marker = f"\x00CITE{len(tokens)}\x00"
        tokens[marker] = cmd
        return marker

    # 1) Pure parenthetical citation groups: (Author, YYYY; Author2, YYYY2) -> \citep{k1,k2}
    def replace_paren(match):
        inner = match.group(1)
        items = [part.strip() for part in inner.split(";")]
        keys = []
        for item in items:
            m = re.fullmatch(r"(.+?),\s*(\d{4})", item)
            if not m or (m.group(1).strip(), m.group(2)) not in lookup:
                return match.group(0)
            keys.append(lookup[(m.group(1).strip(), m.group(2))])
        return stash(r"\citep{" + ",".join(keys) + "}")

    text = re.sub(r"\(([^()]+)\)", replace_paren, text)

    # Sort longest label first so "Estien et al." matches before "Estien"
    ordered = sorted(lookup.items(), key=lambda kv: (-len(kv[0][0]), kv[0][0], kv[0][1]))

    # 2) Narrative citations: Author (YYYY) -> \citet{key}
    for (label, year), key in ordered:
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(label) + r"\s*\(" + re.escape(year) + r"\)")
        text = pat.sub(lambda _m, k=key: stash(r"\citet{" + k + "}"), text)

    # 3) Residual author, year inside mixed parenthetical remarks -> \citealp{key}
    for (label, year), key in ordered:
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(label) + r",\s*" + re.escape(year) + r"(?!\d)")
        text = pat.sub(lambda _m, k=key: stash(r"\citealp{" + k + "}"), text)

    return text, tokens


def tex_inline(text, lookup=None):
    stashed, tokens = inject_latex_citations(text, lookup) if lookup else (text, {})
    result = []
    for value, kinds, url in spans(stashed):
        markup = "$" + value + "$" if "math" in kinds else tex_escape(value)
        for kind in kinds:
            command = {"bold": "textbf", "italic": "emph", "sup": "textsuperscript"}.get(kind)
            if command:
                markup = "\\" + command + "{" + markup + "}"
        if url == value:
            markup = r"\url{" + url + "}"
        elif url:
            markup = r"\href{" + url + "}{" + markup + "}"
        result.append(markup)
    rendered = "".join(result)
    for marker, cmd in tokens.items():
        rendered = rendered.replace(marker, cmd)
    return rendered


def build_latex(path, blocks, references):
    lookup = build_citation_lookup(references)
    output = [
        r"\documentclass[a4paper,11pt]{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[margin=25.4mm]{geometry}",
        r"\usepackage{booktabs,graphicx,array,longtable,natbib}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\setlength{\tabcolsep}{1.1mm}",
        r"\setlength{\emergencystretch}{2em}",
        r"\title{" + tex_inline(blocks[0].text) + "}",
        r"\author{" + r"\\[3pt]".join(
            tex_inline(b.text) if b.kind == "author" else
            r"\parbox{0.95\textwidth}{\centering\small " + tex_inline(b.text) + "}"
            for b in blocks if b.kind in {"author", "affiliation"}
        ) + "}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{abstract}",
    ]
    abstract = True
    list_kind = None
    for block in blocks[1:]:
        if block.kind in {"author", "affiliation"} or block.text == "Abstract":
            continue
        if abstract and block.text.startswith("**Keywords:**"):
            output.append(r"\end{abstract}")
            abstract = False
        this_list = ("enumerate" if block.number else "itemize") if block.kind == "item" else None
        if list_kind != this_list:
            if list_kind:
                output.append(r"\end{" + list_kind + "}")
            if this_list:
                output.append(r"\begin{" + this_list + "}")
            list_kind = this_list
        if block.kind == "table":
            fractions = TABLE_WIDTHS[block.number]
            available = 159.2 - 2.2 * (len(fractions) - 1)
            columns = "".join(r">{\raggedright\arraybackslash}p{" + f"{available * f:.5f}mm" + "}"
                              for f in fractions)
            header = " & ".join(r"\textbf{" + tex_inline(cell, lookup) + "}" for cell in block.rows[0])
            caption = block.text.split("** ", 1)[1]
            output.extend([
                r"\begingroup\footnotesize",
                r"\begin{longtable}{@{}" + columns + "@{}}",
                r"\caption{" + tex_inline(caption, lookup) + r"}\\",
                r"\toprule", header + r"\\", r"\midrule", r"\endfirsthead",
                r"\toprule", header + r"\\", r"\midrule", r"\endhead",
                r"\midrule\endfoot", r"\bottomrule\endlastfoot",
                *(" & ".join(tex_inline(cell, lookup) for cell in row) + r"\\" for row in block.rows[1:]),
                r"\end{longtable}", r"\endgroup",
            ])
        elif block.kind == "figure":
            caption = block.text.split("** ", 1)[1]
            output.extend([
                r"\begin{figure}[!htbp]", r"\centering",
                rf"\includegraphics[width=159.2mm]{{../05_figures/Fig{block.number}.pdf}}",
                r"\caption{" + tex_inline(caption, lookup) + "}", r"\end{figure}",
            ])
        elif block.kind == "heading":
            label = re.sub(r"^\d+(?:\.\d+)?\.\s+|^\d+\.\d+\s+", "", block.text)
            if block.text == "References":
                output.extend([
                    r"\clearpage",
                    r"\bibliographystyle{apalike}",
                    r"\bibliography{references_cs_diagnostic_stress_test}",
                ])
                continue
            command = "subsection" if block.number == 3 else "section"
            if not re.match(r"^\d", block.text):
                command += "*"
            output.append("\\" + command + "{" + tex_inline(label) + "}")
        elif block.kind == "reference":
            continue
        else:
            prefix = r"\item " if list_kind else ""
            output.extend([prefix + tex_inline(block.text, lookup), ""])
    if list_kind:
        output.append(r"\end{" + list_kind + "}")
    output.append(r"\end{document}")
    rendered = "\n".join(output) + "\n"
    write_text(path, rendered)
    return verify_latex_bibtex(rendered, references)


def verify_latex_bibtex(tex_text, references):
    bib_keys = {r["key"] for r in references}
    cited = []
    for match in re.finditer(r"\\cite(?:p|t|alp)\{([^}]+)\}", tex_text):
        for key in match.group(1).split(","):
            cited.append(key.strip())
    cited_set = set(cited)
    missing = sorted(cited_set - bib_keys)
    unused = sorted(bib_keys - cited_set)
    require(r"\bibliography{references_cs_diagnostic_stress_test}" in tex_text,
            "LaTeX manuscript must include \\bibliography{references_cs_diagnostic_stress_test}")
    require(not missing, f"Undefined LaTeX citation keys: {missing}")
    require(not unused, f"Unused BibTeX keys not cited in LaTeX: {unused}")
    require(len(cited_set) == len(bib_keys) == 33, f"Expected 33/33 1:1 BibTeX parity, got {len(cited_set)}/{len(bib_keys)}")
    return {
        "bib_entries": len(bib_keys),
        "cited_unique_keys": len(cited_set),
        "total_cite_commands": len(cited),
        "missing_keys": missing,
        "unused_keys": unused,
        "all_http_200": all(r["http_status"] == 200 for r in references),
        "parity_pass": True,
    }


def build_bibtex(path, references):
    import unicodedata

    def bib_escape(text):
        # TeX accents let classic BibTeX sort and render the verified names.
        accents = {"\u0300": "\\" + chr(96), "\u0301": r"\'", "\u0302": r"\^",
                   "\u0303": r"\~", "\u0308": r"\"", "\u030c": r"\v",
                   "\u0327": r"\c", "\u0304": r"\="}
        special_letters = {"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "ł": "l", "Ł": "L"}
        parts = []
        for char in text:
            if char in special_letters:
                parts.append("{\\" + special_letters[char] + "}")
                continue
            decompose = unicodedata.normalize("NFD", char)
            if len(decompose) == 2 and decompose[1] in accents:
                base = r"\i" if decompose[0] == "i" else decompose[0]
                parts.append("{" + accents[decompose[1]] + "{" + base + "}}")
            else:
                parts.append(tex_escape(char))
        return "".join(parts)

    entries = []
    for record in sorted(references, key=lambda item: item["key"]):
        journal = record["journal"]
        dataset = journal in {"Zenodo", "Borealis"}
        working_paper = "preprint" in journal.lower() or "working paper" in journal.lower()
        kind = "misc" if dataset or working_paper else "article"
        fields = [
            ("author", " and ".join(record["authors"])), ("title", record["title"]),
            ("year", str(record["year"])), ("howpublished" if kind == "misc" else "journal", journal),
            ("volume", record["volume"]), ("number", record["issue"]),
            ("pages", re.sub(r"(?<=\d)[–-](?=\d)", "--", record["page"])),
        ]
        lines = [f"@{kind}{{{record['key']},"]
        for name, value in fields:
            if not value:
                continue
            escaped = bib_escape(value)
            if name == "title":
                escaped = "{" + escaped + "}"
            lines.append(f"  {name} = {{{escaped}}},")
        doi = record["doi"]
        lines.extend([f"  doi = {{{doi}}},", f"  url = {{https://doi.org/{doi}}},", "}"])
        entries.append("\n".join(lines))
    write_text(path, "\n\n".join(entries) + "\n")


def verify_pdf(path, *, promoted=False):
    import fitz

    embedded = drawn = 0
    with fitz.open(str(path)) as document:
        if promoted:
            require(len(document) == 1, f"{path.name}: expected a single figure page")
        require(len(document) > 0, f"{path.name}: no pages")
        if not promoted:
            expected = {
                "creationDate": PDF_DATE, "modDate": PDF_DATE, "creator": AUTHOR,
                "producer": "Deterministic A4 Compiler",
            }
            require(all(document.metadata[key] == value for key, value in expected.items()),
                    f"{path.name}: unexpected PDF metadata")
            check_text(" ".join(value for value in document.metadata.values() if value),
                       f"{path.name} metadata")
            identifier = hashlib.sha256(path.name.encode("ascii")).hexdigest()[:32].lower()
            id_type, trailer_id = document.xref_get_key(-1, "ID")
            require(id_type == "array" and re.findall(r"<([0-9a-f]+)>", trailer_id.lower())
                    == [identifier, identifier], f"{path.name}: unexpected trailer ID")
        for page in document:
            width, height = (WIDTH, FIGURE_HEIGHT) if promoted else (PAGE_WIDTH, PAGE_HEIGHT)
            require(page.rotation == 0 and abs(page.rect.width - width) < .001
                    and abs(page.rect.height - height) < .001, f"{path.name}: unexpected page geometry")
            embedded += len(page.get_images(full=True))
            drawn += len(page.get_image_info())
            if not promoted:
                text = page.get_text()
                check_text(text, f"{path.name} page {page.number + 1}")
                require(chr(96) not in text and "**" not in text,
                        f"{path.name} page {page.number + 1}: unrendered markup")
                for link in page.get_links():
                    if link.get("uri"):
                        check_text(link["uri"], f"{path.name} link")
        require(embedded == drawn == 0, f"{path.name}: {embedded} embedded and {drawn} drawn images")
        return len(document), embedded, drawn


def verify_docx(path):
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
        "dcterms": "http://purl.org/dc/terms/",
    }
    with ZipFile(path) as archive:
        require(all(info.date_time == (2026, 12, 7, 0, 0, 0) for info in archive.infolist()),
                f"{path.name}: ZIP timestamps differ from the fixed timestamp")
        for name in archive.namelist():
            if name.endswith((".xml", ".rels")):
                check_text(archive.read(name).decode("utf-8"), f"{path.name}/{name}")
        document = ElementTree.fromstring(archive.read("word/document.xml"))
        for paragraph in document.findall(".//w:p", ns):
            text = "".join(node.text or "" for node in paragraph.findall(".//w:t", ns))
            check_text(text, path.name)
            require(chr(96) not in text and "**" not in text, f"{path.name}: unrendered markup")
        require(len(document.findall(".//w:tbl", ns)) == 3, f"{path.name}: expected three main tables")
        extents = document.findall(".//wp:inline/wp:extent", ns)
        require(len(extents) == 4 and all(e.get("cx") == "5731200" for e in extents),
                f"{path.name}: expected four 159.20 mm figures")
        core = ElementTree.fromstring(archive.read("docProps/core.xml"))
        require(all(core.findtext(f"dcterms:{key}", namespaces=ns) == "2026-12-07T00:00:00Z"
                    for key in ("created", "modified")), f"{path.name}: invalid core dates")


def render_previews(preprint, pages, directory):
    import fitz

    directory.mkdir()
    with fitz.open(str(preprint)) as pdf:
        for index in sorted(pages):
            pdf[index].get_pixmap(dpi=150, colorspace=fitz.csRGB, alpha=False).save(
                str(directory / f"page-{index + 1:03d}.png")
            )


def file_digest(path):
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)
            size += len(chunk)
    return {"sha256": sha256.hexdigest(), "bytes": size}


def project_manifest(staged_outputs):
    paths = {
        *(ROOT / "03_analysis_code").glob("*.py"),
        *TABLES.glob("*"),
        *FIGURES.glob("Fig*.pdf"), *FIGURES.glob("Fig*.png"),
        FIGURES / "HUMAN_SELECTION_RECORD.md",
        FIGURES / "STYLE_PROVENANCE.md",
        FIGURES / "mined_replication_repos.json",
        FIGURES / "technical_qa_report.json",
        *MANUSCRIPT.glob("*"),
        AUDIT / "deai_strict_wmbe_audit.json",
        AUDIT / "bib_audit_report.json",
        AUDIT / "v1_0_vs_v1_1_diff_audit.json",
        *staged_outputs,
    }
    for required in (FIGURES / "HUMAN_SELECTION_RECORD.md", AUDIT / "deai_strict_wmbe_audit.json"):
        require(required.is_file(), f"Missing manifest input: {required.relative_to(ROOT)}")
    return {
        path.relative_to(ROOT).as_posix(): file_digest(staged_outputs.get(path, path))
        for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())
        if path in staged_outputs or path.is_file()
    }


def main():
    from PIL import Image

    source, raw_matches = manuscript_source()
    blocks = parse_manuscript(source)
    references = read_references(blocks)
    supplement = list(read_supplement())
    raster_stats = {}
    for i in range(1, 5):
        figure = FIGURES / f"Fig{i}.pdf"
        raster_stats[figure.name] = verify_pdf(figure, promoted=True)
        with Image.open(FIGURES / f"Fig{i}.png") as image:
            dpi = image.info.get("dpi", ())
            require(image.format == "PNG" and image.mode == "RGB" and len(dpi) == 2
                    and all(abs(value - 600) < .1 for value in dpi),
                    f"Fig{i}.png: expected 600 DPI RGB PNG")
    with TemporaryDirectory(prefix=".compile-", dir=ROOT) as temporary:
        stage = Path(temporary)
        preprint, si, docx, tex, bib = (stage / name for name in OUTPUTS)
        title = blocks[0].text
        figure_pages = build_pdf(preprint, title, blocks=blocks)
        build_pdf(si, title, supplement=supplement)
        build_docx(docx, blocks)
        bib_audit = build_latex(tex, blocks, references)
        build_bibtex(bib, references)
        bib_audit_staged = stage / "bib_audit_report.json"
        write_text(bib_audit_staged, json.dumps(bib_audit, ensure_ascii=False, indent=2) + "\n")
        for path in (preprint, si):
            raster_stats[path.name] = verify_pdf(path)
        verify_docx(docx)
        for path in (tex, bib):
            check_text(path.read_text(encoding="utf-8"), path.name)
        previews = stage / "a4_page_previews"
        render_previews(preprint, figure_pages, previews)
        stray = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                       if p.is_file() and p.name.lower().endswith(".aux.xml"))
        require(not stray, f"Unexpected .aux.xml files: {', '.join(stray)}")
        staged_outputs = {MANUSCRIPT / name: stage / name for name in OUTPUTS}
        staged_outputs[AUDIT / "bib_audit_report.json"] = bib_audit_staged
        manifest = project_manifest(staged_outputs)
        manifest_path = stage / "MANIFEST_SHA256.json"
        write_text(manifest_path, json.dumps({"files": manifest}, ensure_ascii=False, indent=2) + "\n")

        for target, staged in staged_outputs.items():
            staged.replace(target)
        target_directory = AUDIT / previews.name
        target_directory.mkdir(exist_ok=True)
        for preview in sorted(previews.iterdir()):
            preview.replace(target_directory / preview.name)
        manifest_path.replace(AUDIT / manifest_path.name)

    for name, (pages, embedded, drawn) in raster_stats.items():
        print(f"{name}: {pages} page(s), {embedded} embedded and {drawn} drawn raster images")
    if raw_matches:
        print(f"{SOURCE.name}: {raw_matches} forbidden matches in raw absolute figure targets; "
              "0 after validating and normalizing those targets in memory")
    print(f"BibTeX 1:1 parity: {bib_audit['cited_unique_keys']}/{bib_audit['bib_entries']} keys cited ({bib_audit['total_cite_commands']} commands), 0 unused, 0 missing")
    print(f"Manifest: {len(manifest)} files; {len(figure_pages)} A4 previews; 0 .aux.xml files")
    for name in OUTPUTS:
        entry = manifest[(MANUSCRIPT / name).relative_to(ROOT).as_posix()]
        print(f"{entry['sha256']}  {name}")


if __name__ == "__main__":
    main()
