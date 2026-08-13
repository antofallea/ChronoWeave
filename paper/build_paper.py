"""Build the ChronoWeave v0.2 paper as an accessible DOCX artifact."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(
    r"C:\Users\hacki\.codex\plugins\cache\openai-primary-runtime\documents"
    r"\26.812.11052\skills\documents\scripts"
)
sys.path.insert(0, str(SCRIPTS))
from table_geometry import apply_table_geometry  # noqa: E402

OUTPUT = ROOT / "paper" / "ChronoWeave_Paper.docx"
RESULTS = ROOT / "results" / "benchmark_results.json"
CHART = ROOT / "results" / "benchmark_chart.png"

# Design system: standard_business_brief, with editorial_cover as the first-page
# header pattern. The exact base tokens are encoded in configure().
NAVY, BLUE, MUTED, PALE, PALE_ROW = "0B2545", "2E74B5", "5B6573", "E8EEF5", "F4F6F9"


def font(run, *, size=11, color="000000", bold=False, italic=False, name="Calibri"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold, run.italic = bold, italic
    return run


def shade(cell, color):
    properties = cell._tc.get_or_add_tcPr()
    node = OxmlElement("w:shd")
    node.set(qn("w:fill"), color)
    properties.append(node)


def repeat_header(row):
    properties = row._tr.get_or_add_trPr()
    node = OxmlElement("w:tblHeader")
    node.set(qn("w:val"), "true")
    properties.append(node)


def page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instruction, end))


def bottom_rule(paragraph, color="D7DBE2"):
    properties = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "5")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    properties.append(borders)


def paragraph(doc, text, *, size=11, color="000000", bold=False, italic=False,
              align=None, before=0, after=6, style=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.10
    font(p.add_run(text), size=size, color=color, bold=bold, italic=italic)
    return p


def heading(doc, text, level=1):
    return paragraph(doc, text, style=f"Heading {level}", after=5)


def equation(doc, text):
    p = paragraph(doc, text, size=9.5, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER,
                  before=3, after=5)
    for run in p.runs:
        font(run, size=9.5, color=NAVY, name="Cambria Math")


def code(doc, text):
    table = doc.add_table(rows=1, cols=1)
    apply_table_geometry(table, [9360], indent_dxa=120)
    # Word tables are announced to assistive technologies; mark the single
    # descriptive row as a header so the code block is not an unlabelled grid.
    repeat_header(table.rows[0])
    cell = table.cell(0, 0)
    shade(cell, "F2F4F7")
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    font(p.add_run(text), size=8.5, color=NAVY, name="Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def cell_text(cell, value, *, header=False, highlight=False, center=False):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if header:
        shade(cell, PALE)
    elif highlight:
        shade(cell, PALE_ROW)
    p = cell.paragraphs[0]
    p.clear()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    font(p.add_run(str(value)), size=7.8, color=NAVY if header else "000000", bold=header or highlight)


def results_table(doc, rows):
    paragraph(doc, "Tabella 1. Mediana di tre seed; candidates e il numero medio di record valutati dallo scoring.",
              size=8.8, color=MUTED, italic=True, before=4, after=4)
    widths = [650, 2500, 1100, 1100, 1100, 1450, 1460]
    table = doc.add_table(rows=1, cols=len(widths))
    apply_table_geometry(table, widths)
    headers = ("N", "Metodo", "trusted@1", "recall@10", "p50 ms", "candidati", "speedup")
    for cell, value in zip(table.rows[0].cells, headers):
        cell_text(cell, value, header=True, center=True)
    repeat_header(table.rows[0])
    for row in rows:
        cells = table.add_row().cells
        values = (
            f"{row['size']:,}", row["method"], f"{row['trusted_at_1']:.3f}",
            f"{row['recall_at_10']:.3f}", f"{row['p50_ms']:.4f}",
            f"{row['candidates_mean']:.1f}", f"{row['speedup_vs_exact']:.2f}x",
        )
        native = row["method"] == "ChronoWeave-LSH"
        for index, (cell, value) in enumerate(zip(cells, values)):
            cell_text(cell, value, highlight=native, center=index != 1)
    apply_table_geometry(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def configure(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10
    for level, size, before, after in ((1, 16, 16, 8), (2, 13, 12, 6), (3, 12, 8, 4)):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(BLUE)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    font(header.add_run("ChronoWeave | research artifact v0.2"), size=8.3, color=MUTED)
    bottom_rule(header)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    font(footer.add_run("Pagina "), size=8.3, color=MUTED)
    page_field(footer)


def main():
    if not RESULTS.exists() or not CHART.exists():
        raise FileNotFoundError("Run benchmarks/run_benchmarks.py and render_chart.py first")
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    doc = Document()
    configure(doc)
    doc.core_properties.title = "ChronoWeave v0.2: retrieval vettoriale temporale con evidenza per fonte"
    doc.core_properties.author = "ChronoWeave research prototype"
    doc.core_properties.subject = "AI retrieval data structure"

    paragraph(doc, "RESEARCH ARTIFACT", size=10, color=BLUE, bold=True,
              align=WD_ALIGN_PARAGRAPH.CENTER, before=105, after=12)
    paragraph(doc, "ChronoWeave", size=30, color=NAVY, bold=True,
              align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    paragraph(doc, "Retrieval vettoriale temporale con evidenza per fonte", size=16,
              color=BLUE, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
    paragraph(doc, "Astrazione, specifica formale, implementazione e benchmark riproducibili",
              size=11, color=MUTED, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=100)
    paragraph(doc, "Versione 0.2 | agosto 2026", size=10, color=NAVY, bold=True,
              align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    paragraph(doc, "Artefatto software per repository GitHub", size=9, color=MUTED,
              align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    doc.add_page_break()

    heading(doc, "Abstract")
    paragraph(doc, "ChronoWeave e un indice per retrieval AI in cui similarita semantica, freschezza temporale, affidabilita dell'evidenza e corroborazione sono componenti esplicite della query. La versione 0.2 introduce un punteggio normalizzato con pesi configurabili, un ledger per fonte e gruppo di correlazione, backend intercambiabili (flat, LSH temporale, FAISS flat e FAISS HNSW), e persistenza JSONL WAL con snapshot atomici e update idempotenti. Il benchmark seeded confronta l'LSH nativo, il ranking esatto e FAISS IndexFlatIP seguito da post-filter temporale/evidenziale. A 8.000 vettori, LSH nativo raggiunge trusted@1=0,979 con 2,4 candidati/query e p50 31,58x inferiore al ranking esatto, ma recall@10=0,210. FAISS post-filter conserva trusted@1=1,000 e recall@10=0,866, ma non supera LSH in latenza su questo micro-benchmark CPU. I risultati rendono esplicito un compromesso, non una pretesa di dominanza universale.")
    paragraph(doc, "Parole chiave: RAG; memoria di agenti; evidence-aware retrieval; LSH; FAISS; WAL.",
              size=9.2, color=MUTED, italic=True, after=9)

    heading(doc, "1. Problema e contributo")
    paragraph(doc, "Un motore ANN tradizionale privilegia la vicinanza nello spazio degli embedding; una memoria per agenti deve spesso considerare anche quando un'informazione e stata osservata e quanto sia corroborata. Lasciare tempo e affidabilita come filtro post-hoc puo sprecare candidati e rende il ranking poco ispezionabile.")
    paragraph(doc, "ChronoWeave separa candidati e semantica: un backend produce vicini semantici e il core applica un contratto comune per tempo ed evidenza. LSH rende inoltre il bin temporale parte dell'indirizzo, eliminando epoche intere prima dello scoring. I contributi sono (i) score pesato esplicito e test di monotonicita, (ii) aggregazione anti-sindacazione per fonti, (iii) API backend, (iv) WAL con recovery e update concorrenti cooperativi, e (v) benchmark con FAISS post-filter.")

    heading(doc, "2. Score configurabile")
    paragraph(doc, "Per una query normalizzata q, record r, eta Delta, supporto aggregato S e contraddizione C, tutti i segnali sono normalizzati nell'intervallo [0,1].")
    equation(doc, "semantic=max(0, cos(q,r));  recency=exp(-lambda Delta);  reliability=(S+a)/(S+C+2a);  strength=S/(S+h)")
    equation(doc, "Score(q,r)=(ws*semantic + wt*recency + we*reliability + wc*strength)/(ws+wt+we+wc)")
    paragraph(doc, "I pesi sono non negativi e a somma positiva, quindi rendono il trade-off auditabile. I test verificano monotonicita: aumentare similarita, freschezza o supporto non abbassa lo score; aumentare la contraddizione non lo alza.")

    heading(doc, "3. Evidenza per fonte e backend")
    paragraph(doc, "Ogni record conserva source_id -> (group_id, peso, supporto, contraddizione). La stessa fonte si accumula; entro ogni gruppo di correlazione conta solo la massa pesata massima. Gruppi distinti sono sommati.")
    equation(doc, "S=sum_g max_(j in g)(weight_j*support_j);  C=sum_g max_(j in g)(weight_j*contradiction_j)")
    paragraph(doc, "Questa regola evita che copie sindacate siano interpretate come conferme indipendenti. La API VectorBackend ammette flat exact, LSH temporale, faiss-flat e faiss-hnsw. I backend FAISS usano il modello add/search dell'indice e applicano tempo/evidenza nel core; l'adapter HNSW ricostruisce agli update e non e un percorso write-heavy.")
    code(doc, "index = ChronoWeave(768, backend='lsh', weights=ScoringWeights(.45,.15,.30,.10))\nindex.upsert('claim:7', vector, timestamp=now, source_id='crossref', source_group='scholarly')\nhits, trace = index.query(query, now=now, min_timestamp=now-30*86400, k=8, with_trace=True)")

    heading(doc, "4. Persistenza e concorrenza")
    paragraph(doc, "Con storage_path, ogni upsert e appenduto e fsyncato nel JSONL WAL prima dell'applicazione in memoria. mutation_id rende i retry idempotenti; per contenuto e metadati prevale deterministicamente la coppia massima (timestamp, mutation_id), mentre le contribuzioni di fonti differenti sono commutative. Un RLock rende le operazioni linearizzabili nel processo. Writer cooperativi fra processi usano lock advisory sul WAL e sync() per leggere append altrui; checkpoint() scrive uno snapshot atomico e tronca il log sotto lo stesso lock.")

    heading(doc, "5. Metodo sperimentale")
    paragraph(doc, "Il workload sintetico contiene 48 topic, un record recente verificato, un near-duplicate ancora piu vicino ma contestato e una coda storica. Configurazione: embedding 32D, 12 iperpiani, probe radius 1, bin da 60 unita, finestra timestamp>=900, N=2.000/4.000/8.000 e seed 11/29/47. ExactEvidence e l'oracolo flat con lo stesso score; SemanticLSH mantiene i candidati LSH senza evidenza; FaissFlatPostFilter e un reale IndexFlatIP con budget k*128 e post-filter identico.")
    paragraph(doc, "Metriche: trusted@1, topic@1, recall@10 rispetto all'oracolo, p50/p95 di latenza, candidati, memoria stimata e picco Python (che esclude le allocazioni native di FAISS).")

    heading(doc, "6. Risultati")
    results_table(doc, rows)
    paragraph(doc, "Figura 1. Latenza p50 e candidati valutati, generati dal runner del repository.",
              size=8.8, color=MUTED, italic=True, after=3)
    image = doc.add_picture(str(CHART), width=Inches(6.35))
    image._inline.docPr.set("descr", "Benchmark: p50 latency and candidates for ChronoWeave LSH, exact evidence, semantic LSH, and FAISS post-filter at three dataset sizes.")
    image._inline.docPr.set("title", "ChronoWeave benchmark v0.2")
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading(doc, "6.1 Interpretazione", 2)
    paragraph(doc, "A 8.000 record ChronoWeave-LSH e 31,58x piu rapido dell'oracolo ExactEvidence nel p50 (0,0573 contro 1,8108 ms) e valuta 2,4 record contro 8.000, ma conserva solo recall@10=0,210. Con gli stessi candidati, SemanticLSH ha trusted@1=0,000: la differenza dipende dalla semantica di evidenza, non da un vantaggio geometrico. FAISS post-filter conserva alta accuracy ma qui e piu lento dell'oracolo Python per overhead e budget di 1.280 candidati; non viene quindi presentato come battuto universalmente.")

    heading(doc, "7. Limiti e conclusione")
    paragraph(doc, "Il benchmark e sintetico e a bassa dimensionalita. Non dimostra superiorita su dataset ANN standard, su FAISS/HNSW ottimizzati o in produzione distribuita. Il WAL non offre consenso, cifratura, sharding o difesa da fonti ostili; le policy di reputazione devono essere calibrate dal chiamante. Il contributo e un contratto riproducibile: LSH batte il ranking esatto sul costo di query nel workload in scope, in cambio di una perdita di recall chiaramente misurata.")
    paragraph(doc, "ChronoWeave v0.2 offre una base sperimentale per retrieval AI dove tempo, provenienza e conflitto non sono metadati opachi ma componenti quantitative del layout e del ranking.")

    heading(doc, "Riferimenti")
    for reference in (
        "[1] M. Charikar. Similarity Estimation Techniques from Rounding Algorithms. STOC, 2002.",
        "[2] Y. Malkov e D. Yashunin. Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. arXiv:1603.09320, 2016.",
        "[3] J. Johnson, M. Douze e H. Jegou. Billion-scale similarity search with GPUs. arXiv:1702.08734, 2017.",
    ):
        paragraph(doc, reference, size=8.8, after=3)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
