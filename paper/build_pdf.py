"""Build the ChronoWeave v0.2 paper as a publication-ready PDF."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper" / "ChronoWeave_Paper.pdf"
RESULTS = ROOT / "results" / "benchmark_results.json"
CHART = ROOT / "results" / "benchmark_chart.png"
NAVY, BLUE, MUTED, PALE = "#102A43", "#1967A9", "#52606D", "#EAF2F8"


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=29,
                                leading=33, textColor=colors.HexColor(NAVY), alignment=TA_CENTER, spaceAfter=8),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=15,
                                   leading=19, textColor=colors.HexColor(BLUE), alignment=TA_CENTER, spaceAfter=24),
        "kicker": ParagraphStyle("Kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.5,
                                 leading=12, textColor=colors.HexColor(BLUE), alignment=TA_CENTER, spaceAfter=12),
        "meta": ParagraphStyle("Meta", parent=base["Normal"], fontName="Helvetica", fontSize=9.2,
                               leading=12, textColor=colors.HexColor(MUTED), alignment=TA_CENTER),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14.5,
                             leading=17, textColor=colors.HexColor(BLUE), spaceBefore=13, spaceAfter=6,
                             keepWithNext=True),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                             leading=14, textColor=colors.HexColor(BLUE), spaceBefore=8, spaceAfter=4,
                             keepWithNext=True),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.4,
                                leading=13.1, alignment=TA_JUSTIFY, spaceAfter=6),
        "abstract": ParagraphStyle("Abstract", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
                                    leading=13.3, alignment=TA_JUSTIFY, spaceAfter=6,
                                    borderColor=colors.HexColor("#C9D9E8"), borderWidth=0.7,
                                    borderPadding=8, backColor=colors.HexColor("#F8FBFE")),
        "small": ParagraphStyle("Small", parent=base["Normal"], fontName="Helvetica", fontSize=8.4,
                                 leading=11, textColor=colors.HexColor(MUTED), spaceAfter=5),
        "equation": ParagraphStyle("Equation", parent=base["Code"], fontName="Courier", fontSize=8.6,
                                    leading=12, textColor=colors.HexColor(NAVY), alignment=TA_CENTER,
                                    spaceBefore=2, spaceAfter=4),
        "code": ParagraphStyle("Code", parent=base["Code"], fontName="Courier", fontSize=7.6,
                                leading=10.2, textColor=colors.HexColor(NAVY), backColor=colors.HexColor("#F2F4F7"),
                                borderColor=colors.HexColor("#D9E2EC"), borderWidth=0.5, borderPadding=6,
                                spaceAfter=7),
        "caption": ParagraphStyle("Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.2,
                                   leading=10.5, textColor=colors.HexColor(MUTED), spaceAfter=3),
    }


def p(text, style):
    return Paragraph(text, style)


def result_table(rows):
    data = [["N", "Metodo", "trusted@1", "recall@10", "p50 ms", "candidati", "speedup"]]
    for item in rows:
        data.append([
            f"{item['size']:,}", item["method"], f"{item['trusted_at_1']:.3f}",
            f"{item['recall_at_10']:.3f}", f"{item['p50_ms']:.4f}",
            f"{item['candidates_mean']:.1f}", f"{item['speedup_vs_exact']:.2f}x",
        ])
    table = Table(data, colWidths=[0.48*cm, 3.05*cm, 1.62*cm, 1.62*cm, 1.45*cm, 1.68*cm, 1.55*cm], repeatRows=1)
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALE)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.7),
        ("LEADING", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D9E8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]
    for index, row in enumerate(rows, 1):
        if row["method"] == "ChronoWeave-LSH":
            commands += [("BACKGROUND", (0, index), (-1, index), colors.HexColor("#F6FAFD")),
                         ("FONTNAME", (0, index), (-1, index), "Helvetica-Bold")]
    table.setStyle(TableStyle(commands))
    return table


def header_footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9E2EC"))
    canvas.line(document.leftMargin, A4[1]-0.55*cm, A4[0]-document.rightMargin, A4[1]-0.55*cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawRightString(A4[0]-document.rightMargin, A4[1]-0.39*cm, "ChronoWeave | research artifact v0.2")
    canvas.drawRightString(A4[0]-document.rightMargin, 0.43*cm, f"Pagina {document.page}")
    canvas.restoreState()


def main():
    if not RESULTS.exists() or not CHART.exists():
        raise FileNotFoundError("Run benchmarks/run_benchmarks.py and render_chart.py first")
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    st = styles()
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=1.65*cm, rightMargin=1.65*cm,
                            topMargin=1.6*cm, bottomMargin=1.35*cm,
                            title="ChronoWeave v0.2: retrieval vettoriale temporale con evidenza per fonte",
                            author="ChronoWeave research prototype")
    story = [
        Spacer(1, 5.2*cm), p("RESEARCH ARTIFACT", st["kicker"]), p("ChronoWeave", st["title"]),
        p("Retrieval vettoriale temporale con evidenza per fonte", st["subtitle"]), Spacer(1, 1.0*cm),
        p("Astrazione, specifica formale, implementazione e benchmark riproducibili", st["meta"]),
        Spacer(1, 8.0*cm), p("Versione 0.2 | agosto 2026", st["meta"]),
        p("Artefatto software per repository GitHub", st["meta"]), PageBreak(),
        p("Abstract", st["h1"]),
        p("ChronoWeave e un indice per retrieval AI in cui similarita semantica, freschezza temporale, affidabilita dell'evidenza e corroborazione sono componenti esplicite della query. La versione 0.2 introduce un punteggio normalizzato con pesi configurabili, un ledger per fonte e gruppo di correlazione, backend intercambiabili (flat, LSH temporale, FAISS flat e FAISS HNSW), e persistenza JSONL WAL con snapshot atomici e update idempotenti. Il benchmark seeded confronta l'LSH nativo, il ranking esatto e FAISS IndexFlatIP seguito da post-filter temporale/evidenziale. A 8.000 vettori, LSH nativo raggiunge trusted@1=0,979 con 2,4 candidati/query e p50 31,58x inferiore al ranking esatto, ma recall@10=0,210. FAISS post-filter conserva trusted@1=1,000 e recall@10=0,866, ma non supera LSH in latenza su questo micro-benchmark CPU. I risultati rendono esplicito un compromesso, non una pretesa di dominanza universale.", st["abstract"]),
        p("<i>Parole chiave:</i> RAG; memoria di agenti; evidence-aware retrieval; LSH; FAISS; WAL.", st["small"]),
        p("1. Problema e contributo", st["h1"]),
        p("Un motore ANN tradizionale privilegia la vicinanza nello spazio degli embedding; una memoria per agenti deve spesso considerare anche quando un'informazione e stata osservata e quanto sia corroborata. Lasciare tempo e affidabilita come filtro post-hoc puo sprecare candidati e rende il ranking poco ispezionabile.", st["body"]),
        p("ChronoWeave separa candidati e semantica: un backend produce vicini semantici e il core applica un contratto comune per tempo ed evidenza. LSH rende inoltre il bin temporale parte dell'indirizzo, eliminando epoche intere prima dello scoring. I contributi sono score pesato esplicito e test di monotonicita, aggregazione anti-sindacazione per fonti, API backend, WAL con recovery e update concorrenti cooperativi, e benchmark con FAISS post-filter.", st["body"]),
        p("2. Score configurabile", st["h1"]),
        p("Per una query normalizzata q, record r, eta Delta, supporto aggregato S e contraddizione C, tutti i segnali sono normalizzati nell'intervallo [0,1].", st["body"]),
        p("semantic=max(0, cos(q,r)); recency=exp(-lambda Delta); reliability=(S+a)/(S+C+2a); strength=S/(S+h)", st["equation"]),
        p("Score(q,r)=(ws*semantic + wt*recency + we*reliability + wc*strength)/(ws+wt+we+wc)", st["equation"]),
        p("I pesi sono non negativi e a somma positiva, quindi rendono il trade-off auditabile. I test verificano monotonicita: aumentare similarita, freschezza o supporto non abbassa lo score; aumentare la contraddizione non lo alza.", st["body"]),
        p("3. Evidenza per fonte e backend", st["h1"]),
        p("Ogni record conserva source_id -> (group_id, peso, supporto, contraddizione). La stessa fonte si accumula; entro ogni gruppo di correlazione conta solo la massa pesata massima. Gruppi distinti sono sommati.", st["body"]),
        p("S=sum_g max_(j in g)(weight_j*support_j); C=sum_g max_(j in g)(weight_j*contradiction_j)", st["equation"]),
        p("Questa regola evita che copie sindacate siano interpretate come conferme indipendenti. La API VectorBackend ammette flat exact, LSH temporale, faiss-flat e faiss-hnsw. I backend FAISS applicano tempo ed evidenza nel core; l'adapter HNSW ricostruisce agli update e non e un percorso write-heavy.", st["body"]),
        p("index = ChronoWeave(768, backend='lsh', weights=ScoringWeights(.45,.15,.30,.10))<br/>index.upsert('claim:7', vector, timestamp=now, source_id='crossref', source_group='scholarly')<br/>hits, trace = index.query(query, now=now, min_timestamp=now-30*86400, k=8, with_trace=True)", st["code"]),
        p("4. Persistenza e concorrenza", st["h1"]),
        p("Con storage_path, ogni upsert e appenduto e fsyncato nel JSONL WAL prima dell'applicazione in memoria. mutation_id rende i retry idempotenti; per contenuto e metadati prevale deterministicamente la coppia massima (timestamp, mutation_id), mentre le contribuzioni di fonti differenti sono commutative. Un RLock rende le operazioni linearizzabili nel processo. Writer cooperativi fra processi usano lock advisory sul WAL e sync() per leggere append altrui; checkpoint() scrive uno snapshot atomico e tronca il log sotto lo stesso lock.", st["body"]),
        p("5. Metodo sperimentale", st["h1"]),
        p("Il workload sintetico contiene 48 topic, un record recente verificato, un near-duplicate ancora piu vicino ma contestato e una coda storica. Configurazione: embedding 32D, 12 iperpiani, probe radius 1, bin da 60 unita, finestra timestamp>=900, N=2.000/4.000/8.000 e seed 11/29/47. ExactEvidence e l'oracolo flat con lo stesso score; SemanticLSH mantiene i candidati LSH senza evidenza; FaissFlatPostFilter e un reale IndexFlatIP con budget k*128 e post-filter identico.", st["body"]),
        p("Metriche: trusted@1, topic@1, recall@10 rispetto all'oracolo, p50/p95 di latenza, candidati, memoria stimata e picco Python (che esclude le allocazioni native di FAISS).", st["body"]),
        p("6. Risultati", st["h1"]), p("Tabella 1. Mediana di tre seed; candidates e il numero medio di record valutati dallo scoring.", st["caption"]), result_table(rows), Spacer(1, 0.18*cm),
        p("Figura 1. Latenza p50 e candidati valutati, generati dal runner del repository.", st["caption"]),
        Image(str(CHART), width=16.4*cm, height=8.95*cm),
        p("6.1 Interpretazione", st["h2"]),
        p("A 8.000 record ChronoWeave-LSH e 31,58x piu rapido dell'oracolo ExactEvidence nel p50 (0,0573 contro 1,8108 ms) e valuta 2,4 record contro 8.000, ma conserva solo recall@10=0,210. Con gli stessi candidati, SemanticLSH ha trusted@1=0,000: la differenza dipende dalla semantica di evidenza, non da un vantaggio geometrico. FAISS post-filter conserva alta accuracy ma qui e piu lento dell'oracolo Python per overhead e budget di 1.280 candidati; non viene quindi presentato come battuto universalmente.", st["body"]),
        p("7. Limiti e conclusione", st["h1"]),
        p("Il benchmark e sintetico e a bassa dimensionalita. Non dimostra superiorita su dataset ANN standard, su FAISS/HNSW ottimizzati o in produzione distribuita. Il WAL non offre consenso, cifratura, sharding o difesa da fonti ostili; le policy di reputazione devono essere calibrate dal chiamante. Il contributo e un contratto riproducibile: LSH batte il ranking esatto sul costo di query nel workload in scope, in cambio di una perdita di recall chiaramente misurata.", st["body"]),
        p("ChronoWeave v0.2 offre una base sperimentale per retrieval AI dove tempo, provenienza e conflitto non sono metadati opachi ma componenti quantitative del layout e del ranking.", st["body"]),
        p("Riferimenti", st["h1"]),
        p("[1] M. Charikar. <i>Similarity Estimation Techniques from Rounding Algorithms.</i> STOC, 2002.", st["small"]),
        p("[2] Y. Malkov e D. Yashunin. <i>Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.</i> arXiv:1603.09320, 2016.", st["small"]),
        p("[3] J. Johnson, M. Douze e H. Jegou. <i>Billion-scale similarity search with GPUs.</i> arXiv:1702.08734, 2017.", st["small"]),
    ]
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
