# ChronoWeave v0.2: retrieval vettoriale temporale con evidenza per fonte

**Research artifact riproducibile - agosto 2026**

## Abstract

ChronoWeave e un indice per retrieval AI in cui similarita semantica, freschezza temporale, affidabilita dell'evidenza e corroborazione sono componenti esplicite della query. La versione 0.2 introduce un punteggio normalizzato con pesi configurabili, un ledger di evidenza per fonte e gruppo di correlazione, backend intercambiabili (flat, LSH temporale, FAISS flat e FAISS HNSW), e persistenza JSONL WAL con snapshot atomici e update idempotenti. Il benchmark seeded confronta l'LSH nativo, il ranking esatto e FAISS `IndexFlatIP` seguito da post-filter temporale/evidenziale. A 8.000 vettori, l'LSH nativo raggiunge `trusted@1=0,979` con 2,4 candidati/query e p50 31,58x inferiore al ranking esatto, ma `recall@10=0,210`; FAISS post-filter conserva `trusted@1=1,000` e `recall@10=0,866`, ma su questo micro-benchmark CPU a 32 dimensioni non supera l'LSH in latenza. I risultati espongono il compromesso, non una pretesa di dominanza universale.

## 1. Problema

Un motore ANN tradizionale privilegia la vicinanza nello spazio degli embedding. Un sistema RAG o una memoria di agente deve spesso aggiungere due domande: quanto e recente il record e quanto e corroborata la sua fonte? Lasciare entrambe come filtro post-hoc puo sprecare candidati e rende il ranking poco ispezionabile.

ChronoWeave separa il problema in due livelli: un backend produce candidati semantici e il core applica una semantica comune per tempo ed evidenza. Il backend LSH nativo fa un passo ulteriore: rende il bin temporale parte dell'indirizzo e scarta intere epoche prima dello scoring.

## 2. Score configurabile

Per query normalizzata `q`, record `r`, eta `Delta`, massa di supporto aggregata `S` e contraddizione `C`:

```text
semantic = max(0, cosine(q, r))
recency  = exp(-lambda * Delta)
reliability = (S + a) / (S + C + 2a)
strength = S / (S + h)
```

Con pesi non negativi `ws, wt, we, wc`, di somma positiva:

```text
Score = (ws*semantic + wt*recency + we*reliability + wc*strength)
        / (ws + wt + we + wc)
```

Ogni termine e in `[0,1]`, dunque il trade-off e riproducibile e auditabile. I test dimostrano monotonicita rispetto a similarita, freschezza, supporto e contraddizione.

## 3. Evidenza per fonte

Ogni record conserva un ledger `source_id -> (group_id, weight, support, contradiction)`. Le osservazioni della stessa fonte si accumulano. Per ogni gruppo di correlazione contribuisce soltanto la massa pesata piu forte; gruppi indipendenti vengono sommati:

```text
S = sum_g max_{j in g}(weight_j * support_j)
C = sum_g max_{j in g}(weight_j * contradiction_j)
```

La regola evita che fonti sindacate siano contate come conferme indipendenti. La classificazione delle fonti e una policy dell'applicazione, non una verita automatica dell'indice.

## 4. Backend e persistenza

La API `VectorBackend` permette flat exact, LSH temporale e adapter FAISS. `faiss-flat` usa `IndexFlatIP`; `faiss-hnsw` usa `IndexHNSWFlat` come adapter di riferimento e ricostruisce l'indice agli update. Entrambi applicano tempo ed evidenza dopo la generazione di candidati.

Con `storage_path`, ogni upsert viene fsyncato nel WAL prima della mutazione in memoria. `mutation_id` garantisce idempotenza; contenuto e metadati scelgono deterministicamente il massimo `(timestamp, mutation_id)`, mentre le contribuzioni di fonti diverse commutano. Un `RLock` rende le operazioni linearizzabili nel processo; writer cooperativi fra processi usano un lock advisory e `sync()`.

## 5. Metodo sperimentale

Il workload contiene 48 topic, un record recente verificato, un near-duplicate ancora piu vicino ma contestato e una coda storica. Sono usati dimensione 32, 12 iperpiani, raggio 1, bin da 60 unita, finestra `timestamp >= 900`, cardinalita 2.000/4.000/8.000 e seed 11/29/47.

I metodi sono: `ChronoWeave-LSH`, `ExactEvidence` (oracle flat), `SemanticLSH` e `FaissFlatPostFilter`. FAISS recupera `k*128` candidati semantici e poi applica esattamente lo stesso filtro/ranking del core. Le metriche comprendono `trusted@1`, `topic@1`, `recall@10` rispetto all'oracolo, p50/p95, candidati e memoria stimata.

## 6. Risultati

| N | Metodo | trusted@1 | recall@10 | p50 ms | candidati | speedup vs exact |
|---:|---|---:|---:|---:|---:|---:|
| 2.000 | ChronoWeave-LSH | 0,979 | 0,210 | 0,0554 | 2,4 | 14,32x |
| 2.000 | ExactEvidence | 1,000 | 1,000 | 0,7935 | 2.000,0 | 1,00x |
| 2.000 | FaissFlatPostFilter | 1,000 | 1,000 | 2,0564 | 1.280,0 | 0,39x |
| 8.000 | ChronoWeave-LSH | 0,979 | 0,210 | 0,0573 | 2,4 | 31,58x |
| 8.000 | ExactEvidence | 1,000 | 1,000 | 1,8108 | 8.000,0 | 1,00x |
| 8.000 | FaissFlatPostFilter | 1,000 | 0,866 | 2,1562 | 1.280,0 | 0,84x |

![Benchmark v0.2](../results/benchmark_chart.png)

L'LSH ottiene il risultato affidabile grazie allo score di evidenza; `SemanticLSH`, con gli stessi candidati ma senza score evidenziale, ottiene `trusted@1=0,000`. Il prezzo dell'LSH e la recall@10 bassa. FAISS flat conserva alta recall, ma in questa configurazione il post-filter di 1.280 candidati e l'overhead Python rendono la query piu lenta: e un dato importante, non un difetto da nascondere.

## 7. Limiti

Il benchmark e sintetico, a dimensione bassa e non e un confronto con FAISS/HNSW ottimizzati su hardware dedicato. L'HNSW adapter privilegia trasparenza e ricostruisce agli update; non e un percorso write-heavy. Il WAL non offre consenso distribuito, cifratura, sharding o difesa da fonti ostili. Per produzione occorrono dataset reali, calibrazione delle sorgenti, profiling nativo e un log transazionale condiviso.

## 8. Conclusione

ChronoWeave v0.2 trasforma tempo ed evidenza in un contratto quantitativo: lo stesso core puo essere posto sopra LSH, ricerca esatta e FAISS. Il beneficio del layout LSH e un pruning drastico; il costo e una perdita di recall esplicitamente misurata. L'artefatto fornisce quindi una base riproducibile per sperimentare retrieval AI affidabile, non un sostituto indifferenziato di ogni vector database.

## Riferimenti

[1] M. Charikar. *Similarity Estimation Techniques from Rounding Algorithms.* STOC, 2002.

[2] Y. Malkov e D. Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* arXiv:1603.09320, 2016.

[3] J. Johnson, M. Douze e H. Jegou. *Billion-scale similarity search with GPUs.* arXiv:1702.08734, 2017.
