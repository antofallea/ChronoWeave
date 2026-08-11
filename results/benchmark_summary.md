# Benchmark results

The FAISS result is a real FAISS `IndexFlatIP` retrieval followed by ChronoWeave's time/evidence post-filter.

| N | Method | trusted@1 | topic@1 | recall@10 | p50 ms | p95 ms | candidates | index MiB | Python peak MiB | speedup vs exact |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | ChronoWeave-LSH | 0.979 | 0.995 | 0.210 | 0.0554 | 0.0801 | 2.4 | 1.236 | 3.925 | 14.32x |
| 2,000 | ExactEvidence | 1.000 | 1.000 | 1.000 | 0.7935 | 1.1328 | 2000.0 | 1.190 | 3.475 | 1.00x |
| 2,000 | SemanticLSH | 0.000 | 0.995 | 0.210 | 0.0559 | 0.0801 | 2.4 | 1.236 | 3.937 | 14.19x |
| 2,000 | FaissFlatPostFilter | 1.000 | 1.000 | 1.000 | 2.0564 | 2.8251 | 1280.0 | 0.961 | 3.623 | 0.39x |
| 4,000 | ChronoWeave-LSH | 0.979 | 0.995 | 0.210 | 0.0571 | 0.0831 | 2.4 | 2.472 | 7.543 | 17.67x |
| 4,000 | ExactEvidence | 1.000 | 1.000 | 1.000 | 1.0097 | 1.1781 | 4000.0 | 2.380 | 6.822 | 1.00x |
| 4,000 | SemanticLSH | 0.000 | 0.995 | 0.210 | 0.0571 | 0.0824 | 2.4 | 2.472 | 7.637 | 17.67x |
| 4,000 | FaissFlatPostFilter | 1.000 | 1.000 | 1.000 | 2.1285 | 2.6028 | 1280.0 | 1.923 | 7.102 | 0.47x |
| 8,000 | ChronoWeave-LSH | 0.979 | 0.995 | 0.210 | 0.0573 | 0.0810 | 2.4 | 4.944 | 15.193 | 31.58x |
| 8,000 | ExactEvidence | 1.000 | 1.000 | 1.000 | 1.8108 | 2.8690 | 8000.0 | 4.761 | 13.891 | 1.00x |
| 8,000 | SemanticLSH | 0.000 | 0.995 | 0.210 | 0.0570 | 0.0811 | 2.4 | 4.944 | 15.291 | 31.80x |
| 8,000 | FaissFlatPostFilter | 1.000 | 1.000 | 0.866 | 2.1562 | 3.0349 | 1280.0 | 3.845 | 14.434 | 0.84x |
