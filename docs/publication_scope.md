# Publication scope and validation history

Final numerical results are the Full E1–E6 and Full E9 runs. The final E7–E8 SciFact run provides retrieval quality, storage and historical timings. The controlled E7-S run provides the primary latency and amortization evidence. Historical tables and methodological supplements retain their original run identifiers.

The initial E7-S MATLAB attempt quantified durations as integers through an implicit conversion when assembling timing rows. That attempt was invalidated. The corrected pilot and all three corrected rounds passed semantic validation. The historical E7–E8 code path did not use the affected table. A figure postprocessing issue was corrected from saved valid observations. [Controlled study](semantic_latency_controlled_study.md)

The public snapshot includes E7-S raw timings, microbenchmarks, preparation and conversion measurements, plus processed and comparative tables. Historical E7 per-query raw files, large numerical artifacts, worker exchanges, invalidated attempts, model caches, and the original datasets remain outside this snapshot. Historical links to these artifacts are represented by their original relative paths. Hardware, software versions, checksums and test logs are retained with local installation paths anonymized. Figures are shared as generated.

The project was evaluated on one platform and the semantic study used one corpus. Thread counts are configured ceilings. Independent E7-S observations are the three rounds per runtime. The historical E7 latency difference cannot be assigned uniquely to execution order, cache, JIT, or BLAS. The released figures and reports describe the archived runs.

[Final experimental report](final_experimental_report.md) · [E7-S integrity report](../results/20261206-144929-semantic-latency-fadf4c/metadata/integrity.json)
