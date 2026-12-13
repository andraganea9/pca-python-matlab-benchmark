# Ghid de redactare a articolului TAPMS

Pentru un articol scurt în limba română, ordinea sugerată este motivație, algoritmi și ipoteze, protocol, rezultate numerice, căutare semantică, apoi limite. Folosește valorile de mai jos și păstrează separarea dintre măsurători, metrici calculate și concluzii.

## Obiective și contribuții

Proiectul compară PCA prin descompunere proprie și SVD în Python și MATLAB pe aceleași intrări. Întrebările sunt când contează forma matricei, precizia și condiționarea, ce câștig aduce paralelizarea și câtă relevanță păstrează reprezentările compacte. Contribuțiile sunt implementările echivalente ca orientare și convenții, validarea prin referințe independente, protocolul comparativ cu proveniență și checkpointuri, integrarea SciFact și studiul controlat al diferenței de latență E7-S.

| Implementare | Operație |
|---|---|
| Python EIG | NumPy `eigh` pe covarianța simetrică, ordonare descrescătoare și selectarea vectorilor proprii |
| Python SVD | NumPy `svd(full_matrices=False)` pe matricea centrată, selectarea vectorilor singulari drepți |
| MATLAB EIG | `eig(C,'vector')`, cu simetrizare din triunghiul inferior dacă este necesar, urmat de ordonare și selectare |
| MATLAB SVD | `svd(Xc,'econ')`, selectarea vectorilor singulari drepți |

Referințele sunt scikit-learn PCA și MATLAB Statistics Toolbox `pca`. Verificarea pentru condiționare folosește și o referință SVD double pe datele deja cuantizate. Suplimentul de precizie controlează separat precizia internă a solverului.

## Formule implementate

Pentru observații pe rânduri, μ = mean(X, axis=0), Xc = X − 1μ, C = XcᵀXc/(N−1), iar EIG rezolvă Cwᵢ = λᵢwᵢ. Pentru SVD, Xc = UΣVᵀ și λᵢ = σᵢ²/(N−1). Z = XcWₖ și X̂ = ZWₖᵀ + 1μ. Fracția cumulată de varianță este Σᵢ≤ₖ λᵢ / (‖Xc‖²_F/(N−1)). Reziduul relativ centrat este ‖X−X̂‖_F/‖Xc‖_F. Verificarea subspațiului compară proiectorii WWᵀ, iar ortogonalitatea este verificată prin WᵀW față de I.

La căutare se normalizează L2 reprezentările, apoi se calculează produsul scalar. Scorurile se ordonează descrescător, cu departajare lexicală stabilă. Recall@k împarte relevanții regăsiți la numărul de relevanți, MRR@k folosește inversul rangului primului rezultat relevant, iar nDCG@k împarte DCG-ul cu discount logaritmic la idealul corespunzător. Amortizarea este max(0, ceil((P_redus−P_original)/(T_original−T_redus))) când economia de timp este pozitivă. Codul tratează separat economia egală cu zero și absența unui prag finit. Pentru E9, speedup = mediana la un fir / mediana la plafonul testat, iar eficiența este speedup împărțit la acel plafon.

## Platformă și protocol

Intel Core Ultra 7 258V, 8 nuclee fizice și 8 fire logice, 32 GiB RAM și Windows 11 Pro build 26200. Python 3.12.10, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.6.1, OpenBLAS 0.3.29 pentru NumPy și 0.3.28 pentru SciPy. MATLAB R2026a Update 5, Intel MKL 2025.3 și LAPACK 3.12.1. Proveniența acestor configurații este în [raportul final](docs/final_experimental_report.md) și în metadatele fiecărei rulări.

Full a folosit trei încălziri și 20 de repetări, aceleași matrice sintetice cu SHA-256 și configurații controlate de formă, K, dtype, condiționare și plafon de fire. Se păstrează distinct timpii de fit, transformare, inversă și fit + transformare. RSS eșantionat reprezintă working set-ul observat, iar suplimentul Fresh RSS folosește procese proaspete. Timing rounds verifică stabilitatea clasamentelor, iar controlled precision verifică efectul preciziei interne.

E7–E8 folosesc SciFact, embeddings Float32 all-MiniLM-L6-v2, spliturile oficiale și selecție K pe train. Revizia și preprocesarea sunt în manifestul embeddings. E7 folosește o încălzire și cinci repetări. E7-S folosește trei runde independente, procese Python și MATLAB noi, plafon de un fir, trei încălziri și cinci repetări, ordine contrabalansată, interogări test fixe și batch de 32. Timpii independenți cap-coadă sunt separați de timpii instrumentați pe etape. Produsul izolat și conversiile de layout sunt evaluate separat. Seed-urile și grilele complete sunt în [configurații](configs) și în metadatele rulărilor. Detalii în [protocolul final](docs/final_experimental_report.md), [validarea pre-Full](docs/pre_full_validation.md) și [protocolul E7-S](docs/semantic_latency_controlled_study.md).

| Experiment | Întrebare și măsurători |
|---|---|
| E1 | Corectitudine pe exemple analitice și numerice. Spectru, ortogonalitate, proiectori, reconstrucție |
| E2 | Scalare cu N la D și K fixe. Timp și memorie |
| E3 | Scalare cu D, cu regimuri tall și wide separate |
| E4 | Efectul Float32/Float64 pe aceleași valori generate |
| E5 | Condiționare, valori proprii brute negative, rang numeric și eroare în coada spectrului |
| E6 | Varianță explicată și reconstrucție pe grila K pentru date latente și gaussiene |
| E7 | Relevanță, distorsiune și latență pentru B1 brut, B2 centrat, B3 complet și toate valorile K |
| E8 | Pragul de amortizare față de B1, individual și batch |
| E9 | Mediane, speedup și eficiență la plafoane diferite de fire |
| E7-S | Controlul ordinii, etapelor și layout-ului, plus praguri E8 pe runde |

## Rezultate verificabile

Configurațiile din tabel identifică rândurile sursă. Unitățile sunt cele ale coloanelor. Mediana timpului agregă cronometraje directe, în timp ce relevanța, rapoartele și pragurile sunt metrici derivate.

| Rezultat | Valoare | Run ID și CSV | Coloană | Configurație | Unitate și agregare | Tip |
|---|---:|---|---|---|---|---|
| E2 fit + transformare | 0.68148 | 20261205-225415-full-both-78427d · [results/20261205-225415-full-both-78427d/processed/numerical.csv](results/20261205-225415-full-both-78427d/processed/numerical.csv) | fit_transform_s_median | MATLAB EIG, N=100000, D=384, K=128, float64, 1 fir(e) | s, mediană | cronometrare directă |
| E6 varianță explicată și reziduu | 40.586% / 0.77080 | 20261205-225415-full-both-78427d · [results/20261205-225415-full-both-78427d/processed/numerical.csv](results/20261205-225415-full-both-78427d/processed/numerical.csv) | explained, relative_error | N=10000, D=384, K=4, latent, float64, MATLAB EIG | %, respectiv raport; un rezumat pe configurație | calculat |
| E6 varianță explicată și reziduu | 99.980% / 0.01405 | 20261205-225415-full-both-78427d · [results/20261205-225415-full-both-78427d/processed/numerical.csv](results/20261205-225415-full-both-78427d/processed/numerical.csv) | explained, relative_error | N=10000, D=384, K=12, latent, float64, MATLAB EIG | %, respectiv raport; un rezumat pe configurație | calculat |
| E7 nDCG@10 | 0.64508 | 20261205-225027-semantic-both-ac2378 · [results/20261205-225027-semantic-both-ac2378/processed/semantic.csv](results/20261205-225027-semantic-both-ac2378/processed/semantic.csv) | ndcg_at_10 | Python, B1, B1, K=384, test, individual | fracție, medie macro | calculat din ranking și qrels |
| E7 B1 istoric | 0.00138955 | 20261205-225027-semantic-both-ac2378 · [results/20261205-225027-semantic-both-ac2378/processed/semantic.csv](results/20261205-225027-semantic-both-ac2378/processed/semantic.csv) | latency_median_s | Python B1, test, individual | s/interogare, mediană | cronometrare directă |
| E7 nDCG@10 | 0.63403 | 20261205-225027-semantic-both-ac2378 · [results/20261205-225027-semantic-both-ac2378/processed/semantic.csv](results/20261205-225027-semantic-both-ac2378/processed/semantic.csv) | ndcg_at_10 | Python, reduced, EIG, K=128, test, individual | fracție, medie macro | calculat din ranking și qrels |
| E7 B3 istoric | 0.00044315 | 20261205-225027-semantic-both-ac2378 · [results/20261205-225027-semantic-both-ac2378/processed/semantic.csv](results/20261205-225027-semantic-both-ac2378/processed/semantic.csv) | latency_median_s | Python B3 EIG complet, test, individual | s/interogare, mediană | cronometrare directă |
| E9 speedup și eficiență | 1.300 / 0.162 | 20261205-234916-full-both-a1b1ec · [results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv](results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv) | speedup, efficiency | Python EIG, 8 fire, SHA-256 ea600088ab39… | raport și fracție, rapoarte din mediane | calculat |
| E9 speedup și eficiență | 0.943 / 0.118 | 20261205-234916-full-both-a1b1ec · [results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv](results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv) | speedup, efficiency | Python SVD, 8 fire, SHA-256 ea600088ab39… | raport și fracție, rapoarte din mediane | calculat |
| E9 speedup și eficiență | 2.055 / 0.257 | 20261205-234916-full-both-a1b1ec · [results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv](results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv) | speedup, efficiency | MATLAB EIG, 8 fire, SHA-256 ea600088ab39… | raport și fracție, rapoarte din mediane | calculat |
| E9 speedup și eficiență | 1.350 / 0.169 | 20261205-234916-full-both-a1b1ec · [results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv](results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv) | speedup, efficiency | MATLAB SVD, 8 fire, SHA-256 ea600088ab39… | raport și fracție, rapoarte din mediane | calculat |
| E7-S latență | 1.1123 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) | median | Python B3 EIG, test, individual, toate rundele | ms/interogare, mediană convertită din s | cronometrare directă |
| E7-S latență | 1.0668 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) | median | Python B1, test, individual, toate rundele | ms/interogare, mediană convertită din s | cronometrare directă |
| E7-S latență | 0.8099 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) | median | Python PCA128 EIG, test, individual, toate rundele | ms/interogare, mediană convertită din s | cronometrare directă |
| E7-S latență | 0.6432 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) | median | MATLAB PCA128 EIG, test, individual, toate rundele | ms/interogare, mediană convertită din s | cronometrare directă |
| E7-S latență | 0.8384 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) | median | MATLAB B1, test, individual, toate rundele | ms/interogare, mediană convertită din s | cronometrare directă |
| E7-S latență | 0.8982 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv](results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) | median | MATLAB B3 EIG, test, individual, toate rundele | ms/interogare, mediană convertită din s | cronometrare directă |
| E7-S accelerare | 1.32–2.19 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv](results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv) | ratio_of_medians | Python, single, B3/PCA128 același solver, EIG și SVD, runde 1–3 | raport, interval al raporturilor medianelor | calculat |
| E7-S amortizare | 187–265 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | Python, EIG, single, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S amortizare | 1182–2012 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | Python, SVD, single, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S accelerare | 0.99–1.19 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv](results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv) | ratio_of_medians | Python, batch, B3/PCA128 același solver, EIG și SVD, runde 1–3 | raport, interval al raporturilor medianelor | calculat |
| E7-S amortizare | 529–611 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | Python, EIG, batch, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S amortizare | 3755–5462 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | Python, SVD, batch, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S accelerare | 1.38–1.46 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv](results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv) | ratio_of_medians | MATLAB, single, B3/PCA128 același solver, EIG și SVD, runde 1–3 | raport, interval al raporturilor medianelor | calculat |
| E7-S amortizare | 235–273 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | MATLAB, EIG, single, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S amortizare | 875–1054 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | MATLAB, SVD, single, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S accelerare | 1.15–1.20 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv](results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv) | ratio_of_medians | MATLAB, batch, B3/PCA128 același solver, EIG și SVD, runde 1–3 | raport, interval al raporturilor medianelor | calculat |
| E7-S amortizare | 503–743 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | MATLAB, EIG, batch, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
| E7-S amortizare | 2049–3489 | 20261206-144929-semantic-latency-fadf4c · [results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv](results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) | queries_break_even | MATLAB, SVD, batch, K=128, runde 1–3, historical_mean | interogări, minim–maxim din pragurile pe runde | calculat din medianele pregătirii și media latenței |
## Interpretare și limite

Avantajul mare B1–B3 observat în E7 nu s-a reprodus în E7-S. Mecanismul exact al discrepanței istorice nu a fost identificat. Layout-ul a influențat produsul izolat, iar în cadrul aceluiași layout diferențele B1–B3 au fost mici. Similaritatea a contribuit cel mai mult la câștigul B3–PCA128. Raporturile și pragurile depind de mediu, solver, mod și rundă. Separă abaterea de relevanță după reducerea K de viteza căutării. B2–B3 este verificat la toleranța numerică și prin top-10. Surse în [validarea semantică E7-S](results/20261206-144929-semantic-latency-fadf4c/processed/semantic_validation.csv) și [tabelul pe etape](results/20261206-144929-semantic-latency-fadf4c/processed/stage_breakdown.csv).

Concluziile sunt descriptive, pe o singură platformă și un singur corpus semantic. Cele trei runde sunt unitățile independente în E7-S. Interogările și apelurile din aceeași rundă sunt dependente. Starea cache, frecvențele CPU și detaliile interne BLAS nu au fost instrumentate. Pragurile de amortizare sunt specifice protocolului. Cazurile cu separare spectrală insuficientă trebuie interpretate la nivel de subspațiu. Păstrează distincția dintre RSS proaspăt și RSS eșantionat. Incidentele și remedierea sunt consemnate în [raportul E7-S](docs/semantic_latency_controlled_study.md).

## Figuri și tabele pentru articol

Pentru spațiul disponibil, prioritizează o figură numerică de scalare sau stabilitate, o figură pentru E7-S și un tabel compact de latență și amortizare. Inventarul complet și referințele originale sunt în [inventarul articolului](docs/final_article_inventory.md) și în secțiunea următoare. Pentru clasamente citează [case_winners.csv](results/final_execution/tables/case_winners.csv). Pentru selecția K citează [candidates.csv](results/20261205-225027-semantic-both-ac2378/processed/candidates.csv). Pentru Pareto, tabelul original din rularea Python preliminară și derivarea din agregatele finale sunt identificate separat în manifest.

## Bibliografie

Bibliografia deja documentată în proiect este reprodusă prin referință. Pentru fundamentul PCA folosește Jolliffe și Cadima, Jolliffe, respectiv Golub și Van Loan. Pentru analiza erorilor folosește Higham. Pentru partea semantică, consultă Reimers și Gurevych, Thakur și colaboratorii și Wadden și colaboratorii. Identificatorii și restul referințelor se găsesc în [bibliografia proiectului](docs/bibliography.md).

### Grafice prioritare

- E2_all · [PNG](figures/20261205-225415-full-both-78427d/E2_all.png) · [PDF](figures/20261205-225415-full-both-78427d/E2_all.pdf)
- E3_wide · [PNG](figures/20261205-225415-full-both-78427d/E3_wide.png) · [PDF](figures/20261205-225415-full-both-78427d/E3_wide.pdf)
- E5_float32_k128 · [PNG](figures/20261205-225415-full-both-78427d/E5_float32_k128.png) · [PDF](figures/20261205-225415-full-both-78427d/E5_float32_k128.pdf)
- E5_float32_k64 · [PNG](figures/20261205-225415-full-both-78427d/E5_float32_k64.png) · [PDF](figures/20261205-225415-full-both-78427d/E5_float32_k64.pdf)
- E6_gaussian · [PNG](figures/20261205-225415-full-both-78427d/E6_gaussian.png) · [PDF](figures/20261205-225415-full-both-78427d/E6_gaussian.pdf)
- E6_latent · [PNG](figures/20261205-225415-full-both-78427d/E6_latent.png) · [PDF](figures/20261205-225415-full-both-78427d/E6_latent.pdf)
- E7_SciFact · [PNG](figures/20261205-225027-semantic-both-ac2378/E7_SciFact.png) · [PDF](figures/20261205-225027-semantic-both-ac2378/E7_SciFact.pdf)
- E8_single · [PNG](figures/20261205-225027-semantic-both-ac2378/E8_single.png) · [PDF](figures/20261205-225027-semantic-both-ac2378/E8_single.pdf)
- E8_batch · [PNG](figures/20261205-225027-semantic-both-ac2378/E8_batch.png) · [PDF](figures/20261205-225027-semantic-both-ac2378/E8_batch.pdf)
- E9_all · [PNG](figures/20261205-234916-full-both-a1b1ec/E9_all.png) · [PDF](figures/20261205-234916-full-both-a1b1ec/E9_all.pdf)
- E9_scaling · [PNG](figures/final_experiments/E9_scaling.png) · [PDF](figures/final_experiments/E9_scaling.pdf)
- Controlled_precision · [PNG](figures/final_experiments/Controlled_precision.png) · [PDF](figures/final_experiments/Controlled_precision.pdf)
- RSS_fresh · [PNG](figures/final_experiments/RSS_fresh.png) · [PDF](figures/final_experiments/RSS_fresh.pdf)
- Timing_rounds · [PNG](figures/final_experiments/Timing_rounds.png) · [PDF](figures/final_experiments/Timing_rounds.pdf)
- latency · [PNG](results/20261206-144929-semantic-latency-fadf4c/figures/latency.png) · [PDF](results/20261206-144929-semantic-latency-fadf4c/figures/latency.pdf)
- stages · [PNG](results/20261206-144929-semantic-latency-fadf4c/figures/stages.png) · [PDF](results/20261206-144929-semantic-latency-fadf4c/figures/stages.pdf)
- rounds · [PNG](results/20261206-144929-semantic-latency-fadf4c/figures/rounds.png) · [PDF](results/20261206-144929-semantic-latency-fadf4c/figures/rounds.pdf)
- layout · [PNG](results/20261206-144929-semantic-latency-fadf4c/figures/layout.png) · [PDF](results/20261206-144929-semantic-latency-fadf4c/figures/layout.pdf)
- order · [PNG](results/20261206-144929-semantic-latency-fadf4c/figures/order.png) · [PDF](results/20261206-144929-semantic-latency-fadf4c/figures/order.pdf)
- amortization · [PNG](results/20261206-144929-semantic-latency-fadf4c/figures/amortization.png) · [PDF](results/20261206-144929-semantic-latency-fadf4c/figures/amortization.pdf)

[Frontiera Pareto derivată](results/20261205-225027-semantic-both-ac2378/tables/article_pareto_derived.csv) folosește nDCG@10 maxim, latența mediană minimă și stocarea minimă. Filtrul este test, individual, separat pe medii. Rândurile și valorile provin integral din [results/20261205-225027-semantic-both-ac2378/processed/semantic.csv](results/20261205-225027-semantic-both-ac2378/processed/semantic.csv).
