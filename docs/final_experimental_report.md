# Raport experimental final PCA Python–MATLAB

## Platformă și protocol

ASUS Vivobook S 14 S5406SA, Windows 11 Pro build 26200, Intel Core Ultra 7 258V, 8 nuclee fizice și 8 fire logice, 32 GiB RAM instalați, SSD NVMe MTFDKBA1T0QGN-1BN1AABGA de aproximativ 1 TB. Intel Arc 140V cu driver 32.0.101.8132 face parte din platformă. Experimentele au folosit CPU. La preflight, sistemul a raportat 10.914.967.552 bytes RAM disponibili și 583.807.631.360 bytes liberi pe volumul proiectului.

Mediul a folosit Python 3.12.10 cu numpy 2.2.6, scipy 1.15.3, scikit-learn 1.6.1, threadpoolctl 3.8.0, psutil 7.2.2.

MATLAB 26.1.0.3346908 (R2026a) Update 5. BLAS Intel(R) oneAPI Math Kernel Library Version 2025.3-Product Build 20251007 for Intel(R) 64 architecture applications (CNR branch AVX2). LAPACK Intel(R) oneAPI Math Kernel Library Version 2025.3-Product Build 20251007 for Intel(R) 64 architecture applications (CNR branch AVX2) supporting Linear Algebra PACKage (LAPACK 3.12.1).

Backendurile Python înregistrate sunt numpy.libs openblas 0.3.29, scipy.libs openblas 0.3.28.

Datele de intrare sunt identificate prin SHA-256. Full folosește profilul numeric cu 3 warm-up și 20 de repetări, iar SciFact folosește 1 warm-up, 5 repetări și termen de 900 s per sarcină. RSS fresh folosește protocolul separat validat pre-Full. [Protocol și validare pre-Full](pre_full_validation.md)

## Rulări și starea execuției

| Etapă | Încercare | Run ID | Perete (s) | Plan | Măsurate | Eșuate | Reutilizate | Exit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | 1 | 20261205-224703-quick-both-60872b | 54.516 | 54 | 54 | 0 | 0 | 0 |
| timing-rounds | 1 | 20261205-224756-timing-rounds-38d71d | 104.97 | 48 | 48 | 0 | — | 0 |
| controlled-precision | 1 | 20261205-224942-precision-study-844ebb | 44.984 | 8 | 8 | 0 | — | 0 |
| SciFact | 1 | 20261205-225027-semantic-both-ac2378 | 228.42 | 28 | 28 | 0 | — | 0 |
| Full E1-E6 | 1 | 20261205-225415-full-both-78427d | 3301.6 | 306 | 306 | 0 | 0 | 0 |
| Full E9 | 1 | 20261205-234916-full-both-a1b1ec | 407.09 | 16 | 16 | 0 | 0 | 0 |

RSS cu procese proaspete reutilizat din 20261205-223216-fresh-rss-2f39aa, 36/36 măsurători în 215,5 s. Acest set a fost colectat înaintea execuției finale și este analizat separat. [Verificarea provenienței RSS](../results/final_execution/fresh_rss_reuse.json)

[Jurnalul complet cu ID-urile tuturor rundelor și încercărilor](../results/final_execution/journal.jsonl)

### Incidente și proveniență

Jurnalul secvenței finale consemnează zero ieșiri cu eroare și zero eșecuri raportate în cele șase etape.

## E1–E6 și E9 · acoperire numerică

| Experiment | Plan | Măsurate | Eșuate | Omise | Reutilizate | Cronometre (s) | Perete estimat (s) | Perechi în toleranță |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 54 | 54 | 0 | 0 | 0 | 42.234 | 73.728 | 135/135 |
| E2 | 24 | 24 | 0 | 0 | 0 | 869.76 | 1104.5 | 36/36 |
| E3 | 32 | 32 | 0 | 0 | 0 | 658.4 | 835.2 | 48/48 |
| E4 | 24 | 24 | 0 | 0 | 0 | 371.02 | 481.23 | 36/36 |
| E5 | 112 | 112 | 0 | 0 | 0 | 35.776 | 82.469 | 168/168 |
| E6 | 60 | 60 | 0 | 0 | 0 | 510.56 | 672.58 | 90/90 |
| E9 | 16 | 16 | 0 | 0 | 0 | 305.36 | — | 24/24 |

Suma cronometrelor însumează etapele înregistrate după warm-up. Durata de perete include și warm-up, I/O, procesarea și pornirea mediilor. Pentru E1–E6, coloana de perete folosește ferestrele dintre ultimele checkpointuri consecutive, pornind de la startup MATLAB pentru E1. Exportul inițial și verificările de după ultimul checkpoint intră în durata totală a rulării din tabelul etapelor.

[Verificarea acoperirii, a repetărilor și provenienței](../results/final_execution/tables/coverage.csv)

[Erori numerice și teste de echivalență Full](../results/20261205-225415-full-both-78427d/processed/equivalence.csv)

[Echivalență numerică E9](../results/20261205-234916-full-both-a1b1ec/processed/equivalence.csv)

### E1 · Validare numerică

Pytest a trecut 23/23 teste. MATLAB a trecut 6/6 teste. Rezultatul Pytest și logurile MATLAB sunt consemnate în artefactele validării. Ambiguitatea semnului este tratată prin proiectoare, iar perechile cu subspațiu neidentificabil sunt marcate separat.

[Testele Python și rezultatul validării](../results/final_execution/validation-1.log)

### E2, E3, E4, E5 și E6 · alegeri condiționate de problemă

- **E2** · Python EIG 4/6, MATLAB EIG 2/6. În 1 din 6 cazuri, IQR-urile primelor două metode se suprapun. Criteriul este mediana fit + transform.
- **E3** · Python EIG 3/8, MATLAB SVD 3/8, MATLAB EIG 2/8. În 2 din 8 cazuri, IQR-urile primelor două metode se suprapun. Criteriul este mediana fit + transform.
- **E4** · MATLAB EIG 4/6, Python EIG 2/6. În 1 din 6 cazuri, IQR-urile primelor două metode se suprapun. Criteriul este mediana fit + transform.
- **E5** · MATLAB EIG 21/28, Python EIG 7/28. În 6 din 28 cazuri, IQR-urile primelor două metode se suprapun. Criteriul este mediana fit + transform.
- **E6** · Python EIG 14/15, MATLAB EIG 1/15. În 6 din 15 cazuri, IQR-urile primelor două metode se suprapun. Criteriul este mediana fit + transform.

Pentru intrări tall sau wide, decizia se ia pe forma concretă și pe memoria disponibilă. Pentru probleme condiționate, verifică mai întâi eroarea cozii spectrului și rangul numeric. CSV-ul păstrează clasificările pe fiecare criteriu, inclusiv egalitățile și suprapunerea IQR.

[Clasamente pe configurație și criteriu](../results/final_execution/tables/case_winners.csv)

[Tabelul comparativ Full](../results/20261205-225415-full-both-78427d/tables/comparative_numerical.csv)

[Spectrul teoretic și referința double E5](../results/20261205-225415-full-both-78427d/tables/stability_reference.csv)

| Categorie | N × D, K | Mediană minimă | Timp (s) | IQR (s) |
| --- | --- | --- | --- | --- |
| E2 tall | 100000 × 384, 128 | MATLAB EIG | 0.68148 | 0.026479 |
| E3 tall | 10000 × 1536, 64 | MATLAB EIG | 0.97451 | 0.079174 |
| E3 wide | 512 × 1536, 64 | MATLAB SVD | 0.10172 | 0.0054497 |
| E4 Float32 | 50000 × 384, 128 | Python EIG | 0.17514 | 0.0050806 |
| E4 Float64 | 50000 × 384, 128 | Python EIG | 0.31968 | 0.0020174 |

Tabelul folosește cea mai mare matrice măsurată în fiecare regim și criteriul fit + transform. Acoperirea completă a comparațiilor rămâne în CSV. [Toate metodele pentru cazurile din tabel](../results/final_execution/tables/largest_cases.csv)

| Solver | κ efectiv | Rang | Negative brute | Eroare abs. max. |
| --- | --- | --- | --- | --- |
| Python EIG | 9.2561e+07 | 58 | 31 | 1.7009e-11 |
| MATLAB SVD | 9.2561e+07 | 58 | 0 | 3.3224e-10 |
| Python SVD | 9.2561e+07 | 58 | 0 | 1.7149e-11 |
| MATLAB EIG | 9.2561e+07 | 58 | 32 | 1.041e-10 |

În cazul Float32 cu ținta 10⁸, rangul numeric scade și EIG poate produce valori proprii brute negative. Verificarea echivalenței la scara matricei și degradarea cozii spectrului descriu proprietăți distincte.

Pentru matricea latentă E6, variația explicată și reziduul de reconstrucție se schimbă la trecerea de la K=4 la K=12. Tabelul arată extremitățile între cele patru implementări.

| K | Varianță min. (%) | Varianță max. (%) | Reziduu relativ min. | Reziduu relativ max. |
| --- | --- | --- | --- | --- |
| 4 | 40.586 | 40.586 | 0.7708 | 0.7708 |
| 8 | 73.116 | 73.116 | 0.51849 | 0.51849 |
| 12 | 99.98 | 99.98 | 0.014048 | 0.014048 |

Delta RSS eșantionată la cea mai mare matrice E2, în protocolul principal, rămâne distinctă de RSS fresh.

| Solver | Delta RSS MiB |
| --- | --- |
| MATLAB EIG | 587.07 |
| Python EIG | 392.33 |
| MATLAB SVD | 592.59 |
| Python SVD | 1178.9 |

### E7–E8 · relevanță și amortizare

Pentru E7, suma cronometrelor de căutare și preprocesare disponibile este 162.02 s. E8 este calculat din aceste latențe și nu are o execuție separată.

| Mediu | Metodă | K | nDCG@10 | Recall@10 | MRR@10 | Stocare Δ (%) | Mediană (ms) | Prag E8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MATLAB | B1 | 384 | 0.64508 | 0.78333 | 0.60472 | 0 | 0.90465 | — |
| MATLAB | B2 | 384 | 0.64423 | 0.785 | 0.60371 | -0.019294 | 0.9069 | — |
| MATLAB | EIG | 384 | 0.64423 | 0.785 | 0.60371 | -7.4281 | 0.3801 | — |
| MATLAB | EIG | 256 | 0.64188 | 0.785 | 0.60074 | 28.375 | 0.3191 | 26 |
| MATLAB | EIG | 128 | 0.63403 | 0.77722 | 0.59408 | 64.178 | 0.2529 | 17 |
| MATLAB | EIG | 64 | 0.55663 | 0.70239 | 0.51401 | 82.079 | 0.22505 | 11 |
| MATLAB | EIG | 32 | 0.4624 | 0.61578 | 0.41917 | 91.03 | 0.2279 | 11 |
| MATLAB | EIG | 16 | 0.27062 | 0.43383 | 0.22691 | 95.505 | 0.21605 | 12 |
| MATLAB | SVD | 384 | 0.64423 | 0.785 | 0.60371 | -7.4281 | 0.38385 | — |
| MATLAB | SVD | 256 | 0.64188 | 0.785 | 0.60074 | 28.375 | 0.3063 | 95 |
| MATLAB | SVD | 128 | 0.63403 | 0.77722 | 0.59408 | 64.178 | 0.2766 | 99 |
| MATLAB | SVD | 64 | 0.55663 | 0.70239 | 0.51401 | 82.079 | 0.478 | 645 |
| MATLAB | SVD | 32 | 0.4624 | 0.61578 | 0.41917 | 91.03 | 0.219 | 73 |
| MATLAB | SVD | 16 | 0.27062 | 0.43383 | 0.22691 | 95.505 | 0.22875 | 74 |
| Python | B1 | 384 | 0.64508 | 0.78333 | 0.60472 | 0 | 1.3896 | — |
| Python | B2 | 384 | 0.64423 | 0.785 | 0.60371 | -0.019294 | 1.378 | — |
| Python | EIG | 384 | 0.64423 | 0.785 | 0.60371 | -7.4281 | 0.44315 | — |
| Python | EIG | 256 | 0.64188 | 0.785 | 0.60074 | 28.375 | 0.3741 | 22 |
| Python | EIG | 128 | 0.63403 | 0.77722 | 0.59408 | 64.178 | 0.314 | 17 |
| Python | EIG | 64 | 0.55663 | 0.70239 | 0.51401 | 82.079 | 0.29455 | 15 |
| Python | EIG | 32 | 0.4624 | 0.61578 | 0.41917 | 91.03 | 0.30375 | 16 |
| Python | EIG | 16 | 0.27062 | 0.43383 | 0.22691 | 95.505 | 0.2686 | 11 |
| Python | SVD | 384 | 0.64423 | 0.785 | 0.60371 | -7.4281 | 0.4381 | — |
| Python | SVD | 256 | 0.64188 | 0.785 | 0.60074 | 28.375 | 1.2187 | 3261 |
| Python | SVD | 128 | 0.63403 | 0.77722 | 0.59408 | 64.178 | 0.32865 | 150 |
| Python | SVD | 64 | 0.55663 | 0.70239 | 0.51401 | 82.079 | 0.28075 | 130 |
| Python | SVD | 32 | 0.4624 | 0.61578 | 0.41917 | 91.03 | 0.3391 | 414 |
| Python | SVD | 16 | 0.27062 | 0.43383 | 0.22691 | 95.505 | 0.2727 | 132 |

- Pentru K=256, cea mai scurtă mediană individuală observată a fost MATLAB SVD cu 0.3063 ms și nDCG@10 0.64188 pe test.
- Pentru K=128, cea mai scurtă mediană individuală observată a fost MATLAB EIG cu 0.2529 ms și nDCG@10 0.63403 pe test.

| Mediu | Metodă | Prag train | K ales | nDCG@10 test |
| --- | --- | --- | --- | --- |
| MATLAB | EIG | 0.01 | — | — |
| MATLAB | EIG | 0.03 | 256 | 0.64188 |
| MATLAB | EIG | 0.05 | 128 | 0.63403 |
| MATLAB | SVD | 0.01 | — | — |
| MATLAB | SVD | 0.03 | 256 | 0.64188 |
| MATLAB | SVD | 0.05 | 128 | 0.63403 |
| Python | EIG | 0.01 | — | — |
| Python | EIG | 0.03 | 256 | 0.64188 |
| Python | EIG | 0.05 | 128 | 0.63403 |
| Python | SVD | 0.01 | — | — |
| Python | SVD | 0.03 | 256 | 0.64188 |
| Python | SVD | 0.05 | 128 | 0.63403 |

Eroarea maximă de similaritate B2–B3 este 1.43e-06, cu 8/8 verificări în toleranță.

Diferența medie pereche de nDCG@10 MATLAB − Python are magnitudinea maximă 0 în comparațiile bootstrap. Intervalele se referă la variația interogărilor observate.

Alege K din grila validată pe train în funcție de pragul de calitate. Stocarea, latența individuală și latența batch răspund unor constrângeri distincte. Un prag E8 gol indică lipsa amortizării pe termen lung.

[Tabelul semantic complet](../results/20261205-225027-semantic-both-ac2378/processed/semantic.csv)

[Praguri individuale și batch](../results/20261205-225027-semantic-both-ac2378/processed/amortization.csv)

[Bootstrap pereche](../results/20261205-225027-semantic-both-ac2378/tables/paired_ndcg_bootstrap.csv)

### E7-S · Latență semantică în condiții controlate

Rularea `20261206-144929-semantic-latency-fadf4c` a măsurat 12 configurații în fiecare dintre cele trei runde independente, cu 55.800 de apeluri de căutare valide. Avantajul mare al B3 față de B1 din E7 nu s-a reprodus după contrabalansare. Similaritatea a contribuit cel mai mult la accelerarea B3–PCA128. Metricile de relevanță au coincis cu E7, iar pragurile E8 controlate au fost mai mari decât pragurile finale E8 în toate configurațiile. Estimările istorice și cele controlate sunt raportate împreună, fiecare cu protocolul propriu. [Studiu E7-S](semantic_latency_controlled_study.md) · [Latențe](../results/20261206-144929-semantic-latency-fadf4c/tables/comparative_latency.csv) · [Amortizare](../results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv)

### E9 · Scalabilitate pe fire

| Mediu | Metodă | Cel mai rapid plafon | Speedup | Eficiență |
| --- | --- | --- | --- | --- |
| Python | EIG | 4 | 1.382 | 0.3455 |
| Python | SVD | 2 | 1.0785 | 0.53926 |
| MATLAB | EIG | 4 | 2.2455 | 0.56138 |
| MATLAB | SVD | 4 | 1.9685 | 0.49212 |

Speedup este raportul între mediana fit + transform la un fir și mediana la plafonul ales. Plafonul nu este o măsurare a ocupării reale a nucleelor.

[Scalarea completă la 1, 2, 4 și 8 fire](../results/20261205-234916-full-both-a1b1ec/tables/thread_speedups.csv)

## Suplimente metodologice

Clasamentul complet a fost stabil în 0/4 configurații finale ale studiului pe trei runde. Medianele, IQR și CV se păstrează per rundă.

| Braț | Mediu | Metodă | Fit + transform (s) | Eroare spectrală absolută |
| --- | --- | --- | --- | --- |
| native | Python | SVD | 0.041223 | 2.3952e-07 |
| native | Python | EIG | 0.0055062 | 7.4504e-08 |
| native | MATLAB | SVD | 0.049197 | 1.6896e-06 |
| native | MATLAB | EIG | 0.017369 | 4.0996e-07 |
| controlled | Python | SVD | 0.038322 | 2.3952e-07 |
| controlled | Python | EIG | 0.0057954 | 7.4504e-08 |
| controlled | MATLAB | SVD | 0.068949 | 2.3952e-07 |
| controlled | MATLAB | EIG | 0.018541 | 8.3846e-08 |

RSS fresh pentru 12.000 × 384, K=128, păstrează mediana deltei în MiB din câte trei procese.

| Mediu | Metodă | Delta RSS mediană MiB |
| --- | --- | --- |
| Python | EIG | 48.586 |
| MATLAB | SVD | 85.641 |
| MATLAB | EIG | 79.281 |
| Python | SVD | 147.64 |

[Variabilitate pe runde](../results/20261205-224756-timing-rounds-38d71d/processed/rounds.csv)

[Precizie nativă și controlată](../results/20261205-224942-precision-study-844ebb/processed/precision.csv)

[RSS fresh](../results/20261205-223216-fresh-rss-2f39aa/processed/rss.csv)

## Limitări și concluzii

Cele șase etape consecutive au durat în total 4.141,6 s de perete, aproximativ 1 h 9 min. Verificarea livrabilelor a confirmat cele 20 de repetări pentru fiecare combinație Full și E9, plafoanele E9 din datele brute, legăturile din documentație și 44 de perechi PNG la 300 DPI și PDF.

Rezultatele descriu această platformă Windows și aceste versiuni ale backendurilor. RSS măsoară maximul eșantionat. Reutilizarea sesiunii MATLAB, procesele proaspete Python și JIT pot afecta atât timpul cât și memoria. Dtype-ul public și precizia solverului pot diferi. Valorile extreme ale condiționării pot produce subspații neidentificabile sau erori relative mari în coada spectrului.

Rezultatele Full sunt păstrate separat de Quick. Alegerea unei implementări depinde de criteriul urmărit. Clasamentele pe matrice, erorile spectrale, intervalele descriptive de timp, pragurile semantice și speedup-ul pe fire permit alegerea în funcție de forma intrării și de obiectivul aplicației.

[Inventarul tabelelor și figurilor pentru articol](final_article_inventory.md)
