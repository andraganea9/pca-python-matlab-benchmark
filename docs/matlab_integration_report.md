# Raport de integrare MATLAB și comparație PCA

## A. Audit și evoluția protocolului

Proiectul Python conținea deja implementările PCA, E1–E9, un export NPY/MAT și rezultate reale. Directorul MATLAB era rezervat replicării. Auditul a identificat lipsa verificării payload-ului MAT în utilizare, alinierea necondiționată a unor CSV-uri istorice, lipsa Precision@K, diferențele de precizie internă și limitele RSS. Protocolul v2 verifică ambele payload-uri, intercalează metodele și salvează identitatea completă a rulării. Rezultatele originale Python v1 sunt păstrate și documentate separat. [Audit](matlab_integration_audit.md) [Rezultate v1](results_interpretation.md)

## B. Implementare

`matlab/algorithms` conține API-ul fit/transform/reconstrucție și adaptorul Statistics Toolbox. `comparison_worker.m` execută experimentele numerice și trialurile RSS, `matrix_checksum.m` verifică matricea, iar `semantic_trial.m` și `cosine_search.m` implementează pipeline-ul semantic. Testele MATLAB sunt în `matlab/tests`. Python orchestrează prin `comparative.py` și `comparative_semantic.py`. `comparative_reporting.py` adaugă comparația, graficele și bootstrap-ul. Am adaptat CLI-ul, exportul, încărcarea datelor în workerul Python, cazul de referință complet constant și calculul semantic din API-ul existent. [Interfața MATLAB](../matlab/README.md) [Ghidul E1–E9](experiment_guide.md)

EIG diagonalizează matricea simetrică de covarianță. SVD folosește U, S și V economice și valori proprii σ²/(N−1). Modelul stochează componentele ca D × K și media corpusului. Solverul MATLAB folosește MKL 2025.3 și LAPACK 3.12.1. NumPy 2.2.6 folosește OpenBLAS 0.3.29 și promovează intern descompunerile reale la dublă precizie. Distincția dintre backend, layout și algoritm rămâne parte din întrebarea experimentală. [Protocol](benchmarking_protocol.md)

## C. Validare

Pytest a trecut 22/22 teste. MATLAB a trecut 5/5 teste, inclusiv exemplul analitic în single și double, degenerescențele, intrările invalide, referința nativă și departajarea scorurilor egale. E1 a măsurat 54/54 combinații, cu 0 eșecuri de execuție. Licența Statistics and Machine Learning Toolbox era disponibilă.

Au fost verificate 135 perechi E1, cu 0 depășiri de toleranță și 30 cazuri cu proiector nedefinit numeric. Erorile absolute maxime au fost 1.53e-16 pentru medie, 7.55e-15 pentru spectru și 3.89e-16 pentru raportul de varianță. Distanța maximă între proiectoarele identificabile a fost 4.04e-13. Perechi E1 (historical artifact: `results/20261205-215318-quick-both-1155f6/processed/equivalence.csv`)

Rulările de diagnostic au păstrat logurile pentru citirea MAT cu dtype de stocare, diferențele referințelor native la varianță exact nulă și blocările tranzitorii de fișiere. Citirea importă tipul logic MATLAB, adaptoarele păstrează spectrul brut și aplică politica comună de zero pentru spectrul corectat al unei matrice constante, iar canalul de schimb folosește cereri cu nume unice și reîncearcă blocările scurte.

## D. Rezultate numerice Quick

Rularea `20261205-215415-quick-both-a7ca5c` a măsurat 250/250 combinații în 93.453 s. Echivalență între perechi disponibile: 429/429 în toleranță. Statusul RSS se verifică separat de timpi. Toate configurațiile și statisticile (historical artifact: `results/20261205-215415-quick-both-a7ca5c/processed/numerical.csv`) Timpi pe repetare (historical artifact: `results/20261205-215415-quick-both-a7ca5c/raw/timings.csv`) Spectre E5 (historical artifact: `results/20261205-215415-quick-both-a7ca5c/raw/spectra.csv`) Comparații numerice (historical artifact: `results/20261205-215415-quick-both-a7ca5c/processed/equivalence.csv`) Speedup (historical artifact: `results/20261205-215415-quick-both-a7ca5c/tables/speedups.csv`) Raportul rulării (historical artifact: `results/20261205-215415-quick-both-a7ca5c/comparative_report.md`).

| Experiment | N × D, K, dtype | Python EIG | Python SVD | MATLAB EIG | MATLAB SVD |
| --- | --- | --- | --- | --- | --- |
| E2 | 1000 × 48, 16, float64 | 0.358 | 1.497 | 3.102 | 1.972 |
| E3 | 32 × 96, 16, float64 | 0.358 | 0.170 | 0.523 | 0.305 |
| E4 | 500 × 48, 16, float32 | 0.223 | 0.892 | 0.692 | 0.870 |
| E4 | 500 × 48, 16, float64 | 0.261 | 0.861 | 0.404 | 1.337 |
| E5 | 128 × 32, 16, float32 | 0.126 | 0.155 | 0.142 | 0.178 |
| E6 | 500 × 64, 12, float64 | 0.407 | 1.531 | 2.910 | 4.378 |

Valorile din tabel sunt mediane fit + transform în ms. E2 păstrează D și K fixe. E3 include ramuri tall și wide. E4 compară valori float64 cu conversia acelorași valori în float32. E5 compară spectrele calculate cu o referință double pe valorile cuantizate și cu spectrul generatorului. E6 adaugă K=4 și K=12 la grila Quick existentă pentru familia latentă, unde K=8 era deja prezent.

| E5 la κ țintă 10⁸ | κ efectiv | Rang numeric | Negative brute | Eroare abs. max. |
| --- | --- | --- | --- | --- |
| MATLAB SVD | 9.43431e+07 | 19 | 0 | 3.26191e-10 |
| Python EIG | 9.43431e+07 | 19 | 9 | 4.15839e-10 |
| Python SVD | 9.43431e+07 | 19 | 0 | 1.39471e-10 |
| MATLAB EIG | 9.43431e+07 | 19 | 10 | 9.24309e-10 |

La κ țintă 10⁸ în float32, rangul numeric scade înainte ca eroarea absolută globală să devină mare. Coada spectrului și valorile negative brute evidențiază efectul produsului Gram. Alegerea K la nivelul cozii depinde de separarea spectrală.

Pentru E6 latent, SVD MATLAB a păstrat K=4: 53.592%, K=8: 84.206%, K=12: 99.984%. Zgomotul aditiv explică energia reziduală la K=12.

RSS disponibil pentru 196 trialuri. Diferențele dintre sesiunea MATLAB reutilizată și procesele Python proaspete limitează concluziile despre delta RSS.

Auditul de transfer a confirmat și cele 30 de perechi NPY/MAT din exportul istoric, pentru cele 60 de intrări ale manifestului. Pentru E5, spectrul teoretic și referința double pe valorile cuantizate pot fi aliniate după checksum și indicele componentei. Graficele sunt disponibile în PDF și PNG la 300 DPI. Spectrul de referință (historical artifact: `results/20261205-215415-quick-both-a7ca5c/tables/stability_reference.csv`) Figuri Quick (historical artifact: `figures/20261205-215415-quick-both-a7ca5c`) 

La 1000 × 48 în E2, cea mai scurtă mediană a fost Python EIG, iar cea mai lungă a fost MATLAB EIG cu un raport de 8.66×. Ordinea observată se aplică formei din pilot și se citește împreună cu variabilitatea.

La 32 × 96 în E3, cea mai scurtă mediană a fost Python SVD, iar cea mai lungă a fost MATLAB EIG cu un raport de 3.08×. Ordinea observată se aplică formei din pilot și se citește împreună cu variabilitatea.

E9 pilot `20261205-215550-quick-both-8441b6` a măsurat 16/16 combinații în 17 s pe matricea 500 × 48 cu K=16. Speedup și eficiență E9 (historical artifact: `results/20261205-215550-quick-both-8441b6/tables/thread_speedups.csv`).

| Mediu | Metodă | Plafon fire | Speedup | Eficiență |
| --- | --- | --- | --- | --- |
| Python | SVD | 1 | 1 | 1 |
| Python | EIG | 1 | 1 | 1 |
| MATLAB | SVD | 1 | 1 | 1 |
| MATLAB | EIG | 1 | 1 | 1 |
| Python | SVD | 2 | 0.49 | 0.245 |
| Python | EIG | 2 | 0.861 | 0.43 |
| MATLAB | EIG | 2 | 0.38 | 0.19 |
| MATLAB | SVD | 2 | 0.151 | 0.0757 |
| MATLAB | EIG | 4 | 0.393 | 0.0981 |
| Python | SVD | 4 | 0.333 | 0.0833 |
| Python | EIG | 4 | 0.768 | 0.192 |
| MATLAB | SVD | 4 | 0.308 | 0.0769 |
| Python | EIG | 8 | 1.04 | 0.13 |
| Python | SVD | 8 | 0.252 | 0.0315 |
| MATLAB | EIG | 8 | 0.202 | 0.0253 |
| MATLAB | SVD | 8 | 0.193 | 0.0241 |

Pilotul poate arăta când costul de paralelizare domină lucrul util pe o matrice mică. Rezultatul se limitează la forma și biblioteca folosite.

Figuri E9 (historical artifact: `figures/20261205-215550-quick-both-8441b6`)

## E. SciFact, E7 și E8

Rulare `20261205-220959-semantic-recovered-62410c`. Au fost măsurate 28/28 reprezentări în 829.219 s, pe 5183 documente, 1109 interogări, 809 train și 300 test, cu embeddings 384-dimensionale din sentence-transformers/all-MiniLM-L6-v2. Cache-ul verificat a furnizat aceleași valori în ambele medii.

Rularea inițială `20261205-215608-semantic-both-e0707e` a înregistrat o expirare de termen. Reluarea `20261205-220856-semantic-both-20f7d7` a repetat configurația afectată și baseline-urile din mediul respectiv. Calculele E8 ale configurației recuperate folosesc baseline-ul proaspăt al reluării. [Istoricul incidentelor](../results/20261205-220959-semantic-recovered-62410c/processed/attempt_failures.csv) [Proveniența consolidării](../results/20261205-220959-semantic-recovered-62410c/metadata/sources.json).

| Mediu | Config. | K | nDCG@10 | Recall@10 | MRR@10 | Stocare Δ (%) | Căutare medie ms | Prag E8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MATLAB | B1 | 384 | 0.645082 | 0.783333 | 0.604725 | 0 | 0.7395 | — |
| MATLAB | B2 | 384 | 0.644232 | 0.785 | 0.603714 | -0.01929 | 0.7435 | — |
| MATLAB | B3 EIG | 384 | 0.644232 | 0.785 | 0.603714 | -7.428 | 0.9741 | — |
| MATLAB | B3 SVD | 384 | 0.644232 | 0.785 | 0.603714 | -7.428 | 0.6575 | — |
| MATLAB | reduced EIG | 256 | 0.641876 | 0.785 | 0.600737 | 28.37 | 0.6282 | 1476 |
| MATLAB | reduced SVD | 256 | 0.641876 | 0.785 | 0.600737 | 28.37 | 0.8238 | — |
| MATLAB | reduced EIG | 128 | 0.634026 | 0.777222 | 0.594085 | 64.18 | 0.4809 | 232 |
| MATLAB | reduced SVD | 128 | 0.634026 | 0.777222 | 0.594085 | 64.18 | 0.6744 | — |
| MATLAB | reduced EIG | 64 | 0.556628 | 0.702389 | 0.514012 | 82.08 | 0.5944 | 1471 |
| MATLAB | reduced SVD | 64 | 0.556628 | 0.702389 | 0.514012 | 82.08 | 0.7037 | — |
| MATLAB | reduced EIG | 32 | 0.462404 | 0.615778 | 0.419173 | 91.03 | 0.8133 | 242 |
| MATLAB | reduced SVD | 32 | 0.462404 | 0.615778 | 0.419173 | 91.03 | 0.5056 | 1467 |
| MATLAB | reduced EIG | 16 | 0.270619 | 0.433833 | 0.226906 | 95.51 | 0.5334 | 414 |
| MATLAB | reduced SVD | 16 | 0.270619 | 0.433833 | 0.226906 | 95.51 | 0.5153 | 1254 |
| Python | B1 | 384 | 0.645082 | 0.783333 | 0.604725 | 0 | 1.39 | — |
| Python | B2 | 384 | 0.644232 | 0.785 | 0.603714 | -0.01929 | 0.9952 | — |
| Python | B3 EIG | 384 | 0.644232 | 0.785 | 0.603714 | -7.428 | 1.326 | — |
| Python | B3 SVD | 384 | 0.644232 | 0.785 | 0.603714 | -7.428 | 1.745 | — |
| Python | reduced EIG | 256 | 0.641876 | 0.785 | 0.600737 | 28.37 | 1.084 | 518 |
| Python | reduced SVD | 256 | 0.641876 | 0.785 | 0.600737 | 28.37 | 1.134 | 3845 |
| Python | reduced EIG | 128 | 0.634026 | 0.777222 | 0.594085 | 64.18 | 0.866 | 184 |
| Python | reduced SVD | 128 | 0.634026 | 0.777222 | 0.594085 | 64.18 | 0.8921 | 1244 |
| Python | reduced EIG | 64 | 0.556628 | 0.702389 | 0.514012 | 82.08 | 0.6941 | 109 |
| Python | reduced SVD | 64 | 0.556628 | 0.702389 | 0.514012 | 82.08 | 0.7239 | 755 |
| Python | reduced EIG | 32 | 0.462404 | 0.615778 | 0.419173 | 91.03 | 0.8061 | 127 |
| Python | reduced SVD | 32 | 0.462404 | 0.615778 | 0.419173 | 91.03 | 0.6591 | 757 |
| Python | reduced EIG | 16 | 0.270619 | 0.433833 | 0.226906 | 95.51 | 0.5825 | 99 |
| Python | reduced SVD | 16 | 0.270619 | 0.433833 | 0.226906 | 95.51 | 0.4206 | 318 |

Căutarea din tabel însumează similaritatea și selecția top-K. E8 include și proiecția și normalizarea query-ului în latența totală. Tabelele integrale includ modul batch, timpii de preprocesare, overlap, distorsiune și Precision@K.

| Mediu | Metodă | Prag pierdere train | K selectat | nDCG@10 test |
| --- | --- | --- | --- | --- |
| MATLAB | EIG | 0.01 | — | — |
| MATLAB | EIG | 0.03 | 256 | 0.641876 |
| MATLAB | EIG | 0.05 | 128 | 0.634026 |
| MATLAB | SVD | 0.01 | — | — |
| MATLAB | SVD | 0.03 | 256 | 0.641876 |
| MATLAB | SVD | 0.05 | 128 | 0.634026 |
| Python | EIG | 0.01 | — | — |
| Python | EIG | 0.03 | 256 | 0.641876 |
| Python | EIG | 0.05 | 128 | 0.634026 |
| Python | SVD | 0.01 | — | — |
| Python | SVD | 0.03 | 256 | 0.641876 |
| Python | SVD | 0.05 | 128 | 0.634026 |

B2 versus B3 a avut eroare maximă de similaritate 1.43e-06 și 8/8 verificări în toleranță. Departajarea scorurilor exact egale este lexicală. Rotunjirea poate schimba ordinea scorurilor aproape egale.

Diferența medie pereche maximă de nDCG@10 MATLAB − Python, în valoare absolută, a fost 0. [Intervale bootstrap pereche la 95%](../results/20261205-220959-semantic-recovered-62410c/tables/paired_ndcg_bootstrap.csv).

Selecția a fost aceeași pentru ambele medii și ambele metode. Pragul relativ de 3% pe train a ales K=256, iar pragul de 5% a ales K=128. Pentru K=128, stocarea cu model scade cu aproximativ 64,2%, iar nDCG@10 pe test este 0,63403, față de 0,64508 pentru B1. La pragul de 1%, niciun K redus din grilă nu a fost eligibil. Figuri SciFact și amortizare (historical artifact: `figures/20261205-220959-semantic-recovered-62410c`)

[Metrici SciFact](../results/20261205-220959-semantic-recovered-62410c/processed/semantic.csv) [Amortizare completă](../results/20261205-220959-semantic-recovered-62410c/processed/amortization.csv) [Selecție train și rezultat test](../results/20261205-220959-semantic-recovered-62410c/processed/candidates.csv) Scoruri per query (historical artifact: `results/20261205-220959-semantic-recovered-62410c/raw/relevance.csv`).

## F. Metodologie și limite

Execuție secvențială pe CPU, date comune, MATLAB batch și procese Python izolate la măsurătorile numerice. Timpii exclud încărcarea și exportul. Quick folosește 3 repetări și un warm-up, iar Semantic 5 repetări și un warm-up. O sesiune MATLAB deservește mai multe configurații, deci JIT, cache și allocator pot afecta măsurarea. Numărul de fire este un plafon controlat prin threadpoolctl în Python și maxNumCompThreads în MATLAB. Pilotul nu stabilește utilizarea fizică a fiecărui fir. Observațiile de timp provin dintr-o singură platformă și runde succesive, iar diferențele mici se interpretează împreună cu IQR și CV. [Protocol](benchmarking_protocol.md) [HP3](hp3_analysis.md)

Platforma măsurată este ASUS Vivobook S 14 S5406SA, Windows 11 Pro build 26200, Intel Core Ultra 7 258V, 8 nuclee fizice și 8 logice, 32 GiB RAM instalați și SSD NVMe MTFDKBA1T0QGN-1BN1AABGA de aproximativ 1 TB. Sistemul raportează Intel Arc 140V, iar toate configurațiile au folosit CPU. MATLAB R2026a Update 5 are versiunea 26.1.0.3346908. Python rulează din mediul virtual 3.12.10.

## G. Comenzi

```powershell
$pythonPca = ".\.venv\Scripts\python.exe"
& $pythonPca main.py validate
& $pythonPca main.py validate --environment matlab
& $pythonPca main.py validate --environment both
& $pythonPca main.py benchmark --environment both --profile quick
& $pythonPca main.py benchmark --environment both --experiment E2 --profile quick
& $pythonPca main.py benchmark --environment both --experiment E9 --profile quick
& $pythonPca main.py semantic --environment both
& $pythonPca main.py semantic --environment both --resume ID_SCIFACT
& $pythonPca main.py plots --run ID_RULARE
& $pythonPca main.py report --run ID_RULARE
& $pythonPca main.py compare --python-run ID_PYTHON_V2 --matlab-run ID_MATLAB_V2
```

Poți rula un benchmark Python v2 separat cu `--comparative`. `--resume ID_RULARE` repetă configurația originală într-un director nou, reutilizând fișierele comune verificate. `--matlab` suprascrie calea detectată.

## H. Pregătirea Full

Profilul Full E1–E6 are 72 configurații și cel mult 306 combinații mediu–metodă în limita statică de memorie, cu 37 matrici unice. Workspace-ul conservator maxim per configurație eligibilă este 3.82 GiB. Perechile NPY + MAT au o limită orientativă de 1.79 GiB înainte de compresie, fără artefactele de ieșire. Un buget disponibil de cel puțin 4 GiB acoperă exporturile și oferă spațiu pentru tabele, modele și loguri. Bugetul dinamic de RAM poate exclude configurații pe parcurs.

Extrapolarea medianelor Quick însumează aproximativ 2.07 ore pentru operațiile cronometrate ale celor patru implementări. Modelul scalează fit EIG cu ND²+D³, fit SVD cu max(N,D)·min(N,D)² și proiecțiile cu NDK. Durata de perete crește odată cu exporturile, referințele, numărul de procese, checksumul și trialurile RSS. Extrapolarea este sensibilă la efectele de cache și la costurile fixe ale matricilor Quick.

Full rămâne în așteptarea aprobării. Comanda pentru etapa aprobată este

```powershell
& $pythonPca main.py benchmark --environment both --profile full
```

## Status E1–E9

| Experiment | Python | MATLAB |
| --- | --- | --- |
| E1 | 27/27 măsurate | 27/27 măsurate |
| E2 | 6/6 măsurate | 6/6 măsurate |
| E3 | 8/8 măsurate | 8/8 măsurate |
| E4 | 8/8 măsurate | 8/8 măsurate |
| E5 | 56/56 măsurate | 56/56 măsurate |
| E6 | 20/20 măsurate | 20/20 măsurate |
| E7 | 14/14 măsurate | 14/14 măsurate |
| E8 | 10/10 măsurate | 10/10 măsurate |
| E9 | 8/8 măsurate | 8/8 măsurate |
