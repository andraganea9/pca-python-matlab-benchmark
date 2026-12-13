# E7-S — Studiu controlat al latenței căutării semantice

## Întrebarea studiului

B1, B2 și B3 au câte 384 de coloane, însă E7 a măsurat latențe individuale mai mici după PCA complet. E7-S testează dacă diferența se menține când schimbăm poziția în bloc, dacă apare la produsul izolat cu layout comun și dacă sortarea depinde de scorurile produse. Descompunerea pe etape permite compararea acestor factori cu costul proiecției. Comparația B3–PCA128 folosește același solver și furnizează timpi pentru o reevaluare a pragurilor E8. Cache-ul, JIT, sistemul și backendurile rămân mecanisme potențiale care cer dovezi distincte pentru o atribuire cauzală.

## Audit preliminar

Rularea finală `20261205-225027-semantic-both-ac2378` pune B1 pe pozițiile 1–2 și B2 pe 3–4. Numai ordinele mediilor în perechile de referință și ordinea configurațiilor PCA sunt randomizate. Fiecare configurație termină toate repetările train și test înaintea următoarei. La fiecare repetare, modul individual precedă batch. O singură încălzire precedă cele cinci repetări. Această structură face ca reprezentarea și poziția să fie confundate în comparația istorică.

Ambele medii folosesc embeddings și rezultate PCA cu interfață Float32, același corpus, aceeași ordine lexicografică și aceleași interogări în fiecare split. Normalizarea este L2 cu vectorii nuli păstrați. Python folosește normă pe rând și împărțire cu mască. MATLAB calculează explicit suma pătratelor, rădăcina și împărțirea. Similaritatea este un produs dens cu transpusa corpusului. Python folosește `argsort(-scores, kind="stable")`, care alocă scorurile negate. MATLAB folosește `sort(...,'descend')` cu indici și stabilitate. Egalitățile exacte respectă ordinea ID-urilor. Ambele sortează exhaustiv și rețin 100 de rezultate, apoi folosesc prefixul de 10 pentru metricile analizate aici.

Cronometrele istorice includ proiecția, normalizarea, similaritatea și selecția. Timpul total istoric include și instrumentarea celor patru etape. Felierea interogărilor și evaluarea relevanței sunt în exterior. Batch are până la 32 de interogări. E8 utilizează mediana pregătirii și media neponderată a timpilor per interogare obținuți împărțind durata fiecărui apel la numărul său de interogări. Această medie acordă aceeași pondere unui batch complet și celui final incomplet.

Python limitează pool-urile native cu threadpoolctl, iar MATLAB verifică plafonul raportat de maxNumCompThreads. NumPy poate păstra ordinea memoriei la normalizare și folosește o vedere pentru transpunere. Layout-ul nu este înregistrat istoric. MATLAB stochează matricile în ordine column-major și aplică transpunerea fără conjugare. Din cod nu se poate determina dacă backendul materializează temporare pentru produs.

Validarea istorică a raportat 300/300 clasamente top-10 B2–B3 identice pe test pentru ambii solveri și ambele medii. Erorile maxime raportate se află între 7,15×10⁻⁷ și 1,25×10⁻⁶. Auditul nu a identificat o eroare care să invalideze rezultatele Full. Designul istoric limitează atribuirea cauzală a diferențelor de latență.

Pentru calea individuală cu EIG, B3 a ocupat poziția 21 în Python și poziția 18 în MATLAB. În Python, media etapei de similaritate a scăzut de la 0,826 ms la B1 la 0,169 ms la B3, iar selecția de la 0,627 ms la 0,264 ms. În MATLAB, aceleași medii au scăzut de la 0,514 la 0,161 ms și de la 0,528 la 0,221 ms. Prin urmare, ambele etape intră în comparația controlată. Apelurile E7 finale (historical artifact: `results/20261205-225027-semantic-both-ac2378/raw/queries.csv`) · [Rezultatele E7 finale](../results/20261205-225027-semantic-both-ac2378/processed/semantic.csv) · [Validarea B2–B3](../results/20261205-225027-semantic-both-ac2378/processed/full_cosine_validation.csv)

## Incidente și reluare

Prima lansare MATLAB în sandbox a întâmpinat eroarea de sistem de fișiere documentată și la integrarea anterioară. MATLAB a pornit în execuția locală autorizată în afara sandboxului. În prima încercare E7-S, concatenarea indicilor întregi importați din MAT cu duratele în secunde a convertit implicit rândurile de timing la întregi în workerul nou. Au rezultat 27.900 de durate totale MATLAB nule. Verificarea separată a ceasului a produs durate pozitive. Corecția convertește indicii la `double` înainte de concatenare și impune durate totale strict pozitive. Pilotul și toate cele trei runde au fost reluate cu această verificare. Încercarea inițială este arhivată integral și exclusă din agregate. Workerul E7 istoric nu folosește secvența importată prin noul fișier MAT. Eroare la pornire (historical artifact: `results/20261206-143318-semantic-latency-pilot-1022cd/round-1/matlab/matlab_jobs/stderr.log`) · Încercarea cu durate cuantizate (historical artifact: `results/20261206-143546-semantic-latency-a0c986/raw/timings.csv`)

## Protocol E7-S

Rulare `20261206-144929-semantic-latency-fadf4c`. SciFact conține 5.183 documente și 1.109 interogări cu 384 de coloane Float32.
S-au verificat manifestul, SHA-256 pentru cache și payload, ordinea ID și separarea train/test (809/300).
K=128 a fost fixat înainte de măsurare. Au fost utilizate aceleași funcții PCA EIG și SVD ca în E7 și cutoff 100.
Cele trei runde pornesc fiecare un proces Python și un proces MATLAB. Mediile rulează secvențial și ordinea lor
este Python–MATLAB, MATLAB–Python, Python–MATLAB. Plafonul CPU raportat este un fir în fiecare backend.

```powershell
./.venv/Scripts/python.exe main.py supplement semantic-latency --pilot
./.venv/Scripts/python.exe main.py supplement semantic-latency
```

Pilotul cronometrează primele 32 de interogări și verifică relevanța pe toate cele 300. Estimarea
pentru rularea completă scalează conservator durata integrală a pilotului după numărul de interogări
și runde, inclusiv costurile fixe. CLI oprește lansarea dacă estimarea depășește 45 de minute și nu a
fost autorizată continuarea.

În fiecare rundă, cele șase reprezentări au trei blocuri de încălzire și cinci blocuri măsurate.
Schema rotește ciclic o permutare generată cu seed 42, în ordine inversă în celălalt mediu.
În cele 15 blocuri măsurate, fiecare reprezentare ocupă fiecare poziție de două sau trei ori per mediu.
Perechile de vecini rămân dependente de permutarea inițială.
Modurile individual și batch alternează ordinea între blocuri. Cele 300 ID-uri sunt fixe în fiecare bloc.
Batch are 32 de interogări, cu un ultim apel de 12. Pregătirea măsoară pasul de construire a corpusului
normalizat, inclusiv fit și transformare pentru PCA, și construirea apelabilului de proiecție.
Cele șase corpusuri din ultimul bloc de pregătire sunt păstrate pentru faza
de căutare, care are propriile încălziri. Timpul total este măsurat printr-un apel dedicat independent.
Urmează un al doilea apel cu instrumentare pe etape. Felierea, evaluarea calității, conversiile de
benchmark, pornirea, I/O și comunicarea între medii sunt excluse.

[Ordine](../results/20261206-144929-semantic-latency-fadf4c/raw/execution_order.csv) · [Configurație](../results/20261206-144929-semantic-latency-fadf4c/metadata/run.json) ·
[Sesiuni și backenduri](../results/20261206-144929-semantic-latency-fadf4c/metadata/sessions.json) · [Manifest](../results/20261206-144929-semantic-latency-fadf4c/metadata/embeddings.json)

## Latență și accelerare

Medianele sunt în ms per interogare. Pentru batch, fiecare durată este împărțită la numărul de interogări
din apel. Statisticile `per_call` pentru batch includ numai apelurile complete. Valorile centralizate
folosesc observațiile cumulate. Diferențele pereche folosesc aceeași rundă, repetare și aceleași ID-uri.
Cele trei procese pe mediu constituie replicile independente. Toate analizele sunt descriptive.
CSV-urile păstrează timpii în secunde și throughput-ul în interogări pe secundă.

| Mediu | Reprezentare | Individual | Batch |
|---|---|---:|---:|
| Python | B1 | 1.0668 | 0.7848 |
| Python | B2 | 1.0651 | 0.7827 |
| Python | B3 EIG | 1.1123 | 0.7947 |
| Python | B3 SVD | 1.1195 | 0.7912 |
| Python | PCA128 EIG | 0.8099 | 0.6723 |
| Python | PCA128 SVD | 0.8207 | 0.6770 |
| MATLAB | B1 | 0.8384 | 0.7150 |
| MATLAB | B2 | 0.8407 | 0.7107 |
| MATLAB | B3 EIG | 0.8982 | 0.7264 |
| MATLAB | B3 SVD | 0.9080 | 0.7206 |
| MATLAB | PCA128 EIG | 0.6432 | 0.6188 |
| MATLAB | PCA128 SVD | 0.6487 | 0.6183 |

### Rezultate pe runde

| Mediu | Reprezentare | Mod | R1 | R2 | R3 |
|---|---|---|---:|---:|---:|
| Python | B1 | single | 0.9619 | 1.1220 | 1.0517 |
| Python | B1 | batch | 0.6414 | 0.8170 | 0.7841 |
| Python | B2 | single | 0.8047 | 1.0970 | 1.0618 |
| Python | B2 | batch | 0.5508 | 0.8148 | 0.7804 |
| Python | B3 EIG | single | 0.8530 | 1.1479 | 1.1040 |
| Python | B3 EIG | batch | 0.5429 | 0.8256 | 0.7932 |
| Python | B3 SVD | single | 1.0889 | 1.1462 | 1.1039 |
| Python | B3 SVD | batch | 0.5839 | 0.8048 | 0.7879 |
| Python | PCA128 EIG | single | 0.5411 | 0.8475 | 0.7952 |
| Python | PCA128 EIG | batch | 0.5096 | 0.6963 | 0.6703 |
| Python | PCA128 SVD | single | 0.4978 | 0.8700 | 0.8097 |
| Python | PCA128 SVD | batch | 0.5906 | 0.7055 | 0.6702 |
| MATLAB | B1 | single | 0.8434 | 0.8568 | 0.8252 |
| MATLAB | B1 | batch | 0.7243 | 0.7459 | 0.6763 |
| MATLAB | B2 | single | 0.8416 | 0.8811 | 0.8258 |
| MATLAB | B2 | batch | 0.7200 | 0.7215 | 0.6835 |
| MATLAB | B3 EIG | single | 0.8904 | 0.9494 | 0.8881 |
| MATLAB | B3 EIG | batch | 0.7469 | 0.7467 | 0.6827 |
| MATLAB | B3 SVD | single | 0.9191 | 0.9430 | 0.8874 |
| MATLAB | B3 SVD | batch | 0.7410 | 0.7532 | 0.6841 |
| MATLAB | PCA128 EIG | single | 0.6438 | 0.6523 | 0.6345 |
| MATLAB | PCA128 EIG | batch | 0.6364 | 0.6223 | 0.5925 |
| MATLAB | PCA128 SVD | single | 0.6516 | 0.6631 | 0.6348 |
| MATLAB | PCA128 SVD | batch | 0.6299 | 0.6527 | 0.5970 |

### Rapoarte ale medianelor

| Mediu | Solver | Mod | B3/PCA128 în R1, R2, R3 | B1/PCA128 în R1, R2, R3 |
|---|---|---|---|---|
| Python | EIG | single | 1.577×, 1.354×, 1.388× | 1.778×, 1.324×, 1.323× |
| Python | EIG | batch | 1.065×, 1.186×, 1.183× | 1.259×, 1.173×, 1.170× |
| Python | SVD | single | 2.188×, 1.317×, 1.363× | 1.932×, 1.290×, 1.299× |
| Python | SVD | batch | 0.989×, 1.141×, 1.176× | 1.086×, 1.158×, 1.170× |
| MATLAB | EIG | single | 1.383×, 1.455×, 1.400× | 1.310×, 1.314×, 1.301× |
| MATLAB | EIG | batch | 1.174×, 1.200×, 1.152× | 1.138×, 1.199×, 1.141× |
| MATLAB | SVD | single | 1.410×, 1.422×, 1.398× | 1.294×, 1.292×, 1.300× |
| MATLAB | SVD | batch | 1.176×, 1.154×, 1.146× | 1.150×, 1.143×, 1.133× |

B1/PCA128 combină schimbarea reprezentării cu schimbarea dimensionalității.
B3/PCA128 menține solverul și protocolul. Schimbarea K poate afecta și scorurile care intră în sortare.
[Apeluri brute](../results/20261206-144929-semantic-latency-fadf4c/raw/timings.csv) · [Statistici agregate](../results/20261206-144929-semantic-latency-fadf4c/processed/latency_summary.csv) ·
[Statistici pe runde](../results/20261206-144929-semantic-latency-fadf4c/processed/round_summary.csv) · [Diferențe pereche](../results/20261206-144929-semantic-latency-fadf4c/processed/paired_comparisons.csv)

## Ordine, etape și memorie

Tabelul prezintă diferențele medii pereche B1 minus B3 în µs per interogare pentru căutarea individuală,
calculate în fiecare rundă și apoi mediate cu ponderi egale. Semnul pozitiv indică un timp mai mare pentru B1.

| Mediu | Solver | Proiecție | Normalizare | Similaritate | Sortare | Total independent |
|---|---|---:|---:|---:|---:|---:|
| Python | EIG | -73.85 | 19.85 | 35.12 | 27.40 | 8.78 |
| Python | SVD | -80.86 | 18.02 | 32.58 | 17.90 | -2.94 |
| MATLAB | EIG | -74.78 | -0.39 | 17.45 | 10.46 | -48.87 |
| MATLAB | SVD | -77.61 | -1.01 | 11.01 | 6.82 | -63.33 |

Testul de layout convertește ambii operanzi păstrând valorile. Conversia corpusului este măsurată
separat (inclusiv cazul fără copie). Normalizarea și pregătirea transpunerii în Python au loc înaintea
produsului izolat. În MATLAB, produsul izolat păstrează expresia column-major `unit*C.'`.
Un vector NumPy cu un singur rând satisface ambele criterii de contiguitate. În acest caz, diferența
controlată de layout privește matricea corpusului.
Costul conversiei interogărilor este măsurat separat, în trei procese Python de control pe aceleași
intrări și blocuri. Măsurătorile includ cazurile în care conversia întoarce matricea fără copie.
Memoria raportată de `whos` descrie matricile publice. Buffer-ele BLAS, transpunerile interne
și alocările JIT nu sunt observate. Scorurile reale pentru sortare sunt calculate în afara timerului.
Controlul reutilizează scorurile B1 pentru toate reprezentările, iar ordinea real/control alternează.
Timpul unui timer gol este măsurat separat. Diferența dintre totalul instrumentat și cel independent
include instrumentarea și efectul ordinii celor două apeluri.

| Mediu | Mod | Raport median poziția 1 | Raport median poziția 6 |
|---|---|---:|---:|
| Python | single | 1.000 | 1.000 |
| Python | batch | 1.004 | 0.998 |
| MATLAB | single | 1.000 | 1.000 |
| MATLAB | batch | 1.002 | 1.000 |

### Produsul matricial izolat

Medianele sunt în µs per apel individual.

| Mediu | Reprezentare | Nativ | C | F |
|---|---|---:|---:|---:|
| Python | B1 | 389.60 | 397.60 | 292.90 |
| Python | B2 | 396.70 | 392.20 | 286.30 |
| Python | B3 EIG | 397.80 | 399.50 | 292.40 |
| Python | B3 SVD | 406.20 | 404.35 | 290.30 |
| MATLAB | B1 | 320.55 | — | — |
| MATLAB | B2 | 318.60 | — | — |
| MATLAB | B3 EIG | 322.70 | — | — |
| MATLAB | B3 SVD | 320.00 | — | — |

### Sortarea scorurilor

Medianele sunt în µs per apel individual.

| Mediu | Reprezentare | Scoruri reale | Aceleași scoruri B1 |
|---|---|---:|---:|
| Python | B1 | 580.00 | 575.20 |
| Python | B2 | 581.50 | 582.00 |
| Python | B3 EIG | 582.60 | 582.70 |
| Python | B3 SVD | 583.25 | 583.30 |
| MATLAB | B1 | 493.00 | 512.30 |
| MATLAB | B2 | 501.20 | 512.30 |
| MATLAB | B3 EIG | 513.85 | 503.30 |
| MATLAB | B3 SVD | 501.10 | 512.80 |

Raportul din tabelul pozițiilor normalizează mediana blocului prin mediana blocurilor aceleiași
reprezentări, aceluiași mediu și aceluiași mod, în interiorul aceleiași runde.

[Etape](../results/20261206-144929-semantic-latency-fadf4c/processed/stage_breakdown.csv) · [Layout](../results/20261206-144929-semantic-latency-fadf4c/raw/memory_layout.csv) ·
[Microbenchmarkuri](../results/20261206-144929-semantic-latency-fadf4c/processed/layout_comparison.csv) · [Ordine](../results/20261206-144929-semantic-latency-fadf4c/processed/order_effect.csv) ·
[Conversia interogărilor](../results/20261206-144929-semantic-latency-fadf4c/processed/query_layout_conversion.csv) ·
[Timer gol](../results/20261206-144929-semantic-latency-fadf4c/processed/timer_overhead.csv)

## Validare semantică

Evaluarea folosește aceleași funcții de relevanță și overlap ca rularea E7 finală.
Comparația include toate cele 300 de interogări și verifică metricile per interogare.
O egalitate sintetică verifică ordinea stabilă a ID-urilor. Eroarea B2–B3 este maximul
diferenței absolute pentru toate perechile test–corpus și se compară cu pragul 2×10⁻⁵.

| Mediu | Reprezentare | nDCG@10 | Recall@10 | MRR@10 | Overlap cu B1 | B2 top-10 identic | Eroare max. față de B2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Python | B1 | 0.64508 | 0.78333 | 0.60472 | 1.00000 | 29/300 | 0.283 |
| Python | B2 | 0.64423 | 0.78500 | 0.60371 | 0.92400 | 300/300 | 0 |
| Python | B3 EIG | 0.64423 | 0.78500 | 0.60371 | 0.92400 | 300/300 | 7.15e-07 |
| Python | B3 SVD | 0.64423 | 0.78500 | 0.60371 | 0.92400 | 300/300 | 7.75e-07 |
| Python | PCA128 EIG | 0.63403 | 0.77722 | 0.59408 | 0.81033 | 1/300 | 0.215 |
| Python | PCA128 SVD | 0.63403 | 0.77722 | 0.59408 | 0.81033 | 1/300 | 0.215 |
| MATLAB | B1 | 0.64508 | 0.78333 | 0.60472 | 1.00000 | 29/300 | 0.283 |
| MATLAB | B2 | 0.64423 | 0.78500 | 0.60371 | 0.92400 | 300/300 | 0 |
| MATLAB | B3 EIG | 0.64423 | 0.78500 | 0.60371 | 0.92400 | 300/300 | 1.25e-06 |
| MATLAB | B3 SVD | 0.64423 | 0.78500 | 0.60371 | 0.92400 | 300/300 | 1.13e-06 |
| MATLAB | PCA128 EIG | 0.63403 | 0.77722 | 0.59408 | 0.81033 | 1/300 | 0.215 |
| MATLAB | PCA128 SVD | 0.63403 | 0.77722 | 0.59408 | 0.81033 | 1/300 | 0.215 |

Metricile per interogare coincid cu E7 în toate rundele. Valorile din tabel sunt din runda 1.
Erorile sunt prezentate ca verificare de echivalență numai pentru B3.
[Validare semantică](../results/20261206-144929-semantic-latency-fadf4c/processed/semantic_validation.csv)

## Amortizarea E8

Costurile de pregătire sunt mediane din cinci repetări. Formula folosește media neponderată a timpilor
per interogare, ca în E8. CSV-ul include și estimarea alternativă cu medianele timpilor de căutare.
Pragul se exprimă în interogări inclusiv pentru batch. „∞” indică lipsa unui prag finit. „—” indică
lipsa unei măsurători istorice pentru combinația respectivă. Tabelul folosește rularea comparativă
recuperată ca referință preliminară. CSV-ul include și rularea inițială exclusiv Python.

[Rularea preliminară comparativă](../results/20261205-220959-semantic-recovered-62410c/processed/amortization.csv) ·
[Rularea inițială Python](../results/20261205-152721-semantic-0ac9b7/processed/amortization.csv)

| Mediu | Solver | Mod | Preliminar | Final E8 | Controlat R1, R2, R3 |
|---|---|---|---:|---:|---|
| Python | EIG | single | 184 | 17 | 191, 187, 265 |
| Python | EIG | batch | 1920 | 45 | 529, 611, 608 |
| Python | SVD | single | 1244 | 150 | 1182, 1402, 2012 |
| Python | SVD | batch | 5434 | 417 | 5462, 3755, 4600 |
| MATLAB | EIG | single | 232 | 17 | 235, 247, 273 |
| MATLAB | EIG | batch | 310 | 27 | 743, 503, 605 |
| MATLAB | SVD | single | ∞ | 99 | 875, 1052, 1054 |
| MATLAB | SVD | batch | ∞ | 166 | 2049, 3489, 2264 |

[Praguri și costuri](../results/20261206-144929-semantic-latency-fadf4c/tables/amortization_comparison.csv) ·
[Pregătire brută](../results/20261206-144929-semantic-latency-fadf4c/raw/preprocessing.csv)

## Concluzii și limite

1. **Diferența B1–B3 după controlarea ordinii.** Avantajul mare din E7 nu se reproduce. În căutarea individuală, raportul medianelor B1/B3 se află între 0,88 și 1,13 în Python și între 0,90 și 0,95 în MATLAB, în funcție de solver și rundă. Pozițiile 1 și 6 au mediane normalizate practic egale în modul individual. În batch, diferența dintre cele două poziții este sub 1% în ambele medii. Rezultatul indică sensibilitate la protocol, fără a identifica ordinea ca mecanism unic.
2. **Diferența după controlarea memoriei.** Corpusurile native NumPy au avut toate layout C, iar transpusele au fost vederi F. La produsul individual izolat cu D=384, medianele au fost 392–404 µs pentru layout C și 286–293 µs pentru F. Diferența între layout-uri este mai mare decât diferențele B1–B3 în același layout. În MATLAB, medianele produsului nativ cu D=384 se află între 319 și 323 µs. Concluzia privește produsul izolat. Experimentul nu a schimbat layout-ul în traseul complet de căutare.
3. **Etapele care contribuie.** În E7-S, proiecția este cea mai mare contribuție individuală, ca magnitudine, la contrastul B1–B3 pentru căutarea individuală. Ea adaugă aproximativ 74–81 µs la B3, iar similaritatea compensează aproximativ 11–35 µs, în funcție de mediu și solver. Pentru B3–PCA128, etapa de similaritate furnizează cea mai mare parte a câștigului. Controlul sortării pe scoruri reale și pe scoruri B1 comune a produs diferențe de ordinul câtorva procente în mediane. Nu se reproduce diferența mare de sortare din E7.
4. **Stabilitatea raportului B3/PCA128.** În individual, intervalul observat este 1,32–2,19× în Python și 1,38–1,45× în MATLAB. În batch, intervalul este 0,99–1,19× în Python și 1,15–1,20× în MATLAB. Avantajul median pentru PCA128 s-a observat în 23 din 24 comparații solver–mediu–rundă–mod. Excepția este Python SVD în batch, runda 1. Raporturile B1/PCA128 sunt disponibile separat.
5. **Stabilitatea amortizării.** Toate cele 24 de praguri estimate prin agregarea E8 au fost finite. Au fost sistematic mai mari decât pragurile finale E8, iar maximele pe runde sunt între 1,16 și 1,70 ori minimele configurațiilor corespunzătoare. Diferențele au legătură cu ambele intrări ale formulei, costul pregătirii și economia per interogare. Valorile sunt sensibile la mediu, solver, mod și agregare.
6. **Afirmații susținute pentru articol.** Pe SciFact, cu acest hardware și plafon de un fir, PCA128 a oferit în general un avantaj măsurabil față de PCA complet, în principal prin produsul de similaritate. nDCG@10 pentru PCA128 a fost 0,63403 față de 0,64508 pentru B1. B2 și B3 au avut top-10 identic pentru toate interogările din toate rundele. Pragurile E8 pot fi raportate cu protocolul și dispersia observată.
7. **Limitele afirmațiilor.** Cele trei runde per mediu susțin o descriere a variației, fără inferență de semnificație statistică. Warm-up-urile reduc dependența de primele apeluri, iar timpii de pornire rămân în afara estimandului. Studiul nu a instrumentat cache-ul, JIT, temperatura, frecvențele CPU sau buffer-ele BLAS. Discrepanța istorică rămâne neatribuită unui mecanism exact. Rezultatele nu stabilesc un prag universal de amortizare sau viteza pe alte corpusuri și platforme.

## Verificarea livrabilelor

Au fost validate 55.800 de apeluri de căutare, 223.740 de măsurători de control, 83.700 de cronometraje ale conversiei interogărilor și 180 de durate de pregătire. Cele 12 configurații au avut acoperire completă în fiecare rundă. Pilotul corectat, măsurătorile finale și generarea artefactelor au însumat aproximativ 11 minute și 28 de secunde de execuție. Au trecut 23/23 teste Python și 6/6 teste MATLAB.

[Log Python](../results/20261206-144929-semantic-latency-fadf4c/logs/pytest.log) · [Log MATLAB](../results/20261206-144929-semantic-latency-fadf4c/logs/matlab-tests-final.log) · [Metadate de finalizare](../results/20261206-144929-semantic-latency-fadf4c/metadata/completion.json)

## Grafice

- latency · [PDF](../results/20261206-144929-semantic-latency-fadf4c/figures/latency.pdf) · [PNG](../results/20261206-144929-semantic-latency-fadf4c/figures/latency.png)
- stages · [PDF](../results/20261206-144929-semantic-latency-fadf4c/figures/stages.pdf) · [PNG](../results/20261206-144929-semantic-latency-fadf4c/figures/stages.png)
- rounds · [PDF](../results/20261206-144929-semantic-latency-fadf4c/figures/rounds.pdf) · [PNG](../results/20261206-144929-semantic-latency-fadf4c/figures/rounds.png)
- layout · [PDF](../results/20261206-144929-semantic-latency-fadf4c/figures/layout.pdf) · [PNG](../results/20261206-144929-semantic-latency-fadf4c/figures/layout.png)
- order · [PDF](../results/20261206-144929-semantic-latency-fadf4c/figures/order.pdf) · [PNG](../results/20261206-144929-semantic-latency-fadf4c/figures/order.png)
- amortization · [PDF](../results/20261206-144929-semantic-latency-fadf4c/figures/amortization.pdf) · [PNG](../results/20261206-144929-semantic-latency-fadf4c/figures/amortization.png)
