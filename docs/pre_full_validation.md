# Validare metodologică înainte de Full

## RSS cu procese proaspete

`supplement fresh-rss` execută EIG și SVD, în Python și MATLAB, pe 1.200 × 96 cu K=32, 96 × 512 cu K=32 și 12.000 × 384 cu K=128. Pentru fiecare pereche matrice–mediu–metodă pornește trei procese independente, cu o singură operație fit + transform per proces. Datele Float64 sunt verificate prin SHA-256 în ambele medii. Baseline-ul RSS este după încărcare și verificarea datelor, înainte de semnalul de pornire. Inițializarea procesului este în afara ferestrei RSS. Se înregistrează PID-ul, baseline-ul, maximul eșantionat, diferența și intervalul nominal de 2 ms.

Protocolul suplimentar `pca-fresh-rss-v1` are propriile fișiere `raw/rss.csv` și `processed/rss.csv`. Benchmarkul principal păstrează măsurătorile anterioare, cu etichete explicite pentru proces Python proaspăt și sesiune MATLAB reutilizată. RSS include pagini rezidente ale procesului, iar inițializarea bibliotecilor la primul apel și publicarea semnalului final pot influența fereastra. Planificarea Windows și operațiile scurte pot ascunde vârfurile. Delta zero înseamnă că samplerul nu a observat o creștere.

Au fost finalizate 36/36 măsurători în 215,5 s de perete, cu trei observații pentru fiecare combinație. Tabelul arată creșterea mediană de RSS observată, în MiB. Fișierele păstrează și baseline-ul, maximul eșantionat și distribuția fiecărui grup. Măsurători brute RSS (historical artifact: `results/20261205-223216-fresh-rss-2f39aa/raw/rss.csv`) [Rezumat RSS](../results/20261205-223216-fresh-rss-2f39aa/processed/rss.csv)

| Matrice | K | Python EIG | Python SVD | MATLAB EIG | MATLAB SVD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.200 × 96 | 32 | 1,12 | 1,43 | 8,21 | 4,98 |
| 96 × 512 | 32 | 9,67 | 0,89 | 11,53 | 4,38 |
| 12.000 × 384 | 128 | 48,59 | 147,64 | 79,28 | 85,64 |

Pe matricea mare, EIG Python a avut delta mediană mai mică decât EIG MATLAB, iar la SVD ordinea mediilor a fost inversă. Rezultatele se aplică vârfurilor observate în această fereastră, cu formate de încărcare și alocatoare distincte.

## SciFact

Incidentul MATLAB EIG cu K=32 este legat de cererea `request-0005.json`, publicată la 21:58:39. Fișierele MAT și JSON pentru jobul `e1302e1c92d24f67860d4a715d34017e` au marcajul 22:05:28, iar răspunsul final conține `status: ok`. Termenul aplicat fusese 240 s. Logurile nu conțin o eroare MATLAB care să explice decalajul. Marcajele nu despart așteptarea înainte de preluare, calculul, starea sistemului sau publicarea fișierelor. Datele disponibile susțin concluzia că răspunsul a sosit după termen, iar incidentul rămâne în istoricul original și în raportul consolidat.

Profilul Semantic declară acum 900 s per sarcină. Mesajele noi pentru expirarea așteptării răspunsului păstrează identificatorul jobului, numărul cererii și termenul. Reluarea verifică același protocol și aceleași setări de măsurare, cu excepția termenului operațional. Pentru măsurătorile finale se pornește o rulare completă E7–E8, cu verificarea cache-ului existent. Incident (historical artifact: `results/20261205-215608-semantic-both-e0707e/processed/failures.csv`) [Proveniența recuperării](../results/20261205-220959-semantic-recovered-62410c/metadata/sources.json)

Verificarea cache-ului înainte de Full a confirmat 5.183 × 384 embeddings pentru corpus și 1.109 × 384 pentru interogări.

## Continuarea benchmarkului numeric

`--resume` repetă configurațiile folosind matricile din rularea sursă. `--continue-from` pornește o rulare nouă, validează setările exacte, protocolul, mediul, versiunile Python și pachetele, BLAS și MATLAB, sursele și configurația hardware. Pentru fiecare configurație verifică MAT și NPY, forma, dtype-ul și checksumul aplicabil. Fiecare checkpoint atomic conține identitatea configurației, mediul, metoda, timpii tuturor repetărilor, metricile, baza pentru verificările numerice și RSS când este obligatoriu. Un checkpoint lipsă, incomplet sau invalid declanșează măsurarea perechii configurație–metodă. Incompatibilitățile globale de proveniență opresc continuarea.

Rândurile recuperate păstrează `run_id` și ordinea sursă, plus `reused_in_run`. Metadatele arată relația dintre rulări. Rezultatele pot proveni din mai multe sesiuni de același tip, cu cache și temperatură diferite. Distincția rămâne vizibilă în date. Rulările istorice fără asemenea checkpointuri rămân eligibile pentru `--resume`.

Pilotul a pornit de la o copie a unei rulări Quick E9 în care au fost copiate 15 dintre cele 16 checkpointuri. Continuarea a reutilizat 15 și a executat o singură combinație. Rezultatul are 16/16 combinații, fără eșecuri de execuție sau de echivalență. Rularea din care s-a făcut copia rămâne integrală. Proveniență (historical artifact: `results/20261205-223641-quick-both-c23a2e/metadata/retry.json`) Rezultate continuate (historical artifact: `results/20261205-223641-quick-both-c23a2e/processed/numerical.csv`)

## Variabilitatea timpilor

`supplement timing-rounds` pornește trei sesiuni independente. Subsetul include E2 tall, E3 wide și E4 în Float32 și Float64. Configurația finală măsoară șapte repetări per metodă și rundă, iar pilotul folosește trei. Ordinea bazei este permutată cu seed 42 și rotită între runde. Fișierul `rounds.csv` păstrează mediana, IQR și CV pentru fiecare etapă, cu timpii individuali în rulările sursă. `rank_stability.csv` compară ordinea medianelor fit + transform ale celor patru implementări.

Pilotul a măsurat 48/48 combinații în 45,8 s. Clasamentul complet a fost stabil pentru E2, la 1.000 × 48 cu K=16. E3 wide și ambele variante E4 au schimbat ordinea cel puțin o dată. Prima poziție a rămas aceeași în fiecare configurație pe cele trei runde. Clasamentul unui pilot pe matrici mici nu stabilește o diferență generalizabilă de performanță. Mediane, IQR și CV (historical artifact: `results/20261205-223129-timing-rounds-0ab205/processed/rounds.csv`) Stabilitatea clasamentului (historical artifact: `results/20261205-223129-timing-rounds-0ab205/processed/rank_stability.csv`)

## Precizia internă și E9

E4 nativ rămâne comparația principală. Dtype-ul public acoperă intrarea și rezultatele PCA. În NumPy 2.2.6, `eigh` și `svd` folosesc intern double pentru intrări reale și convertesc ieșirile în dtype-ul public. Pentru MATLAB nativ se păstrează apelul direct la solver și se verifică tipul public. Nu a fost instrumentată rutina LAPACK aleasă intern de MATLAB.

`supplement controlled-precision` păstrează intrarea, centrarea, produsul Gram și rezultatele publice Float32. În brațul controlat MATLAB convertește la double doar la intrarea în descompunere și convertește vectorii și valorile brute înapoi înainte de pașii următori. Se măsoară și brațul MATLAB nativ pe același payload. Python nativ este reperul comun. Costul conversiilor intră în timpul brațului controlat. Backendul, layout-ul și strategia solverului pot continua să difere.

Pilotul 300 × 48 cu K=16 a finalizat 8/8 combinații în 28,75 s, fără depășiri de toleranță între implementările comparate în fiecare braț. Pe acest payload, eroarea spectrală absolută maximă MATLAB față de referința double a scăzut de la 4,99 × 10⁻⁷ la 1,22 × 10⁻⁷ pentru EIG și de la 1,49 × 10⁻⁶ la 2,10 × 10⁻⁷ pentru SVD. Valorile descriu pilotul pe această matrice. Rezultate precizie (historical artifact: `results/20261205-223555-precision-study-e04345/processed/precision.csv`)

E9 Full este configurat pentru 16.000 × 512, K=128, la plafoane de 1, 2, 4 și 8 fire pe platforma cu 8 fire logice. Volumul de calcul pentru produsul Gram dens, estimat prin 2ND², este de ordinul a 8,4 miliarde de operații în virgulă mobilă și justifică alegerea unei matrice mai mari pentru E9. MATLAB citește valoarea returnată de `maxNumCompThreads`, iar Python verifică limitele bibliotecilor BLAS încărcate prin threadpoolctl. Plafonul nu măsoară câte fire au fost active în fiecare operație și nici gradul de utilizare. Pilotul Quick verifică mecanismul de plafonare pe o formă mică. E9 se lansează separat de Full E1–E6.

Pilotul E9 Quick a finalizat 16/16 combinații în 16,13 s. În ambele medii, plafonul raportat a coincis cu cel cerut pentru toate cele patru valori și ambele metode. Plafoane observate (historical artifact: `results/20261205-223624-quick-both-50b483/processed/numerical.csv`)

## Ordinea recomandată și comenzi

Rulează în PowerShell din rădăcina proiectului. Comenzile se lansează secvențial. După validarea și suplimentele scurte, ordinea recomandată este SciFact complet, Full numeric E1–E6 după aprobare, apoi E9 separat. Păstrează ID-ul fiecărei rulări pentru raportare. Pilotul de memorie de mai jos a fost efectuat deja și poate servi ca referință.

```powershell
$pcaPython = ".\.venv\Scripts\python.exe"
& $pcaPython main.py validate --environment both
& $pcaPython main.py supplement fresh-rss
& $pcaPython main.py supplement timing-rounds
& $pcaPython main.py supplement controlled-precision
& $pcaPython main.py semantic --environment both
# După aprobarea explicită a etapei Full
& $pcaPython main.py benchmark --environment both --profile full
& $pcaPython main.py benchmark --environment both --profile full --experiment E9
# Dacă Full E1–E6 are configurații lipsă sau eșuate
& $pcaPython main.py benchmark --environment both --profile full --continue-from ID_FULL
# Dacă E9 Full necesită continuare
& $pcaPython main.py benchmark --environment both --profile full --experiment E9 --continue-from ID_E9
# Dacă SciFact necesită recuperarea unor designuri
& $pcaPython main.py semantic --environment both --resume ID_SCIFACT
& $pcaPython main.py report --run ID_RULARE
& $pcaPython main.py plots --run ID_RULARE
```

Estimarea anterioară pentru operațiile cronometrate ale Full E1–E6 este 2,07 ore. Pentru planificare, alocă aproximativ 2,5–3,5 ore pentru întreaga secvență, incluzând I/O, verificarea matricilor, checkpointuri, RSS, SciFact și E9. Intervalul este orientativ. E9 16.000 × 512 și costurile de perete ale profilului Full nu au fost măsurate în această etapă. [Estimarea inițială](matlab_integration_report.md)

## Rezultatele verificărilor

Pytest a trecut 23/23 teste. MATLAB a trecut 6/6 teste, dintre care unul nou pentru brațul controlat. Validările MATLAB au rulat în contextul autorizat în care executabilul este funcțional. Politicile de securitate Windows au rămas intacte.
