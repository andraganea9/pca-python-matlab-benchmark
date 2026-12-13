# Protocol experimental

## Repetări, timp și memorie

`quick` folosește 1 warm-up și 3 repetări. `full` folosește 3 warm-up și 20 repetări. Fiecare repetare măsoară cu `perf_counter_ns` patru apeluri separate. Apelul `fit_transform` ajustează un estimator proaspăt și calculează explicit proiecția. `fit`, `transform` și `inverse_transform` folosesc același estimator în cadrul repetării. Validarea și centrarea sunt incluse în timpii API. Generarea, încărcarea, exportul, calculele metricilor și graficele se fac în afara măsurătorilor.

Totul rulează pe CPU. Profilurile controlează BLAS cu Threadpoolctl, implicit 1 thread. Backend-urile și limitele efective sunt în `metadata/backends.json`. Datele numerice se generează single-thread. Ordinea metodelor este permutată cu seed fix pentru fiecare configurație. Statisticile păstrează toate repetările. Deviația standard este eșantională. Graficele cu bare prezintă deviația standard în jurul medianei.

Măsurarea RSS execută un `fit_transform` separat într-un copil proaspăt. Copilul semnalează baseline-ul după generarea datelor, iar părintele începe eșantionarea înainte de fit. Valoarea maximă observată poate rata vârfurile scurte. Intervalul configurat este intervalul poll, iar planificarea Windows poate mări intervalul real. Pentru matrice mici, un delta zero poate reflecta rezoluția metodei sau reutilizarea memoriei. RSS se păstrează în bytes, iar tabelele de timp în secunde. Figurile convertesc la MiB și milisecunde. Timeout-ul se aplică separat copilului de timp și celui de RSS. Estimarea înainte de rulare include datele și workspace-ul aproximativ și poate fi conservatoare. Configurațiile omise sau eșuate au câmpurile `status` și `reason`.

Speedup pe configurație este mediana SVD împărțită la mediana EIG pentru `fit_transform`. E9 folosește mediana la un thread împărțită la mediana la $p$ thread-uri. Eficiența lui E9 împarte speedup-ul la $p$.

## Convenții numerice

Centrarea, produsul Gram, proiecția și reconstrucția folosesc dtype-ul intrării. În NumPy 2.2.6 cele două descompuneri reale folosesc dublă precizie intern și returnează dtype-ul public. Metricile de reconstrucție, distanța dintre subspații și ortogonalitatea sunt evaluate în float64. Datele E4 provin din același eșantion float64, apoi sunt convertite. Referința SVD float64 se calculează pe aceleași valori reprezentabile ca intrarea măsurată. Referința SVD față de ea însăși poate da eroare zero pentru float64.

Sunt păstrate spectrele brute. Toleranța EIG pentru valori negative este $\epsilon\max(N,D)\max_i|\lambda_i|$. Valorile negative din intervalul de rotunjire se corectează la zero în spectrul utilizat. Celelalte rămân vizibile. Raporturile spectrale relative exclud referințele sub $\epsilon_{64}r\max_i|\lambda_{ref,i}|$. Erorile absolute includ toate valorile comune. Pentru coadă se evaluează ultimele opt valori pe aceeași scară de referință. E5 raportează condiționarea efectivă după conversie și centrare. Fidelitatea presupune maximum 5% abatere relativă și rang numeric complet pentru rangul țintă. Pragul de rang este $\epsilon\max(N,D)\sigma_{max}$.

Pentru matrice constantă fracțiile explicate sunt zero. Eroarea relativă la normă centrată nulă este zero pentru reconstrucție exactă și infinită pentru reziduu nenul. Subspațiile se compară dacă există separare numerică la limita K sau dacă W acoperă tot spațiul caracteristicilor. Câmpul rămâne gol când baza selectată include o parte arbitrară a unui spațiu propriu.

## Recuperare și amortizare

Se concatenează titlul și conținutul după eliminarea spațiilor marginale, cu un singur spațiu între câmpuri. Interogările se tratează cu strip. Modelul MiniLM fix aplică mean pooling, cu stratul final Normalize eliminat pentru a salva vectorii fără normalizare L2. Metadatele păstrează numărul de intrări peste limita de tokeni. Căutarea normalizează corpusul preproiectat o singură dată pe configurație. Vectorii nuli primesc similitudine zero. Sortarea exhaustivă stabilă departajează după ID lexicografic. Batch-ul și modul individual folosesc aceiași pași.

Recall folosește documente cu relevanță strict pozitivă. nDCG folosește câștig exponențial $2^{rel}-1$ și discount logaritmic. MRR utilizează prima relevanță pozitivă. Toate sunt medii macro pe interogările cu cel puțin un document relevant. Overlap este proporția de rezultate comune față de B1 și B2. Distorsiunea folosește perechi interogare–document eșantionate cu seed fix. Pearson și Spearman rămân goale pentru similarități constante.

B1 păstrează vectorii originali, B2 scade media corpusului, iar B3 păstrează toate componentele PCA. În E7, K se selectează pe splitul oficial de dezvoltare, dacă există. În arhiva BEIR utilizată, splitul oficial train servește drept set de calibrare. PCA se ajustează numai pe corpus, iar qrels test sunt rezervate evaluării. Pentru fiecare prag de pierdere relativă față de B1 se selectează cel mai mic K eligibil. Dacă lipsesc splituri independente, selecția este marcată exploratorie.

E8 ia mediana costului de preprocesare și media latenței totale pe interogare. Timpul redus include proiecție, normalizare, similitudine și clasament. Per batch, timpul unei cereri este împărțit la dimensiunea sa. Throughput-ul împarte totalul interogărilor la timpul cumulat. Timpii de generare embeddings sunt separați. Pragul este rotunjit în sus când economia pe interogare este pozitivă. Un câmp gol indică lipsa amortizării pe termen lung. Costul cumulat presupune același ritm mediu și același corpus pe orizontul analizat.
