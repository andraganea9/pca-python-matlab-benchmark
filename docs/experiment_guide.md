# Ghid de prezentare a experimentelor PCA

Consideră o matrice în care fiecare rând este o observație. PCA scade media coloanelor și găsește direcțiile cu variația cea mai mare. Matricea W conține direcțiile, Z conține coordonatele în baza redusă, iar ZWᵀ + μ aproximează datele inițiale. EIG pornește de la covarianță, iar SVD pornește direct de la matricea centrată. Separarea celor două metode în ambele medii face vizibilă interacțiunea dintre algoritm, dimensiuni și biblioteca numerică.

## E1 · Corectitudine

Întrebarea este dacă cele patru implementări calculează aceeași transformare PCA. Ipoteza este că spectrul, fracțiile de varianță și proiectorii coincid în toleranță acolo unde subspațiul este determinat de separarea spectrală. Variem solverul, mediul și tipul de exemplu. Menținem X, K, orientarea și normalizarea N−1 comune. În exemplul analitic, μ = [6, 3], valorile proprii sunt [12,5; 0], proiectorul pentru prima componentă are elemente [0,8; 0,4; 0,4; 0,2], iar reconstrucția este exactă la toleranța de rotunjire. Inspectează erorile pe spectru, medie, varianță, ortogonalitate și reconstrucție în raport. La o valoare proprie repetată la granița K, două alegeri corecte pot avea proiectoare diferite.

## E2 · Scalabilitate în N

Întrebarea este cum crește costul cu numărul de observații. Ipoteza este că volumul de calcul și memoria cresc cu N pentru D și K fixe. Quick folosește N = 200, 500, 1000, D = 48 și K = 16. Măsurăm medianele fit, transform, reconstrucție și operația combinată. RSS reprezintă working set-ul observat periodic. Prezintă separat o serie pe metodă și mediu. La timpi de ordinul submilisecundelor, variabilitatea și costul API pot avea o pondere mare.

## E3 · Scalabilitate în D

Întrebarea este când se schimbă raportul costurilor EIG și SVD. Ipoteza este că produsul Gram și matricea D × D pot dezavantaja EIG când D depășește mult N. Quick se uită la D = 32, 64, 96 pentru N = 500 și la un caz 32 × 96. K, dtype-ul și plafonul de fire sunt controlate. Raportează timpi, RSS și estimarea workspace-ului, cu seriile wide și tall separate. Un singur caz wide Quick arată comportamentul local.

## E4 · Precizie

Întrebarea este cât modifică float32 timpul și eroarea. Ipoteza este că intrarea mai îngustă reduce traficul de date și poate majora erorile spectrale. Pentru fiecare N, datele pornesc de la același eșantion float64, iar varianta float32 este conversia lui. Compară fiecare solver cu referința double pe aceleași valori deja cuantizate. Intrarea, media și componentele se validează ca tip. Interpretează diferențele împreună cu comportamentul intern NumPy și cu biblioteca MATLAB.

## E5 · Condiționare

Întrebarea este când coada spectrului devine dificil de recuperat. Ipoteza este că rotunjirea produsului Gram afectează valorile proprii mici înaintea celor mari. Pentru Xc cu rang complet pe coloane, norma spectrală dă κ(XcᵀXc) = κ(Xc)². La rang deficient, condiționarea întregii matrice este infinită, iar raportul pe valorile singulare nenule descrie subspațiul efectiv. Variază ținta de condiționare, precizia și K. Păstrează dimensiunile, algoritmul generator și seed-ul. Tabelul spectral separă ținta generatorului, calculul referinței SVD double pe datele cuantizate și estimarea fiecărui solver. Comentează rangul numeric, valorile brute negative, eroarea și identificabilitatea subspațiului. Rangul numeric depinde de prag și precizie.

## E6 · Alegerea K

Întrebarea este la ce K apare zona de randament descrescător. Ipoteza este că datele latente concentrează varianța în jurul celor 12 direcții de semnal. Variază K, tipul structurii, solverul și mediul. Pentru fiecare familie păstrează matricea fixă. Include K = 4, 8 și 12 pentru familia latentă și grila originală. Măsoară varianța cumulată, eroarea centrată, timpii de proiecție și reconstrucție și memoria pentru Z, W și μ. Zgomotul gaussian aditiv lasă energie reziduală și după K = 12. Varianța este despre reconstrucția unei matrice, iar relevanța se măsoară în E7.

## E7 · Calitate semantică

Întrebarea este cât de mic poate fi K la un prag de pierdere nDCG@10. Ipoteza este că unele reprezentări reduse păstrează majoritatea relevanței. Compară B1 original, B2 centrat, B3 complet și fiecare K redus. Controlează ordinea lexicografică a ID-urilor, corpusul, qrels, dimensiunea batch și normalizarea L2. Calculează Precision, Recall, MRR, nDCG, overlap și distorsiunea pe perechi fixe. Exclude query-urile fără relevanță pozitivă din mediile macro. Selectează pe train și prezintă pe test toate K predefinite, cu marcarea celor selectate. Compară B2/B3 pentru a vedea efectul numeric al rotației complete. Comparația B1/B2 descrie efectul centrării.

## E8 · Amortizare

Întrebarea este câte interogări recuperează preprocesarea. Ipoteza este că K redus poate economisi timp după un prag. Variază K, solverul, mediul și dimensiunea batch. Păstrează corpusul și pipeline-ul de query. Numărătorul este diferența medianelor de preprocesare față de B1. Numitorul este economia medie de latență totală pe query. Rotunjește în sus și limitează pragul inferior la zero. Un prag lipsă indică lipsa amortizării pe termen lung. Latența se poate schimba odată cu BLAS, ordinea documentelor și gradul de încărcare al sistemului.

## E9 · Fire de calcul

Întrebarea este cât câștigă fiecare solver când crește plafonul de fire. Ipoteza este că beneficiul diferă în funcție de metodă și dimensiune. Variază plafonul 1, 2, 4, 8 sub limita hardware și păstrează X, K și dtype fixe. Speedup = mediana la un fir / mediana la p fire. Eficiența = speedup/p. Numărul configurat este un plafon, iar biblioteca decide câte fire activează pentru o operație. Quick este un pilot pe o singură formă, unde pornirea paralelismului poate costa mai mult decât operația.

Rulările, metricile, tabelele, graficele și interpretările pe această platformă sunt în [raportul integrării](matlab_integration_report.md). Quick confirmă funcționarea protocolului și oferă observații locale. Rezultatele istorice Python v1 sunt documentate în [interpretarea anterioară](results_interpretation.md).
