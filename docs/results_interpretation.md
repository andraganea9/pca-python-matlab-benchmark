# Rezultatele rulate

## Numeric, profilul quick

Rularea `20261205-153024-quick-9b1c50` a finalizat 121 din 121 combinații metodă–configurație, în 83,7 s de timp total. Fiecare combinație are trei repetări cronometrate. Exportul quick a fost citit înapoi cu SciPy. Toate cele 121 checksumuri măsurate corespund matricelor din manifest.

E1 reproduce valoarea proprie teoretică 12,5 din exemplul perfect corelat. În E2, la N=1.000, D=48 și K=16, mediana fit și proiecție a fost 0,498 ms pentru EIG și 3,392 ms pentru SVD. În configurația lată E3 de 32 × 96, K=16, medianele au fost 0,629 ms și respectiv 0,261 ms. Pentru dimensiunile observate, H1 și H2 au susținere preliminară. Timpii pentru cazuri mici variază între repetări și rulări.

În E5, pentru ținta $10^8$ și float32, condiționarea măsurată a matricei centrate a fost aproximativ $9,43\cdot10^7$. Configurația este marcată ca nerezolvată conform criteriului din protocol. EIG a returnat nouă valori proprii brute negative, iar SVD zero. Acest caz susține H3 pentru coada spectrului. E4 arată erori spectrale mai mari în float32 față de float64. Efectul asupra timpului și RSS variază între configurațiile mici, astfel că H4 rămâne parțial neconcludentă. RSS eșantionat se interpretează împreună cu dimensiunea teoretică a matricelor și cu precizia internă a solverelor NumPy.

Estimarea orientativă a profilului full este de ordinul unei ore. Extrapolarea din pilotul E1 de 1.000 × 384 scalează fit-ul EIG cu $ND^2+D^3$, fit-ul SVD cu $\max(N,D)\min(N,D)^2$, iar proiecțiile cu $NDK$. Cele 23 de iterații pentru fiecare metodă însumează aproximativ 51 de minute de operații estimate, la care se adaugă procesele, RSS, generarea și metricile. Schimbarea regimului de cache, layout-ului și alocărilor poate modifica substanțial această estimare. Profilul full E1–E6 este configurat pentru rularea experimentală lungă ulterioară.

## SciFact

Rularea `20261205-152721-semantic-0ac9b7` folosește 5.183 documente și 1.109 interogări oficiale. Din acestea, 809 sunt train și 300 test. La limita de 256 tokeni, 3.681 documente au fost trunchiate. Nicio interogare nu a depășit limita. Inferența pe CPU a durat 124,85 s pentru documente și 3,30 s pentru interogări, separat de măsurarea PCA.

| Configurație | nDCG@10 pe test | Stocare corpus și model (B) |
| --- | ---: | ---: |
| B1 original | 0,64508 | 7.961.088 |
| B2 centrat | 0,64423 | 7.962.624 |
| B3 complet, ambele solvere | 0,64423 | 8.552.448 |
| K=256, ambele solvere | 0,64188 | 5.702.144 |
| K=128, ambele solvere | 0,63403 | 2.851.840 |
| K=64, ambele solvere | 0,55663 | 1.426.688 |

Pe train, pentru pierdere relativă maximă de 1% față de B1, niciun K redus testat nu a fost eligibil. La 3% a fost selectat K=256, iar la 5% K=128. Pe test, pierderile relative pentru aceste două alegeri au fost aproximativ 0,50% și 1,71%. La K=128, stocarea cu model scade cu aproximativ 64,2%. Latența mediană individuală a fost 1,167 ms pentru B1, 0,804 ms pentru EIG și 0,715 ms pentru SVD la K=128. Observațiile susțin H5 pentru configurația măsurată.

La K=128, E8 estimează amortizare după 156 de interogări individuale pentru EIG și 1.348 pentru SVD. Pentru batch, pragurile măsurate sunt 442 și respectiv 2.043. Aceste praguri susțin H6 în condițiile măsurate. Costul este dependent de backend, dimensiunea corpusului, variabilitatea latenței și strategia de selectare top-k.

Pentru B3, diferența maximă absolută între similaritățile test și B2 a rămas sub $7,75\cdot10^{-7}$ pentru ambele metode. Valorile nDCG@10 ale celor două solvere coincid la dimensiunile încercate. H7 este susținută în această rulare SciFact. Generalizarea la alte modele, corpusuri și echipamente necesită măsurători suplimentare.

## Figuri candidate pentru articol

Exemplul bidimensional, scalabilitatea E2, scalabilitatea E3, stabilitatea E5, reconstrucția E6 latentă, relevanța SciFact, frontiera Pareto și amortizarea individuală. Rapoartele per rulare păstrează măsurătorile, configurațiile omise și tabelele complete.

## Paralelizare CPU, E9

Rularea separată `20261205-153240-full-124061` a finalizat opt configurații în 120,4 s, pe matricea 10.000 × 384, K=128, cu 20 de repetări pe configurație. Față de un thread, cel mai mare speedup observat a fost 1,41× la opt thread-uri pentru EIG și 1,36× la două thread-uri pentru SVD. Eficiențele corespunzătoare au fost aproximativ 17,6% și 68,1%. Valorile provin dintr-o singură formă de matrice și o singură platformă.
