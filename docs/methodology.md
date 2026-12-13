# Metodologie și ipoteze

Unitatea experimentului numeric este combinația de matrice, precizie, K, algoritm și număr de thread-uri. Experimentul semantic adaugă splitul de relevanță, metoda de căutare și numărul de documente returnate. Efectul fiecărei variabile se examinează în profiluri controlate cu seed, dimensiuni și precizie declarate.

| Ipoteză | Experiment | Măsurători folosite |
| --- | --- | --- |
| H1. Performanța depinde de N și D | E2, E3 | Mediane fit și fit+transform, RSS, profiluri late și înalte |
| H2. EIG poate avantaja matrice înalte cu D moderat | E2, E3 | Speedup SVD/EIG pe configurație și schimbarea avantajului |
| H3. SVD poate păstra mai bine coada spectrului | E5 | Erori absolute și relative, rang numeric, maxime negative brute, separare spectrală |
| H4. Float32 poate economisi timp și memorie în detrimentul preciziei | E4, E5 | RSS, mediane, MSE, spectru și varianță explicată |
| H5. Compresia poate accelera căutarea cu un compromis semantic | E7 | nDCG@10, Recall, latență, throughput și stocare |
| H6. Preprocesarea PCA poate fi recuperată prin economie per interogare | E8 | Cost corpus suplimentar, latențe pe mod și număr de interogări |
| H7. Subspațiile similare produc rezultate semantice apropiate | E1, E5, E7 | Proiectori, distorsiune, nDCG, Recall și overlap |

E1 validează orientarea și spectrul în raport cu Scikit-learn. E6 compară ponderea varianței, reconstrucția și costurile pe date cu structură latentă și pe date Gaussiene. E9 izolează efectul paralelizării CPU. O ipoteză poate rămâne neconcludentă dacă diferența este de ordinul variabilității sau dacă variația observată depinde de configurație. Rezultatele `quick` verifică implementarea și oferă observații preliminare.

## HP3

- **Performanță.** Compară timpii, creșterea RSS, scalabilitatea, precizia și eficiența paralelă în aceleași unități.
- **Portabilitate.** Se notează versiunile de software, platformele executate, bibliotecile numerice, dependențele de CPU și licențele necesare. Python a fost verificat pe Windows. Datele comune folosesc NPY, MAT v5, JSON și CSV.
- **Productivitate.** Se numără liniile ne-goale cu aceeași regulă pentru cod solver și cod comun, separat de teste. Se inventariază dependențele directe, comenzile necesare, reutilizarea interfețelor și testele automate. Tabelul HP3 păstrează observațiile cantitative și criteriile descriptive fără un scor compozit.
