# Reproducerea ulterioară în MATLAB

Acest document păstrează planul și schema anterioară integrării. Pentru implementarea executabilă consultă [interfața MATLAB](../matlab/README.md) și [protocolul v2](benchmarking_protocol.md).

1. Exportă profilul aferent cu `python main.py export-matlab --profile quick` sau `--profile full`. Manifestul din `data/shared/manifest.json` mapează fiecare configurație la o matrice MAT. Aceeași matrice servește metode și valori K multiple.
2. Încarcă variabila `X`, cu observații pe rânduri, și păstrează clasa single sau double din export. Compară `checksum_sha256` cu rularea Python acolo unde coloana există. Hash-ul folosește bytes little-endian în ordine de rânduri, fără antetul fișierului. `scifact_embeddings.mat`, când este disponibil, include vectori, ID-uri și qrels JSON.
3. Centrează pe media coloanelor. Pentru EIG formează produsul Gram împărțit la N−1 și sortează valorile proprii descrescător. Pentru SVD folosește descompunerea economică și $\sigma^2/(N-1)$. Folosește W de D × K, proiecția explicită și reconstrucția cu media de antrenare.
4. Pornește de la testele E1. Pe cazul de rang unu folosește toleranțe orientative $2\cdot10^{-5}$ în single și $10^{-12}$ în double. Pentru subspații, ține cont de separarea spectrală la granița K. Folosește aceleași praguri și convenții din protocol.
5. Declară versiunea MATLAB, sistemul, CPU, memoria, backend-ul numeric și numărul efectiv de thread-uri. Respectă warm-up, repetări, ordinea metodelor și excluderea calculelor metricilor din timpi. Raportează măsurătorile în secunde, memoria în bytes și limitele instrumentării RSS MATLAB.
6. Pentru tabelul comun, exportă un rând per repetare cu `experiment,n,d,k,dtype,kind,condition,threads,example,method,repetition,fit_transform_s`. Folosește etichetele EIG și SVD și aceleași valori ca în CSV Python pentru identificatori. Valoarea `example` este goală în afara E1. Păstrează eventualele coloane extra și metadate într-un director al rulării MATLAB.
7. Rulează `python main.py report --run ID_PYTHON --matlab-csv calea.csv`. Raportul aliniază medianele Python și MATLAB după identitatea configurației. Criteriile HP3 se aplică ambelor implementări cu aceleași unități.

În configurațiile single, documentează separat precizia descompunerii efective. Pentru o replicare strictă a NumPy 2.2.6, convertește matricea deja centrată sau covarianța deja formată la double la intrarea în descompunere, apoi convertește rezultatele înapoi înainte de pașii următori. O rulare MATLAB cu solver single nativ răspunde unei întrebări suplimentare despre implementarea backend-ului.

