# Raportul rulării 20261205-152721-semantic-0ac9b7

## Observații măsurate


- SciFact test, B1: nDCG@10 = 0.64508, latență mediană = 1.167 ms, stocare = 7961088 B.
- Relevanța, latența și stocarea sunt în tabelul semantic (historical artifact: `results/20261205-152721-semantic-0ac9b7/tables/05_semantica.md`).
- Pragurile selectate pe splitul de calibrare sunt în tabelul candidaților (historical artifact: `results/20261205-152721-semantic-0ac9b7/tables/08_candidati.md`).
- Pragurile de amortizare sunt în tabelul amortizării (historical artifact: `results/20261205-152721-semantic-0ac9b7/tables/06_amortizare.md`). O celulă goală indică lipsa amortizării pe termen lung.
- EIG, K=256: nDCG@10 = 0.64188, pierdere relativă = 0.50%, economie de stocare = 28.37%.
- EIG, K=128: nDCG@10 = 0.63403, pierdere relativă = 1.71%, economie de stocare = 64.18%.
- EIG, K=64: nDCG@10 = 0.55663, pierdere relativă = 13.71%, economie de stocare = 82.08%.
- EIG, K=32: nDCG@10 = 0.46240, pierdere relativă = 28.32%, economie de stocare = 91.03%.
- EIG, K=16: nDCG@10 = 0.27062, pierdere relativă = 58.05%, economie de stocare = 95.51%.
- SVD, K=256: nDCG@10 = 0.64188, pierdere relativă = 0.50%, economie de stocare = 28.37%.
- SVD, K=128: nDCG@10 = 0.63403, pierdere relativă = 1.71%, economie de stocare = 64.18%.
- SVD, K=64: nDCG@10 = 0.55663, pierdere relativă = 13.71%, economie de stocare = 82.08%.
- SVD, K=32: nDCG@10 = 0.46240, pierdere relativă = 28.32%, economie de stocare = 91.03%.
- SVD, K=16: nDCG@10 = 0.27062, pierdere relativă = 58.05%, economie de stocare = 95.51%.
- EIG, pierdere admisă 1%: dimensionalitate aleasă niciuna pe train.
- EIG, pierdere admisă 3%: dimensionalitate aleasă 256 pe train.
- EIG, pierdere admisă 5%: dimensionalitate aleasă 128 pe train.
- SVD, pierdere admisă 1%: dimensionalitate aleasă niciuna pe train.
- SVD, pierdere admisă 3%: dimensionalitate aleasă 256 pe train.
- SVD, pierdere admisă 5%: dimensionalitate aleasă 128 pe train.
- EIG: cel mai mic prag pentru căutare individuală este 129 interogări la K=16.
- SVD: cel mai mic prag pentru căutare individuală este 1019 interogări la K=32.

## Disponibilitate

- Experimente cu măsurători în această rulare: E7, E8.
- Experimente fără măsurători în această rulare: E1, E2, E3, E4, E5, E6, E9.

## Interpretare teoretică

Covarianța poate amplifica efectul condiționării asupra cozii spectrului. Timpul observat depinde de formele matricelor, de costul proiecției, de BLAS și de platformă. Varianța explicată și relevanța cuantifică proprietăți diferite ale reprezentării. Inferențele experimentale se referă la configurațiile rulate.
