# Fundamente matematice

## Centrare, covarianță și componente

Fie $X\in\mathbb R^{N\times D}$, cu o observație pe rând. Reducerea dimensionalității caută $K$ coordonate care păstrează cât mai mult dintr-o proprietate a datelor. PCA liniar maximizează varianța proiectată. Centrarea $X_c=X-\mathbf1\mu^T$, cu $\mu=X^T\mathbf1/N$, mută originea în media eșantionului și păstrează unitățile caracteristicilor.

$C=X_c^T X_c/(N-1)$ este simetrică și semidefinit pozitivă în aritmetică exactă. Diagonala conține varianțele, iar elementele extradiagonale covarianțele. O pereche proprie satisface $Cw=\lambda w$. Pentru $\|w\|=1$, $w^TCw$ dă varianța pe direcția $w$. Primele $K$ direcții ortonormale în ordinea descrescătoare a valorilor proprii formează $W\in\mathbb R^{D\times K}$. Celelalte direcții surprind varianța reziduală.

## SVD, echivalență și reconstrucție

Descompunerea economică $X_c=U\Sigma V^T$ folosește direcțiile singulare stângi și drepte, cu $r=\min(N,D)$ coloane în $U$ și $V$. Rezultă $C=V\Sigma^2 V^T/(N-1)$, iar valorile proprii nenule sunt $\sigma_i^2/(N-1)$. Ambele metode calculează $Z=X_cW$ și $\widehat X=ZW^T+\mathbf1\mu^T$. Covarianța întoarce $D$ valori proprii. SVD întoarce $r$ valori singulare. Centrarea limitează rangul la $\min(N-1,D)$.

Semnul lui $w$ este arbitrar. Un grup de valori proprii egale permite orice bază ortonormală a spațiului asociat. Dacă granița $K$ trece printr-un asemenea grup, chiar și subspațiul selectat poate varia. Pentru un subspațiu identificabil comparăm proiectorii prin $\|W_aW_a^T-W_bW_b^T\|_F$. Ortogonalitatea se măsoară prin $\|W^TW-I\|_F$.

Varianța explicată individual este $\lambda_i/\mathrm{tr}(C)$, iar varianța cumulativă este suma primelor $K$ rapoarte. Pentru date perfect corelate, $X$ cu rânduri $(2i,i)$, $i=1,...,5$, are media $(6,3)$ și $C=[[10,5],[5,2.5]]$. Spectrul exact este $(12.5,0)$. Prima axă, proporțională cu $(2,1)$, explică teoretic 100% și reconstruiește exact observațiile. Pentru date necoliniare, reducerea la o dimensiune lasă o eroare nenulă. Eroarea MSE împarte $\|X-\widehat X\|_F^2$ la $ND$, RMSE este rădăcina MSE, iar eroarea relativă împarte norma reziduală la $\|X_c\|_F$. Convențiile cazului constant sunt documentate în protocol. [Jolliffe și Cadima](https://doi.org/10.1098/rsta.2015.0202)

## Condiționare și precizie

Numărul de condiționare $\kappa_2(X_c)=\sigma_{max}/\sigma_{min}$ exprimă separarea dintre scara dominantă și cea mai mică direcție în cazul rangului complet. Pentru rang complet pe coloane, $\kappa_2(C)=\kappa_2(X_c)^2$. Un raport de $10^4$ devine $10^8$ în covarianță. În precizie finită, erorile de rotunjire ale produsului Gram pot depăși valorile proprii din coadă. La rang deficient, condiționarea pe întregul spațiu este infinită. Putem raporta separat raportul pe spectrul nenul identificat.

Float32 are 24 biți de precizie a mantisei cu bitul implicit și epsilon aproximativ $1.19\cdot10^{-7}$. Float64 are 53 biți și epsilon aproximativ $2.22\cdot10^{-16}$. Primul ocupă 4 B pe element, iar al doilea 8 B. SVD float64 pe aceleași valori de intrare este o referință numerică, cu incertitudine proprie în coada spectrului. [Higham](https://doi.org/10.1137/1.9780898718027)

## Complexitate

| Operație | N ≥ D | N < D | Memorie intermediară dominantă |
| --- | --- | --- | --- |
| Formare covarianță | O(ND²) | O(ND²) | X centrat și C, O(ND + D²) |
| EIG simetric | O(D³) | O(D³) | C, vectori proprii și workspace, O(D²) |
| SVD economic complet | O(ND²) | O(DN²) | X centrat, U de N × r și V de D × r, plus workspace |
| Proiecție sau reconstrucție | O(NDK) | O(NDK) | Z de N × K, model D × K și, la reconstrucție, ieșirea N × D |

Valorile K mai mici reduc costul produsului final și dimensiunea modelului. Solvere complete parcurg întreaga descompunere. Implementarea numerică, BLAS/LAPACK, layout-ul, precizia și thread-urile influențează constantele și timpii observați. [Golub și Van Loan](https://www.press.jhu.edu/books/title/10678/matrix-computations)

## Embeddings și căutare

Un embedding este o reprezentare numerică densă a unui text. Modelul fix MiniLM mapează textele SciFact la 384 coordonate. Cosinusul este $a^Tb/(\|a\|_2\|b\|_2)$, adică produsul scalar după normalizare. PCA cu toate direcțiile păstrează teoretic cosinusurile vectorilor centrați, deoarece transformarea este ortogonală. Cosinusul pe vectorii originali poate diferi după mutarea originii.

PCA optimizează varianța corpusului, o proprietate geometrică fără etichete. Relevanța în căutare depinde de relația dintre interogare și document și se evaluează separat pe qrels. Citările complete sunt în [bibliografie](bibliography.md).
