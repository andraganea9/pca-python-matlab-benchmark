# MATLAB PCA

Din rădăcina proiectului, folosește mediul virtual Python pentru orchestrare. MATLAB se poate configura cu `--matlab` sau variabila `PCA_MATLAB`. Pe Windows se caută și executabilul din instalările MATLAB standard.

```powershell
.venv/Scripts/python.exe main.py validate --environment matlab
.venv/Scripts/python.exe main.py validate --environment both
.venv/Scripts/python.exe main.py benchmark --environment both --profile quick
.venv/Scripts/python.exe main.py semantic --environment both
```

În MATLAB, din rădăcina proiectului:

```matlab
addpath('matlab', fullfile('matlab','algorithms'))
results = runtests(fullfile('matlab','tests'));
assertSuccess(results)
```

`pca_fit(X,K,'EIG')` și `pca_fit(X,K,'SVD')` întorc un struct cu media pe coloane, baza D × K, spectrul brut, spectrul corectat, varianțele și rapoartele selectate, N, D, K și clasa intrării. Un al doilea rezultat întoarce proiecția și corespunde lui `fit_transform`. `pca_transform(model,Xnew)` folosește media și baza corpusului de antrenare. `pca_inverse_transform(model,Z)` reconstruiește datele.

EIG calculează produsul Gram și aplică `eig` pe o matrice simetrică. Dacă produsul Gram diferă între triunghiuri, reconstruiește simetria din triunghiul inferior, același triunghi pe care îl citește implicit NumPy. Costul verificării și al reconstrucției condiționate intră în fit. SVD folosește descompunerea exactă economică, cu toate direcțiile economice stângi și drepte și o matrice diagonală S. EIG produce D valori, iar SVD produce min(N,D). Se compară prefixul comun și se păstrează spectrele brute complete disponibile. Spectrul corectat EIG păstrează valorile negative din afara pragului de rotunjire.

Referința MATLAB folosește `pca` cu SVD centrat, fără ponderare și cu `Economy=false` pentru a păstra direcțiile nule în cazul wide. Adaptorul restrânge spectrul la min(N,D). Pentru o matrice complet constantă adaptoarele fixează spectrul corectat și raportul la zero și păstrează spectrul brut al API-ului nativ, în care pot apărea valori reziduale de rotunjire. Disponibilitatea toolbox-ului se înregistrează la pornire. [Documentație PCA](https://www.mathworks.com/help/stats/pca.html)

MATLAB acceptă tipurile single și double în `eig` și `svd`. Tipurile publice sunt verificate prin teste și la citirea modelelor. NumPy 2.2.6 trasează intrarea reală la double în `_commonType`, apoi convertește rezultatele la tipul public. Timpii E4 descriu execuția nativă, care include verificarea simetriei în MATLAB și diferențele de backend, layout și implementare a solverului. [eig](https://www.mathworks.com/help/matlab/ref/eig.html) [svd](https://www.mathworks.com/help/matlab/ref/double.svd.html)

Consultă [ghidul E1–E9](../docs/experiment_guide.md) și [raportul integrării](../docs/matlab_integration_report.md).

Pentru r = min(N,D), interfața cu trei ieșiri are formele economice N × r, r × r și D × r. Codul aruncă ieșirea U cu `~` și păstrează diagonala lui S și coloanele utile din V. NumPy expune valorile singulare direct ca vector de lungime r. Un S dens adaugă până la r² elemente față de vectorul Python, iar stocarea eventuală a direcțiilor stângi are ordinul N·r. Timpul fit include apelul SVD cu trei ieșiri, dar experimentele nu instrumentează alocările interne sau costul separat al lui U. [SVD economic MathWorks](https://www.mathworks.com/help/matlab/ref/double.svd.html)
