# Auditul integrării MATLAB

| Gravitate | Constatare | Consecință |
| --- | --- | --- |
| Critical | Directorul MATLAB conținea doar un README. | Nicio măsurătoare MATLAB și nicio validare între medii. |
| Critical | Raportarea CSV existentă putea alinia timpi după configurație fără confirmarea identității datelor și a protocolului. | Un raport poate reuni măsurători incompatibile. |
| High | Workerul Python genera datele separat. Manifestul cache verifica NPY și metadata, fără a verifica payload-ul MAT. | Fișierele efectiv utilizate trebuie verificate în fiecare mediu. |
| High | EIG și SVD NumPy 2.2.6 promovează intern intrarea reală la double în `_commonType`, apoi convertesc rezultatul la dtype-ul public. | E4 nativ măsoară întregul lanț numeric, inclusiv diferența backendurilor. |
| High | RSS este eșantionat după intrarea în workerul Python. MATLAB necesită identificarea procesului de calcul și aceeași fereastră. | Vârfurile scurte și reutilizarea allocatorului afectează comparația. |
| Medium | Metricile de retrieval au Recall, nDCG și MRR. Precision@K lipsește. | Se poate adăuga compatibil, păstrând coloanele istorice. |
| Medium | În E6, datele latente conțin zgomot aditiv 0,05 și grila poate sări de la K=8 la K=16. | Rangul 12 este al semnalului latent. Matricea observată poate avea rang complet. |
| Medium | E5 păstrează spectre brute și estimează condiționarea după cuantizare și centrare. Referința este SVD float64 pe valorile cuantizate. | Spectrul generatorului și spectrul efectiv trebuie etichetate distinct. |
| Medium | Numărul de fire este plafon. E9 nu face parte din rularea numerică implicită. | E9 cere o comandă explicită și plafonul nu măsoară utilizarea efectivă. |
| Low | Rezultatele istorice Quick, E7/E8 și pilotul E9 au tabele și grafice. CSV-urile existente folosesc secunde și bytes. | Aceste artefacte documentează protocolul anterior, etichetat aici drept v1. |

Auditul acoperă CLI, algoritmi, teste, profile, generatoare, export, metrici, izolare, rapoarte și documentație. Configurația observată este Windows 11 build 26200, Intel Core Ultra 7 258V, 8 nuclee fizice și 8 logice, 33.806.004.224 bytes RAM accesibilă. Interogările CIM au fost refuzate. Modelul CPU a fost citit din inventarul hardware Windows și configurația nucleelor din psutil. Mediul virtual conține NumPy 2.2.6, SciPy 1.15.3 și Scikit-learn 1.6.1. MATLAB 26.1.0.3346908 folosește MKL 2025.3 și LAPACK 3.12.1. Testul MATLAB a reușit în afara sandboxului după eroarea „System Error: File system inconsistency” în sandbox. Licența Statistics Toolbox a răspuns afirmativ.

E2 variază N, E3 variază D cu un caz wide Quick, E4 compară dtype-urile, E5 variază condiționarea și K, E6 variază K pe date Gaussiene și latente. E7 ajustează modelul pe corpus și selectează K pe train. E8 folosește preprocesarea mediană și latența medie, iar E9 variază plafonul de fire. Fișierele și rezultatele v1 rămân disponibile pentru interpretarea studiului Python.

Inventarul CIM repetat în afara sandboxului a identificat ASUS Vivobook S 14 S5406SA, Windows 11 Pro build 26200, SSD NVMe MTFDKBA1T0QGN-1BN1AABGA de 1.024.209.543.168 bytes după Get-PhysicalDisk, Intel Arc 140V cu driver 32.0.101.8132 și 32 GiB instalați la 8.533 MT/s conform inventarului firmware. Experimentele folosesc numai CPU.
