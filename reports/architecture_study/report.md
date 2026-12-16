# Porównanie architektur identyfikatora obciążeń

Wygenerowano poleceniem `python -m beam_project.evaluation.architecture_report`; sieci trenuje `python -m beam_project.training.architecture_study` (D-032).

Sieci różnią się tylko warstwami ukrytymi. Seedy treningu: 3, 4, 5. Wyniki dotyczą zbioru walidacyjnego (układ S8, szum 1%, próg aktywacji z konfiguracji). Komórki podają średnią z seedów, a w nawiasie najmniejszą i największą wartość. Różnica mniejsza od tych przedziałów nie świadczy o przewadze żadnej sieci.

![Wyniki architektur](architectures.png)

## Skuteczność

| Sieć | Parametry | Trafność liczby sił [%] | F1 wykrywania sił (±0,05 L) | MAE wartości sił, 3 wyjścia [N] | MAE sumy sił [N] | MAE momentu utwierdzenia [N·m] | Błąd ugięcia, mediana [%] | Błąd naprężenia, mediana [%] | Strata walidacyjna |
|---|---|---|---|---|---|---|---|---|---|
| Mini 32-32 | 3 014 | 57,9 (57,6–58,4) | 0,383 (0,377–0,388) | 40,1 (39,8–40,3) | 42,8 (40,6–44,7) | 14,8 (14,0–15,6) | 10,2 (9,6–10,6) | 8,8 (8,5–9,3) | 0,2529 (0,2497–0,2553) |
| Mała 64-64 | 8 070 | 59,0 (59,0–59,1) | 0,397 (0,387–0,403) | 39,3 (39,2–39,4) | 39,6 (39,1–40,4) | 15,1 (14,6–16,1) | 10,3 (9,7–11,2) | 8,9 (8,2–9,5) | 0,2442 (0,2430–0,2459) |
| Średnia 64-128-64 | 20 486 | 61,8 (61,1–62,8) | 0,422 (0,411–0,430) | 37,3 (37,1–37,7) | 35,9 (35,7–36,2) | 13,7 (13,2–14,3) | 8,8 (8,1–9,9) | 7,5 (6,9–8,2) | 0,2273 (0,2243–0,2300) |
| Bazowa 128-256-128 | 73 734 | 62,2 (61,7–63,1) | 0,423 (0,417–0,429) | 37,2 (37,0–37,7) | 36,0 (35,0–37,0) | 14,0 (13,4–14,5) | 9,7 (8,9–10,2) | 8,2 (7,7–8,5) | 0,2268 (0,2253–0,2291) |
| Duża 256-512-256 | 278 534 | 62,7 (61,9–63,3) | 0,423 (0,415–0,430) | 37,1 (36,8–37,6) | 36,9 (35,9–38,2) | 14,5 (14,1–14,9) | 8,9 (7,3–11,3) | 7,6 (6,3–8,8) | 0,2261 (0,2221–0,2322) |
| Bardzo duża 512-1024-512 | 1 081 350 | 63,6 (60,2–66,1) | 0,431 (0,423–0,436) | 37,0 (36,4–37,8) | 35,9 (35,2–36,7) | 14,1 (12,9–14,9) | 9,5 (7,9–10,7) | 7,9 (7,0–8,6) | 0,2245 (0,2206–0,2306) |
| Płytka 1×1200 | 73 206 | 57,1 (57,0–57,4) | 0,398 (0,398–0,398) | 40,0 (39,9–40,1) | 38,3 (37,4–39,2) | 13,9 (12,8–15,0) | 10,0 (8,6–12,0) | 8,4 (7,9–9,4) | 0,2490 (0,2485–0,2494) |
| Głęboka 6×115 | 73 721 | 63,3 (58,9–66,2) | 0,408 (0,365–0,435) | 38,3 (37,3–39,8) | 41,4 (41,0–42,2) | 15,7 (14,8–17,3) | 10,3 (9,6–11,0) | 8,7 (8,0–9,0) | 0,2362 (0,2266–0,2530) |

## Trafność według prawdziwej liczby sił (średnia z seedów)

| Sieć | K=1 | K=2 | K=3 |
|---|---|---|---|
| Mini 32-32 | 50,9% | 50,8% | 71,8% |
| Mała 64-64 | 53,2% | 50,7% | 73,0% |
| Średnia 64-128-64 | 57,1% | 53,3% | 74,9% |
| Bazowa 128-256-128 | 56,9% | 54,7% | 74,9% |
| Duża 256-512-256 | 56,2% | 56,0% | 75,9% |
| Bardzo duża 512-1024-512 | 59,6% | 56,0% | 75,0% |
| Płytka 1×1200 | 49,1% | 43,4% | 78,7% |
| Głęboka 6×115 | 64,4% | 54,6% | 70,7% |

## Przebieg treningu

| Sieć | Seedy | Najlepsza epoka | Strata treningowa w najlepszej epoce | Czas treningu [min] | Zatrzymane przez early stopping |
|---|---|---|---|---|---|
| Mini 32-32 | 3 | 117–231 | 0,2916 | 2,0 | 3/3 |
| Mała 64-64 | 3 | 144–201 | 0,2873 | 2,1 | 3/3 |
| Średnia 64-128-64 | 3 | 176–219 | 0,2817 | 3,1 | 3/3 |
| Bazowa 128-256-128 | 3 | 95–123 | 0,2812 | 2,5 | 3/3 |
| Duża 256-512-256 | 3 | 65–101 | 0,2811 | 3,4 | 3/3 |
| Bardzo duża 512-1024-512 | 3 | 48–99 | 0,2804 | 7,0 | 3/3 |
| Płytka 1×1200 | 3 | 95–125 | 0,2882 | 2,3 | 3/3 |
| Głęboka 6×115 | 3 | 32–125 | 0,2868 | 2,2 | 3/3 |

Czas treningu zmierzono przy kilku treningach działających równolegle, więc służy tylko do porównania rzędu wielkości. Strata treningowa jest wyższa od walidacyjnej, bo trening losuje trudniejsze pomiary (szum do 10%, utrata kanałów, układy S3–S12).
