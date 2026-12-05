# Zbiór syntetyczny belek

Jedna geometria z przypisanym materiałem ma kilka konfiguracji obciążenia. Każda geometria należy w całości do jednego podzbioru.

| Podzbiór | Geometrie | Przypadki | K=1 / 2 / 3 | Materiały (liczby przypadków) | Zakres h₂ [mm] |
|---|---:|---:|---|---|---|
| train | 70 | 700 | 236 / 233 / 231 | steel_ref 370, aluminium_ref 330 | 18.83–50.96 |
| val | 15 | 150 | 48 / 52 / 50 | steel_ref 80, aluminium_ref 70 | 20.95–47.35 |
| test | 15 | 150 | 50 / 48 / 52 | aluminium_ref 100, steel_ref 50 | 19.40–49.03 |
| ood | 5 | 50 | 17 / 17 / 16 | aluminium_ref 30, steel_ref 20 | 51.51–53.16 |

![Rozkłady zbioru treningowego i OOD](distributions.png)

Globalne RMS czystych odczytów z 700 przypadków treningowych wynosi 1.5752 mm dla ugięć i 100.57 µε dla odkształceń.

Liczby odrzuceń według przyczyny (jedna próba może naruszać kilka filtrów): deflection = 9, slenderness = 26, taper_ratio = 14.
