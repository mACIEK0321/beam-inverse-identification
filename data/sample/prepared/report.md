# Zbiór syntetyczny belek

Jedna geometria z przypisanym materiałem ma kilka konfiguracji obciążenia. Każda geometria należy w całości do jednego podzbioru.

| Podzbiór | Geometrie | Przypadki | K=1 / 2 / 3 | Materiały (liczby przypadków) | Zakres h₂ [mm] |
|---|---:|---:|---|---|---|
| train | 7 | 70 | 22 / 24 / 24 | aluminium_ref 40, steel_ref 30 | 24.01–43.92 |
| val | 2 | 20 | 8 / 6 / 6 | aluminium_ref 10, steel_ref 10 | 28.79–45.57 |
| test | 1 | 10 | 4 / 3 / 3 | steel_ref 10 | 43.38–43.38 |
| ood | 1 | 5 | 2 / 2 / 1 | aluminium_ref 5 | 51.51–51.51 |

![Rozkłady zbioru treningowego i OOD](distributions.png)

Globalne RMS czystych odczytów z 70 przypadków treningowych wynosi 1.0562 mm dla ugięć i 94.07 µε dla odkształceń.

Liczby odrzuceń według przyczyny (jedna próba może naruszać kilka filtrów): slenderness = 1.
