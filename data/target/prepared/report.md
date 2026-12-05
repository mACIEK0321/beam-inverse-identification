# Zbiór syntetyczny belek

Jedna geometria z przypisanym materiałem ma kilka konfiguracji obciążenia. Każda geometria należy w całości do jednego podzbioru.

| Podzbiór | Geometrie | Przypadki | K=1 / 2 / 3 | Materiały (liczby przypadków) | Zakres h₂ [mm] |
|---|---:|---:|---|---|---|
| train | 2800 | 28000 | 9350 / 9318 / 9332 | steel_ref 14040, aluminium_ref 13960 | 18.06–51.25 |
| val | 600 | 6000 | 1991 / 1996 / 2013 | steel_ref 3070, aluminium_ref 2930 | 18.00–51.30 |
| test | 600 | 6000 | 1993 / 2019 / 1988 | aluminium_ref 3110, steel_ref 2890 | 18.07–51.27 |
| ood | 200 | 2000 | 667 / 667 / 666 | aluminium_ref 1000, steel_ref 1000 | 51.34–55.00 |

![Rozkłady zbioru treningowego i OOD](distributions.png)

Globalne RMS czystych odczytów z 28000 przypadków treningowych wynosi 1.4122 mm dla ugięć i 95.55 µε dla odkształceń.

Liczby odrzuceń według przyczyny (jedna próba może naruszać kilka filtrów): deflection = 240, slenderness = 913, stress = 63, taper_ratio = 615.
