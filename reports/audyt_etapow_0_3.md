# Audyt implementacji Etapów 0–3

2 grudnia 2026 r. Porównano zastany kod, checklistę planu i rejestr decyzji. Odtworzono oba eksperymenty w oddzielnych katalogach. Projekt znajdował się poza historią commitów nadrzędnego repozytorium. Zapisany identyfikator Git wskazuje jego HEAD, więc sam nie pozwala odtworzyć sprawdzanej wersji źródeł.

| Sprawdzenie | Wynik |
|---|---|
| Testy zastane | 100 przeszło, w tym przypadki z rozwiązaniem zamkniętym, superpozycja, porównania z kwadraturą SciPy i działanie masek. |
| Solver na 200 belkach, seed 2024 | Powtórzono wszystkie zapisane statystyki błędu i uzyskano maksymalny błąd pola ugięcia 1,7555 × 10⁻¹⁴. Mediany czasu w powtórzeniu wyniosły 0,729 ms (fast) i 26,887 ms (reference). |
| Identyfikowalność na domenie bazowej | Przy 900 przypadkach pilotażowych, 60 na klasę w analizie Jacobianu i 20 na klasę w wyszukiwaniu alternatyw odtworzono wszystkie zastane wiersze dopasowań oraz liczbowe podsumowania. |
| Niezależne przeliczenie zapisanych alternatyw | Dla 106 par z obu wariantów przeliczono pomiary solverem referencyjnym. Maksymalna różnica względem zapisanej odległości wyniosła 7,46 × 10⁻¹⁵. Wszystkie alternatywy przeszły filtry fizyczne i miały odległość poniżej 0,01. Część par dotyczy tych samych belek w obu wariantach. |

## Rozbieżności

1. **D-022 wyprzedzała implementację.** W zastanej wersji inicjalizacje i optymalizator używały stałych granic obciążeń. Zmiana YAML zmieniała przypadek referencyjny, podczas gdy alternatywy nadal mogły pochodzić ze starej domeny. Poprawiono cały przepływ, włącznie z konfiguracją czujników oraz opisem progów. Test regresji uruchamia zadanie raportu z zakresem 310–420 N, pozycjami 0,32–0,82 L i odstępem 0,24 L. Domyślna domena miała te same granice co dawne stałe.
2. **Raport liczył dwie różne rzeczy.** W wariancie `free` dla S8 z oboma kanałami i kolejno K=1, 2 i 3 znaleziono alternatywy o **innym K** w 20/20, 20/20 i 10/20 przypadków. Przy dopuszczeniu istotnie innej konfiguracji o **tym samym K** liczby wynoszą 20/20, 20/20 i 18/20. Obie tabele mają teraz własny opis i mianownik. Próg oznacza odległość między dwiema odpowiedziami w przyjętym modelu szumu. Wynik klasyfikatora F1 nadal wymaga ewaluacji.
3. **Częściowa siatka miała błędne współrzędne względne.** Właściwość `BeamResponse.xi` dzieliła przez ostatni punkt siatki. Dla punktów 0,4 m i 0,2 m na belce długości 0,8 m zwracała 2 i 1. Solver przekazuje teraz długość belki, więc wynik to 0,5 i 0,25. Dodano sprawdzenie wymiarów pól oraz test nieuporządkowanej siatki. Pierwotne raporty wykorzystywały pełną siatkę.
4. **Drobne nieścisłości w notatkach.** Dla samych pomiarów ugięcia na S8 przy K=3 pełny rząd wystąpił w 59/60 przypadków. Dla szumu 1% stosunek pozycyjnego RMS ugięcia do odchylenia szumu wyniósł około 1,0 w pozycji 0,05 L i 13,5 w pozycji 0,20 L. Generator przyjmuje teraz metodę i ustawienia kwadratury z konfiguracji. Rozstrzygnięcia zapisano w D-023–D-025.

## Odtworzenie

Z katalogu projektu, po instalacji opisanej w README, można wykonać oba powtórzenia i testy.

```powershell
python -m beam_project.evaluation.validate_forward --n-cases 200 --seed 2024 --out reports/runs/audit_forward
python -m beam_project.evaluation.identifiability_report --workers 7 --out reports/runs/audit_identifiability
python -m pytest -q
```

[Raport solvera](forward_validation/report.md) · [Raport identyfikowalności](identifiability/report.md) · [Rejestr decyzji](../DECISIONS.md)
