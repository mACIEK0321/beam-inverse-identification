# Notatka przekazania (2026-12-15)

Przeczytaj `CLAUDE.md`, a potem D-027 i D-030 w `DECISIONS.md`. Stan: `python -m pytest -q` daje 155 passed.

Projekt ma jeden model AI: identyfikator obciążeń. Detektor osłabienia sztywności usunięto 2026-12-15 (D-030). Nie przywracaj go.

## Zrobione 2026-12-04

* Aplikację sprawdzono w przeglądarce (Edge przez Playwright). Naprawiono trzy błędy treningu w tle w `training/jobs.py` i `ui/models.py`. Opis jest w planie (Tryb 0). Zrzuty znajdują się w `reports/app_screenshots/`.
* `evaluation/evaluate_loads.py` (CLI) używa teraz `model_metrics.compute_load_evaluation`. Raport testowy jest w `reports/model_ai/`.
* `Run.source` jest przenośne między komputerami.
* W planie oznaczono jako zrobione Etapy 6, 7 i 8A oraz Tryby 2 i 3. Tabela w README jest zaktualizowana.

## Następny krok: Etapy 5A i 5B

Solvery `inverse/grid_solver.py` i `inverse/continuous_solver.py` już działają w aplikacji. Brakuje:

* raportu CLI w `reports/classical_inverse/` (markdown, PNG i JSON), z NNLS i L1, grupowaniem, wpływem rozdzielczości siatki i czasem;
* dla 5B: wielu startów z 5A, kary lub reguły wyboru K dobranej na walidacji, limitów iteracji, statusu zbieżności i osobnego eksperymentu oracle K.

Benchmark uruchom na zamrożonych obserwacjach `val` lub `test` S8 (`LoadData.frozen`), tych samych co ANN.

Pozostałe zaległości: strojenie α i β na walidacji oraz co najmniej 3 seedy (Etap 7), wariant B Virtual Sensing (8B), progi ostrzeżeń (Etap 9).

## Uwagi

* Projekt ma własne repozytorium GitHub (D-028) i wspólny magazyn modeli w osobnym repozytorium (D-029, `training/shared_store.py`). Testy magazynu używają fałszywego API (`tests/test_shared_store.py`). Nie wpisuj tokenów do plików w repozytorium.

* Aplikację uruchamiasz poleceniem `python -m streamlit run app.py`. Do testów w przeglądarce użyj Playwright z `channel="msedge"`, bo Chromium nie jest pobrany.
* `artifacts/runs/` i `artifacts/library/` są puste, a testowe modele usunięto. Aktywny jest model bazowy.
* Nie commituj bez prośby użytkownika.
