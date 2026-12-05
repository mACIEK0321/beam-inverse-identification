# Instrukcja dla agentów pracujących nad projektem 5.5

1. **Źródło prawdy o zakresie:** `plan_projektu_5_5_inverse_beam_identification.md`. Podpunkty wykonane są
   oznaczone `[x]`; pod niektórymi są notatki `> **Realizacja:** ...` z nazwą pliku/funkcji i ID decyzji.
2. **Decyzje spoza planu:** `DECISIONS.md` (D-xxx) i otwarte kwestie do decyzji zespołu (Q-xxx).
   Każdą nową decyzję, której nie ma w planie, dopisz tam z kolejnym numerem i odwołaj się do niej w planie.
   Nie zmieniaj po cichu decyzji już zapisanych — dopisz nową, która ją zastępuje (`zastępuje D-xxx`).
3. **Po wykonaniu podpunktu planu** oznacz go `[x]` i dodaj krótką notatkę „Realizacja” (gdzie, jak, ID decyzji).
   Zaktualizuj tabelę statusu w `README.md`.
4. **Przed zakończeniem pracy** uruchom `python -m pytest -q` (z katalogu projektu) — wszystkie testy muszą przechodzić.
5. Kod po angielsku (nazwy, docstringi), dokumentacja projektu po polsku. SI wewnątrz kodu, konwersje tylko w `units.py`.
6. Fizyka (`physics/`) nie importuje ML/Streamlit. Notebooki i aplikacja importują z `src/`, nie duplikują równań.
7. Środowisko: globalny Python 3.12 (bez venv — patrz D-002). Testy działają bez instalacji (`pythonpath=src`);
   komendy CLI: `PYTHONPATH=src python -m beam_project....`.
8. Projekt ma własne repozytorium Git `beam-inverse-identification` (GitHub, aplikacja na Streamlit Community
   Cloud — D-028). Nie commituj ani nie pushuj bez prośby użytkownika.
9. **Produkt docelowy to aplikacja webowa — NIE tworzymy notebooków** (decyzja użytkownika, D-020).
   Wszędzie, gdzie plan wymaga notebooka (`notebooks/0x_*.ipynb`), wynik dostarczamy jako raport CLI w
   `reports/<nazwa>/` (markdown + PNG + JSON) i/lub widok w aplikacji webowej. Wizualizacje pisz jako funkcje
   w `src/beam_project/visualization/`, zwracające obiekty wykresów, które aplikacja webowa może bezpośrednio
   wyświetlić (bez logiki obliczeniowej w warstwie UI).

**Najpierw przeczytaj `NOTATKA_DLA_AGENTA.md`**: zawiera stan przebudowy aplikacji pod modele AI (D-027) i listę rzeczy do dokończenia.

Następny krok wg planu to **Etap 5A i 5B**, klasyczne metody odwrotne. Dane, zamrożone obserwacje i komendy odtworzenia opisuje `README.md`. Domena obciążeń jest ustalona w D-023.
