# Rejestr decyzji implementacyjnych

Decyzje podjęte w trakcie implementacji, których plan nie przesądza (lub które go doprecyzowują).
Format: **D-xxx** — decyzja, uzasadnienie, konsekwencje dla kolejnych etapów. **Q-xxx** — otwarte kwestie
wymagające decyzji zespołu. Nowe wpisy dopisuj na końcu sekcji; decyzji nie usuwaj — zastępuj nowym wpisem.

## Organizacja i środowisko

**D-001 — Korzeń projektu i Git.** Korzeniem projektu jest folder `projekt 3/` (zamiast podkatalogu
`beam-inverse-identification/` z rozdz. 7.1). Folder leży w istniejącym repozytorium Git z korzeniem w `AI/`;
nie tworzymy zagnieżdżonego repozytorium. `.gitignore` projektu wyklucza `data/*`, `artifacts/*`, `reports/runs/`.
Agent nie commituje bez wyraźnej prośby użytkownika.

**D-002 — Środowisko Python.** Używamy globalnego Pythona 3.12 użytkownika (bez venv: folder jest w OneDrive,
a PyTorch zajmuje kilka GB). `pyproject.toml` ma `pythonpath = ["src"]` dla pytest, więc testy działają bez
`pip install -e .`. Komendy CLI uruchamiamy z `PYTHONPATH=src` albo po `pip install -e .`.
Streamlit nie jest jeszcze zainstalowany — potrzebny w Etapie 11 (`pip install -e ".[app]"`).

**D-003 — Zależności.** W `pyproject.toml` minimalne wersje; ciężkie pakiety jako extras (`ml`, `app`, `dev`).
Wersje sprawdzone w środowisku zespołu (2026-12-02): numpy 2.4.3, scipy 1.17.1, pandas 3.0.2, pyarrow 26.0.1,
scikit-learn 1.8.0, torch 2.14.1, matplotlib 3.10.8, PyYAML 6.0.3, pytest 9.0.3, plotly 7.1.0.
Jeśli pojawią się problemy z powtarzalnością, dodać `requirements-lock.txt` z dokładnymi wersjami.

## Kontrakty danych i konwencje

**D-004 — Jednostki.** Wewnątrz kodu wyłącznie SI (m, N, Pa, odkształcenie [-]). Konwersje do mm/MPa/µε/GPa
tylko w `beam_project/units.py`, wywoływane przez wizualizacje, raporty i (w przyszłości) aplikację.

**D-005 — Położenie siły.** `PointLoad` przechowuje położenie bezwzględne `x` [m] od utwierdzenia. Postać
bezwymiarowa `xi = x/L` jest dostępna przez `BeamCase.load_xi`, a `BeamCase.from_xi(...)`/`with_loads(F, xi)`
tworzą przypadki z `xi`. Siły w `BeamCase` są zawsze posortowane rosnąco po położeniu (sortowanie w `__post_init__`).

**D-006 — Brakujące pomiary.** W `SensorObservation` brakujący odczyt to `NaN` + maska `False`
(klasa wymusza tę konwencję). Zastąpienie zerem robi wyłącznie preprocessing ML (Etap 6), po skalowaniu.
Solvery klasyczne usuwają wiersze z maską 0 (`physics.sensors.active_vector`).

**D-007 — Znaki i reakcje.** Konwencja z planu 2.4: `F>0` i `w>0` w dół, `M>0` = rozciąganie górnej
powierzchni, więc dla dozwolonych obciążeń `M, sigma_top, eps_top, w, theta >= 0`. `V(x)=ΣF·1[x<a]`
(w samym punkcie przyłożenia siła nie jest liczona). Reakcje (`reaction_force=ΣF`, `reaction_moment=ΣF·a`)
w `BeamResponse` są **wartościami bezwzględnymi**; kierunek jest przeciwny do obciążeń.

**D-008 — Seedy.** Cztery niezależne seedy w `configs/default.yaml` (`generator`, `split`, `noise`, `training`),
walidowane jako parami różne. Strumienie pochodne: `config.derive_rng(seed, *klucze)` (SeedSequence —
niezależne od kolejności iteracji). Rezerwacja kluczy pierwszego poziomu dla `seed.generator`:
`0` = generator datasetu (Etap 4, zalecane `derive_rng(seed.generator, 0, geometry_index)`),
`3` = pilotaż/analiza identyfikowalności (Etap 3). Dla szumu zalecane `derive_rng(seed.noise, case_index, wariant)`;
dla identyfikatorów tekstowych użyć `config.stable_int(id)` (nie `hash()`, który jest solony).

**D-009 — Konfiguracja i metadane uruchomień.** Jedna konfiguracja `configs/default.yaml` (`config_version: 1`)
z sekcjami `domain, filters, grid, solver, sensors, noise, seeds, dataset, training`; `config.load_config`
waliduje strukturę. Każde polecenie CLI zapisuje `run_metadata.json` (konfiguracja, seedy, commit Git,
wersje bibliotek, `schema_version` z `schemas.SCHEMA_VERSION`) obok swoich wyników (`config.save_run_metadata`).

## Fizyka (Etapy 1–2)

**D-010 — Dwie wersje solvera.** `solve_forward(case, x_eval, method)`:
* `"reference"` — dla każdego punktu całkowanie Gaussa–Legendre'a (24 pkt) na podprzedziałach dzielonych
  w punktach `0, L/2, a_i`; wolne (~50 ms/przypadek), bardzo dokładne;
* `"fast"` (domyślna, do generacji danych) — wspólny zbiór węzłów = siatka bazowa (400 odcinków) + punkty
  ewaluacji + wszystkie punkty nieciągłości; 3-punktowy Gauss na odcinek i dokładna rekurencja
  `theta_{j+1}=theta_j+A_j`, `w_{j+1}=w_j+theta_j·dx+B_j`; zbieżność O(dx⁶), ~1 ms/przypadek.
* `sigma_max` liczone **dokładnie** (nie na siatce): na każdym odcinku między punktami nieciągłości `M` i `h`
  są liniowe, więc `d(M/h²)/dx=0` ma jeden kandydat `t*=(m1·h_a − 2c1·M_a)/(c1·m1)`. W remisie wybierane
  najmniejsze `x`. `M_max` z punktów nieciągłości. `w_max` z gęstych węzłów solvera.
* Wynik walidacji: różnica fast vs reference ≤ 2e-14 (względnie), 38× szybciej — `reports/forward_validation/`.
  Maksimum `|sigma|` leży poza utwierdzeniem w ~13% losowych przypadków, a siatka 101 pkt zaniża je
  do 6.6e-5 — dlatego w datasecie używać `sigma_max`/`sigma_max_x` z solvera, nie z pola na siatce.

**D-011 — Tolerancje testów.** Przypadki z rozwiązaniem zamkniętym: `rtol=1e-10`. Fast vs reference i vs
`scipy.integrate.quad`: wymaganie planu 1e-3, dodatkowo strażnik regresji 1e-8. Błąd pola normalizowany przez
`max|pole referencyjne|` (tolerancja bezwzględna dla wartości bliskich zeru, np. `w` przy utwierdzeniu).
Losowe przypadki testowe pochodzą z domeny 2.2 **bez filtrów** (trudniejsze niż dataset), co 3. ze skrajną geometrią.

## Czujniki i szum (Etap 3)

**D-012 — Reprezentacja układów czujników.** Każda obserwacja w projekcie ma długość 12 (wszystkie pozycje
kandydujące). Układ (S3/S5/S8/S12) i wybór kanałów (`w`, `eps`, `both`) przełączają tylko flagi
`has_w`/`has_eps`. Identyfikator układu: `"{nazwa}_{kanały}"`, np. `S8_both` (`physics.sensors.make_layout`).
Daje to stałe wejście ML z 54 cechami (plan, Etap 6). 12 pozycji kandydujących leży na siatce 101 punktów,
więc odczyty czujników są identyczne z wartościami pól w odpowiednich węzłach (test).

**D-013 — Szum i awarie.** `std = r · s_type`, gdzie `s_type` = globalne RMS czystych odczytów danego typu po
**wszystkich przypadkach treningowych i wszystkich 12 pozycjach** (także tych spoza aktywnego układu).
Losowanie szumu zawsze obejmuje wszystkie 2×12 kanały w stałej kolejności (najpierw `w`, potem `eps`) przed
maskowaniem — ten sam stan RNG daje ten sam szum na danym kanale dla każdego układu (porównania sparowane).
Awarie: `sample_failures(n_fail, p_missing)`; zawsze zostaje co najmniej jeden aktywny kanał.
Konsekwencja definicji globalnej: względny szum jest bardzo duży dla `w` blisko utwierdzenia (małe ugięcia)
i mały przy końcu belki — zgodnie z planem, nie zmieniamy.

**D-014 — Parametryzacja położeń sił.** `inverse/parametrization.py` jest jedynym miejscem definicji
ograniczeń położeń: stick-breaking `v∈[0,1]^K` (`xi_from_v`, `v_from_xi`) dla solverów z ograniczeniami
pudełkowymi (Etap 5B) oraz forma softmax z planu (`xi_from_shares`, K+1 udziałów) dla głów ML (Etap 7).
Stałe `XI_LO=0.15, XI_HI=0.95, XI_SPACING=0.12, F_LO=10, F_HI=250` odpowiadają domyślnej konfiguracji;
funkcje przyjmują `lo, hi, d` — przy zmianie domeny w konfiguracji przekazywać wartości z konfiguracji.

**D-015 — Losowanie przypadków.** `data/generate.py`: geometria `L, b, h0, h1, h2` niezależnie jednostajnie;
filtry geometryczne (smukłość, zbieżność) przez ponowne losowanie geometrii; materiał jednostajnie;
`K` wybiera wywołujący (generator ma cyklicznie przydzielać `K`, by utrzymać balans klas); położenia
**dokładnie jednostajnie** na zbiorze dopuszczalnym (posortowane jednostajne na długości swobodnej `S` + `(i-1)·d`,
bez pętli odrzucania); siły jednostajnie `[10, 250] N`; filtry zależne od obciążeń (naprężenie, ugięcie) →
ponowne losowanie obciążeń dla **tej samej** geometrii (do 50 prób), z liczeniem przyczyn odrzuceń.

**D-016 — Miary identyfikowalności.** Parametry `p=[F_i/250 N, xi_i]`, obserwacje skalowane `[w/s_w, eps/s_eps]`
na aktywnych kanałach, więc przy poziomie szumu `r` każdy kanał ma std `r`. Miarą niedopasowania jest norma
`d = ||y_alt − y_true||₂` (odległość Mahalanobisa w jednostkach `r`); konfiguracja alternatywna jest
„nieodróżnialna przy szumie r”, gdy `d < r` (mniej niż 1σ). *Uwaga:* pierwsza wersja używała RMS po kanałach,
co jest łagodniejsze o czynnik √n — zastąpiona normą, bo tylko ona ma interpretację statystyczną. „Inna konfiguracja” =
inne `K` albo to samo `K` z `|Δxi|>0.05` lub `|ΔF|>15 N`. Dwa warianty: `free` (siły alternatywne ≥ 10 N)
i `sig30` (≥ 30 N, wyklucza trywialne „dołożenie siły 10 N”). Rząd numeryczny Jacobianu: `s_i > 1e-8·s_max`.
Skale szumu w analizie Etapu 3 pochodzą z pilotażu (`reports/identifiability/pilot_noise_scales.json`);
skale ostateczne liczyć z treningu w Etapie 4.

## Raporty, notebooki, struktura

**D-017 — Skrypty raportów w `evaluation/`.** Poza strukturą z planu dodano `evaluation/validate_forward.py`
(Etap 2) i `evaluation/identifiability_report.py` (Etap 3), `physics/identifiability.py`, `config.py`,
`units.py`, `inverse/parametrization.py`. Raporty trafiają do `reports/<nazwa>/` (małe pliki, wersjonowane).

**D-018 — Notebooki.** *(zastąpione przez D-020)* Pierwotnie planowano notebooki jako cienką warstwę nad `src/`.

**D-019 — Zakres `data/generate.py`.** Obecnie tylko samplery (Etap 4, pierwsze dwa podpunkty). CLI generatora,
identyfikatory `case_id`/`geometry_id`, zapis Parquet/NPZ, balans klas, podział i OOD — do zrobienia w Etapie 4.

**D-020 — Bez notebooków; produktem docelowym jest aplikacja webowa** (decyzja użytkownika, 2026-12-02;
zastępuje D-018 i pozycje `notebooks/*.ipynb` z planu). Katalog `notebooks/` nie istnieje i nie należy go tworzyć.
Każdy wynik, który plan przypisywał notebookowi (demo kalkulatora, identyfikowalność, EDA datasetu, wyniki),
dostarczamy jako: (a) powtarzalny raport CLI w `reports/<nazwa>/` (`report.md`, PNG, `summary.json`,
`run_metadata.json`) oraz (b) w miarę sensu — widok/zakładkę aplikacji webowej (Etap 11). Konsekwencje:
* logika obliczeń i wykresów musi żyć w `src/beam_project/` (warstwa UI tylko wywołuje funkcje);
* funkcje wizualizacji powinny zwracać obiekty wykresów (Matplotlib `Figure` lub Plotly `Figure`) gotowe
  do osadzenia w aplikacji; dla interaktywności w aplikacji preferowany Plotly;
* framework aplikacji: Streamlit wg planu (Etap 11), chyba że zespół zdecyduje inaczej — warstwa UI ma być
  wymienialna, bo cała logika jest w `src/`.

**D-021 — Układ bazowy czujników pozostaje S8, oba kanały (`S8_both`).** Wynik Etapu 3
(`reports/identifiability/report.md`, 60 przypadków na K w analizie Jacobianu): S8_both ma pełny rząd lokalnego
Jacobianu w 100% przypadków dla K=1,2,3 (mediana log10 cond: 0.9 / 1.7 / 3.1). Same tensometry są często
zdegenerowane dla K≥2 (S8_eps, K=3: pełny rząd tylko w 15%), same ugięcia mają pełny rząd, ale
~10× gorsze uwarunkowanie (S8_w, K=3: log10 cond 4.2). S3 nie wystarcza dla K≥2 (S3_both, K=3: 20% pełnego rzędu),
S12_both poprawia uwarunkowanie dla K=3 (log10 cond 2.1). Wniosek: układy mieszane są istotnie lepsze od
jednokanałowych; S8_both jest rozsądnym kompromisem i zostaje układem bazowym (zgodnie z planem).
Zamrozić przed testem końcowym.

**D-022 — Granice domeny obciążeń w dopasowaniach biorą się z konfiguracji.** Funkcje dopasowania w
`physics/identifiability.py` (`fit_configuration`, `random_starts`, `find_alternative`) przyjmują argument
`domain` (sekcja `domain` z konfiguracji: `F`, `load_xi`, `min_load_spacing_xi`); bez niego używają stałych
z `inverse/parametrization.py`. Raport Etapu 3 przekazuje `cfg["domain"]`, więc analiza wariantu domeny z Q-001
wymaga tylko innego pliku konfiguracji. Tę samą zasadę stosować w solverach Etapu 5 i głowach ML Etapu 7.

## Audyt i dane do modeli

**D-023 — Domena bazowa (zamyka Q-001, decyzja użytkownika).** Zbiór docelowy obejmuje siły 10–250 N w pozycjach 0,15–0,95 L z minimalnym odstępem 0,12 L. Wariant z większą siłą minimalną w raporcie identyfikowalności pozostaje analizą alternatywnych dopasowań. Zespół oceni rozpoznanie liczby sił na zamrożonym teście.

**D-024 — Dane Etapu 4 (zastępuje D-019).** Generator zachowuje 10 konfiguracji na geometrię, przydziela materiał naprzemiennie między geometriami i cyklicznie wybiera K. Z góry rezerwuje górną dziesiątą część zakresu wysokości końca belki dla OOD (`h2 ≥ 0,0513 m`). Dodatkowe przypadki OOD stanowią 5% liczebności zbioru bazowego. Pilot i zbiór docelowy mają rozłączne strumienie generatora. Podział 70/15/15 dotyczy geometrii bazowych. Walidacja, test i OOD przechowują osobne obserwacje S8 z obiema wielkościami dla czterech poziomów szumu. Ten sam przypadek zachowuje tę samą realizację standardowego szumu między poziomami. Trening losuje układ, typ pomiaru, poziom szumu i utratę 0–2 kanałów na przypadek i epokę. Odchylenie standardowe stałej cechy wejściowej przy skalowaniu zastępujemy jedynką.

**D-025 — Korekta po audycie Etapów 0–3.** W zastanym kodzie D-022 opisywała niezaimplementowaną obsługę granic obciążenia. Raport, inicjalizacje i optymalizator pobierają teraz granice z konfiguracji. Współrzędne względne wyniku solver wyznacza z długości belki również dla częściowej siatki. Raport Etapu 3 podaje osobno liczbę alternatyw o innym K. Dla S8 z oboma kanałami i trzech sił wariant `free` dał 10/20 takich przypadków, a 18/20 obejmuje także alternatywy o tym samym K. Odległość Mahalanobisa dla poziomu szumu `r > 0` wynosi `d/r`. Udział znalezionych alternatyw nie wyznacza maksymalnego osiągalnego F1. Uściślenie D-021 i Q-002: dla S8 z samym ugięciem pełny rząd dla K=3 wystąpił w 59/60 przypadków. Przy szumie 1% stosunek pozycyjnego RMS ugięcia do odchylenia szumu wyniósł około 1,0 dla ξ=0,05 oraz 13,5 dla ξ=0,20.

**D-026 — Pierwszy widok aplikacji.** Po sprawdzeniu solvera i danych udostępniono lokalnie Forward Analysis w Streamlit. Plan dopuszcza rozwijanie interfejsu przed zakończeniem benchmarków (sekcja 8). Wykresy Plotly powstają w `visualization/forward_app.py`. Model fizyczny i filtry pozostają w `physics/`. Zainstalowano opcjonalne zależności aplikacji w środowisku z D-002 (Streamlit 1.68.0).

**D-027 — Aplikacja z priorytetem na modele AI (decyzja użytkownika, 2026-12-04; rozszerza D-026).** Aplikacja ma nawigację wielostronicową (`app.py` + cienkie pliki `app_pages/*.py`, widoki w `src/beam_project/ui/`): „Modele AI: trening i wyniki” (strona domyślna), „Inverse Analysis — identyfikacja nieznanych sił na podstawie pomiarów”, „Virtual Sensing — rekonstrukcja pełnego rozkładu naprężeń i ugięć”, „Diagnostyka osłabienia” i „Kalkulator belki”. Scenariusz (belka, ukryte siły na suwakach, czujniki, szum) jest wspólny dla stron dzięki kluczom `w_*` i `ui/state.keep_widget_state`. Trening z aplikacji działa w wątku w tle (`training/jobs.py`); każdy przebieg trafia do `artifacts/runs/<model>/`, a wybrane modele użytkownik zapisuje w bibliotece `artifacts/library/<model>/<nazwa>/` (wagi, hiperparametry, historia, ewaluacja, PNG, `card.json`, `README.md`). Model aktywny dla stron testowania zapisuje się w `artifacts/library/active.json`. Hiperparametry dobieramy na walidacji (domyślny zbiór w zakładce Skuteczność); test i OOD są dostępne z ostrzeżeniem. Checkpointy mają wersję 2 z polem `architecture`; wersja 1 nadal się wczytuje (domyślna architektura daje te same klucze wag). Ewaluacja jest zapisywana obok checkpointu i kluczowana skrótem SHA-1 pliku wag.

**D-028 — Osobne repozytorium GitHub i publikacja aplikacji (decyzja użytkownika, 2026-12-05; zastępuje D-001 w części o Git).** Folder `projekt 3/` ma teraz własne repozytorium Git `beam-inverse-identification` (nazwa z rozdz. 7.1 planu) z publicznym zdalnym repozytorium na GitHubie. W nadrzędnym repozytorium `AI/` folder pozostaje nieśledzony. Żeby aplikacja działała poza komputerem lokalnym, repozytorium wersjonuje dane `data/` (sample, pilot, target; największy plik `data/target/fields.npz` ma 85 MB i mieści się w limicie GitHuba 100 MB na plik) oraz modele bazowe `artifacts/load_identifier/` i `artifacts/stiffness_detector/`. Lokalne przebiegi i biblioteka modeli (`artifacts/runs/`, `artifacts/library/`) nadal są wykluczone. Hosting to Streamlit Community Cloud: plik wejściowy `app.py`, zależności w `requirements.txt` (PyTorch w wersji CPU z indeksu `download.pytorch.org/whl/cpu`), Python 3.12. `app.py` dopisuje `src/` do `sys.path`, bo serwer nie instaluje pakietu w trybie edytowalnym. Modele trenowane w wersji online znikają przy restarcie kontenera; trwała biblioteka modeli wymaga uruchomienia lokalnego. Agent nadal nie commituje bez prośby użytkownika.

**D-029 — Wspólny, trwały magazyn modeli zespołu (decyzja użytkownika, 2026-12-05; uzupełnia D-027 i D-028).** Aplikacja online ma zespół kilku osób. Dysk kontenera Streamlit Cloud kasuje się przy każdym restarcie. Dlatego `training/shared_store.py` zapisuje w osobnym prywatnym repozytorium GitHub `beam-inverse-identification-models` (gałąź `main`) każdą zmianę w `artifacts/runs/` i `artifacts/library/`. Są to zakończony lub zatrzymany trening (`training/jobs.py`), zapis do biblioteki, usunięcie przebiegu lub modelu i zmiana modelu aktywnego (`training/runs.py`). Jedna zmiana to jeden commit przez Git data API (bloby, drzewo, commit, ref), z ponowieniem przy konflikcie z zapisem innej osoby. Przy starcie serwera (`ui/shared.py`, raz na proces) aplikacja pobiera pliki brakujące lub różne (porównanie SHA-1 blobów Git); lokalnych plików nie usuwa. Przycisk „Pobierz zmiany zespołu” w panelu bocznym pobiera zmiany zrobione w międzyczasie, np. z instalacji lokalnej. Konfiguracja to sekrety lub zmienne środowiskowe `MODEL_STORE_REPO`, `MODEL_STORE_TOKEN` (token fine-grained z uprawnieniem *Contents: read and write* tylko do repozytorium magazynu) i opcjonalnie `MODEL_STORE_BRANCH`. Bez nich aplikacja działa lokalnie jak dotąd. Błąd sieci nie przerywa treningu ani pracy aplikacji: jest pokazywany w panelu bocznym. Osobne repozytorium zamiast gałęzi repozytorium z kodem wybrano, żeby token w aplikacji nie dawał prawa zapisu do kodu i żeby zapisy modeli nie restartowały aplikacji. Dane `data/` i modele bazowe pozostają w repozytorium kodu (D-028). Ewaluacje zapisywane później obok checkpointu przebiegu są pamięcią podręczną i synchronizują się dopiero przy zapisie do biblioteki.

**D-030 — Jeden model AI: identyfikator obciążeń (decyzja użytkownika, 2026-12-15; zastępuje D-027 i D-028 w części o detektorze osłabienia sztywności).** Detektor sztywności usunięto z projektu w całości: sieć, trening, ewaluację, eksperyment z próbną siłą (`physics/stiffness.py`, `configs/damage.yaml`), model bazowy `artifacts/stiffness_detector/`, stronę „Diagnostyka osłabienia” i przełącznik modelu na stronie „Modele AI”. Jedynym modelem jest `load_identifier`, który wyznacza liczbę, wartości i położenia sił. Rejestr `training/runs.py` zachowuje klucz `loads` i folder `load_identifier/`, więc zapisane przebiegi, biblioteka i `active.json` działają bez zmian. Ewentualne przebiegi detektora we wspólnym magazynie (D-029) są ignorowane przez aplikację i można je tam usunąć ręcznie. `evaluation/diagnostics.py` zostaje, bo dotyczy wiarygodności identyfikacji sił (Etap 9).

**D-031 — Identyfikator obciążeń wyłącznie regresyjny (decyzja użytkownika, 2026-12-16; zastępuje architekturę czterech głów z Etapu 7 planu i D-027 w części o wersjach checkpointu).** Usunięto klasyfikator liczby sił, Cross-Entropy i osobne głowy K=1, 2, 3. Wspólny enkoder (54 cechy, konfigurowalne warstwy) zasila dwie głowy po trzy neurony: wartości `[F1, F2, F3]` w zakresie 0–250 N (sigmoid) i położenia `[ξ1, ξ2, ξ3]`. Dataset jest bez zmian: istniejące siły zajmują pierwsze miejsca w kolejności położenia, a brakująca ma wartość 0 N.
* **Liczba sił** to liczba wyjść o wartości co najmniej równej progowi aktywacji (`training.activation_threshold_N`, domyślnie 5 N). Próg zapisuje się w checkpoincie i można go zmienić w aplikacji bez ponownego treningu. Wartości i położenia nieaktywnych sił są zerowane (`activate_loads`), a aktywne przesuwane na pierwsze miejsca. Możliwy wynik to także 0 sił.
* **Położenia** używają parametryzacji stick-breaking jak w D-014, więc kolejność i odstęp 0,12 L są zachowane zawsze. Jedyna siła zajmuje pierwsze miejsce i może leżeć aż do 0,95 L, dlatego każde wyjście obejmuje pełny zakres. Górna granica zależy od liczby aktywnych sił i jest wymuszana po zastosowaniu progu.
* **Strata:** `α·SmoothL1(F/F_ref)` dla wszystkich trzech wyjść + `β·SmoothL1(ξ)` uśredniona po istniejących siłach. Punkt przejścia δ jest hiperparametrem (`smooth_l1_delta`, domyślnie 0,02, czyli 5 N i 0,02 L). Błędy po normalizacji nie przekraczają 1, więc domyślne δ=1 z PyTorcha działa jak MSE: przy niepewnym istnieniu siły sieć podaje wartość średnią, czyli małą nieistniejącą siłę. Walidacja (szum 1%, próg 5 N, jeden seed):

| δ | Trafność liczby sił | F1 wykrywania | MAE 3 wyjść [N] | MAE sumy sił [N] | MAE momentu [N·m] | Mediana błędu w / σ |
|---|---|---|---|---|---|---|
| 1 | 44,9% | 0,383 | 41,6 | 37,9 | 6,3 | 3,3% / 4,7% |
| 0,1 | 53,2% | 0,419 | 37,4 | 32,9 | 10,7 | 5,3% / 5,6% |
| **0,02** | **63,1%** | **0,422** | **37,0** | 36,0 | 14,0 | 8,9% / 7,7% |

  Małe δ lepiej rozpoznaje liczbę sił, duże δ lepiej odtwarza moment i pola (Virtual Sensing).
* **Porównanie z poprzednim modelem** (test, szum 1%, poprzedni → obecny): trafność liczby sił 68,2% → 63,4%, F1 wykrywania 0,414 → 0,422, MAE trzech wartości 39,9 → 37,1 N, MAE sumy sił 38,4 → 36,2 N, MAE momentu 8,5 → 14,1 N·m, mediana błędu ugięcia 4,0% → 8,9%, naprężenia 4,7% → 7,7%.
* **Metryki i zapis:** kalibrację softmax (ECE) i prawdopodobieństwa K zastąpiły: wpływ progu aktywacji, udziały „za mało/za dużo sił”, F1 wykrywania i MAE trzech wyjść. Checkpoint ma wersję 3. Modele z wersji 1–2, także we wspólnym magazynie (D-029), nie dają się wczytać: aplikacja pomija je na listach i pokazuje w bibliotece z możliwością usunięcia.

**D-032 — Porównanie wielkości i kształtu sieci (2026-12-16; uzupełnia D-031).** `training/architecture_study.py` trenuje 8 sieci różniących się tylko warstwami ukrytymi, każdą z seedami 3, 4 i 5. Sześć tworzy oś wielkości od 3 tys. do 1,1 mln parametrów, a dwie (`1×1200`, `6×115`) mają tyle parametrów co sieć bazowa i inny kształt. Limit epok podniesiono do 400, żeby każdy trening kończył early stopping; dla sieci bazowej z seedem 3 wynik jest identyczny z modelem bazowym. Porównanie dotyczy walidacji, test pozostaje nietknięty. Raport: `reports/architecture_study/report.md`.
* **Wynik:** sieci poniżej ok. 20 tys. parametrów i sieć jednowarstwowa są wyraźnie słabsze (trafność liczby sił 57–59%, MAE sił 39–40 N). Od 20 tys. do 1,1 mln parametrów średnie są zbliżone (61,8–63,6%, 37,0–37,3 N), a przedziały między seedami się nakładają. Sieć głęboka ma największy rozrzut między seedami (58,9–66,2%).
* **Model bazowy bez zmian** (128-256-128). Większa sieć nie daje potwierdzonej przewagi przy trzech seedach.
* **Modele w aplikacji:** biblioteka zawiera po jednym przebiegu każdej architektury, zawsze z seedem 3, a nie najlepszym, żeby nie premiować szczęśliwego losowania. Pozostałe seedy są w przebiegach roboczych (`architektura-<sieć>-seed<n>`). Wszystkie są we wspólnym magazynie (D-029).
* **Prostszy widok oceny** (prośba użytkownika): zakładka „Skuteczność” pokazuje cztery miary (trafność liczby sił, F1 wykrywania, średni błąd siły, typowy błąd naprężenia), a pozostałe po włączeniu szczegółów. Obliczenia w `evaluation/model_metrics.py` są bez zmian.

## Otwarte kwestie i historia ich rozstrzygnięć

**Q-001 (rozstrzygnięta w D-023) — Fizyczny „sufit” rozpoznawania liczby sił K (WAŻNE, decyzja przed zamrożeniem domeny w Etapie 4).**
Analiza globalnej niejednoznaczności (Etap 3, 20 przypadków na K, czyste pomiary, kryterium D-016) pokazuje, że
dla prawie każdego przypadku istnieje **inna** konfiguracja (inne K lub istotnie inne siły/położenia), której
pomiary różnią się o mniej niż 1σ przy szumie 1%:
* wariant `free` (siły alternatywne ≥ 10 N): S8_both — 90–100% przypadków, S12_both — 65–100%;
* wariant `sig30` (wszystkie siły alternatywne ≥ 30 N): S8_both — 75–85%, S12_both — 60%;
* typowe mechanizmy: (1) rozbicie jednej siły na dwie w minimalnym odstępie 0.12 (wypadkowa i moment
  zachowane, różnica widoczna tylko na czujnikach między nimi); (2) dołożenie małej siły blisko utwierdzenia
  lub końca belki; (3) przy czujnikach tylko przed obciążeniami — wyłącznie ΣF i ΣF·a są obserwowalne.
Są to dolne oszacowania (multistart lokalny może nie znaleźć najlepszej alternatywy).
Konsekwencja: cel „macro F1 ≥ 0.85 dla K” (plan 6.5) może być nieosiągalny **dla każdej** metody przy domenie
z planu — ograniczenie wynika z fizyki/danych, nie z modelu. Opcje do decyzji zespołu:
1. zostawić domenę i raportować K jako fizycznie ograniczone; główny nacisk na metryki odporne:
   ΣF, ΣF·a, rekonstrukcja pól (Virtual Sensing), detekcja sił z tolerancją (Hungarian, plan 6.2);
2. zawęzić domenę, aby K było lepiej identyfikowalne: większy minimalny odstęp (np. 0.20–0.25) i/lub większe
   `F_min` (np. 30–50 N); sprawdzić to, uruchamiając `identifiability_report --config <zmieniona konfiguracja>`
   (granice domeny są brane z konfiguracji — D-022);
3. połączenie: domena bazowa jak w planie + osobny wariant „łatwy” jako eksperyment dodatkowy.
Rekomendacja agenta: opcja 3 (zachowuje zgodność z planem i pokazuje, kiedy identyfikacja K jest możliwa).
Przykłady trudnych przypadków dla S8_both: `reports/identifiability/hard_cases.json` (do E11 i Etapu 9).

**Q-002 (korekta liczbowa w D-025) — Definicja skali szumu.** Globalne RMS (D-013) oznacza SNR ≪ 1 dla czujników ugięcia przy
utwierdzeniu (ξ=0.05–0.2). To zgodne z planem i realistyczne dla czujnika o stałej rozdzielczości, ale warto
wspomnieć w raporcie. Alternatywa (szum względny per pozycja) **nie** została wdrożona.
