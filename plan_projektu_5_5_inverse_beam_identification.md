# Plan implementacji projektu 5.5

## Data-Driven Inverse Load Identification and Structural Response Reconstruction of Variable Cross-Section Beams

**Temat:** 5.5 Surrogate Modeling and System Identification  
**Tytuł polski:** Identyfikacja nieznanych obciążeń i rekonstrukcja odpowiedzi mechanicznej belek o zmiennym przekroju z wykorzystaniem uczenia maszynowego.

**Zespół:** Abdallah Said, Miłosz Stec, Maciej Kołakowski.

**Status dokumentu:** specyfikacja i plan implementacji. Notatki realizacyjne odsyłają do wyników przeprowadzonych eksperymentów. Zakres obciążeń zatwierdzono w D-023. Progi jakości predykcji wymagają sprawdzenia na danych.

> **Status realizacji (aktualizują agenci):** wykonane podpunkty mają `[x]` i notatkę „Realizacja”. Decyzje spoza planu: [`DECISIONS.md`](DECISIONS.md) (D-xxx), otwarte kwestie zespołu: Q-xxx. Instrukcja pracy: [`CLAUDE.md`](CLAUDE.md). Stan na 2026-12-02: Etapy 0–4 wykonane. [Audyt Etapów 0–3](reports/audyt_etapow_0_3.md), [EDA zbioru docelowego](reports/dataset_target/report.md). Domena zatwierdzona w D-023. Działa też tryb Forward Analysis Etapu 11. Następny krok to klasyczne solvery Etapu 5.
>
> **Zmiana zakresu (decyzja użytkownika, D-020):** produktem docelowym jest **aplikacja webowa**; **nie tworzymy notebooków**. Wszystkie pozycje planu wymagające notebooka (`notebooks/0x_*.ipynb`) realizujemy jako powtarzalne raporty CLI w `reports/<nazwa>/` oraz widoki aplikacji webowej.

---

## Spis treści

1. [Definicja zadania i cel](#1-definicja-zadania-i-cel)
2. [Zakres fizyczny i parametry](#2-zakres-fizyczny-i-parametry)
3. [Architektura rozwiązania](#3-architektura-rozwiazania)
4. [Etapy implementacji](#4-etapy-implementacji)
5. [Specyfikacja eksperymentów](#5-specyfikacja-eksperymentow)
6. [Metryki i kryteria oceny](#6-metryki-i-kryteria-oceny)
7. [Struktura repozytorium i technologie](#7-struktura-repozytorium-i-technologie)
8. [Ograniczenia i ryzyka](#8-ograniczenia-i-ryzyka)
9. [Podział pracy i priorytety](#9-podzial-pracy-i-priorytety)
10. [Końcowa lista kontrolna](#10-koncowa-lista-kontrolna)

---

<a id="1-definicja-zadania-i-cel"></a>
## 1. Definicja zadania i cel

### Theme

5.5 Surrogate Modeling and System Identification

### Topic

**Data-Driven Inverse Load Identification and Structural Response Reconstruction of Variable Cross-Section Beams**

### Task definition

Develop an analytical-numerical model of a cantilever beam with variable cross-sectional geometry and multiple transverse point loads. Generate synthetic sensor measurements and train a machine learning model to identify unknown loading configurations and reconstruct the full structural response from sparse and noisy measurements. Compare the data-driven inverse model with conventional physics-based inverse methods in terms of accuracy, robustness, computational cost and generalization to unseen beam configurations.

### Goal

The goal is to investigate whether machine learning can provide a useful inverse model for estimating unknown forces, their locations and the structural response of a beam when only a limited number of sensor measurements are available. The analytical calculator serves as a forward model, a synthetic data generator and a verification tool rather than as the primary model that machine learning is intended to replace.

### 1.1. Trzy zadania projektu

| Zadanie | Znane dane | Wynik |
|---|---|---|
| Forward Analysis | Geometria, materiał, obciążenia | Rozkłady momentu, ugięcia, naprężenia i odkształcenia |
| Inverse Load Identification | Geometria, materiał, pozycje czujników, pomiary | Szacowana liczba sił, ich wartości i położenia |
| Virtual Sensing | Geometria, materiał, ograniczone pomiary | Rekonstrukcja odpowiedzi mechanicznej również w miejscach bez czujników |

**Wartość dodana ML:** rozwiązanie powtarzalnego problemu odwrotnego bez znajomości rzeczywistego obciążenia, potencjalnie szybciej niż iteracyjne dopasowanie modelu fizycznego. Dodatkowo możliwe jest oszacowanie typowego przebiegu odpowiedzi przy niepełnych pomiarach. ML nie tworzy jednak informacji, której nie ma w danych: niejednoznaczność rozwiązania pozostaje ograniczeniem.

### 1.2. Pytania badawcze

- Czy z ograniczonej liczby pomiarów można rozpoznać liczbę, wartości i lokalizacje nieznanych sił?
- Jak szum, liczba i rozmieszczenie czujników wpływają na identyfikowalność obciążeń?
- Czy można poprawnie odtworzyć rozkład naprężeń i ugięć mimo niedokładnej identyfikacji poszczególnych sił?
- Czy model ML generalizuje na geometrie, których nie widział podczas treningu?
- Czy inferencja ML jest szybsza od dobrze zaimplementowanej klasycznej metody odwrotnej, przy porównywalnej dokładności?

Nie zakładamy z góry pozytywnej odpowiedzi. Wynik pokazujący, że metoda fizyczna jest lepsza, również jest wartościowym wynikiem projektu.

---

<a id="2-zakres-fizyczny-i-parametry"></a>
## 2. Zakres fizyczny i parametry

### 2.1. Model belki

- Belka wspornikowa, idealnie utwierdzona w `x = 0`, swobodna w `x = L`.
- Przekrój prostokątny o stałej szerokości `b` i zmiennej wysokości `h(x)`.
- Geometria określona przez trzy wysokości `h0`, `h1`, `h2` w punktach `0`, `L/2`, `L`; interpolacja odcinkami liniowa.
- Materiał jednorodny, liniowo sprężysty; moduł Younga `E` jest znany.
- Od jednej do trzech statycznych sił skupionych, poprzecznych do osi belki; w MVP wszystkie skierowane w dół.
- Brak obciążeń osiowych, skręcania, ciężaru własnego, plastyczności i dynamiki w MVP.
- Teoria Eulera–Bernoulliego: małe ugięcia, odpowiednio smukła belka, zginanie w jednej płaszczyźnie.
- Naprężenia są **nominalnymi naprężeniami zginającymi**. Model nie wyznacza lokalnych koncentracji naprężeń przy utwierdzeniu, punktach przyłożenia sił czy ostrych zmianach geometrii.

```text
                  F1 ↓                    F2 ↓
  utwierdzenie       |                       |
  █│╲________________________________________|
  █│-----------------------------------------|  oś belki
  █│╱‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
    x=0                x=L/2               x=L
    h0                  h1                  h2
```

### 2.2. Początkowa domena generowania danych

| Parametr | Symbol | Proponowana wartość / zakres |
|---|---|---|
| Długość | `L` | 0.4–1.0 m |
| Szerokość | `b` | 0.025–0.060 m |
| Wysokości przekroju | `h0, h1, h2` | 0.018–0.055 m każda |
| Moduł Younga | `E` | 70 GPa lub 210 GPa (dwa uproszczone materiały referencyjne) |
| Umowna granica plastyczności do filtrowania | `fy` | 250 MPa / 355 MPa, odpowiednio dla powyższych wariantów; nie są to certyfikowane właściwości konkretnych stopów |
| Liczba sił | `K` | 1, 2 lub 3 |
| Wartość pojedynczej siły | `Fi` | 10–250 N |
| Położenie siły | `ai/L` | 0.15–0.95 |
| Minimalny odstęp między siłami | `abs(ai-aj)/L` | 0.12 |
| Liczba punktów rozkładu odpowiedzi | `Nx` | 101, na siatce `xi = x/L` od 0 do 1 |
| Czujniki w konfiguracji bazowej | `Ns` | 8 pozycji, po dwa kanały: ugięcie i odkształcenie |

Wewnątrz kodu obowiązuje SI: m, N, Pa, odkształcenie bezwymiarowe. Interfejs prezentuje również mm, MPa i µε. Wszystkie konwersje odbywają się na granicy interfejsu, nie w solverze.

### 2.3. Filtrowanie konfiguracji

Odrzucić przypadki, gdy `L/max(h) < 10`, `max(h)/min(h) > 2.5`, `max(abs(sigma)) > 0.5*fy` lub `max(abs(w))/L > 0.02`. Są to umowne, konserwatywne filtry projektu, a nie formalna walidacja normowa. Zapisać przyczyny odrzucenia i sprawdzić, czy filtrowanie nie powoduje silnego niezbalansowania klas `K` lub materiałów. Jeżeli tak, dostosować zakresy w pilotażu, a następnie zamrozić je przed eksperymentami.

### 2.4. Model matematyczny (konwencja znaków)

Przyjmujemy dodatnią siłę i dodatnie ugięcie w dół, dodatni moment jako umowną wartość odpowiadającą rozciąganiu górnej powierzchni. W tej konwencji:

```math
h(x) = \operatorname{piecewiseLinear}(x; h_0,h_1,h_2)
```

```math
I(x)=\frac{b h(x)^3}{12}, \qquad M(x)=\sum_{i=1}^{K}F_i\max(a_i-x,0)
```

```math
V(x)=\sum_{i=1}^{K}F_i\mathbf{1}_{x<a_i}
```

`V` jest tu umowną dodatnią siłą tnącą; `M'(x) = -V(x)` poza punktami przyłożenia sił. Wartość w samym punkcie nie ma wpływu na całkowanie.

```math
\kappa(x)=\frac{M(x)}{E I(x)}, \qquad
\sigma_{top}(x)=\frac{M(x)h(x)}{2 I(x)}, \qquad
\varepsilon_{top}(x)=\frac{\sigma_{top}(x)}{E}
```

```math
w(x)=\int_0^x(x-s)\frac{M(s)}{E I(s)}\,ds, \qquad
\theta(x)=\int_0^x\frac{M(s)}{E I(s)}\,ds
```

Warunki utwierdzenia: `w(0)=0`, `theta(0)=0`. Po ostatnim obciążeniu `M=0`, ale ugięcie nie musi być zerowe (pozostaje nachylenie belki). Naprężenie na dolnej powierzchni ma przeciwny znak.

---

<a id="3-architektura-rozwiazania"></a>
## 3. Architektura rozwiązania

```mermaid
flowchart TD
    A[Generator geometrii i obciążeń] --> B[Forward solver]
    B --> C[Pełne rozkłady odpowiedzi i prawdziwe obciążenia]
    B --> D[Wirtualne czujniki]
    D --> E[Szum i maskowanie pomiarów]
    E --> F[Dataset: geometria + pomiary + maski]
    C --> G[Targety treningowe i referencja testowa]
    F --> H[Klasyczny solver odwrotny]
    F --> I[Model ML identyfikacji sił]
    H --> J[Rekonstrukcja odpowiedzi przez forward solver]
    I --> J
    F --> K[Opcjonalny bezpośredni model Virtual Sensing]
    G --> L[Metryki i porównanie]
    J --> L
    K --> L
    L --> M[Aplikacja i raport]
```

**Istotne:** kalkulator zna rzeczywiste obciążenia tylko podczas generowania danych i oceny wyników. Ani klasyczny solver odwrotny, ani model ML nie mogą otrzymywać rzeczywistej liczby sił, ich wartości, pozycji czy pełnego rozkładu jako danych wejściowych podczas testu.

---

<a id="4-etapy-implementacji"></a>
## 4. Etapy implementacji

Każdy etap ma konkretne zadania, wynik i warunek zakończenia. Kolejne etapy zależą od poprawności wcześniejszych, szczególnie od walidacji modelu fizycznego.

### Etap 0. Przygotowanie środowiska i kontraktów danych

**Cel:** zapewnić powtarzalność i wspólny format danych.

- [x] Utworzyć repozytorium Git i strukturę katalogów z rozdziału 7.
  > **Realizacja:** korzeń projektu = folder `projekt 3/`, istniejące repo Git z korzeniem w `AI/` (D-001); bez `notebooks/` (D-020).
- [x] Przygotować środowisko Python, plik zależności i instrukcję instalacji.
  > **Realizacja:** `pyproject.toml` (extras `ml`, `app`, `dev`), `README.md`; globalny Python 3.12 bez venv (D-002, D-003).
- [x] Przygotować `configs/default.yaml` z domeną parametrów, pozycjami czujników, poziomami szumu, seedami i konfiguracją treningu.
  > **Realizacja:** `configs/default.yaml` + `config.load_config/validate_config` (D-009).
- [x] Zdefiniować typy danych: `BeamGeometry`, `Material`, `PointLoad`, `BeamCase`, `SensorLayout`, `SensorObservation`, `BeamResponse`, `InversePrediction`.
  > **Realizacja:** `src/beam_project/schemas.py` (D-004–D-007).
- [x] Wprowadzić walidację dodatnich wymiarów i modułu Younga, poprawnych pozycji oraz zgodności wymiarów tablic.
  > **Realizacja:** walidacja w `__post_init__` klas z `schemas.py`; testy `tests/test_geometry.py`.
- [x] Rozdzielić seedy generatora, podziału danych, szumu i treningu. Zapisywać konfigurację przy każdym uruchomieniu eksperymentu.
  > **Realizacja:** `config.seed_for`, `config.derive_rng`, `config.save_run_metadata` → `run_metadata.json` (D-008, D-009).
- [x] Uruchomić podstawowy zestaw testów `pytest` i automatyczny test importu modułów.
  > **Realizacja:** `tests/test_imports_config.py` (import wszystkich modułów przez `pkgutil`); `python -m pytest -q`.

**Wynik:** repozytorium gotowe do pracy, wspólne kontrakty danych i konfiguracja.

**Warunek zakończenia:** każdy członek zespołu może odtworzyć środowisko i uruchomić testy.

### Etap 1. Kalkulator analityczno-numeryczny (Forward Analysis)

**Cel:** stworzyć poprawny, deterministyczny model referencyjny bez MES.

- [x] Zaimplementować interpolację `h(x)` i `I(x)`.
  > **Realizacja:** `BeamGeometry.h/I/dh_dx` (`schemas.py`), pomocnicze w `physics/geometry.py`.
- [x] Zaimplementować superpozycję momentów i sił tnących od wielu obciążeń.
  > **Realizacja:** `physics/forward.py`: `bending_moment`, `shear_force` (konwencja `V` w D-007).
- [x] Obliczać krzywiznę, nominalne naprężenie na powierzchni i odkształcenie.
  > **Realizacja:** `curvature`, `stress_top` (σ = 6M/(bh²)), `eps_top = σ/E`.
- [x] Zaimplementować całkowanie krzywizny do kąta obrotu i ugięcia.
- [x] W obliczeniach referencyjnych dzielić przedział całkowania w punktach geometrii i przyłożenia sił; użyć np. kwadratury Gaussa–Legendre'a lub `scipy.integrate.quad`.
  > **Realizacja:** `integrate_reference` (Gauss–Legendre 24 pkt na podprzedział); niezależna kontrola `scipy.integrate.quad` w testach (D-010).
- [x] Zaimplementować wydajną wersję wektorową po siatce z dodatkowymi węzłami w punktach nieciągłości pochodnych (np. całkowanie trapezowe z kontrolą zbieżności).
  > **Realizacja:** `integrate_fast` — zamiast trapezów 3-punktowy Gauss na odcinek + dokładna rekurencja (rząd O(dx⁶)); domyślna metoda do generacji danych (D-010).
- [x] Zwracać wyniki na wspólnej siatce 101 punktów oraz bezpośrednio w pozycjach czujników.
  > **Realizacja:** `solve_forward(case, x_eval=None→101 pkt)`, `sensor_values`, `predict_sensors`.
- [x] Wyznaczyć maksimum `abs(sigma)` i jego lokalizację na gęstej siatce uzupełnionej o punkty zmian geometrii i przyłożenia sił; sprawdzić zbieżność maksimum. Dla tej geometrii można też dokładnie sprawdzić ekstrema na odcinkach rozwiązując `M' h - 2 M h' = 0`.
  > **Realizacja:** `sigma_extremum` — wariant dokładny (jeden kandydat na odcinek); porównanie z gęstą siatką w testach i raporcie (D-010).
- [x] Wyznaczyć maksimum `abs(w)`, maksimum `abs(M)` i reakcje podporowe (siła pionowa `sum(Fi)`, wartość momentu reakcji `sum(Fi*ai)`, kierunki przeciwne do obciążeń).
  > **Realizacja:** pola `w_max, M_max, reaction_force, reaction_moment` w `BeamResponse` (reakcje jako wartości bezwzględne, D-007).
- [x] Dodać funkcje rysowania geometrii, sił i rozkładów fizycznych.
  > **Realizacja:** `visualization/beam.py`: `plot_beam`, `plot_response`, `plot_case` (Matplotlib; do aplikacji webowej można dodać wersje Plotly — D-020).

Proponowane API:

```python
solve_forward(case: BeamCase, x_eval: np.ndarray) -> BeamResponse
predict_sensors(case: BeamCase, layout: SensorLayout) -> SensorObservation
check_physical_limits(case: BeamCase, response: BeamResponse) -> bool
```

**Wynik:** moduł `physics/forward.py` oraz demonstracyjny notebook. *(Notebook zastąpiony raportem `reports/forward_validation/` i przyszłym trybem Forward Analysis aplikacji webowej — D-020.)*

**Warunek zakończenia:** kalkulator obsługuje dowolną poprawną geometrię i 1–3 siły, a wyniki można odtworzyć dla identycznych parametrów.

### Etap 2. Weryfikacja kalkulatora

**Cel:** nie trenować ML na błędnych danych referencyjnych.

| Test | Oczekiwany rezultat |
|---|---|
| Brak sił | Zerowe rozkłady momentu, naprężenia i ugięcia |
| Stały przekrój, siła na końcu | `M(0)=FL`, `w(L)=FL³/(3EI)`, `sigma(0)=6FL/(bh²)` |
| Stały przekrój, siła w `a < L` | `w(L)=Fa²(3L-a)/(6EI)`; zerowy moment za siłą |
| Dwie/trzy siły | Suma odpowiedzi od pojedynczych sił |
| Zmiana `E` | Podwojenie `E` zmniejsza ugięcie i odkształcenie o połowę, bez zmiany naprężenia przy zadanym obciążeniu |
| Zmiana sił | Podwojenie wszystkich sił podwaja odpowiedź |
| Warunki brzegowe | `w(0)=0`, `theta(0)=0`, `M(L)=0` dla dozwolonych obciążeń |
| Zmienny przekrój | Weryfikacja względem niezależnej, dokładniejszej kwadratury i zbieżności siatki |
| Jednostki | Niezależnie sprawdzony przypadek liczbowy, poprawne przeliczenia SI |

- [x] Porównać wersję referencyjną i szybką na co najmniej 100 losowych przypadkach, także przy skrajnych geometriach.
  > **Realizacja:** test na 120 przypadkach (`tests/test_forward.py`) i raport na 200 przypadkach (co 3. skrajny); maks. błąd względny 1.8e-14.
- [x] Ustalić tolerancje testów: np. błąd względny ugięcia poniżej 0.1% dla szybkiej wersji (dla wartości bliskich zeru użyć tolerancji bezwzględnej). Analogicznie ocenić naprężenia i maksima.
  > **Realizacja:** D-011 (1e-3 wg planu + strażnik regresji 1e-8; zamknięte wzory 1e-10).
- [x] Zapisać raport walidacji i czas obu wersji.
  > **Realizacja:** `python -m beam_project.evaluation.validate_forward` → `reports/forward_validation/report.md` (mediany w zapisanym raporcie: fast 0,946 ms, reference 36,017 ms). Solver zatwierdzony do generacji danych.

**Wynik:** `tests/test_forward.py`, raport zbieżności, zatwierdzony solver.

**Warunek zakończenia:** testy przechodzą; jeżeli szybka wersja nie spełnia tolerancji, poprawić siatkę lub generować dane wersją dokładniejszą.

### Etap 3. Wirtualne czujniki i wstępna analiza identyfikowalności

**Cel:** zaprojektować realistyczny problem pomiarowy, zanim powstanie duży dataset.

Używamy dwóch typów pomiaru: przemieszczenie poprzeczne `w` oraz odkształcenie podłużne górnej powierzchni `epsilon_top` (odpowiednik tensometru). Są to różne kanały, o różnych jednostkach i właściwościach.

- [x] Zdefiniować 12 dostępnych względnych pozycji czujników: `[.05,.10,.20,.30,.40,.50,.60,.70,.80,.85,.90,.98]`.
  > **Realizacja:** `physics/sensors.py: CANDIDATE_XI` + `configs/default.yaml: sensors.candidate_xi`.
- [x] Zdefiniować zagnieżdżone układy: 3 pozycje `[.20,.50,.90]`; 5 pozycji `[.10,.20,.50,.70,.90]`; 8 pozycji `[.10,.20,.30,.50,.60,.70,.90,.98]`; 12 pozycji – wszystkie. Każda aktywna pozycja może zawierać 1 lub 2 kanały.
  > **Realizacja:** `make_layout(name, channels)` → `SensorLayout` zawsze na 12 pozycjach, id np. `S8_both` (D-012); `layout_without_positions` dla E08.
- [x] Implementować generowanie pomiarów idealnych bezpośrednio z forward solvera.
  > **Realizacja:** `clean_observation`, `clean_all_candidates` (= wartości pól w węzłach siatki 101 pkt — test).
- [x] Implementować szum addytywny Gaussa osobno dla kanałów. Ustalić skale `s_w`, `s_epsilon` jako globalne RMS czystych pomiarów danego typu, wyznaczone wyłącznie z danych treningowych. Odchylenie szumu `std = r * s_type`, gdzie `r = 0, .01, .05, .10`. Nie jest to procent każdej pojedynczej wartości pomiarowej.
  > **Realizacja:** `data/noise.py`: `compute_noise_scales`, `add_noise`, `NoiseScales.save/load` (D-013). Skale z pilotażu: s_w ≈ 1.38 mm, s_eps ≈ 94 µε; **ostateczne liczyć z treningu w Etapie 4**.
- [x] Implementować maski dostępności i awarie czujników (brak jednego lub kilku pomiarów). Brak danych nie jest rzeczywistym zerem pomiarowym.
  > **Realizacja:** `sample_failures(n_fail, p_missing)`, `make_observation`; brak = `NaN` + maska 0 (D-006, D-013).
- [x] Sprawdzić czułość obserwacji na zmianę `Fi` i `ai`, np. Jacobian z różnic skończonych, po bezwymiarowaniu parametrów i kanałów. Raportować rząd numeryczny i wartości singularne / uwarunkowanie dla reprezentatywnych przypadków.
  > **Realizacja:** `physics/identifiability.py: sensitivity_jacobian, jacobian_summary`; tabela dla 60 przypadków/K × 12 układów w `reports/identifiability/report.md` (D-016).
- [x] Porównać układy wyłącznie z ugięciem, wyłącznie z odkształceniem i mieszane.
  > **Realizacja:** ten sam raport; wnioski i wybór układu bazowego w D-021.
- [x] Znaleźć i zapisać przypadki różnych obciążeń dających prawie identyczne pomiary.
  > **Realizacja:** `find_alternative` (multistart, ograniczenia domeny); `reports/identifiability/hard_cases.json`, `ambiguity_example.png`. Przy szumie 1% w S8_both konfigurację z innym K znaleziono dla 20/20, 20/20 i 10/20 przypadków odpowiednio dla K=1, 2 i 3 (wariant free, D-025).

**Ważna obserwacja:** jeśli wszystkie tensometry znajdują się przed wszystkimi obciążeniami, moment w ich położeniach zależy tylko od `sum(Fi)` i `sum(Fi*ai)`. Nie pozwala to jednoznacznie rozróżnić wielu konfiguracji sił. Podobnie ugięcia mierzone wyłącznie przed wszystkimi obciążeniami nie dostarczają dodatkowej niezależnej informacji o poszczególnych siłach w tym modelu. Pełny rząd lokalnego Jacobianu jest pomocny, ale nie dowodzi globalnej jednoznaczności ani identyfikowalności liczby sił.

**Wynik:** `physics/sensors.py`, `notebooks/02_sensor_identifiability.ipynb`. *(Notebook zastąpiony przez `python -m beam_project.evaluation.identifiability_report` → `reports/identifiability/` — D-020.)*

**Warunek zakończenia:** mamy ustalony układ bazowy i udokumentowane konfiguracje trudne. Na podstawie pilotażu można zmienić układ bazowy, ale należy go zamrozić przed testem końcowym.

> **Status Etapu 3:** spełniony — układ bazowy `S8_both` (D-021), konfiguracje trudne w `reports/identifiability/hard_cases.json`. Domenę ustalono w D-023.

### Etap 4. Generator syntetycznego datasetu

**Cel:** przygotować dane do uczciwego treningu i testowania metod odwrotnych.

- [x] Losować geometrię i materiał, następnie liczbę sił `K` oraz położenia i wartości sił w dopuszczalnej domenie.
  > **Realizacja:** `data/generate.py`: `sample_geometry`, `sample_material`, `sample_loads`, `sample_case_for_geometry` (D-015). `K` przydziela wywołujący — generator ma je cyklicznie balansować.
- [x] Sortować siły rosnąco po pozycji, odrzucać zbyt bliskie obciążenia i przypadki poza założeniami teorii.
  > **Realizacja:** położenia losowane dokładnie jednostajnie na zbiorze dopuszczalnym (bez odrzucania za bliskich), sortowanie w `BeamCase`, filtry 2.3 z licznikiem przyczyn (D-015). Domena bazowa zatwierdzona w D-023.
- [x] Obliczać pełne rozkłady oraz idealne pomiary we wszystkich 12 dostępnych pozycjach.
  > **Realizacja:** Solver oblicza pola i odczyty na sumie obu siatek w `data/generate.py`.
- [x] Zapisać każdy przypadek z unikalnym `case_id` i `geometry_id`. Dla danej geometrii generować kilka różnych konfiguracji obciążeń.
  > **Realizacja:** Identyfikatory łączą wiersze Parquet z tablicami NPZ. Każda pełna grupa ma 10 konfiguracji (D-024).
- [x] Przygotować pilot ok. 1 000 poprawnych przypadków, a następnie dataset docelowy ok. 30 000–50 000 przypadków (np. 10 obciążeń na geometrię). Skalować liczbę próbek dopiero po pilotażu.
  > **Realizacja:** Wytworzono pilot 1 000 + 50 OOD, następnie 40 000 + 2 000 OOD. Raporty EDA w `reports/dataset_pilot/` i `reports/dataset_target/`.
- [x] Utrzymać możliwie równomierną reprezentację klas `K=1,2,3` i materiałów; raportować rozkłady po filtrowaniu.
  > **Realizacja:** Cykliczny przydział K i materiałów oraz rozkłady po filtrowaniu w raportach EDA (D-024).
- [x] Przeprowadzić podział na grupy geometrii: 70% trening, 15% walidacja, 15% test. Ta sama geometria ani wariant zaszumienia tego samego przypadku nie może trafić do różnych zbiorów.
  > **Realizacja:** `data/split.py` losuje grupy geometrii przed utworzeniem wariantów szumu.
- [x] Osobno przygotować OOD (out-of-distribution): np. zarezerwować profile wysokości w określonym przedziale lub nową rodzinę kształtów przed treningiem; sprawdzić różnice domen. OOD nie służy do strojenia.
  > **Realizacja:** Próg h2 = 51,3 mm ustalono przed generacją. Zakresy obserwowane w każdym podzbiorze podaje EDA (D-024).
- [x] Dopiero po podziale wyznaczyć skale szumu i normalizacji z treningu. Generować szum i maski dla treningu jako augmentację, a dla walidacji/testu zamrozić seedy i warianty.
  > **Realizacja:** RMS kanałów i skalowanie 6 cech z treningu, augmentacja według epoki, osobne zamrożone pliki dla walidacji, testu i OOD w `prepared/`.

#### Kontrakt danych

| Pole | Typ / rozmiar | Rola |
|---|---|---|
| `case_id`, `geometry_id` | identyfikatory | grupowanie i śledzenie |
| `L,b,h0,h1,h2,E,fy` | skalarne | geometria i materiał; `fy` do filtra, niepotrzebne jako wejście ML |
| `K` | 1 skalar | prawdziwa liczba sił; target |
| `load_F`, `load_xi` | po 3 wartości | posortowane prawdziwe obciążenia; padding dla nieaktywnych |
| `load_mask` | 3 wartości 0/1 | aktywne obciążenia; tylko target |
| `sensor_xi` | 12 | stałe pozycje w domenie bazowej |
| `sensor_w_clean`, `sensor_eps_clean` | po 12 | idealne pomiary, materiał do augmentacji |
| `sensor_w`, `sensor_eps` | po 12 | dostępne zaszumione obserwacje |
| `mask_w`, `mask_eps` | po 12 | dostępność kanałów |
| `field_w`, `field_sigma`, `field_M` | po 101 | referencyjne rozkłady na wspólnej siatce |
| `sigma_max`, `sigma_max_xi`, `w_max` | skalarne | referencyjne maksima |
| `split`, `noise_seed`, `noise_level`, `layout_id` | metadane | odtwarzanie eksperymentów, nie targety ani ukryte cechy |

Zapisać metadane i parametry skalarne w Parquet, tablice pól w NPZ lub innym zwartym formacie numerycznym (spójność przez `case_id`). Zamrożone obserwacje testowe zapisać osobno. Do repozytorium nie trzeba wrzucać wielkich plików: wystarczy generator, konfiguracja i mały przykład.

**Wynik:** `data/generate.py`, `data/split.py`, opis datasetu i raport EDA.

**Warunek zakończenia:** poprawne wymiary, brak NaN w czystych danych, brak przecieków między splitami, powtarzalna generacja i wiarygodne rozkłady.

### Etap 5. Klasyczne metody rozwiązania problemu odwrotnego

**Cel:** stworzyć uczciwy punkt odniesienia dla ML. To kluczowy element projektu: porównujemy metody odwrotne, nie tylko czas sieci z czasem prostego kalkulatora.

#### 5A. Model bazowy na dyskretnej siatce obciążeń

Dla danej geometrii i zadanych pozycji potencjalnych obciążeń odpowiedź belki jest liniowa względem wartości sił. Zbudować macierz wpływu `A`, której kolumny są odpowiedziami czujników na jednostkową siłę w kolejnych pozycjach `xi` (np. 81 pozycji od .15 do .95).

```math
\widehat{f}=\arg\min_{f\geq 0}\|W(Af-y)\|_2^2+\lambda\|f\|_1
```

- [ ] Użyć nieujemnych najmniejszych kwadratów (NNLS) jako prostego wariantu `lambda=0` i wariantu z karą L1 dla rzadkości (np. odpowiednia optymalizacja z ograniczeniami; samo `nnls` nie obsługuje kary L1).
- [ ] Usuwać wiersze odpowiadające niedostępnym pomiarom; `W` skaluje kanały według ustalonych skal / niepewności pomiaru.
- [ ] Zgrupować sąsiadujące aktywne pozycje, wyznaczyć wypadkowe siły i ich ważone położenia; próg aktywności, grupowanie i limit 3 sił dobrać na walidacji. Zapisać residual po postprocessingu.
- [ ] Raportować wpływ rozdzielczości siatki na dokładność i czas.

#### 5B. Ciągłe dopasowanie fizyczne (główny klasyczny benchmark)

```math
\widehat{K},\widehat{F},\widehat{a}=
\arg\min_{K\in\{1,2,3\},F,a}
\|W(g(F,a;\text{geometry})-y)\|_2^2+\lambda_K K
```

`g` oblicza odpowiedź w aktywnych pozycjach czujników. Dla każdego kandydata `K` szukać sił i pozycji w domenie, z minimalnym odstępem. Przykładowo użyć `scipy.optimize.least_squares` z parametryzacją pozycji zapewniającą uporządkowanie i odstępy; alternatywnie optymalizatora z jawnie zadanymi ograniczeniami.

- [ ] Zastosować wiele startów, np. 3–10 deterministycznych inicjalizacji oraz rozwiązanie z 5A jako dodatkowy start.
- [ ] Dopasować karę za liczbę sił lub regułę selekcji na walidacji, z uwzględnieniem poziomu szumu. Dla szumu zerowego użyć niezerowej skali numerycznej.
- [ ] Opcjonalnie przy zadanych pozycjach rozwiązywać ograniczony liniowy problem wartości sił, a optymalizować tylko pozycje (variable projection).
- [ ] Ustalić limity iteracji i wywołań modelu przed testem. Rejestrować czas, liczbę iteracji, residual, status zbieżności i przypadki bez poprawnego rozwiązania.
- [ ] Nie używać prawdziwej liczby sił ani prawdziwych pozycji jako startu. Wariant z podanym `K` można raportować wyłącznie jako osobny eksperyment oracle.
- [ ] Wydajna metoda może wykorzystywać macierz wpływu i cache dla ustalonej geometrii. Uczciwie mierzyć przypadek pierwszej geometrii oraz powtarzanych pomiarów na tej samej geometrii.

**Wynik:** `inverse/grid_solver.py`, `inverse/continuous_solver.py`.

**Warunek zakończenia:** dla testów bezszumowych z jednym dobrze identyfikowalnym obciążeniem solver znajduje poprawną wartość i położenie z ustaloną tolerancją; trudne przypadki i porażki są raportowane, nie usuwane.

### Etap 6. Przygotowanie wejść i targetów dla ML

- [x] Przygotować dataset PyTorch oraz wspólną funkcję preprocessing dla treningu, testu i aplikacji.
- [x] Normalizować wyłącznie z parametrów wyznaczonych na treningu.
- [x] Normalizować pozycje do `xi=x/L`; wartości sił np. do `Fi/F_ref`, `F_ref=250 N`.
- [x] Dla ugięć i odkształceń stosować oddzielne skale. Brakujący pomiar po skalowaniu zastąpić zerem i dołączyć maskę; do klasycznego solvera przekazywać wyłącznie aktywne kanały.
- [x] W MVP stałe pozycje czujników są częścią kontraktu; aby obsłużyć dowolne pozycje w przyszłości, trzeba jawnie uwzględnić współrzędne w wejściu i trenować na takich układach.
- [x] Przygotować uporządkowane pozycje i siły, po trzy na przypadek; nieistniejąca siła ma wartość 0 (D-031).
- [x] Zapisać normalizatory razem z wersją modelu. Nie normalizować przez prawdziwe obciążenie ani przez maksimum prawdziwego pola konkretnego przypadku.
  > **Realizacja:** `data/dataset.py` (`encode`, `LoadData`: 54 cechy, skale `s_w`/`s_eps` i normalizacja z treningu, brak = 0 + maska, posortowane siły z paddingiem), `models/load_identifier.encode_observation` dla aplikacji; preprocessing zapisany w checkpoincie. Siły normalizowane przez `F_ref` w stracie. Sprawdzone 2026-12-04 przeglądem kodu i testami `tests/test_dataset.py`.

Wektor wejściowy dla ANN w MVP: `[L,b,h0,h1,h2,E]` (6 wartości) + 12 ugięć + 12 odkształceń + 12 masek ugięcia + 12 masek odkształcenia = **54 cechy**. Współrzędne 12 pozycji są znane i stałe. Poziom szumu nie musi być cechą wejściową; jeśli jest znany i zostanie dodany, podać tę samą informację metodom porównawczym.

**Wynik:** `data/dataset.py`, zapisany preprocessing i testy zgodności wejść.

### Etap 7. Model ML do identyfikacji nieznanych obciążeń

**Cel:** estymacja liczby sił oraz ich wartości i położeń z pomiarów.

Architektura (D-031, zastępuje pierwotny wariant z klasyfikatorem i trzema głowami): sieć MLP ze wspólną częścią i dwiema głowami regresyjnymi po trzy neurony. Liczba sił wynika z progu aktywacji.

```text
54 cechy wejściowe
     ↓
Dense(128) + ReLU
     ↓
Dense(256) + ReLU
     ↓
Dense(128) + ReLU
     ├── Force head: F1, F2, F3 w [0, 250] N (brak siły = 0 N)
     └── Position head: ξ1, ξ2, ξ3
```

- [x] Zaimplementować model w PyTorch.
- [x] Parametryzować wyjścia sił tak, aby pozostawały w `[0,250] N` (skalowany sigmoid). Dla pozycji wymusić kolejność, zakres `[.15,.95]` i odstęp `.12` (stick-breaking, D-014 i D-031).
- [x] Podczas treningu liczyć loss wartości dla wszystkich trzech sił, a loss położeń tylko dla sił istniejących.
- [x] Podczas inferencji wyznaczyć `K` jako liczbę sił o wartości co najmniej równej progowi aktywacji (domyślnie 5 N) i wyzerować wartości oraz położenia pozostałych.
- [x] Użyć Smooth L1 (bez Cross-Entropy) dla znormalizowanych wartości sił i pozycji.
- [ ] Początkowa funkcja straty: `loss = alpha*SmoothL1(F/F_ref) + beta*SmoothL1(xi)`; wagi startowe `alpha=beta=1`, dostosować na walidacji.
  > **Realizacja:** częściowo: strata zaimplementowana w `models/load_identifier.objective` (α=β=1, δ=0,02 wybrane z trzech wartości na walidacji, D-031), α, β i δ można zmieniać w aplikacji; brak systematycznego strojenia α i β.
- [x] Użyć AdamW, startowego learning rate `1e-3`, batch size 256, maks. 150 epok i early stopping po np. 15 epokach bez poprawy walidacji. To parametry startowe, nie wymagania wyniku.
- [x] W pilotażu najpierw sprawdzić overfitting na kilkudziesięciu przykładach i prosty wariant jednego obciążenia bez szumu.
- [x] Następnie trenować dla 1–3 sił z augmentacją szumu i masek (np. układ losowany z 3/5/8/12 oraz awaria pojedynczego kanału).
  > **Realizacja:** `models/load_identifier.py`, `training/train_loads.py` (pilot: 36 czystych przypadków, strata 0,56→0,051, trafność liczby sił 86%), augmentacja `LoadData.training` (D-024). Model bazowy: `artifacts/load_identifier/`, raport testowy `reports/model_ai/` (trafność liczby sił 63,4% przy progu 5 N, MAE wartości sił 37,1 N, MAE sumy sił 36,2 N).
- [ ] Zapisać najlepszy checkpoint według walidacyjnej funkcji straty, historię treningu i konfigurację. Co najmniej trzy niezależne seedy treningu w końcowych porównaniach, o ile zasoby pozwalają.
  > **Realizacja:** częściowo: najlepszy checkpoint wg straty walidacyjnej, `history.json` i `run_metadata.json` są zapisywane. Porównanie 8 architektur z 3 seedami na walidacji jest w `reports/architecture_study/` (`training/architecture_study.py`, D-032); brak 3 seedów w końcowym porównaniu metod na teście (Etap 10).

Opcjonalny prostszy benchmark ML: klasyfikator Random Forest dla `K` i oddzielne regresory Random Forest dla każdego `K`. Nie jest konieczny do MVP, ale pozwala ocenić, czy ANN daje przewagę nad prostszym modelem tablicowym.

**Wynik:** `models/load_identifier.py`, `training/train_loads.py`, checkpointy.

**Warunek zakończenia:** model działa dla wszystkich klas, respektuje ograniczenia położeń i sił, a predykcja nie wymaga prawdziwego `K`. Ocena jakości końcowej następuje dopiero po zamrożeniu modelu.

### Etap 8. Virtual Sensing — rekonstrukcja pełnej odpowiedzi

**Cel:** uzyskać rozkład mechaniczny na całej belce, także w punktach bez pomiarów.

#### Wariant A — rekonstrukcja fizyczna (obowiązkowy)

- [x] Przekazać siły przewidziane przez ANN do forward solvera wraz ze znaną geometrią i materiałem.
- [x] Obliczyć `w`, `sigma`, `M` na 101 punktach i wyznaczyć maksima.
- [x] W identyczny sposób odtworzyć pola z klasycznej metody odwrotnej.
- [x] Porównać z pełnymi polami referencyjnymi, zarówno w pozycjach czujników, jak i poza nimi (główna metryka wirtualnego czujnika).
- [x] Obliczyć residual względem pomiarów dostępnych na wejściu.
  > **Realizacja:** `evaluation/model_metrics.field_errors` (pola z solvera dla przewidzianych sił, błędy na całej siatce i poza czujnikami, profil wzdłuż belki), `evaluation/diagnostics.residual_rms`, strona Virtual Sensing. Pola metod klasycznych liczone na razie tylko w aplikacji dla pojedynczego przypadku; zbiorcze porównanie należy do Etapu 10.

Zaleta: odpowiedź wynika z mechaniki i spełnia warunki brzegowe w ramach przyjętego modelu. Wada: błędna identyfikacja obciążenia przenosi się na rekonstrukcję.

#### Wariant B — bezpośrednia rekonstrukcja ML (drugi model, zalecane rozszerzenie)

- [ ] Wytrenować osobny MLP przy tych samych wejściach, zwracający 101 ugięć i 101 naprężeń nominalnych (202 wyjścia).
- [ ] Skalować oba pola osobno na podstawie treningu; użyć Huber/MSE dla każdego pola, z porównywalnymi wagami.
- [ ] Dodać maskowany składnik zgodności z dostępnymi pomiarami, np. `w` w położeniach czujników i `sigma/E` dla tensometrów, przez interpolację siatki. Uwzględnić szum (nie wymuszać idealnego dopasowania do zaszumionych danych).
- [ ] Wymusić `w(0)=0` i `sigma(L)=0` przez parametryzację wyjść lub odpowiedni loss. Sprawdzać również nachylenie przy utwierdzeniu i zgodność naprężenia z krzywizną; nie deklarować pełnej zgodności fizycznej tylko na podstawie tych dwóch warunków.
- [ ] Porównać bezpośrednią rekonstrukcję z wariantem A. Sprawdzić, czy poprawnie przewiduje pole mimo pomyłki co do liczby sił w zadaniach niejednoznacznych.

**Wynik:** `models/virtual_sensor.py`, `evaluation/reconstruct.py`.

**Warunek zakończenia:** pełne pola dla wszystkich testowanych metod, metryki w punktach bez czujników i wizualizacja krzywych. Wariant A wystarcza do kompletnego MVP.

### Etap 9. Diagnostyka wiarygodności i niejednoznaczności

**Cel:** zapobiec prezentowaniu jednej predykcji jako pewnego rozwiązania.

- [ ] Obliczyć znormalizowany residual między pomiarami a predykcją fizyczną (użyć tylko aktywnych kanałów). Progi ostrzeżeń ustalić na walidacji; zależnie od szumu i liczby kanałów.
- [ ] Sprawdzić zgodność domeny wejściowej, liczbę aktywnych czujników i warunki fizyczne rekonstruowanej konfiguracji.
- [ ] Pokazywać surowe wyjścia sił względem progu aktywacji i sprawdzić wpływ progu na walidacji (D-031; zastępuje kalibrację softmax). Odległość od progu nie jest miarą całkowitej niepewności rozwiązania.
  > **Realizacja:** częściowo: `evaluation/model_metrics.threshold_sweep`, `evaluation/diagnostics.network_outputs`, wykresy w aplikacji; brak ostrzeżeń dla wartości bliskich progu.
- [ ] Wykorzystać wyniki z różnych startów klasycznego solvera do znalezienia różnych konfiguracji o podobnym residualu. Prezentować je jako alternatywne hipotezy, nie jako wszystkie możliwe rozwiązania.
- [ ] Opcjonalnie wytrenować ensemble z 3–5 seedów, raportować rozrzut rekonstrukcji i parametrów (dla sił porównywać dopasowane pozycje lub przypadki zgodnego `K`). Jeśli mają to być przedziały predykcyjne, skalibrować je i zmierzyć empiryczne pokrycie na niezależnym zbiorze. Rozrzut ensemble sam w sobie nie jest gwarantowanym przedziałem ufności.
- [ ] Utworzyć osobny zestaw przykładów niejednoznacznych z etapu 3 i sprawdzić, czy system zgłasza ostrzeżenia. Niski residual nie gwarantuje prawidłowej identyfikacji sił.

**Wynik:** `evaluation/diagnostics.py`, statusy: `OK within tested domain`, `low confidence`, `insufficient measurements`, `out of domain`, `solver failure`. Status OK nie jest certyfikatem bezpieczeństwa.

### Etap 10. Eksperymenty i porównanie metod

- [ ] Zamrozić dataset, podział danych, konfigurację modelu, progi i klasyczne benchmarki po zakończeniu strojenia.
- [ ] Uruchomić wszystkie metody na tych samych obserwacjach, seedach szumu i maskach.
- [ ] Raportować wyniki osobno dla `K=1,2,3` i każdego typu czujników oraz ogółem.
- [ ] Zrealizować macierz eksperymentów z rozdziału 5; w pierwszej kolejności eksperymenty obowiązkowe.
- [ ] Rejestrować także nieudane predykcje i brak zbieżności, nie liczyć metryk wyłącznie na wygodnym podzbiorze bez podania jego udziału.
- [ ] Mierzyć czas online na tym samym sprzęcie, przy jednakowym trybie obliczeń; osobno czas treningu, generacji danych, cache i inicjalizacji.
- [ ] Zapisać surowe predykcje, metryki per przypadek, konfiguracje i wykresy. Opcjonalnie przedziały bootstrap po grupach geometrii.

**Wynik:** `evaluation/run_benchmarks.py`, tabele wyników i wykresy.

### Etap 11. Aplikacja demonstracyjna (Streamlit)

**Cel:** umożliwić interaktywną demonstrację kalkulatora, identyfikacji i wirtualnych czujników.

#### Tryb 1 — Forward Analysis

- [x] Formularz geometrii (`L,b,h0,h1,h2`), wyboru materiału i 1–3 sił (`F, x`).
- [x] Wykres kształtu belki i strzałek obciążeń; wyraźnie zaznaczyć utwierdzenie.
- [x] Wykresy `M`, `sigma`, `w` i opcjonalnie `epsilon`, oznaczenie maksimum i jego położenia.
- [x] Konwersja do jednostek inżynierskich; ostrzeżenia o przekroczeniu zakresu teorii / domeny treningowej.
  > **Realizacja:** `app.py` i `visualization/forward_app.py` udostępniają formularz, interaktywny schemat z utwierdzeniem oraz trzy pola z oznaczeniem maksimum. Widok korzysta z solvera Etapu 1, filtrów fizycznych i domeny z D-023/D-024. Test wejść, przeliczenia oraz błędnego położenia w `tests/test_forward_app.py` (D-026).

#### Tryb 2 — Inverse Load Identification

- [x] Formularz geometrii, materiału i aktywnych czujników, pola wartości pomiarowych lub import CSV.
- [x] Tryb demonstracyjny: użytkownik definiuje ukryte obciążenie, a aplikacja tworzy syntetyczne pomiary, dodaje szum i ukrywa wybrane kanały. Moduły odwrotne otrzymują wyłącznie pomiary, maski i znane parametry.
- [x] Przycisk identyfikacji z wyborem metod: ML, grid baseline, continuous baseline.
- [x] Wizualizacja przewidywanych sił i położeń, tabela predykcji, prawdopodobieństwa `K`, residual oraz ostrzeżenia.
- [x] W trybie demonstracyjnym opcjonalne ujawnienie prawdziwych sił po predykcji i wyświetlenie błędów. Przy zewnętrznych pomiarach bez ground truth nie wyświetlać fikcyjnej dokładności.
  > **Realizacja:** `ui/inverse.inverse_page`, `ui/common.identification_scenario`, import `data/measurement_csv.py`. ANN liczy się automatycznie, metody klasyczne po przełączniku. Sprawdzone w przeglądarce 2026-12-04, także import CSV bez prawdy: brak błędów względem referencji (D-027).

#### Tryb 3 — Virtual Sensing

- [x] Wykresy rekonstruowanych ugięć, naprężeń i momentów na całej belce (moment tylko dla wariantów fizycznych, jeśli bezpośredni model go nie przewiduje).
- [x] Nałożyć wyniki metod, aktywne pomiary i (w demonstracji) rozkłady referencyjne.
- [x] Pokazać maksimum naprężenia/ugięcia, lokalizację krytyczną i residual.
- [ ] Jeżeli dostępny jest wariant B, umożliwić przełączanie A/B i porównanie ich pól.
- [x] Umożliwić eksport tabeli predykcji i pól do CSV.
  > **Realizacja:** `ui/inverse.virtual_sensing_page`, `visualization/inverse_app.py`; eksport pól ANN i pomiarów do CSV. Przełączanie A/B czeka na wariant B (Etap 8B). Sprawdzone w przeglądarce 2026-12-04.

Dane z CSV w MVP powinny odpowiadać zdefiniowanym 12 pozycjom i jednostkom. Przykład kontraktu: `sensor_xi,w_mm,epsilon_microstrain,has_w,has_epsilon`. Nie interpolować arbitralnych pozycji do układu bazowego bez osobnego przetestowanego algorytmu.

**Wynik:** `app.py`, moduły widoków, przykładowe pliki wejściowe.

**Warunek zakończenia:** użytkownik może przejść od zdefiniowania belki do identyfikacji sił i porównania rozkładów bez uruchamiania notebooka.

#### Tryb 0 — Modele AI: trening, hiperparametry, wyniki i biblioteka modeli (priorytet użytkownika, D-027)

Najważniejsza część aplikacji to modele AI i wizualizacja ich działania; kalkulator i zabawa siłami są na drugim miejscu.

- [x] Zmiana hiperparametrów z poziomu aplikacji (architektura, aktywacja, dropout, LR, weight decay, batch, epoki, early stopping, harmonogram LR, wagi i δ straty, próg aktywacji sił, augmentacja szumu/układów/awarii, część danych, seed) i trening nowych modeli w tle z podglądem krzywych na żywo oraz przyciskiem zatrzymania.
- [x] Wykresy przebiegu uczenia (strata train/val, trafność, MAE sił, LR) i skuteczności (macierz pomyłek liczby sił, trafność per K, wpływ progu aktywacji, wykresy parytetu sił i położeń, histogramy błędów, odporność na szum, profil błędu Virtual Sensing wzdłuż belki).
- [x] **Biblioteka najlepszych modeli:** zapis wybranego przebiegu z nazwą i notatką wraz z wagami, hiperparametrami, historią, wynikami ewaluacji, wykresami PNG i kartą `README.md`; szybki powrót do modelu i **przełączanie modelu aktywnego** używanego na stronach testowania (zapamiętywane między uruchomieniami).
- [x] Porównanie wielu modeli: nakładanie krzywych uczenia i odporności na szum, tabela hiperparametrów i metryk walidacyjnych.
- [x] Ręczna weryfikacja w przeglądarce treningu w tle (fragment odświeżany co 1 s) i dopracowanie wyglądu; zrzuty ekranu do raportu.
  > **Realizacja:** sprawdzone 2026-12-04 w Edge (Playwright): start treningu, odświeżanie co 1 s, przełączanie zakładek w trakcie, „Zatrzymaj”, „Analizuj nowy model”, zapis w bibliotece, „Ustaw jako aktywny”, porównanie i użycie modelu na stronie Inverse. Naprawiono: konflikt argumentu `out` w `TrainingJob` (trening nie startował), brak przełączenia modelu po „Analizuj nowy model” (zapisywał się model bazowy) i `StreamlitWidgetAlreadyInstantiatedError` po zapisie. Zrzuty: `reports/app_screenshots/`.
  > **Realizacja:** strona `app_pages/models.py` → `ui/models.py`; jedyny model to identyfikator obciążeń (D-030); trening `training/train_loads.fit` (callback `progress`, `should_stop`), hiperparametry `training/hyperparams.py`, zadania w tle `training/jobs.py`, rejestr i biblioteka `training/runs.py` (`artifacts/runs/`, `artifacts/library/`, `artifacts/library/active.json`), ewaluacja `evaluation/model_metrics.py` (cache w `evaluation/` obok checkpointu), wykresy `visualization/model_charts.py`, PNG i karta `visualization/model_report.py`. Testy: `tests/test_models.py`, `tests/test_forward_app.py`.

### Etap 12. Dokumentacja, raport i prezentacja

- [ ] Opisać równania, założenia fizyczne, generowanie danych, podział i zakres wejść.
- [ ] Pokazać walidację solvera i analizę identyfikowalności przed prezentowaniem metryk ML.
- [ ] Opisać obie klasyczne metody i architekturę ANN, funkcje straty, ograniczenia i procedurę treningu.
- [ ] Przedstawić eksperymenty, tabelę błędów, czasy i przykłady porażek.
- [ ] Rozdzielić zgodność z syntetycznym modelem referencyjnym od skuteczności na rzeczywistych konstrukcjach.
- [ ] Wskazać, w jakich warunkach ML ma przewagę, a w jakich metoda fizyczna jest lepsza lub dane są niewystarczające.
- [ ] Przygotować README z poleceniami odtworzenia danych, treningu, testów i aplikacji.
- [ ] Przygotować 2–3 demonstracje: przypadek łatwy, przypadek z szumem/awarią czujnika, przypadek niejednoznaczny.

**Opcjonalna walidacja rzeczywista:** prosta belka, znane obciążenia z odważników, pomiar przemieszczeń lub tensometry; niezależna weryfikacja położenia i wartości sił. Nie używać tych samych przypadków jednocześnie do kalibracji i oceny. Eksperyment fizyczny nie jest wymagany do projektu syntetycznego, ale jest potrzebny przed deklarowaniem skuteczności na rzeczywistym obiekcie.

---
<a id="5-specyfikacja-eksperymentow"></a>
## 5. Specyfikacja eksperymentów

### 5.1. Metody porównywane

| ID | Metoda | Rola |
|---|---|---|
| REF | Forward solver z prawdziwymi siłami | Ground truth syntetyczny, nie metoda odwrotna |
| B1 | Grid-based NNLS / sparse inverse | Prosty klasyczny benchmark |
| B2 | Continuous physics-based inverse solver | Główny klasyczny benchmark |
| ML1 | MLP: liczba, wartości i położenia sił + forward reconstruction | Główny model projektu |
| ML2 | MLP: bezpośrednia rekonstrukcja pól | Rozszerzenie; nie przewiduje sił |
| HYB | ML1 jako inicjalizacja B2, ograniczona liczba iteracji | Rozszerzenie; łączy szybkość ML z dopasowaniem fizycznym |

Dla HYB można użyć najlepszych głów ANN dla kilku wartości `K`, a następnie doprecyzować rozwiązania fizycznym solverem i zastosować tę samą regułę selekcji co w B2. Raportować łączny czas inferencji i optymalizacji, nie tylko czas sieci.

### 5.2. Macierz eksperymentów

Bazowy przypadek: 8 pozycji czujników, dwa kanały na pozycję, szum 1%, test na niewidzianych geometriach z tej samej domeny. Zmieniać pojedynczy czynnik względem tej konfiguracji, chyba że eksperyment jawnie dotyczy interakcji. Wszystkie porównywane metody otrzymują dokładnie te same dane.

| ID | Eksperyment | Warianty | Priorytet |
|---|---|---|---|
| E01 | Porównanie metod odwrotnych | B1, B2, ML1; ML2/HYB jeśli zaimplementowano | Obowiązkowy |
| E02 | Wpływ liczby pozycji czujników | 3, 5, 8, 12, dwa kanały | Obowiązkowy |
| E03 | Wpływ szumu | 0%, 1%, 5%, 10% według definicji z etapu 3 | Obowiązkowy |
| E04 | Wpływ liczby sił | K=1, 2, 3; wyniki per klasa | Obowiązkowy |
| E05 | Rekonstrukcja pól | Wszystkie punkty, punkty bez pomiarów, maksima i pozycja krytyczna | Obowiązkowy |
| E06 | Typ pomiaru | Tylko ugięcie, tylko odkształcenie, oba | Obowiązkowy |
| E07 | Koszt obliczeniowy | Jedna predykcja, batch, nowa geometria, powtórzona geometria | Obowiązkowy |
| E08 | Brakujące dane | 1 lub 2 pozycje usunięte z układu bazowego; 25% losowo brakujących aktywnych kanałów | Zalecany |
| E09 | Rozmiar danych treningowych | 1k, 5k, 10k, 25k lub pełny train set (zagnieżdżone podzbiory grup) | Zalecany |
| E10 | Ekstrapolacja geometrii | OOD: odłożona rodzina geometrii / zakres parametru | Zalecany |
| E11 | Niejednoznaczność | Konfiguracje o podobnych pomiarach i różnych siłach | Obowiązkowy |
| E12 | Interakcja szumu i liczby czujników | 3/8/12 pozycji × 0/5/10% szumu | Rozszerzenie |
| E13 | Rozmieszczenie czujników | Układ bazowy vs skupiony przy utwierdzeniu vs rozłożony po długości | Rozszerzenie |
| E14 | Zmiana modelu fizycznego / pomiary rzeczywiste | Niewielki błąd E lub geometrii, systematyczny błąd czujnika, niezależne pomiary | Rozszerzenie |

W E06 trenować wspólny model z losowym maskowaniem całego typu pomiaru lub osobne modele dla każdego typu; procedurę ustalić przed testem. W E13 nie podawać modelowi nieznanych pozycji bez odpowiedniego wejścia i treningu: użyć osobno trenowanych modeli ze stałym layoutem albo rozszerzenia obsługującego współrzędne. W E09 ten sam test set i niezmienny zbiór walidacyjny, podzbiory treningu tworzone według `geometry_id`.

Praktyczna realizacja: główny ANN wytrenować raz na mieszaninie dozwolonych poziomów szumu, układów i masek; jasno raportować, które warianty były w augmentacji. Testy warunków spoza tej mieszaniny oznaczać osobno jako OOD. Jeżeli pełny B2 okaże się kosztowny, w pilotażu ustalić reprezentatywny, zamrożony podzbiór testowy (np. 500–1000 przypadków, stratyfikacja po K i materiale) i porównywać wszystkie metody na nim. Wyniki ML na pełnym zbiorze można pokazać oddzielnie.

### 5.3. Wykresy do przygotowania

- Krzywe walidacji forward solvera i zbieżność całkowania.
- Rozkłady geometrii, liczby sił, wartości i lokalizacji obciążeń w datasetach.
- Confusion matrix dla liczby sił.
- Predykcja vs wartość referencyjna dla sił, pozycji, maksymalnego ugięcia i naprężenia.
- Rozkłady błędów (boxplot/ECDF) z podziałem na liczbę sił.
- Błąd vs liczba czujników; błąd vs poziom szumu; opcjonalnie mapa cieplna interakcji.
- Wykresy ugięcia i naprężenia dla reprezentatywnych przypadków z nałożonymi predykcjami i zaznaczonymi czujnikami.
- Porównanie czasu obliczeń oraz kompromisu dokładność–czas.
- Przykład dwóch różnych konfiguracji sił o prawie identycznych pomiarach.

---

<a id="6-metryki-i-kryteria-oceny"></a>
## 6. Metryki i kryteria oceny

### 6.1. Identyfikacja liczby sił

- Accuracy i macro F1 dla klas 1, 2, 3.
- Confusion matrix i recall każdej klasy.
- Udział przypadków z niepoprawną lub niedostępną predykcją.

### 6.2. Wartości i położenia sił

Dla przypadków z poprawnym K dopasować siły według kolejności pozycji (dzięki ograniczeniu separacji). Obliczać MAE siły w N, MAE pozycji w mm i jako procent L oraz RMSE. Zawsze podać, jaki odsetek testu miał poprawne K — nie traktować tych metryk jako wyniku dla całego testu.

Dodatkowo ocenić wszystkie przypadki niezależnie od K: dopasować siły jeden do jednego na podstawie najbliższych pozycji, np. algorytmem Hungarian, z maksymalną tolerancją 5% L. Niezgodne pary oraz brakujące i nadmiarowe siły liczyć jako FN/FP. Raportować precision, recall i F1 detekcji obciążeń; dla prawidłowo dopasowanych pozycji raportować błąd wartości siły. Opcjonalnie wymagać jednocześnie tolerancji wartości siły do zdefiniowania metryki sukcesu całej konfiguracji.

Raportować również błąd całkowitej siły `sum(Fi)` i momentu przy utwierdzeniu `sum(Fi*ai)`. Te wartości bywają identyfikowalne nawet wtedy, gdy podział na poszczególne siły nie jest jednoznaczny.

### 6.3. Rekonstrukcja odpowiedzi

- MAE/RMSE ugięcia w mm i naprężenia w MPa na pełnej siatce oraz poza aktywnymi czujnikami danego typu (pozycje pokrywające się z czujnikiem z tolerancją numeryczną wyłączyć z odpowiedniej metryki).
- Znormalizowany RMSE pola: RMSE dzielony przez globalną skalę pola z treningu, osobno dla ugięć i naprężeń.
- Błąd względny maksimum ugięcia i maksimum naprężenia, z zabezpieczeniem dla mianownika bliskiego zeru i podaniem użytej tolerancji.
- Błąd położenia maksimum naprężenia w mm oraz % L. Dla niemal równoważnych maksimów raportować dodatkowo błąd wartości naprężenia w przewidywanym przekroju krytycznym.
- Opcjonalnie R² dla poszczególnych skalarnych targetów na zbiorze testowym. Nie zastępuje błędów w jednostkach fizycznych.
- Residual na obserwowanych kanałach jako miara dopasowania, nie jako dowód zgodności z prawdziwymi obciążeniami.

### 6.4. Czas obliczeń

- Mediana i P95 czasu od dostępnych pomiarów do predykcji sił, a osobno do pełnej rekonstrukcji pól (bez renderowania UI i zapisu plików).
- Osobno: cold start, warm start, pojedynczy przypadek i batch. Uwzględnić preprocessing i forward reconstruction, gdy należą do porównywanego zadania.
- Ten sam sprzęt i jawnie opisana liczba wątków; dla GPU uwzględnić synchronizację i transfer danych. Podstawowe porównanie zalecane na CPU.
- Podawać czas treningu i generowania danych oddzielnie, a także koszt przygotowania cache klasycznego solvera.
- Speedup = `median_time_B2 / median_time_ML1` dla identycznego zadania. Jeżeli speedup < 1, ML jest wolniejszy.
- Opcjonalnie próg opłacalności: `(czas generacji danych + czas treningu) / (czas B2 - czas ML1)` dla dodatniej różnicy czasów i porównywalnej jakości. Założenie: wielokrotne użycie tego samego wytrenowanego modelu.

### 6.5. Proponowane cele jakościowe pilotażu

Poniższe wartości są roboczymi celami, nie przewidywanymi wynikami ani wymaganiami bezpieczeństwa konstrukcji. Po pilotażu na treningu/walidacji zatwierdzić je przed otwarciem testu.

| Obszar | Roboczy cel dla przypadku bazowego |
|---|---|
| Liczba sił | Macro F1 ≥ 0.85 |
| Lokalizacja siły | MAE ≤ 5% L w przypadkach z poprawnym K |
| Wartość siły | MAE ≤ 15 N w przypadkach z poprawnym K |
| Maksymalne ugięcie i naprężenie | Mediana błędu względnego ≤ 5% dla każdego targetu osobno |
| Porównanie kosztu obliczeń | Zmierzyć rzeczywisty speedup względem B2, bez narzuconego wyniku |

Jeżeli cele nie zostaną osiągnięte, przeanalizować przyczynę: ograniczenia identyfikowalności, szum, model ML, niewłaściwy preprocessing albo niewystarczająca liczba danych. Nie usuwać nieudanych przypadków, aby poprawić raportowany wynik.

---

<a id="7-struktura-repozytorium-i-technologie"></a>
## 7. Struktura repozytorium i technologie

### 7.1. Proponowana struktura

```text
beam-inverse-identification/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── default.yaml
│   └── experiments.yaml
├── src/beam_project/
│   ├── __init__.py
│   ├── schemas.py
│   ├── physics/
│   │   ├── geometry.py
│   │   ├── forward.py
│   │   └── sensors.py
│   ├── data/
│   │   ├── generate.py
│   │   ├── split.py
│   │   ├── noise.py
│   │   └── dataset.py
│   ├── inverse/
│   │   ├── grid_solver.py
│   │   └── continuous_solver.py
│   ├── models/
│   │   ├── load_identifier.py
│   │   └── virtual_sensor.py
│   ├── training/
│   │   ├── train_loads.py
│   │   └── train_fields.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── diagnostics.py
│   │   ├── reconstruct.py
│   │   └── run_benchmarks.py
│   └── visualization/
│       ├── beam.py
│       └── plots.py
├── notebooks/                  # USUNIĘTE (D-020): zamiast notebooków raporty CLI w reports/ + aplikacja webowa
├── tests/
│   ├── test_geometry.py
│   ├── test_forward.py
│   ├── test_sensors.py
│   ├── test_dataset.py
│   ├── test_inverse.py
│   ├── test_models.py
│   └── test_metrics.py
├── data/                       # generowane dane, poza Gitem
├── artifacts/                  # checkpointy, normalizatory, konfiguracje
├── reports/                    # tabele, wykresy, raport
└── app.py
```

Moduły fizyczne nie zależą od ML ani Streamlit. Notebooki i aplikacja importują funkcje z `src/`, zamiast duplikować równania i preprocessing. Dzięki temu łatwiej utrzymać zgodność generatora, testów i demonstracji.

### 7.2. Technologie

| Narzędzie | Zastosowanie |
|---|---|
| Python | Główny język projektu |
| NumPy | Operacje wektorowe, obliczenia fizyczne |
| SciPy | Całkowanie, optymalizacja odwrotna, NNLS, dopasowanie obciążeń |
| pandas / pyarrow | Metadane, Parquet, tabele wyników |
| scikit-learn | Podział grupowy, normalizacja, metryki, opcjonalne benchmarki ML |
| PyTorch | ANN, trening, inferencja |
| Matplotlib / Plotly | Wykresy i interaktywne wizualizacje |
| Streamlit | Aplikacja demonstracyjna |
| pytest | Testy jednostkowe i integracyjne |
| Git | Kontrola wersji, współpraca |

Wersje bibliotek przypiąć po sprawdzeniu zgodności w środowisku zespołu. Projekt nie wymaga MES ani GPU; GPU może skrócić trening, ale nie jest założeniem MVP.

### 7.3. Docelowe polecenia uruchomienia

Poniżej kontrakt CLI do zaimplementowania, nie istniejące jeszcze komendy projektu:

```bash
pip install -e .
pytest -q
python -m beam_project.data.generate --config configs/default.yaml
python -m beam_project.data.split --config configs/default.yaml
python -m beam_project.training.train_loads --config configs/default.yaml
python -m beam_project.evaluation.run_benchmarks --config configs/experiments.yaml
streamlit run app.py
```

Każde polecenie powinno zapisywać konfigurację, seed, wersję danych i podstawowe informacje o środowisku, a przy błędzie kończyć się czytelnym komunikatem. Wersja modelu musi wskazywać wersję preprocessing i schematu danych.

---

<a id="8-ograniczenia-i-ryzyka"></a>
## 8. Ograniczenia i ryzyka

| Ryzyko | Konsekwencja | Sposób postępowania |
|---|---|---|
| Niejednoznaczny problem odwrotny | Różne siły dają podobne obserwacje | Analiza Jacobianu, rozmieszczenie czujników, ograniczenia domeny, alternatywne rozwiązania |
| Bardzo mała siła lub bliskie obciążenia | Trudność rozróżnienia K | Minimalna siła i separacja w MVP; rozszerzenie z bliskimi obciążeniami testować osobno |
| Błędny model fizyczny | ML uczy się błędnej referencji | Walidacja analityczna, niezależna kwadratura, testy zbieżności |
| Dane syntetyczne | Brak dowodu skuteczności na rzeczywistej belce | Jawny zakres wniosków, opcjonalna walidacja fizyczna i test błędu modelu |
| Przeciek informacji | Zawyżona dokładność ML | Podział po geometrii, preprocessing tylko na treningu, zamrożony test |
| Niezbalansowany dataset po filtrowaniu | Model preferuje łatwiejsze przypadki | Raport klas i materiałów, kontrolowane próbkowanie |
| ML nie przewyższa B2 | Brak przyspieszenia lub gorsza jakość | Raportować wynik; zbadać HYB i scenariusze wielokrotnej inferencji |
| Predykcja poza domeną | Nieprzewidywalny błąd | Kontrola wejścia, test OOD, ostrzeżenia; brak deklaracji bezpieczeństwa |
| Błąd lokalnych naprężeń | Teoria belki nie obejmuje koncentracji naprężeń | Nazywać wyniki naprężeniami nominalnymi; nie używać jako certyfikowanej analizy konstrukcji |
| Czas klasycznego benchmarku | Długie serie eksperymentów | Wektoryzacja, cache, zamrożony wspólny podzbiór testowy |

Projekt dotyczy identyfikacji obciążeń w znanym, uproszczonym układzie mechanicznym, a nie odkrywania nowych równań ruchu. Jest to zadanie estymacji problemu odwrotnego powiązane z System Identification oraz surrogate inverse modeling. Nie należy deklarować identyfikacji nieznanych właściwości materiału, sztywności czy uszkodzeń, skoro te nie są targetami w MVP.

### Możliwe rozszerzenia po ukończeniu wersji podstawowej

- Siły o przeciwnych zwrotach, momenty skupione lub obciążenia rozłożone.
- Więcej punktów kontrolnych geometrii, zmienna szerokość, inne przekroje.
- Identyfikacja nieznanego E lub lokalnej redukcji sztywności przy znanych obciążeniach (osobne zadanie, wymaga ponownej analizy identyfikowalności).
- Optymalizacja rozmieszczenia czujników na podstawie uwarunkowania macierzy czułości.
- Model przyjmujący dowolne pozycje i liczbę czujników.
- Hybryda ML + fizyczna optymalizacja jako inicjalizacja i korekta rozwiązania.
- Niezależny eksperyment laboratoryjny.

Nie dodawać tych funkcji przed ukończeniem głównego porównania metod odwrotnych.

---

<a id="9-podzial-pracy-i-priorytety"></a>
## 9. Podział pracy i priorytety

### 9.1. Proponowane role w trzyosobowym zespole

| Rola | Odpowiedzialność | Etapy |
|---|---|---|
| A — mechanika i metody klasyczne | Kalkulator fizyczny, testy analityczne, oba solvery odwrotne | 1, 2, 5 |
| B — dane i ML | Czujniki, dataset, preprocessing, trening ANN | 3, 4, 6, 7 |
| C — eksperymenty i aplikacja | Metryki, rekonstrukcja, diagnostyka, benchmarki, Streamlit | 8, 9, 10, 11 |
| Wspólnie | Kontrakty, przeglądy kodu, wnioski, raport i prezentacja | 0, 12 |

Role nie są przypisane do konkretnych nazwisk. Uzgodnić je w zespole. Osoba C może od początku implementować metryki na sztucznych przykładach i przygotować UI na uzgodnionych kontraktach, zanim dostępny będzie wytrenowany model. Osoba B może rozpocząć strukturę datasetu równolegle z etapem 1, ale generację produkcyjną rozpocząć po walidacji fizyki.

### 9.2. Kamienie milowe i kolejność zależności

| Kamień milowy | Wymagane etapy | Rezultat |
|---|---|---|
| M1 — Physics ready | 0 → 1 → 2 | Zweryfikowany forward solver |
| M2 — Data ready | M1 → 3 → 4 | Dataset, czujniki, identyfikowalność, zamrożony podział |
| M3 — Inverse baselines ready | M1 + 3 + pilot 4 → 5 | Klasyczne metody odwrotne |
| M4 — ML ready | M2 → 6 → 7 | Wytrenowany model identyfikacji obciążeń |
| M5 — Scientific comparison | M3 + M4 → 8 → 9 → 10 | Rekonstrukcja, diagnostyka i porównanie metod |
| M6 — Final delivery | M5 → 11 → 12 | Działająca aplikacja, raport i instrukcja reprodukcji |

Etapy 5 i 6–7 mogą być wykonywane równolegle po przygotowaniu pilotażu. Interfejs można rozwijać wcześniej, lecz integrację i prezentację wyników wykonać po ukończeniu benchmarków.

### 9.3. MVP — zakres, którego należy dopilnować w pierwszej kolejności

1. Belka wspornikowa, zmienna wysokość w trzech punktach, stała szerokość.
2. Zweryfikowany kalkulator analityczno-numeryczny.
3. Od 1 do 3 sił poprzecznych o dodatniej wartości, nieznanych pozycjach.
4. Wirtualne czujniki ugięcia i odkształcenia, szum oraz maski.
5. Dane syntetyczne z podziałem po geometrii.
6. Klasyczny solver odwrotny (B2 obowiązkowy; B1 prosty punkt odniesienia i możliwa inicjalizacja).
7. ANN z identyfikacją K, sił i pozycji.
8. Rekonstrukcja pól z przewidzianych obciążeń (Virtual Sensing A).
9. Porównanie jakości, wpływu szumu i liczby czujników oraz czasu.
10. Prosta aplikacja z trzema trybami i ostrzeżeniami.

Bezpośredni model Virtual Sensing B, model hybrydowy HYB, ensemble, rozbudowane UI i eksperyment fizyczny są rozszerzeniami. Nie są konieczne do wykazania głównej koncepcji.

---

<a id="10-koncowa-lista-kontrolna"></a>
## 10. Końcowa lista kontrolna

### Fizyka i dane

- [x] Kalkulator przechodzi testy klasycznych przypadków i zbieżności.
- [x] Obsługuje zmienną wysokość przekroju oraz 1–3 siły.
- [x] Generator zapisuje prawdziwe siły, pomiary i pola referencyjne.
- [x] Dane są filtrowane zgodnie z przyjętą domeną fizyczną.
- [x] Splity nie współdzielą geometrii ani wariantów szumu tego samego przypadku.

### Modele i badania

- [ ] Klasyczne metody i ML otrzymują te same dostępne obserwacje.
- [ ] ANN identyfikuje liczbę sił bez podawania jej na wejściu.
- [ ] Predykowane siły i pozycje mieszczą się w domenie modelu.
- [ ] Rekonstrukcja pól działa również poza pozycjami czujników.
- [ ] Metryki uwzględniają błędną liczbę sił oraz przypadki bez zbieżności.
- [ ] Zmierzono wpływ szumu, liczby czujników i liczby sił.
- [ ] Porównano koszt obliczeń dla równoważnych zadań.
- [ ] Zbadano przynajmniej jeden przypadek niejednoznaczny. *(analiza fizyczna gotowa w Etapie 3 — Q-001; brakuje oceny metod odwrotnych na tych przypadkach, E11)*

### Dostarczenie projektu

- [ ] Aplikacja ma tryby Forward Analysis, Inverse Load Identification, Virtual Sensing.
- [ ] Wyświetla siły, geometrię, pomiary, rozkłady i porównanie metod.
- [ ] Nie pokazuje błędów względem nieznanej referencji przy realnym wejściu.
- [ ] Repozytorium zawiera instrukcję odtworzenia wyników i testy.
- [ ] Raport odróżnia wyniki syntetyczne od ewentualnej walidacji rzeczywistej.
- [ ] Wnioski odpowiadają na pytanie o wartość dodaną ML względem klasycznej metody odwrotnej, niezależnie od tego, która metoda okaże się lepsza.

---

## Oczekiwany efekt końcowy

System, w którym użytkownik może przeprowadzić klasyczną analizę belki, zasymulować ograniczone pomiary, a następnie — bez przekazywania rzeczywistych obciążeń — oszacować ich konfigurację i odtworzyć odpowiedź mechaniczną. Aplikacja umożliwia porównanie przewidywań ANN i klasycznej metody odwrotnej z syntetyczną referencją, a eksperymenty pokazują, kiedy identyfikacja jest możliwa i czy model ML daje przewagę w praktyce.
