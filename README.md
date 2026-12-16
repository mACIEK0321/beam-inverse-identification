# Inverse load identification of variable cross-section beams (topic 5.5)

Data-driven inverse load identification and structural response reconstruction of
variable-height cantilever beams. Team: Abdallah Said, Miłosz Stec, Maciej Kołakowski.

* Full specification and stage checklist: [plan_projektu_5_5_inverse_beam_identification.md](plan_projektu_5_5_inverse_beam_identification.md)
* Decisions made during implementation (read before changing contracts): [DECISIONS.md](DECISIONS.md)

## Stan projektu

| Etap | Stan i wyniki |
|---|---|
| 0–1. Kontrakty danych i solver | Zaimplementowane i sprawdzone. [Audyt Etapów 0–3](reports/audyt_etapow_0_3.md) |
| 2. Walidacja solvera | Odtworzono porównanie na 200 belkach. [Raport](reports/forward_validation/report.md) |
| 3. Czujniki i identyfikowalność | Odtworzono eksperyment dla domeny bazowej i poprawiono obsługę zmienionej domeny. [Raport](reports/identifiability/report.md) |
| 4. Dane syntetyczne | Gotowe CLI, podział po geometrii, zamrożone obserwacje i zbiór OOD. [Pilot](reports/dataset_pilot/report.md) · [Zbiór docelowy](reports/dataset_target/report.md) |
| 5–10. Metody odwrotne, ML i benchmarki | Etapy 6, 7 (bez strojenia α/β i 3 seedów) i 8A działają. [Raport ANN na teście](reports/model_ai/metrics.json): model wyłącznie regresyjny (D-031), trafność liczby sił 63,4% przy progu 5 N, MAE wartości sił 37,1 N. [Porównanie 8 architektur z 3 seedami](reports/architecture_study/report.md) (D-032): powyżej ok. 20 tys. parametrów większa sieć nie daje wyraźnej poprawy. Kolejny krok to raport i benchmark klasycznych solverów Etapu 5. |
| 11. Aplikacja Streamlit | Strony: Modele AI (trening z hiperparametrami, wykresy uczenia i skuteczności, porównanie, biblioteka modeli), Inverse Analysis, Virtual Sensing, Kalkulator (D-027). Jedyny model AI to identyfikator obciążeń (D-030). Tryby 0–3 sprawdzone w przeglądarce. [Zrzuty ekranu](reports/app_screenshots/). |
| 12. Raport końcowy | Do wykonania po eksperymentach. |

## Uruchomienie aplikacji

Z katalogu projektu, w Pythonie ≥ 3.10 (sprawdzono na 3.12.10 pod Windows):

```powershell
python -m pip install -e ".[app,dev]"
python -m streamlit run app.py
```

Otwórz adres lokalny wypisany przez Streamlit. Strona startowa „Modele AI” pozwala zmieniać hiperparametry, trenować modele w tle, oglądać krzywe uczenia i skuteczność oraz zapisywać najlepsze modele w bibliotece (`artifacts/library/`) i przełączać model aktywny. Poniższy opis dotyczy strony „Kalkulator belki”. W panelu bocznym ustaw długość, szerokość i trzy wysokości belki w mm, wybierz materiał i wprowadź 1–3 siły w N z położeniami w mm od utwierdzenia. Wartości maksymalne i oba wykresy aktualizują się po zmianie parametrów. Pod wykresem geometrii można wybrać ugięcie, naprężenie lub moment i odczytać miejsce maksimum. Przekroczenie filtra fizycznego lub zakresu treningu wyświetla ostrzeżenie. Siła poza belką wymaga poprawienia współrzędnej.

Do samych obliczeń i testów wystarczy `python -m pip install -e ".[dev]"`. Opcjonalne zależności przyszłych etapów ML instaluje `python -m pip install -e ".[ml]"`. Przy pracy bez instalowania pakietu ustaw w PowerShell `$env:PYTHONPATH="src"`. Pytest korzysta z konfiguracji katalogu źródłowego w `pyproject.toml`.

## Wersja online i publikacja

Repozytorium: https://github.com/mACIEK0321/beam-inverse-identification. Aplikacja jest hostowana na Streamlit Community Cloud (D-028), więc do jej używania wystarczy przeglądarka i nie trzeba niczego instalować.

Szybkie wdrożenie: [Deploy na Streamlit Cloud](https://share.streamlit.io/deploy?repository=mACIEK0321/beam-inverse-identification&branch=main&mainModule=app.py). Ręcznie: zaloguj się kontem GitHub na https://share.streamlit.io, wybierz **Create app**, a potem **Deploy a public app from GitHub**. Wskaż repozytorium `beam-inverse-identification`, gałąź `main` i plik `app.py`, a w **Advanced settings** ustaw Python 3.12. Zależności serwer instaluje z `requirements.txt`. Po każdym `git push` do `main` aplikacja aktualizuje się sama.

Wersja online zawiera zbiory `data/` i modele bazowe z `artifacts/`.

### Wspólne modele zespołu

Przebiegi treningu, biblioteka modeli i wybór modelu aktywnego są wspólne dla całego zespołu. Zapisują się w prywatnym repozytorium [beam-inverse-identification-models](https://github.com/mACIEK0321/beam-inverse-identification-models) (D-029), więc nie znikają przy restarcie serwera. Stan połączenia widać w panelu bocznym aplikacji. Przycisk „Pobierz zmiany zespołu” pobiera modele zapisane przez innych od uruchomienia serwera.

Konfiguracja wymaga tokenu GitHub:

1. Na https://github.com/settings/personal-access-tokens/new utwórz token typu *fine-grained*. W *Repository access* wybierz tylko `beam-inverse-identification-models`. W *Permissions → Contents* ustaw *Read and write*.
2. W Streamlit Cloud otwórz *Settings → Secrets* aplikacji i wklej:

   ```toml
   MODEL_STORE_REPO = "mACIEK0321/beam-inverse-identification-models"
   MODEL_STORE_TOKEN = "github_pat_..."
   ```

3. Przy uruchomieniu lokalnym wklej te same dwie linie do `.streamlit/secrets.toml`. Ten plik jest w `.gitignore`. Wtedy także modele trenowane lokalnie trafiają do zespołu.

Jeśli panel boczny zgłasza, że token nie ma dostępu do repozytorium, sprawdź na GitHubie, czy w *Repository access* tokenu jest wybrane `beam-inverse-identification-models`.

Bez tych sekretów aplikacja działa jak wcześniej, z modelami zapisanymi tylko na danym komputerze lub serwerze.

## Odtworzenie danych i sprawdzeń

Poniższe polecenia tworzą nowy pilot i zbiór docelowy. Opcja `--out` pozwala wybrać inny katalog na kolejne uruchomienie. Przy przygotowywaniu podziału `--source` wskazuje katalog ukończonej generacji.

```powershell
python -m beam_project.data.generate --size pilot --out data/pilot_v2
python -m beam_project.data.split --source data/pilot_v2
python -m beam_project.data.generate --size target --out data/target_v2
python -m beam_project.data.split --source data/target_v2
python -m pytest -q
```

Pilotaż obejmuje 1 000 przypadków i 50 dodatkowych OOD. Zbiór docelowy obejmuje 28 000 przykładów treningowych, 6 000 walidacyjnych, 6 000 testowych i 2 000 OOD. Domena bazowa ma 10–250 N, pozycje 0,15–0,95 L i minimalny odstęp 0,12 L. Dla OOD zarezerwowano wysokość końca belki od 51,3 mm. W `data/sample/` znajduje się mały przykład formatu (100 + 5 OOD), wygenerowany z początkowych grup strumienia pilotażowego. Służy do sprawdzania integracji.

| Plik względem katalogu generacji | Zawartość |
|---|---|
| `cases.parquet`, `fields.npz` | Metadane przypadku i geometrii, parametry SI, ekstrema naprężenia i ugięcia. NPZ zawiera `case_id`, siatki, trzy pola, dwa czyste kanały oraz wektory `load_F`, `load_xi`, `load_mask` długości 3. Nieaktywne cele mają padding 0. |
| `prepared/cases.parquet` | Przypisanie każdego przypadku do train, val, test albo ood. Wiersze tablic i tabel łączy `case_id`. |
| `prepared/noise_scales.json`, `prepared/normalization.json` | RMS obu kanałów oraz średnie i odchylenia standardowe cech L, b, h0, h1, h2, E z treningu. |
| `prepared/{val,test,ood}_{0,1,2,3}.npz` | Zamrożone pomiary S8, maski, poziom szumu, seedy i identyfikatory. Indeks odpowiada kolejno 0%, 1%, 5% i 10% w domyślnej konfiguracji. Trening korzysta z `training_observation(..., epoch)`. |
| `prepared/report.md`, `distributions.png`, `summary.json` w tym samym katalogu | Rozkłady po filtrowaniu oraz porównanie domeny treningowej z OOD. |
| `run_metadata.json` w każdym katalogu wynikowym | Konfiguracja, seedy, wersje bibliotek i commit nadrzędnego repozytorium. |

Porównanie architektur (ok. 25 minut na 4-rdzeniowym CPU; gotowe treningi są pomijane):

```powershell
python -m beam_project.training.architecture_study
python -m beam_project.evaluation.architecture_report
```

Raporty z pierwszych etapów można odtworzyć poleceniami `python -m beam_project.evaluation.validate_forward` i `python -m beam_project.evaluation.identifiability_report`. Opis powtórzenia z zapisem do oddzielnych katalogów zawiera [audyt](reports/audyt_etapow_0_3.md).

## Layout

```text
configs/default.yaml        domain, filters, sensors, noise levels, seeds, training start values
src/beam_project/
  schemas.py                data contracts (BeamGeometry, Material, PointLoad, BeamCase, SensorLayout,
                            SensorObservation, BeamResponse, InversePrediction)
  config.py                 config loading/validation, seed streams, run metadata
  units.py                  SI <-> mm / MPa / µε (UI and reports only)
  physics/geometry.py       h(x), I(x) helpers, breakpoints, slenderness/taper
  physics/forward.py        forward solver (fast + reference), exact extrema, filters
  physics/sensors.py        layouts S3/S5/S8/S12 on 12 candidate positions, clean readings
  physics/identifiability.py Jacobian/SVD, alternative-configuration search
  data/noise.py             global-RMS noise scales, Gaussian noise, masks/failures
  data/generate.py          filtered case generator, keyed Parquet/NPZ export
  data/split.py             geometry splits, train scales, frozen observations
  inverse/parametrization.py ordered/spaced load-position parametrisations (solvers + ML)
  evaluation/validate_forward.py, evaluation/identifiability_report.py   report CLIs
  visualization/beam.py     beam sketch + field plots
tests/                      pytest suite
reports/                    generated reports (small, versioned)
data/, artifacts/           generated data and base checkpoints (versioned for the hosted app, D-028)
```

The final deliverable is a **web application** (stage 11); there are no notebooks — analyses are
reproducible CLI reports in `reports/` and views in the app (see DECISIONS.md D-020).

## Conventions (short)

SI inside the code; positive force and deflection downward; positive moment = top surface in
tension; stresses are *nominal* bending stresses. Missing sensor readings are `NaN` + mask 0.
Details and rationale in [DECISIONS.md](DECISIONS.md).
