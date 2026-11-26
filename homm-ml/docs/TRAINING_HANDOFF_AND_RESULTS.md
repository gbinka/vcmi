# HoMM3 Battle AI — Dokumentacja Treningu, Architektury `EHGT` i Wyników (Handoff po Sesji Treningowej)

Dokument stanowi kompletny zapis stanu projektu po zaprojektowaniu, wdrożeniu i przeprowadzeniu treningów modelu AI bitewnego dla **Heroes of Might and Magic III (VCMI `MMAI v15`)** w dniach **25–26.11.2026**. Zawiera wszystkie ścieżki, wyniki, poprawki w C++, szczegóły architektury oraz gotowe komendy pozwalające wznowić pracę po restarcie serwera lub utracie sesji czatu.

*(Dokument uzupełnia wcześniejszy opis kompilacji środowiska z pliku `SETUP_AND_HANDOFF.md`).*

---

## 1. Podsumowanie wytrenowanych modeli i wyników

Przeprowadzono dwa pełne przebiegi treningowe na lokalnej maszynie (**AMD Threadripper PRO 3945WX 12C/24T + 123 GiB RAM + 3× NVIDIA RTX 3090 24 GB**):

### A. Model docelowy: `Entity-Hex Graph Transformer (EHGT)` — 11,7 h @ 190 W
- **Katalog przebiegu:** `$HOMM_ROOT/checkpoints/target_ehgt_v15_12h/`
- **Architektura:** `DNAEHGTModel` (`model_policy` + `model_value`, łącznie **`22 973 956` parametrów**; sama sieć polityki w ONNX waży `45 MB` w FP32 i gra obiema stronami pola bitwy: `MMAI::Schema::Side::BOTH = 2`).
- **Przerobione dane (`42 009 s` ≈ `11,7 h`):**
  - **`1 700` rolloutów = `6 963 200` świeżych kroków decyzyjnych = `249 535` pełnych bitew HoMM3**,
  - plus ok. **`6 000 000` dodatkowych kroków gradientowych** z pierścieniowego bufora powtórek w pamięci RAM (`49 152` stanów).
- **Stabilność sprzętowa:** limit mocy `190 W` na kartę (`realny pobór 127–186 W`, temperatury `59–68°C`), płaskie `8,11 GB` zarezerwowanego VRAM (`szczyt 7,76 GB`), płaskie `8,85 GB` RSS procesu uczącego (`0,00 GB` dryfu przez 11,7 h), `119` automatycznych restartów pojedynczych workerów C++ przez watchdog bez ani jednej przerwy w treningu.
- **Jakość krytyka (`explained_var`):** **`0,9415` (`94,15%` wyjaśnionej wariancji zwrotów)**.
- **Latencja inferencji ONNX CPU (`v15`):** **`~32,7 ms / ruch`** (ponad 2× szybciej niż mniejszy `GENConv GNN`).

### B. Model bazowy (weryfikacyjny): `GENConv GNN` — 2,0 h @ 240 W
- **Katalog przebiegu:** `$HOMM_ROOT/checkpoints/simple_v15_3gpu/`
- **Architektura:** `DNAModel` oparty o 3-warstwowy heterogeniczny `GENConv` (`9 322 540` parametrów).
- **Przerobione dane (`7 214 s` ≈ `2,0 h`):** `168` rolloutów = `516 096` kroków = `17 464` bitew (`latencja ONNX: 68,5 ms`).

### C. Wyniki Wielkiego Turnieju na identycznych, lustrzanych armiach (`--mirror-armies`, 50% Atak / 50% Obrona, po 100 bitew na każdego rywala na `gym/ml-eval.vmap`)

| Przeciwnik (`--mirror-armies`) | Losowy (`0` kr.) | Bazowy `GENConv` (`2,0 h`, `516k`) | `EHGT best` (`r1255`, `8,4 h`) | **Mistrz: `EHGT final` (`r1700`, `11,7 h`)** | Statystyki szczegółowe `EHGT final` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`StupidAI`** | `0,00%` | `53,75%` | `84,00%` | **`81,00%`** | `Att: 87,23%`, `Def: 75,47%`, `NetVal: +132,2` |
| **`HARBot`** *(skrypt hit-and-run)* | `0,00%` | `30,00%` | `68,00%` | **`77,00%`** | `Att: 73,33%`, `Def: 78,57%`, `NetVal: +109,5` |
| **`VIPBot`** *(skrypt defensywny)* | `0,00%` | `45,00%` | `71,00%` | **`75,00%`** | `Att: 72,55%`, `Def: 77,55%`, `NetVal: +103,8` |
| **`BattleAI`** *(domyślne AI VCMI)* | `0,00%` | `25,00%` | `55,00%` | **`57,00%`** | **`Att: 61,70%`, `Def: 52,83%`, `NetVal: +20,7`** |
| *Średnia przeciwko 4 botom VCMI* | *`0,00%`* | *`38,44%`* | *`69,50%`* | ***`72,50%`*** | ***Dodatni bilans armii z każdym botem (`+91,6`)*** |
| **Własny `GENConv` 2h (`homm_simple_v15_best.onnx`)** | — | *`50,00%`* | `85,00%` | **`90,00%`** | **`Att: 97,92%`, `Def: 82,69%`, `NetVal: +141,6`** |
| **Oficjalny `vcmi-gym v2.1` (`pdpspars` + `zvyspars`)** | `0,00%` | — | `12,00%` | **`13,00%`** | `Att: 17,78%`, `Def: 9,09%`, `NetVal: -123,0` |
| **Średnia w całym turnieju (600 bitew)** | — | — | `62,50%` | **`65,50%`** | Wybrany i zainstalowany jako model produkcyjny |

---

## 2. Mapa kluczowych plików, checkpointów i modeli ONNX

### Kod źródłowy pakietu treningowego (`$HOMM_ROOT/training/`)
- `ehgt_model.py` — architektura **Entity-Hex Graph Transformer (`EHGTModel`, `DNAEHGTModel`, `PPOEHGTModel`)** oraz kompatybilny z C++ wrapper ONNX opset 18 **`ExportableEHGTModel`**.
- `async_collector.py` — asynchroniczny serwer aktorów (**`actor_collector_main` + `AsyncCollectorClient`**): zarządza pulą `30` procesów C++ VCMI na kolektor (`60` łącznie), dynamicznie grupuje gotowe areny co `~2,5 ms` bez bariery *lockstep*, liczy dokładne GAE($\lambda$) na ciągłych 64-krokowych wycinkach i przesyła segmenty oraz wagi przez stałe pierścienie POSIX `SharedMemory` (zero `pickle`, zero wycieków deskryptorów plików).
- `replay_buffer.py` — pierścieniowy bufor doświadczeń w RAM (`GraphReplayBuffer`, pojemność `24 576` grafów/rangę = `49 152` globalnie, przejmowanie własności w czasie `O(1)` bez klonowania tensorów).
- `train_async.py` / `run_train_async.py` — główny trener **Async Actor-Learner + Dual-Clip PPO (`c=3.0`) + PPG KL-Distillation + Elastic Value Replay + Self-Play League** (`run_train_async.py` to czysty punkt wejścia bez importów PyTorch na poziomie modułu, dzięki czemu procesy `spawn` workerów C++ ważą ~250–350 MB RSS zamiast >1 GB).
- `config.py` — profile sprzętowe (`3gpu_target_12h`, `cpu_ehgt_smoke`, `3gpu_simple`, `cpu_smoke`), filtr `IGNORED_EDGES_EHGT_V15` (zostawia dokładnie 18 relacji używanych przez `EHGT`, redukując rozmiar grafu o ~36%) oraz konfiguracja 30-workerowej ligi przeciwników.
- `persistence.py` — atomowy system checkpointów odporny na utratę zasilania (`.tmp` + `os.fsync(fd)` + `os.replace()` + `os.fsync(dir_fd)`), sloty `rolling_0`, `rolling_1`, kamienie milowe `milestone_*`, `best`, `final` i automatyczny fallback przy `--auto-resume`.
- `export_onnx.py` — eksporter i weryfikator parzystości numerycznej ONNX (`atol=1e-4` względem PyTorch) obsługujący zarówno `arch="ehgt"`, jak i `arch="gnn"`.
- `simulate_battles.py` — symulator bitew: tryby `benchmark` (obsługuje też `--mirror-armies` i parę oficjalnych modeli `vcmi_gym_v21` / `vcmi_gym_v10`), `replay` (zapis planszy ANSI tura po turze) oraz `vcmi-cli` (natywne wywołanie `mlclient-cli --headless`).
- `launch_train_target.sh` — skrypt startowy z 30-minutowym strażnikiem dostępności VRAM (`>= 12 000 MiB` wolnego na każdej karcie) i automatycznym `--auto-resume`.
- `worker_proc.py` / `worker_venv.py` / `train_ddp.py` / `run_train.py` / `launch_train_3gpu.sh` — moduły workerów C++ oraz synchronicznego trenera bazowego 3-GPU DDP.

### Checkpointy i zainstalowane modele ONNX
- **Mistrzowski model produkcyjny (`EHGT final`, `r1700`):**
  - Pełny stan do wznowienia treningu (wagi + stan `AdamW` + liczniki): `$HOMM_ROOT/checkpoints/target_ehgt_v15_12h/checkpoints/final/checkpoint.pt`
  - Same wagi PyTorch: `$HOMM_ROOT/checkpoints/target_ehgt_v15_12h/checkpoints/final/model_weights.pt`
  - Plik ONNX w katalogu runu: `$HOMM_ROOT/checkpoints/target_ehgt_v15_12h/champion_model.onnx` (oraz `final_model.onnx`)
  - Zainstalowany w VCMI dla GUI (`mmai-settings.json` wskazuje na ten plik dla obu stron!): `$HOMM_ROOT/vcmi-gym/vcmi/Mods/mmai/models/homm_target_v15_best.onnx`
  - Zainstalowany w VCMI dla CLI (`mlclient-cli` / `VcmiEnv` `MMAI_MODEL`): `$HOMM_ROOT/vcmi-gym/vcmi/data/Saves/ai_models/homm_target_v15_best.onnx` (klucz zasobu VCMI: **`SAVES/ai_models/homm_target_v15_best.onnx`**)
- **Pobrane oficjalne modele `vcmi-gym` (do porównań):**
  - Katalog źródłowy: `$HOMM_ROOT/models/vcmi_gym_official/` (skopiowane też do `vcmi/data/Saves/ai_models/`)
  - Wydanie `v2.1` (schemat `v15` GNN): `attacker-pdpspars-202610132318.onnx` (`side=0`) oraz `defender-zvyspars-202610152155.onnx` (`side=1`)
  - Wydanie `v1.0` (schemat `v13`): `attacker-nkjrmrsq-202509291846.onnx` (`side=0`) oraz `defender-tukbajrv-202509241418.onnx` (`side=1`)

---

## 3. Krytyczne ustalenia techniczne i poprawki w C++ (Ważne przy dalszych pracach!)

1. **Naprawiony błąd w silniku C++ VCMI (`HARBot.cpp`):**
   - W pliku `$HOMM_ROOT/vcmi-gym/vcmi/AI/MMAI/BAI/scripted/HARBot.cpp` (linia 173) konstruktor `ReachabilityInfo::Parameters` otrzymywał błędnie `enemy->unitSide()` zamiast `target->unitSide()`, co powodowało wyjątek C++ `CBattleInfoEssentials::battleGetAllObstacles called with invalid parameters!`. Poprawiono i przekompilowano `libvcmi.so`, `libmlclient.so` oraz `connector_v15.so`.
2. **Naprawiony opcjonalny import w `vcmi-gym/rl/v15/util/wandb.py`:**
   - Zabezpieczono `import vastai_sdk` blokiem `try ... except ImportError`, żeby moduły pomocnicze `vcmi-gym` działały bez pakietu Vast.ai.
3. **Dlaczego modele ONNX dla `mlclient-cli` i `MMAI_MODEL` ładujemy przez `SAVES/ai_models/...`:**
   - W kompilacji *single-directory* (`vcmi/rel/bin/data`) system plików VCMI (`Filesystem.cpp`) montuje prefiks `CONFIG/` dwukrotnie (`loaders.size() == 2`), co wywołuje błąd `Bad torch model path`. Katalog `vcmi/data/Saves/` (prefiks `SAVES/`) jest montowany dokładnie raz (`loaders.size() == 1`). Nie należy również tworzyć duplikatu symlinku `~/.local/share/vcmi/Mods`.
4. **Ograniczenia `HARBot` i banków stworzeń w generatorze armii VCMI:**
   - Arena z `creature_bank_chance=100` wymaga `swap_sides=0` oraz `role="defender"`, a otwarte pole z `HARBot` wymaga `random_army_value_min >= 10000` i `random_army_target_var=30`. Sporadyczne wyjątki brzegowe C++ (~1 na 2 000 bitew) są bezpiecznie przechwytywane i restartowane przez watchdog w `async_collector.py` / `worker_venv.py`.
5. **Współdzielenie maszyny z innymi procesami (`VLLM`):**
   - Na serwerze okresowo działają procesy `VLLM`, które rezerwują VRAM oraz własne duże bufory `/dev/shm/psm_*` (161–241 MB). **Nigdy nie wykonuj `rm /dev/shm/psm_*` w ciemno** bez sprawdzenia `lsof /dev/shm/psm_*`.

---

## 4. Gotowe komendy po restarcie komputera

### Krok 0: Ustawienie cichego limitu mocy GPU (`190 W`) po restarcie hosta (opcjonalnie, wymaga `sudo`)
```bash
sudo nvidia-smi -pl 190
```

### Krok 1: Aktywacja izolowanego środowiska
```bash
source $HOMM_ROOT/activate.sh
cd $HOMM_ROOT
export PYTHONPATH="$HOMM_ROOT:$HOMM_ROOT/vcmi-gym"
```

### Krok 2: Kontynuacja / dotrenowanie modelu docelowego od `6,96 mln` kroków (np. o kolejne 11,7 h -> `--max-seconds 84000`)
*(Uwaga: jeśli `global_second` w checkpoincie wynosi już `42009`, aby trenować kolejną sesję w tym samym katalogu, podaj większy łączny limit `--max-seconds`, np. `84000` dla łącznych ~23,3 h; dobrze też zwiększyć `min_learning_rate` lub dodać Cosine Warm Restart przy długim dotrenowywaniu).*
```bash
$HOMM_ROOT/training/launch_train_target.sh \
    $HOMM_ROOT/checkpoints/target_ehgt_v15_12h \
    --max-seconds 84000
```

### Krok 3: Uruchomienie sprawiedliwego turnieju (`--mirror-armies`) przeciwko wszystkim botom i `vcmi-gym v2.1`
```bash
python3 $HOMM_ROOT/training/simulate_battles.py \
    --mode benchmark \
    --config $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/config.json \
    --weights $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/checkpoints/final/model_weights.pt \
    --opponents "StupidAI,VIPBot,HARBot,BattleAI,SAVES/ai_models/homm_simple_v15_best.onnx,vcmi_gym_v21" \
    --mirror-armies \
    --episodes 100 \
    --num-envs 12
```

### Krok 4: Zapis wizualnej powtórki bitwy tura po turze (ANSI) lub test w natywnym C++ `mlclient-cli`
```bash
# Powtórka ANSI w terminalu / do pliku:
python3 $HOMM_ROOT/training/simulate_battles.py \
    --mode replay \
    --config $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/config.json \
    --weights $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/checkpoints/final/model_weights.pt \
    --opponents BattleAI \
    --mirror-armies \
    --episodes 2 \
    --replay-out $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/replay_manual.txt

# Natywny silnik C++ VCMI + ONNX Runtime:
python3 $HOMM_ROOT/training/simulate_battles.py \
    --mode vcmi-cli \
    --onnx-model SAVES/ai_models/homm_target_v15_best.onnx \
    --opponents BattleAI \
    --episodes 10
```

---

## 5. Rekomendowany plan kolejnego etapu (jak przebić również wielodniowe modele `vcmi-gym v2.1`)

1. **Liga *Prioritized Fictitious Self-Play (PFSP)* + *Cosine Warm Restarts*:** zwiększenie odsetka workerów *Self-Play* z `20%` do `50–60%` (z pulą 6–8 historycznych kamieni milowych ważonych prawdopodobieństwem przegranej `1 - winrate`) oraz cykliczne wznawianie `learning_rate` (`1,2e-4 -> 2e-5`) na kolejne 20–30 h.
2. **Drzewo przeszukiwania w czasie gry (*Gumbel AlphaZero / 1-2 ply Tactical Search*):** wykorzystanie bardzo dobrze skalibrowanej głowy wartości (`explained_var = 0,94`) do symulacji kilku najbardziej obiecujących ruchów w przód.
3. **Rozszerzenie schematu `MMAI` w C++ o rzucanie czarów i fazę rozstawienia taktycznego.**
