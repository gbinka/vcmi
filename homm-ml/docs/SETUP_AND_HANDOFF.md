# HoMM3 Battle AI — Dokumentacja środowiska, kompilacji i przekazania (Handoff)

Dokument opisuje wszystko, co zostało pobrane, skonfigurowane, skompilowane i zweryfikowane w katalogu `$HOMM_ROOT/`, aby kolejny agent AI mógł bez powtarzania analizy od razu kontynuować prace nad treningiem AI bitewnego (styl AlphaGo / Gumbel Stochastic MuZero).

---

## 1. Maszyna i zasoby sprzętowe

- **OS:** Ubuntu 26.04.1 LTS (Resolute Raccoon), jądro `Linux 7.0.0-43-generic`, `x86_64`
- **CPU:** AMD Ryzen Threadripper PRO 3945WX 12-Cores (**24 wątki**)
- **RAM:** 123 GiB (+ 8 GiB swap)
- **GPU:** **3× NVIDIA GeForce RTX 3090 (24 576 MiB VRAM każda = 72 GB VRAM łącznie)**
- **Sterownik NVIDIA / CUDA:** Driver `595.91.07`, systemowy `nvcc` `12.4.131`
- **Uwaga o dostępności VRAM:** Podczas testu alokacji tensora na `cuda:0` w tej sesji wszystkie 3 karty miały zajęte ~23 980 MiB VRAM (~147–151 MiB wolne) przez inne procesy działające na maszynie. **Przed uruchomieniem treningu na GPU** należy sprawdzić `nvidia-smi` i w razie potrzeby zwolnić VRAM lub wskazać wolne GPU przez `CUDA_VISIBLE_DEVICES`.

---

## 2. Struktura katalogów w `$HOMM_ROOT/`

```text
$HOMM_ROOT/
├── activate.sh                 # Skrypt aktywacji izolowanego środowiska (.env)
├── ai_bitwa_plan_startowy.md   # Główny plan projektu AI
├── vcmi_analiza.md             # Analiza VCMI i zasobów gry
├── SETUP_AND_HANDOFF.md        # Ten dokument
├── Data/                       # Oryginalne zasoby HoMM3 (861 MB)
├── Maps/                       # Oryginalne mapy HoMM3 (5 MB) + symlink gym -> vcmi-gym/maps/gym
├── Mp3/                        # Muzyka HoMM3 (76 MB)
├── .env/                       # Izolowane środowisko micromamba + uv (C++ deps + Python 3.12 + PyTorch CUDA)
├── .devcontainer/              # Opcjonalny Dockerfile + devcontainer.json (pod Dockera/VS Code)
├── vcmi-gym/                   # Klon https://github.com/smanolloff/vcmi-gym.git
│   ├── data -> vcmi/data       # Symlink wymagany przy uruchamianiu z katalogu vcmi-gym/
│   ├── vcmi/                   # Submoduł smanolloff/vcmi (gałąź treningowa mmai-ml, commit d5b2e438f)
│   │   ├── data/               # Zawiera config/, Saves/ oraz symlinki Data, Maps, Mp3
│   │   └── rel/                # Skompilowane binaria VCMI (Release + Ninja + ccache)
│   └── vcmi_gym/connectors/rel/# Skompilowane moduły pybind11 (.so)
└── homm3-decomp/               # Płytki klon (--depth 1) https://github.com/sushi-shi/homm3-decomp.git (CC0)
```

### Dowiązania symboliczne zasobów gry
Aby zarówno binaria VCMI, jak i `vcmi-gym` widziały zasoby `Data/`, `Maps/`, `Mp3/` oraz mapy treningowe `gym/*.vmap`:
- `~/.local/share/vcmi/{Data,Maps,Mp3}` → `$HOMM_ROOT/{Data,Maps,Mp3}`
- `$HOMM_ROOT/Maps/gym` → `$HOMM_ROOT/vcmi-gym/maps/gym`
- `$HOMM_ROOT/vcmi-gym/vcmi/data/{Data,Maps,Mp3}` → `$HOMM_ROOT/{Data,Maps,Mp3}`
- `$HOMM_ROOT/vcmi-gym/data` → `$HOMM_ROOT/vcmi-gym/vcmi/data`
- `$HOMM_ROOT/vcmi-gym/vcmi/rel/bin/data` → `$HOMM_ROOT/vcmi-gym/vcmi/data` (utworzone przez CMake)

*(Z kopii źródłowej celowo pominięto `homm3.7z` i `lubuntu.vdi`, ponieważ to stary obraz VM z 2019 r.)*

---

## 3. Izolowane środowisko (`.env/`) — zero pakietów instalowanych w systemie

Na tej maszynie nie ma Dockera, Podmana ani LXD, a użytkownik nie chciał instalować pakietów `-dev` przez `sudo apt` w systemie gospodarza. Cały toolchain C++ i środowisko Pythona zostały zainstalowane w `$HOMM_ROOT/.env` przy użyciu `micromamba` (`2.8.1`) oraz `uv`.

### Aktywacja środowiska (obowiązkowa przed każdą kompilacją lub skryptem)
```bash
source $HOMM_ROOT/activate.sh
```
Skrypt `activate.sh` ustawia:
- aktywację `micromamba` dla `$HOMM_ROOT/.env`
- `ONNXRUNTIME_ROOT=$HOMM_ROOT/.env`
- `CMAKE_PREFIX_PATH=$HOMM_ROOT/.env`
- `LD_LIBRARY_PATH=$HOMM_ROOT/.env/lib:${LD_LIBRARY_PATH:-}`

### Zainstalowane pakiety w `.env`
- **C++ / Build (`conda-forge`):** `cmake 3.31.8`, `ninja 1.13.2`, `ccache 4.14.3`, `pkg-config`, `libboost-devel 1.92.0`, `zlib 1.3.2`, `tbb-devel 2023.2.0`, `luajit 2.1`, `sqlite 3.54.1`, `libiconv 1.18`, `xz 5.8.3`, `sdl2 2.32.56`, `sdl2_image 2.8.12`, `sdl2_ttf 2.24.0`, `sdl2_mixer 2.6.3`, `libcurl 8.23.0`, `minizip 4.2.2`, `onnxruntime-cpp 1.32.0`.
- **Zbudowane ręcznie ze źródeł do `.env`:** `libsquish 1.15` (`libsquish.a` + `squish.h`, skompilowane z `-DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON`, aby uniknąć błędu linkowania `GOMP_parallel` przy statycznym linkowaniu do `vcmiclient` i `mlclient-cli`).
- **Python (`3.12.16`) + ML (`uv pip install`):**
  - `torch==2.11.0+cu128`
  - `torch-geometric==2.8.1`
  - `torch-scatter==2.1.2+pt211cu128`
  - `onnxruntime==1.32.0`, `onnx==1.23.2`, `onnxscript==0.7.2`
  - `gymnasium==1.4.0`
  - `wandb==0.31.2`, `pygit2==1.21.0`, `boto3==1.44.11`, `numpy==2.5.5`

*(W katalogu `$HOMM_ROOT/.devcontainer/` zapisano też `Dockerfile` i `devcontainer.json` na wypadek przeniesienia projektu na maszynę z Dockerem / VS Code Dev Containers).*

---

## 4. Kompilacja VCMI i konektorów `pybind11` (jak przebudowywać po zmianach w C++)

### 4.1. Kompilacja silnika VCMI (`vcmi-gym/vcmi/rel`)
Konfiguracja CMake została wygenerowana z kluczowymi flagami dla środowiska izolowanego:
- `-DENABLE_ML=ON -DENABLE_MMAI=ON` — włącza `libmlclient.so`, `mlclient-cli` oraz `MMAI`
- `-DENABLE_CLIENT=ON` — wymagane przez `ML/CMakeLists.txt` (linkuje `vcmiclientcommon`)
- `-DENABLE_DISCORD=OFF` — **KRYTYCZNE**: z `ENABLE_DISCORD=ON` konektor Pythona segfaultuje w `Discord::setPlayingStatus` z `CServerHandler::startGameplay`, ponieważ Discord RPC nie jest inicjalizowany w trybie konektora
- `-DENABLE_VIDEO=OFF -DENABLE_LAUNCHER=OFF -DENABLE_EDITOR=OFF -DENABLE_TRANSLATIONS=OFF -DENABLE_NULLKILLER2_AI=OFF` — wyłącza zbędne zależności (ffmpeg, Qt)

Komendy do ponownej konfiguracji / przebudowy VCMI:
```bash
source $HOMM_ROOT/activate.sh

# Konfiguracja (już wykonana; powtarzać tylko po zmianie CMakeLists.txt):
cmake -S $HOMM_ROOT/vcmi-gym/vcmi \
      -B $HOMM_ROOT/vcmi-gym/vcmi/rel \
      -G Ninja -Wno-dev \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=$HOMM_ROOT/.env \
      -DENABLE_CCACHE=ON \
      -DENABLE_NULLKILLER2_AI=OFF \
      -DENABLE_LAUNCHER=OFF \
      -DENABLE_EDITOR=OFF \
      -DENABLE_TRANSLATIONS=OFF \
      -DENABLE_VIDEO=OFF \
      -DENABLE_DISCORD=OFF \
      -DENABLE_CLIENT=ON \
      -DENABLE_ML=ON \
      -DENABLE_MMAI=ON \
      -DONNXRUNTIME_ROOT=$HOMM_ROOT/.env

# Szybka inkrementalna kompilacja (z ccache):
cmake --build $HOMM_ROOT/vcmi-gym/vcmi/rel -- -j$(nproc)
```

Zbudowane artefakty w `vcmi-gym/vcmi/rel/bin/`:
- `libvcmi.so`, `libmlclient.so`, `libmlserverplugin.so`, `mlclient-cli`, `vcmiclient`, `vcmiserver`.

### 4.2. Kompilacja konektorów `pybind11` (`vcmi-gym/vcmi_gym/connectors/rel`)
Po każdej zmianie w `AI/MMAI/schema/` lub `vcmi_gym/connectors/`:
```bash
source $HOMM_ROOT/activate.sh
cd $HOMM_ROOT/vcmi-gym
make vastai-build-connector
```
Buduje `connector_v15.so`, `exporter_v15.so`, `connector_v13.so`, `exporter_v13.so`.
**Uwaga z planu:** Nie uruchamiać `make edge-typos`, jeśli trenujemy nowe modele od zera.

---

## 5. Co zostało już zweryfikowane (Smoke testy)

1. **CLI VCMI (`mlclient-cli`):**
   - `./mlclient-cli --headless --map gym/A1.vmap --max-battles 1 --left-ai VIPBot --right-ai StupidAI` → `EXIT=0`
   - `./mlclient-cli --headless --map gym/A1.vmap --max-battles 1 --left-ai MMAI_USER --right-ai StupidAI` → `EXIT=0`
2. **Środowisko RL Python (`VcmiEnv` v15):**
   - `VcmiEnv(mapname='gym/A1.vmap', role='attacker', opponent='BattleAI', max_steps=50)`
   - `env.reset()` zwraca słownik z kluczami `['nodes', 'edges', 'active_action_ids']`, gdzie węzły to `['Global', 'Player', 'Unit', 'Hex', 'Action']`.
   - Wykonano kroki `env.step(act)` (legalne akcje z `obs['active_action_ids']`) do końca bitwy (`battle_1 ended at step 4, rew=-1502.0`), a następnie kolejny `env.reset()` rozpoczął następną bitwę poprawnie.
   - **Znana uwaga dotycząca zamykania:** Wywołanie `env.close()` przy zamykaniu procesu potrafi rzucić `SIGSEGV` (kod 139) podczas niszczenia wątku konektora — jest to znana cecha `ThreadConnector` opisana w `vcmi-gym/rl/v15/issues.txt`. Dlatego w treningu docelowym środowiska powinny działać jako izolowane procesy potomne (z watchdogiem).
3. **PyTorch / PyG:**
   - `torch 2.11.0+cu128` wykrywa `cuda: True` i wszystkie 3 karty `NVIDIA GeForce RTX 3090`.
   - `torch_geometric 2.8.1` i `torch_scatter 2.1.2+pt211cu128` importują się poprawnie.

---

## 6. Od czego zacząć w kolejnej sesji (Next Steps)

1. **Przeczytaj plany i kontekst:**
   - `$HOMM_ROOT/ai_bitwa_plan_startowy.md` (szczególnie sekcje 2, 4, 5, 7, 8, 9 — pułapki VRAM w `v15`, `BF16`, wycięcie gęstych krawędzi, brak S3, izolowane procesy workerów).
   - `$HOMM_ROOT/vcmi-gym/rl/v15/config.py`, `dna_gnn.py`, `dual_vec_env.py`, `issues.txt`.
2. **Sprawdź wolny VRAM na GPU:**
   ```bash
   nvidia-smi
   ```
   Upewnij się, które karty RTX 3090 są wolne (lub zwolnij je z użytkownikiem), zanim odpalisz trening.
3. **Krok 1 (Benchmark CPU i smoke-test treningu `v15`):**
   - Aktywuj środowisko: `source $HOMM_ROOT/activate.sh`
   - Zmierz throughput `VcmiEnv` / `DualVecEnv` na 24 wątkach CPU.
   - Dostosuj `rl/v15/config.py` (lokalne checkpointy zamiast S3, `BF16` bez `GradScaler`, `ignored_edges` dla `BecomesMeleeTargetAfter`/`BecomesShootTargetAfter`, bezpieczny minibatch `64–128`).
   - Odpal krótki trening `dna_gnn.py`, wyeksportuj `.onnx` przez `rl/v15/export.py` i zweryfikuj ładowanie w `mlclient-cli` (`--left-ai MMAI_MODEL --left-model ...`).
4. **Krok 2 (Rozwój w stronę AlphaGo / MuZero):**
   - Rozszerzenie `AI/MMAI/schema/v15` i `BAI_v15.cpp` o czary bohatera/stworzeń oraz fazę taktyki.
   - Budowa lżejszego Graph Transformera (bez eksplozji krawędzi akcji) i wdrożenie **Gumbel Stochastic MuZero** w ukrytej przestrzeni wektorowej (z wykorzystaniem wzorów z `homm3-decomp/`).
