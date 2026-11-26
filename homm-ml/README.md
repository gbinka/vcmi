# HoMM3 MMAI — trening AI bitewnego, gra w przeglądarce, deploy

Branch `homm-mmai-training` forka VCMI (baza: `smanolloff/vcmi` gałąź `mmai-ml`, commit `d5b2e438f`, VCMI 1.8.0 + MMAI v15).
Zawiera zmiany w silniku oraz cały kod/skrypty potrzebne do dalszego treningu i uruchomienia gry z wytrenowanymi modelami.
Rzeczy, których nie wolno/nie warto trzymać w Git (pliki HoMM3, modele `.onnx`, checkpointy, binarki), są w osobnym
**ZIP-ie z zasobami** (`homm-mmai-assets-*.zip`, tworzony przez `pack_assets_zip.sh`).

## Zawartość

| Ścieżka | Co to jest |
|---|---|
| `bootstrap.sh` | tworzy workspace (`HOMM_ROOT`) wokół tego repo: klonuje `vcmi-gym` (przypięty commit + `patches/`), linkuje kod, rozpakowuje ZIP z zasobami |
| `setup_env.sh` | izolowane środowisko `<workspace>/.env` (micromamba: cmake/boost/SDL2/onnxruntime…; Python 3.12 + PyTorch 2.11 cu128 + PyG; libsquish) — bez pakietów systemowych |
| `build_vcmi.sh` | konfiguracja + build VCMI (`ENABLE_ML/ENABLE_MMAI`, bez Discorda) i konektorów pybind11 `vcmi-gym` |
| `activate.sh` | aktywacja środowiska (`source <workspace>/activate.sh`) |
| `training/` | trening: `EHGT` (Entity-Hex Graph Transformer, async actor-learner, replay, liga) i bazowy `GENConv` DDP, eksport ONNX, turnieje/replaye (`simulate_battles.py`) |
| `package_client.sh` | przenośna paczka klienta Linux (`--with-assets`, `--model`, `--stage-only`) |
| `docker/` | obraz `homm-novnc`: gra + modele + noVNC (port 6080), `build.sh`, `deploy.sh`, `docker-compose.yml` |
| `pack_assets_zip.sh` | tworzy ZIP z zasobami z bieżącego workspace'u |
| `env/` | specyfikacja środowiska (`environment.yml`, `environment.lock.yml`, `requirements.txt`) |
| `docs/` | dokumentacja z sesji: setup, wyniki treningu i turniejów, plan, analiza VCMI |

## Zmiany w VCMI (C++)

- **Wybór modelu na ekranie bitwy** — dropdown „AI: … ▼” u góry pola walki (`client/battle/BattleWindow.cpp`,
  `config/widgets/mmaiModelSelector.json`, `lib/battle/BattleAIModelSelection.*`). Lista: domyślny z
  `mmai-settings.json`, wszystkie `Mods/mmai/models/*.onnx`, boty BattleAI/StupidAI/VIPBot/HARBot.
  Router MMAI (`AI/MMAI/BAI/router.cpp`) używa wybranego modelu od startu bitwy i podmienia go w trakcie walki
  (od następnego ruchu jednostki AI). Wybór trwa do restartu gry (buildy ML nie zapisują `settings.json`).
- **Zwykłe mapy w buildzie ML** — `ML::ServerPlugin` (losowe armie, pule bohaterów, statystyki) włącza się tylko
  gdy `VCMI_ML_SERVER_PLUGIN=1`, co ustawia `MLClient::init` (`mlclient-cli`, konektory `vcmi-gym`). Wcześniej
  każda zwykła mapa kończyła się błędem „Expected hero tempOwner 0 or 1”. `replayAllowed` wymuszane tylko z pluginem.
- **Bohaterowie wroga walczą modelem** — przy wyłączonym Nullkiller2 przygodowe AI to „EmptyAI”, które w bitwie
  zawsze się broniło. `CEmptyAdventureAI` deleguje bitwy do `settings ai/combatEnemyAI` (MMAI).
- Poprawka `HARBot` (`ReachabilityInfo::Parameters` — strona celu zamiast wroga).
- `Mods/mmai/config/mmai-settings.json` wskazuje na mistrza `homm_target_v15_best.onnx` (z ZIP-a).

## Szybki start na nowej maszynie (Linux x86_64)

```bash
git clone -b homm-mmai-training git@github.com:gbinka/vcmi.git ~/homm-src/vcmi
~/homm-src/vcmi/homm-ml/bootstrap.sh ~/homm /ścieżka/homm-mmai-assets-YYYYMMDD.zip
```

### A) Gra w przeglądarce (Docker, bez kompilacji)

```bash
PREBUILT=1 DOCKER_BUILD_HOST=local ~/homm/docker/build.sh
docker compose -f ~/homm/docker/docker-compose.yml up -d
# http://127.0.0.1:6091  (noVNC; port tylko na localhost)
```
Szybki test modelu: New Game → Single Scenario → **Battle Mode** → bohaterowie + jednostki → Begin → ✗ przy
wyniku szybkiej walki = powtórka z ręcznym sterowaniem i dropdownem modelu.

### B) Trening (Linux + GPU NVIDIA)

```bash
~/homm-src/vcmi/homm-ml/setup_env.sh ~/homm      # raz: ~15 GB (PyTorch CUDA)
~/homm-src/vcmi/homm-ml/build_vcmi.sh ~/homm     # VCMI + konektory
source ~/homm/activate.sh
$HOMM_ROOT/training/launch_train_target.sh       # EHGT, 3 GPU (2 learnery DDP + 1 aktor); --auto-resume
```
Szczegóły, profile, wyniki i komendy turniejów: `docs/TRAINING_HANDOFF_AND_RESULTS.md`, `training/README.md`.
Po treningu: `training/export_onnx.py` instaluje model w `Mods/mmai/models/` i `data/Saves/ai_models/`
(pojawi się automatycznie w dropdownie po przebudowie obrazu).

### C) Deploy na serwer z Dockerem

```bash
source ~/homm/activate.sh
DOCKER_BUILD_HOST=<host-ssh> ~/homm/docker/deploy.sh   # build lokalnie z kodu, obraz budowany na serwerze
```
Kontener publikuje noVNC tylko na `127.0.0.1:6091` — wystaw go przez własny reverse proxy z TLS
i uwierzytelnianiem (np. nginx + basic auth; obsługa websocketów pod ścieżką `/websockify`).
Kontener ma niski priorytet CPU (`cpu_shares 256`, limit 1,5 CPU / 3 GB), renderowanie programowe (bez llvmpipe),
20 FPS — ok. 45% jednego rdzenia w menu.

## Windows

- **Gra z MMAI i dropdownem: tak.** Upstream VCMI buduje MMAI na Windows (MSVC + conan, `vcmi-dependencies`
  dostarcza onnxruntime 1.18.1, `ENABLE_MMAI=ON` domyślnie). Nasze modele mają opset 18 / IR 8 — zgodne z ORT 1.18.
  Najprościej: w forku na GitHubie włącz Actions i uruchom ręcznie workflow „Daily Builds and Tests”
  (`workflow_dispatch`) na tym branchu — artefakty Windows zawierają instalator. Lokalnie: presety
  `windows-msvc-release` / `windows-msvc-ninja-release` + `conan` wg `docs/developers/Building_Windows.md`.
  Modele `.onnx` skopiuj do `Mods/mmai/models/` (i ustaw `combatEnemyAI/combatNeutralAI = MMAI`).
  Nie testowaliśmy jeszcze builda Windows z tymi zmianami.
- **Trening: nie natywnie.** `ENABLE_ML` (mlclient-cli, plugin serwera), konektory pybind11 `vcmi-gym` i skrypty
  są pisane pod Linuksa. Na Windows użyj **WSL2 (Ubuntu) + CUDA** i kroków z sekcji B.
