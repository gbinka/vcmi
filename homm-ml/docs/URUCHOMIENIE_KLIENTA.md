# Udostępnianie gry VCMI 1.8.0 + AI (`MMAI` ONNX) na komputer z monitorem

Dokument zbiera porównanie metod uruchomienia gry na zdalnym komputerze z monitorem oraz instrukcję budowania i używania przenośnej paczki klienta (`package_client.sh`).

---

## 1. Porównanie metod udostępnienia gry z serwera treningowego

| Metoda | Płynność / FPS | Dźwięk | Wymagania na serwerze | Uwagi |
|---|---|---|---|---|
| **Paczka przenośna na komputerze z monitorem (`package_client.sh`)** | **60+ FPS (natywnie)** | **Tak** | Brak (działa lokalnie na PC z monitorem) | **Najlepsza opcja** dla Linuxa `x86_64`. Model ONNX działa na CPU; paczka ma też fallback `glibc` dla starszych dystrybucji (np. Ubuntu 22.04/24.04). |
| **`TigerVNC` (+ opcjonalnie `noVNC`)** | Dobra w turówce | Brak (domyślnie) | `tigervnc-standalone-server` (dostępny w `apt`) | Najszybsze rozwiązanie bez kopiowania binarek na inny OS (działa w trybie software SDL2 na CPU, nie zajmuje VRAM z 3× RTX 3090). |
| **`Sunshine` + `Moonlight`** | **60 FPS** | **Tak** | Headless Xorg + Sunshine + wirtualny sink audio | Najlepsze strumieniowanie wideo (sprzętowe kodowanie NVENC na RTX 3090), ale zajmuje ~100–300 MB VRAM i wymaga konfiguracji Xorg. |
| **`ssh -X` / `ssh -YC`** | Niska (często kilka FPS, rwie) | **Brak** | Już działa (`X11Forwarding yes`, `xauth`) | Nadaje się tylko do szybkiego testu „czy okno wstaje” z `SDL_RENDER_DRIVER=software`; do normalnego grania zbyt duże opóźnienia protokołu X11. |

> **Ważna uwaga o wersji VCMI:** W `$HOMM_ROOT/vcmi-gym/vcmi` skompilowana jest gałąź **VCMI 1.8.0 (`mmai-ml`)** ze schematem **MMAI v15**. Nie jest ona zgodna w multiplayerze ani pod kątem schematu modelu z wcześniejszą instalacją **VCMI 1.7.5 Flatpak** opisaną w `vcmi_analiza.md`.

---

## 2. Budowanie przenośnej paczki (`package_client.sh`)

Skrypt `$HOMM_ROOT/package_client.sh` tworzy przenośne archiwum `.tar.gz` dla Linuxa `x86_64`, zawierające:
- binarki `.vcmiclient.bin`, `.vcmiserver.bin`, `.mlclient-cli.bin`,
- wszystkie wymagane biblioteki `.so` z `vcmi-gym/vcmi/rel/bin/` oraz `.env/lib/` (m.in. `libSDL2-2.0.so.0`, `libSDL3.so.0`, `libonnxruntime.so.1`, Boost, TBB, LuaJIT, ICU),
- zapasowe biblioteki `glibc/` (z Ubuntu 26.04 / `glibc 2.43`) — wrapper `_exec_vcmi.sh` wykrywa starsze `glibc` na maszynie docelowej i automatycznie uruchamia klienta oraz proces potomny `vcmiserver` przez `glibc/ld-linux-x86-64.so.2`,
- katalogi `config/`, `scripts/`, `Mods/` (w tym `mmai`), `Maps/gym/` oraz gotowe skrypty `play.sh` i `watch_ai_battle.sh`.

### Wariant A — paczka „lite” (~117 MB, domyślna)
Nie kopiuje `Data/` (861 MB) ani `Mp3/` (76 MB) — użyteczna, gdy docelowy komputer ma już zasoby HoMM3 (np. w `~/.local/share/vcmi`, `~/.var/app/eu.vcmi.VCMI/data/vcmi` lub `<katalog-HoMM3>`):

```bash
cd $HOMM_ROOT
./package_client.sh
```

Jeśli chcesz spakować najnowszy model docelowy (np. `homm_target_v15_best.onnx` zamiast domyślnego `homm_simple_v15_best.onnx`), wskaż go przez `--model`:

```bash
./package_client.sh --model $HOMM_ROOT/vcmi-gym/vcmi/Mods/mmai/models/homm_target_v15_best.onnx
```

### Wariant B — paczka „full” (~1 GB, w pełni samowystarczalna)
Dołącza `Data/`, pełny katalog `Maps/` oraz `Mp3/` — działa na dowolnym Linuxie `x86_64` bez posiadania lokalnych plików gry:

```bash
cd $HOMM_ROOT
./package_client.sh --with-assets --model $HOMM_ROOT/vcmi-gym/vcmi/Mods/mmai/models/homm_target_v15_best.onnx
```

Gotowe archiwa trafiają do `$HOMM_ROOT/dist/`.

---

## 3. Kopiowanie i uruchamianie na komputerze z monitorem

1. Skopiuj archiwum z serwera treningowego (po LAN lub VPN) i rozpakuj:

```bash
scp <user>@<serwer-treningowy>:$HOMM_ROOT/dist/vcmi-mmai-client-*.tar.gz .
tar -xzf vcmi-mmai-client-*.tar.gz
cd vcmi-mmai-client-*
```

2. Zagraj w VCMI przeciwko wytrenowanemu AI (`MMAI`):

```bash
./play.sh
```

Jeśli korzystasz z wersji „lite” i Twoje zasoby HoMM3 (`Data/`, `Mp3/`) leżą w niestandardowym katalogu:

```bash
HOMM_ASSETS_DIR=/sciezka/do/homm ./play.sh
```

Aby wejść od razu na mapę testową z zestawu treningowego:

```bash
./play.sh --testmap gym/ml-eval.vmap
```

3. Podgląd bitwy w GUI między wytrenowanym modelem (`MMAI_MODEL`) a botem VCMI (`BattleAI` / `VIPBot` / innym modelem):

```bash
./watch_ai_battle.sh
```

Przykładowe nadpisanie przeciwnika lub test modelu z samym sobą:

```bash
VCMI_OPP=VIPBot ./watch_ai_battle.sh
./watch_ai_battle.sh --right-ai MMAI_MODEL --right-model SAVES/ai_models/homm_simple_v15_best.onnx
```

---

## 4. Istotne szczegóły techniczne tej kompilacji

1. **`Nullkiller2` jest wyłączony (`-DENABLE_NULLKILLER2_AI=OFF`)** — bez ustawienia `"adventureEnemyAI": "EmptyAI"` w `data/config/settings.json` gra rzuciłaby wyjątek `Nullkiller2 is not available in this build!`. Paczka ustawia automatycznie:
   - `"adventureAlliedAI": "EmptyAI"`, `"adventureEnemyAI": "EmptyAI"` (AI nie przemieszcza bohaterów po mapie przygody, ale broni się i walczy w bitwach),
   - `"combatEnemyAI": "MMAI"`, `"combatNeutralAI": "MMAI"` (wszystkie bitwy z wrogiem i jednostkami neutralnymi prowadzi model ONNX).
   - *Jeśli potrzebujesz pełnego AI również na mapie przygody, konieczna jest rekompilacja VCMI z flagą `-DENABLE_NULLKILLER2_AI=ON`.*
2. **Tryb przenośny (`#ifdef ML`)** — ze względu na definicję makra `ML(...)` w `Global.h` i `VCMIDirs.cpp`, `vcmiclient` w tym buildzie zapisuje konfigurację, logi i zapisy gry w `./data/` wewnątrz rozpakowanego katalogu (nie nadpisuje `~/.config/vcmi` ani `~/.local/share/vcmi`).
3. **Podmiana samego modelu** — po kolejnym treningu nie trzeba kopiować całej paczki; wystarczy podmienić plik `Mods/mmai/models/homm_simple_v15_best.onnx` (oraz `data/Saves/ai_models/homm_simple_v15_best.onnx` dla `mlclient-cli`).
4. **Flagi wideo** — build ma `-DENABLE_VIDEO=OFF`, więc `play.sh` uruchamia klienta z `--disable-video -i` (`--nointro`).

---

## 5. Alternatywa szybka bez paczki: `TigerVNC` na serwerze treningowym

Gdybyś wolał odpalać klienta bezpośrednio na serwerze treningowym bez kopiowania archiwum:

```bash
# Na serwerze treningowym:
sudo apt install tigervnc-standalone-server
vncserver :1 -geometry 1600x900 -localhost yes

# Na komputerze z monitorem (tunel SSH + klient VNC na localhost:5901):
ssh -L 5901:127.0.0.1:5901 <user>@<serwer-treningowy>

# Wewnątrz terminala w sesji VNC:
source $HOMM_ROOT/activate.sh
cd $HOMM_ROOT/vcmi-gym/vcmi/rel/bin
SDL_RENDER_DRIVER=software ./vcmiclient --disable-video -i
```
*(Przed tym w `vcmi-gym/vcmi/data/config/settings.json` trzeba również ustawić sekcję `"ai"` z `EmptyAI` na mapie przygody i `MMAI` w bitwie, jak w punkcie 4.)*
