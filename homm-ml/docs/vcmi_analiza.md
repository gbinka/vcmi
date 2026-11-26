# Analiza projektu Heroes 3 / VCMI oraz ocena potencjału Deep Learning (styl AlphaGo) w AI bitewnym

## 1. Zawartość katalogu projektu i obrazu `lubuntu.vdi`

Katalog projektu zawiera oryginalne zasoby gry *Heroes of Might and Magic III* (*Restoration of Erathia* + *Armageddon's Blade* / *Complete*):
- `Data/` — archiwa gry (`H3bitmap.lod`, `H3sprite.lod`, `Heroes3.snd`, `video.vid`, `HiScore.dat`, `H3ab_bmp.lod`, `H3ab_spr.lod`, `H3ab_ahd.snd`, `H3ab_ahd.vid`).
- `Maps/` — 160 plików map (`.h3m` oraz `Tutorial.tut`).
- `Mp3/` — 57 plików muzycznych `.mp3`.
- `homm3.7z` (~2,8 GiB) — archiwum zawierające obraz dysku maszyny wirtualnej `lubuntu.vdi` (12,25 GB po rozpakowaniu).

### Co znajduje się wewnątrz `lubuntu.vdi`
- **System:** Ubuntu 18.10 (Cosmic Cuttlefish) w wariancie Lubuntu (użytkownik `heroes`, dodatki `VBoxGuestAdditions-5.2.18`).
- **Silnik gry:** otwartoźródłowy **VCMI** skompilowany ze źródeł (klon `https://github.com/vcmi/vcmi.git`, gałąź `develop`, commit `be8d86fe4f40d8cea4becb847a806aaa0b845c65` z 6 stycznia 2019 r. w katalogu domowym VM, binaria w katalogu domowym VM).
- **Zasoby w VM:** kopia `Data/`, `Maps/`, `Mp3/` w `~/.local/share/vcmi/` oraz dwa autozapisy w `Saves/` z 7 stycznia 2019 r.

---

## 2. Lokalne uruchomienie i porównanie z innymi projektami

- **Alternatywy open source:** **VCMI** pozostaje jedynym dojrzałym, w pełni grywalnym silnikiem open source dla *Heroes III*. Projekty takie jak `FreeHeroes` (`mapron/FreeHeroes`) to wczesne eksperymenty architektoniczne / emulatory bitew, a `fheroes2` dotyczy *Heroes II*.
- **Lokalna instalacja:** na Ubuntu 22.04.5 LTS (`i9-13900K`, 125 GiB RAM, `RTX 2060 6 GB`) zainstalowano najnowsze wydanie **VCMI 1.7.5** przez Flatpak (`eu.vcmi.VCMI`, ponieważ oficjalny AppImage wymagał `GLIBC_2.38`, a Ubuntu 22.04 ma `GLIBC 2.35`).
  - Zasoby `Data/`, `Maps/`, `Mp3/` z `<katalog-HoMM3>/` zostały podpięte przez dowiązania symboliczne do `~/.var/app/eu.vcmi.VCMI/data/vcmi/` (z uprawnieniem odczytu Flatpaka nadanym przez `flatpak override --user --filesystem=<katalog-HoMM3>:ro eu.vcmi.VCMI`).
  - Uruchomienie launchera: `flatpak run eu.vcmi.VCMI` (logi w `~/.var/app/eu.vcmi.VCMI/cache/vcmi/`, konfiguracja w `~/.var/app/eu.vcmi.VCMI/config/vcmi/`, biblioteka AI neuronowego gotowa w `/app/lib/AI/libMMAI.so`).
- **Multiplayer z oryginalnym HoMM3:** **niemożliwy** — VCMI to przepisany od zera silnik z własnym protokołem klient–serwer i własnym lobby online, niekompatybilny z `Heroes3.exe` / DirectPlay / lobby HD Moda. Wspólna gra wymaga używania tego samego silnika po obu stronach (wszyscy na VCMI 1.7.5 albo wszyscy na oryginalnym HoMM3 np. przez Wine/Lutris).
- **Wierność oryginałowi:** bardzo wysoka w oprawie (oryginalne zasoby) i podstawowych zasadach gry, natomiast **AI (zarówno mapy przygody, jak i bitwy) zostało napisane od zera** i zachowuje się wyraźnie inaczej niż w wersji z 1999 r. Drobne różnice występują też w pathfindingu i krawędziowych wyzwalaczach kampanii.

---

## 3. Ocena kodu źródłowego VCMI pod kątem Deep Learning / „AlphaGo” w bitwie

Analiza na podstawie aktualnego kodu źródłowego `vcmi/vcmi` (`AI/MMAI/`, `AI/BattleAI/`, `lib/battle/`).

### 3.1. Co już istnieje w VCMI (`AI/MMAI/`)
VCMI posiada już moduł uczenia maszynowego **`MMAI`** (wkompilowany także jako `libMMAI.so` w VCMI 1.7.5), współpracujący z zewnętrznym środowiskiem RL **`vcmi-gym`**:
- **Inferencja ONNX (`AI/MMAI/BAI/v15/nn_model_v15.h`, `nn_model_v15.cpp`):** wczytuje wytrenowane modele w formacie ONNX przez `onnxruntime_cxx_api.h`.
- **Grafowa reprezentacja pola bitwy (`AI/MMAI/schema/v15/graph.h`, `constants.h`):** stan bitwy kodowany jest jako graf heterogeniczny (pod GNN) złożony z:
  - 5 typów węzłów: `NODE_GLOBAL`, `NODE_PLAYER`, `NODE_UNIT`, `NODE_HEX`, `NODE_ACTION`,
  - 30 typów krawędzi opisujących relacje przestrzenne i taktyczne (kolejność tur `EDGE_UNIT_ACTS_BEFORE_UNIT`, sąsiedztwo heksów `EDGE_HEX_ADJACENT_HEX`, estymacje obrażeń wręcz/dystansowych `EDGE_UNIT_MELEE_DMG_UNIT` / `EDGE_UNIT_SHOOT_DMG_UNIT`, oraz krawędzie predykcji zagrożeń po akcji, np. `EDGE_UNIT_BECOMES_MELEE_THREAT_AFTER_ACTION`, `EDGE_UNIT_BECOMES_SHOOT_THREAT_AFTER_ACTION`).
  - Dzięki kodowaniu cech jednostek (zamiast sztywnego ID konkretnego potwora) sieć ma potencjał do generalizacji na różne armie.
- **Wyjścia sieci (`nn_model_v15.cpp`):** model zwraca wybraną akcję, rozkład prawdopodobieństwa po legalnych akcjach (`active_probs`) oraz skalar `value`.
- **Tryb headless (`vcmiclient --headless`):** silnik potrafi uruchamiać bitwy bez GUI w ~150 ms inicjalizacji, co bardzo ułatwia masowy *self-play*.

### 3.2. Dlaczego obecne `MMAI` nie jest jeszcze jak AlphaGo / AlphaZero
1. **Brak przeszukiwania drzewa gry (MCTS):**
   - `NNModel::getAction()` w `nn_model_v15.cpp` wykonuje tylko pojedyncze przejście przez sieć (*model-free policy*, np. PPO), bez symulacji w głąb na kilka tur do przodu.
   - Metoda `NNModel::getValue()` w `nn_model_v15.cpp` nie jest używana i obecnie zwraca `0` (`(not used, not implemented)`).
2. **Ograniczona przestrzeń akcji sieci (`AI/MMAI/schema/v15/types.h`, `BAI_v15.cpp`):**
   - Sieć decyduje wyłącznie o akcjach: `WAIT`, `DEFEND`, `MOVE`, `AMOVE`, `SHOOT`.
   - Rzucanie czarów bohatera (`maybeCastSpell`), czarów stworzeń (`maybeCastCreatureSpell`), obsługa machin oblężniczych (`maybeBuildAutoAction`) oraz faza taktyki (`TacticsHandler`) są delegowane do heurystycznego `BattleEvaluator` z `BattleAI` lub prostych reguł.
3. **Brak szybkiego, czystego symulatora bitwy w pamięci pod MCTS (`lib/battle/`):**
   - Rzeczywista rozgrywka w VCMI opiera się na mutowaniu stanu (`BattleInfo` w `lib/battle/BattleInfo.h`) poprzez komunikację klient–serwer (`CBattleCallback`), a nie na lekkiej funkcji czystej `next_state = step(state, action)`.
   - `BattleAI` korzysta z przybliżonego `HypotheticBattle` (`BattleProxy` w `AI/BattleAI/StackWithBonuses.h`), ale do pełnego MCTS (setki/tysiące rozwinięć drzewa na ruch) potrzebny byłby szybki, deterministyczny kloner pełnego stanu bitwy w pamięci (albo model dynamiki świata uczony w stylu **MuZero**).

### 3.3. Czy takie AI mogłoby odkryć nowe, nieznane ludziom strategie?
- **W mikro-taktyce walki — tak:** połączenie sieci grafowej (jak w `MMAI v15`), *self-play* oraz MCTS (wariant dla gier z losowością, np. **Stochastic MuZero** / MCTS z węzłami szansy ze względu na losowy rozrzut obrażeń, morale, szczęście i szanse efektów) może odkrywać nieludzkie, nieintuicyjne wzorce: precyzyjne poświęcanie małych oddziałów (*baiting*), blokowanie kluczowych heksów i strzelców, manipulowanie kolejką tur i kontratakami.
- **Warunek pełnego przełomu strategicznego:** konieczne jest włączenie **czarów bohatera/jednostek oraz fazy taktyki** do przestrzeni akcji sieci oraz zbudowanie szybkiego symulatora stanu bitwy (lub modelu MuZero), aby MCTS mógł planować kombinacje wieloturowe (np. *czekanie + zaklęcie + atak* w jednej sekwencji rund).

> Szczegółowy plan startowy, analiza projektu `sushi-shi/homm3-decomp`, pułapki z `vcmi-gym` oraz konfiguracja pod **3× RTX 3090 + 128 GB RAM** znajdują się w osobnym dokumencie: [ai_bitwa_plan_startowy.md](./ai_bitwa_plan_startowy.md).
