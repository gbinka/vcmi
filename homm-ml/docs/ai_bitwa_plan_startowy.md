# Plan startowy: Trening nadludzkiego AI bitewnego do Heroes III (styl AlphaGo / MuZero)

Dokument zbiera kompletną wiedzę techniczną, analizę istniejących repozytoriów (`vcmi`, `vcmi-gym`, `homm3-decomp`), architekturę docelową, konfigurację pod sprzęt **3× RTX 3090 (72 GB VRAM) + 128 GB RAM** oraz plan wdrożenia krok po kroku.

---

## 1. Kluczowe repozytoria i ocena `sushi-shi/homm3-decomp` vs `VCMI`

### 1.1. Zestawienie źródeł
1. **VCMI (`https://github.com/vcmi/vcmi`)** — otwartoźródłowy silnik gry w C++20; zawiera produkcyjny moduł inferencji sieci neuronowych `AI/MMAI/` oparty na **ONNX Runtime** (`libMMAI.so`).
2. **vcmi-gym (`https://github.com/smanolloff/vcmi-gym`)** + fork treningowy VCMI (`https://github.com/smanolloff/vcmi`, gałąź `mmai-ml`) — gotowe środowisko Reinforcement Learning (Gymnasium), szybki konektor C++/pybind11, kodowanie pola bitwy do grafu heterogenicznego (`v15`) oraz skrypty treningowe PyTorch Geometric i eksport do `.onnx`.
3. **homm3-decomp (`https://github.com/sushi-shi/homm3-decomp`, gałąź `decomp-complete-4.0`, licencja CC0 1.0)** — rekonstrukcja dekompilacyjna 1:1 pliku `HEROES3.EXE` (*HoMM3 Complete 4.0*, wrzesień 2000), zweryfikowana bajtowo w **99,14%** (4596 / 4785 funkcji identycznych binarnie) przy użyciu symboli debugowych z portu Dreamcast (`H3.EXE`) oraz portu Mac OS.

---

### 1.2. Ocena `sushi-shi/homm3-decomp` — czy zastąpi VCMI?

**Jako środowisko uruchomieniowe do treningu RL dzisiaj: NIE.**
- Projekt kompiluje pojedyncze jednostki translacji oryginalnym kompilatorem MSVC 6.0 SP3 przez Wine/Nix w celu weryfikacji zgodności bajtowej z `HEROES3.EXE` (jak wprost podaje `README.md`: *„It does not yet produce a playable game”*).
- Kod opiera się na globalnych singletonach Win32 z epoki 1999 r. (np. `extern combatManager* g_combatManager` pod adresem `.bss 0x6993d0`, `g_windowManager`, `g_game`, `g_processingCombatAction`), a logika bitwy w `src/cmbtmgr.cpp` i `src/army.cpp` jest bezpośrednio przepleciona z rysowaniem klatek animacji (`DrawBolt`, `updateCombatArea`, `army::DrawToBuffer`). Nie da się z tego od ręki odpalić 32 równoległych instancji bezgłowych (*headless*) na Linuksie.

**Jako referencja algorytmiczna i specyfikacja pod symulator: BEZCENNA KOPALNIA ZŁOTA (CC0 / Public Domain!).**
Z `homm3-decomp` można bezpośrednio wyciągnąć rzeczy niedostępne wcześniej nigdzie indziej w czystym C++:

| Pliki w `homm3-decomp` | Co dokładnie zawierają i jak to wykorzystać w projekcie AI |
| :--- | :--- |
| `include/cmbtmgr.h`, `src/cmbtmgr.cpp`, `include/army.h`, `src/army.cpp` | **100% autorytatywna matematyka walki NWC:** siatka `17 × 11` (z 2 niewidocznymi kolumnami brzegowymi `0` i `16`, czyli `15 × 11 = 165` grywalnych heksów), dokładne rozstrzyganie kolejki inicjatywy (`combatManager::actsBefore`), modyfikatory ataku/obrony (`computeDamageModifier`), tarcza ogniowa (`computeFireShieldDamage`), tabele rozstawienia armii (`g_combatDeployHexes`, formacja zwarta/luźna), obrażenia i geometria fosy (w tym podwójna fosa Cytadeli `g_innerMoatHexes`), strach Błękitnych Smoków (`applyAzureDragonFear`). **Idealna specyfikacja 1:1 do napisania własnego ultraszybkiego symulatora bitwy w JAX/CUDA lub płaskiego C++ pod MCTS.** |
| `src/spells.cpp`, `src/spelldefs.cpp`, `include/spelleffect_type.h` | **Dokładne działanie wszystkich czarów bitewnych:** promienie rażenia (`markAreaEffect`, `markBerserkAreaEffect`), wskrzeszanie demonów (`findDemonicResurrectionTarget`), interakcje z terenami magicznymi (`ECombatSpellRestriction` dla 5 pól magicznych i zakazu czarów stworzeń), czasy trwania hipnozy (`g_hypnotizeTurns`), liczba celów Łańcucha Piorunów (`g_chainLightningTargets`). |
| `include/ai_tactical.h`, `src/ai_tactical.cpp`, `include/ai_combat.h`, `src/ai_combat.cpp` | **Prawdziwe AI taktyczne i Quick-Combat z HoMM3:** dokładna symulacja wymiany ciosów (`type_AI_combat_parameters::simulateAttack`), wycena strat (`getLossCombatValue`), drabinka przewagi skracająca horyzont planowania AI (`g_aiOddsLadder = {2.6, 1.9, 1.5, 1.31, 1.2, 1.13}`), wagi morale (`+0.0173` / `-0.0833`) i szczęścia (`+0.0173` / `-0.0122`), bonusy ataku wielogłowego i zionięcia smoka (`getMultiHeadBonus`, `getBreathBonus`). Świetne źródło **cech wejściowych (feature engineering)** dla GNN oraz **autentycznego bota-sparingpartnera** do ligi treningowej. |
| `include/ai_spellvalue.h`, `src/philai.cpp` | **Oryginalna wycena wartości księgi czarów i many:** podział zaklęć na 6 klas wartości (`DAMAGE`, `DAMAGE_ONCE`, `MASS_DAMAGE`, `ENCHANTMENT`, `SUMMONING`, `SPECIAL`) i uwzględnianie artefaktów blokujących (np. *Płaszcz Przeciwstawienia* `0x53`). Przydatne przy projektowaniu funkcji nagrody (*reward shaping*) za oszczędzanie/wydawanie many. |

> **Wniosek strategiczny:** Używamy **VCMI + `vcmi-gym`** jako środowiska wykonawczego i platformy do grania w HD (przez `libMMAI.so`), natomiast **`homm3-decomp`** traktujemy jako otwartą (CC0) księgę wzorów do budowy szybkiego symulatora MCTS / GPU oraz cech domenowych.

---

## 2. Co już jest w `vcmi-gym` i jakie pułapki udało się zidentyfikować w kodzie

Analiza aktualnego repozytorium `smanolloff/vcmi-gym` pokazuje zaawansowany punkt wyjścia, ale też **trzy krytyczne pułapki**, o których trzeba wiedzieć przed startem:

### Pułapka 1: Eksplozja VRAM w PyTorch Geometric (`rl/v15/issues.txt` i `config.py`)
- W schemacie `v15` (`rl/v15/gnn_model.py`) używana jest warstwa `torch_geometric.nn.GENConv` (`aggr="softmax"`, 2-warstwowe MLP wewnątrz każdej warstwy GNN) na grafach heterogenicznych `HeteroData`.
- Gdy włączone są wszystkie krawędzie akcji, dwie relacje: `("Hex", "BecomesMeleeTargetAfter", "Action")` oraz `("Hex", "BecomesShootTargetAfter", "Action")` generują **30 000 – 40 000 krawędzi w jednym stanie bitwy** (np. przy szybkich jednostkach latających jak Archanioły — nawet setki tysięcy!).
- W notatkach autora (`rl/v15/issues.txt`) przy `venvs=10, vsteps=70` zużycie pamięci sięgało **23–30+ GB VRAM**, co powodowało błędy OOM na pojedynczej karcie!
- **Rozwiązanie na RTX 3090 (24 GB VRAM):**
  1. Zawsze utrzymywać `ignored_edges` dla obu powyższych gęstych typów krawędzi (tak jak w `rl/v15/config.py`, linie 50–54).
  2. Zamiast ciężkiego `GENConv` z `aggr="softmax"` na wszystkich krawędziach akcji, użyć lżejszego **`ResGatedGraphConv` / `GATv2Conv`** albo przetwarzać głęboki **Graph Transformer tylko na węzłach `(Global, Player, Unit, Hex)`** (~185 węzłów łącznie!), a węzły `Action` wyliczać dopiero na wyjściu przez lekki *Pointer / Cross-Attention Head*. Zmniejsza to zużycie VRAM **5–10×** (do ~3–5 GB VRAM)!

### Pułapka 2: Dlaczego porzucono wczesne MuZero w `rl/algos/mctx_muzero/abandoned.py`
- Autor próbował już połączyć bibliotekę DeepMind `mctx` (MuZero w JAX) z modelem świata (`rl/world/t10n`).
- Eksperyment utknął, ponieważ **nie użyto enkodera do przestrzeni ukrytej** (`# NOTE: no encoder => latent=obs` w `abandoned.py`), próbując przewidywać w każdym kroku rekurencyjnym pełny, surowy wektor obserwacji wszystkich 165 heksów wraz z binarną maską legalnych ruchów! Drobny błąd predykcji po 2–3 krokach psuł maskę akcji.
- **Rozwiązanie docelowe:** W prawdziwym **Gumbel Stochastic MuZero** graf pola bitwy kodujemy przez GNN **tylko raz w korzeniu drzewa** (`s_0 = RepresentationGNN(obs_graph)`), a kolejne kroki drzewa MCTS działają wyłącznie na zwięzłym wektorze ukrytym `s_k` (np. `256`–`512` floatów) + hierarchicznej przestrzeni akcji.

### Pułapka 3: Brak czarów i fazy taktyki w aktualnym `MMAI v15`
- W pliku VCMI `AI/MMAI/schema/v15/types.h` sieć ma dostęp tylko do 5 typów akcji: `WAIT`, `DEFEND`, `MOVE`, `AMOVE`, `SHOOT`.
- W `AI/MMAI/BAI/v15/BAI_v15.cpp` (linie 195–296) faza taktyki, machiny oblężnicze oraz **rzucanie czarów bohatera i stworzeń** są delegowane do starego, heurystycznego `BattleEvaluator` z `BattleAI`.
- W pliku konfiguracyjnym `vcmi-gym/rl/v15/config.py` trening toczy się domyślnie przy `mana_min=0, mana_max=0`.
- **Rozwiązanie:** Aby AI odkrywało pełne, nieludzkie strategie w HoMM3, trzeba włączyć czary i fazę taktyki bezpośrednio do przestrzeni decyzji modelu.

---

## 3. Problem „silnika bitwy w VRAM” — 3 warianty wykonania symulacji

Dane jednej bitwy zajmują zaledwie kilkanaście KB (w 24 GB VRAM zmieszczą się setki tysięcy stanów), ale obiektowy kod VCMI (~15,6 tys. linii C++ w `server/battles/`, `lib/battle/`, `lib/spells/`) działa wyłącznie na CPU. Do wyboru są trzy architektury:

### Wariant A (Rekomendowany na start i średni termin): CPU C++ Arena + Wyuczony Model Świata w VRAM (Gumbel Stochastic MuZero)
- Prawdziwe bitwy toczą się równolegle w **32–48 wątkach/procesach C++** na CPU w pamięci RAM (przez bezpośredni konektor `vcmi-gym` bez gniazd TCP i bez restartu mapy).
- Na kartach RTX 3090 w VRAM działa **wyuczony model dynamiki (Stochastic MuZero)**, który podczas wyboru ruchu rozwija w VRAM drzewo MCTS dla batcha bitew jednocześnie.
- **Zalety:** 100% zgodności z pełnymi regułami VCMI (wszystkie jednostki, artefakty, mody), zero miesięcy spędzonych na przepisywaniu zasad gry na CUDA.

### Wariant B (Dokładne przeszukiwanie drzewa jak w AlphaZero): Płaski symulator `FastBattleState` w C++
- Na bazie wzorów z `homm3-decomp` (`cmbtmgr.cpp`, `army.cpp`) i `VCMI` (`BattleInfo`) budujemy osobną, bezwskaźnikową strukturę C++ `struct FastBattleState` (~4–8 KB czystego POD — *Plain Old Data*, bez `std::shared_ptr` i bez callbacków sieciowych).
- Klonowanie stanu węzła w MCTS to pojedyncze `memcpy` trwające **kilkadziesiąt nanosekund** w cache L1/L2 procesora, a GPU liczy wyłącznie wsadowo politykę i wartość (`Policy + Value Network`).
- **Zalety:** brak błędów aproksymacji modelu świata — MCTS zna dokładne reguły gry co do 1 HP.

### Wariant C (1 000 000+ kroków/s w czystym VRAM — podejście *Sim-to-Real* w JAX)
- Przepisanie rdzenia mechaniki bitwy (siatka 165 heksów, BFS zasięgu ruchu, atak wręcz, strzał, kontratak, *Wait/Defend*, morale/szczęście + ~15 kluczowych czarów wg wzorów z `homm3-decomp`) jako czystych operacji tensorowych w **JAX** (`jax.jit` + `jax.vmap` na 4096 równoległych bitwach na jednej karcie RTX 3090).
- Cała pętla *env.step() + MCTS + aktualizacja wag* nie opuszcza VRAM (styl *Pgx* / *Brax* / *JaxMARL*).
- Po wytrenowaniu potężnego rdzenia taktycznego w kilkanaście godzin w JAX, przenosimy wagi i robimy **fine-tuning na pełnym silniku VCMI C++**, żeby domknąć rzadkie zdolności specjalne jednostek.

---

## 4. Docelowa architektura sieci i algorytmu AI

### 4.1. Sieć neuronowa: **Heterogeneous Entity-Hex Graph Transformer (~15–30M parametrów)**
1. **Wejście (Enkoder Grafu / Bytów):**
   - **Węzły `Hex` (165 szt.):** współrzędne osiowe heksów `(q, r)`, przeszkody, fosa, miny, ściana ognia, stan murów (`0..3`), maski zagrożenia.
   - **Węzły `Unit` (do ~20–30 szt.):** znormalizowana wartość stacka względem całej bitwy (`VALUE_REL`), HP pierwszego stworzenia i całego stacka, strzały, prędkość, wektor zdolności specjalnych (latanie, brak kontrataku, podwójny atak, zionięcie 2-heksowe, atak dookoła, odporności, aktywne buffy/debuffy z czasem trwania).
   - **Węzły `Hero / Player` (2 szt.):** Atak, Obrona, Moc, Wiedza, aktualna mana, flaga czy rzucono czar w tej rundzie, maska dostępnych czarów z ich poziomem mistrzostwa (`0..3`), zagregowane cechy z `ai_tactical.h` (np. stosunek sił żywych/oślepionych jednostek).
   - **Węzeł `Global` (1 szt.):** numer rundy, stan wieżyczek i bramy, teren magiczny.
2. **Rdzeń przetwarzający:**
   - 4–6 bloków **Hetero-GATv2 / Graph Transformer** z połączeniami rezydualnymi, `LayerNorm` i `GELU`/`SiLU`, wspomaganych relacyjnymi atrybutami krawędzi (kolejność w kolejce tur, szacowany bilans wymiany wręcz i dystansowej wyliczony wg wzorów z `BattleEvaluator` / `ai_tactical.cpp`).
3. **Hierarchiczna (autoregresyjna) głowica akcji + Głowica wartości (Dual/Actor-Critic):**
   - **Krok 1 (`ActionType`):** `MOVE`, `AMOVE`, `SHOOT`, `WAIT`, `DEFEND`, `HERO_SPELL`, `MONSTER_SPELL` (+ `TACTIC_MOVE` w fazie taktyki).
   - **Krok 2 (`SpellID`, jeśli wybrano czar):** wybór zaklęcia z maską many i dostępności.
   - **Krok 3 (`TargetHex` + `AttackDirection`, Pointer/Cross-Attention po węzłach `Hex`):** wybór docelowego heksa ruchu/strzału/czaru oraz (dla ataku wręcz) kierunku podejścia (8 sąsiadów, w tym pozycjonowanie jednostek 2-heksowych!).
   - **Value Head:** rozkład kategoryczny wartości (jak w MuZero / C51, np. 51 koszyków w zakresie `[-1, +1]`), który znacznie stabilniej uczy się przy dużej wariancji obrażeń i morale niż zwykły błąd średniokwadratowy MSE.

### 4.2. Algorytm uczenia i planowania
- **Etap bazowy:** **Masked PPO z architekturą DNA (Dual Network Architecture / PPG)** — osobny backbone dla polityki i osobny dla funkcji wartości (już zaimplementowany kierunkowo w `vcmi-gym/rl/v15/dna_gnn.py`, co zapobiega niszczeniu cech polityki przez skoki gradientu funkcji wartości).
- **Etap „AlphaGo”:** **Gumbel Stochastic MuZero**
  - **Afterstate Network:** po akcji gracza `(s_t, a_t)` sieć przechodzi w stan pośredni `as_t` (*afterstate* — np. „oddział uderzył w cel”), a następnie węzeł losowy (*chance node*, kodowany małym dyskretnym słownikiem VQ-VAE np. 16–32 kodów) modeluje rozrzut RNG (morale, szczęście, widełki obrażeń, oślepienie) do kolejnego stanu `s_{t+1}`.
  - **Gumbel MCTS:** w trakcie treningu wystarcza **16–32 symulacje na ruch**; podczas właściwej gry przeciwko człowiekowi zwiększamy budżet do **512–1024 symulacji na ruch (~0,5–1,5 s na RTX 3090)**, uzyskując głęboką kalkulację wieloturową.

---

## 5. Architektura sprzętowa pod `3× RTX 3090 + 128 GB RAM`

Zestaw **3× RTX 3090 (łącznie 72 GB VRAM, NVLink/PCIe) + 128 GB RAM** jest w pełni wystarczający i pozwala rozdzielić generowanie doświadczenia od ciężkiego uczenia:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     HOST: Wielordzeniowy CPU + 128 GB RAM               │
│                                                                         │
│  • 32–48 równoległych środowisk C++ VCMI Arena (ok. 16–24 GB RAM)       │
│  • Centralny Replay Buffer w RAM (ok. 60–80 GB RAM -> miliony kroków)   │
│  • Ewaluator ligowy (lustrzane mecze testowe w tle)                     │
└───────────────┬───────────────────────────┬─────────────────────────────┘
                │                           │
      Strumień obserwacji / akcji     Duże batche treningowe (BF16)
                │                           │
                ▼                           ▼
┌───────────────────────────────┐ ┌───────────────────────────────────────┐
│  GPU #1 + GPU #2 (2× 24 GB)   │ │          GPU #0 (24 GB VRAM)          │
│   ACTORS / INFERENCE + MCTS   │ │                LEARNER                │
│                               │ │                                       │
│ • Wsadowa inferencja polityki │ │ • Trening sieci Policy/Value/Dynamics │
│ • Wsadowy Gumbel MCTS w VRAM  │ │ • PyTorch + torch.compile + BF16      │
│ • Przeciwnicy z Ligi (PFSP)   │ │ • Co N kroków wysyła nowe wagi na     │
│   załadowani bezpośrednio     │ │   GPU #1 i GPU #2                     │
│   w VRAM (zero narzutu CPU)   │ │ • Zużycie z bezpiecznym minibatchem:  │
│                               │ │   ~8–16 GB / 24 GB VRAM               │
└───────────────────────────────┘ └───────────────────────────────────────┘
```

*(W początkowej fazie czystego PPO/DNA możesz też użyć `torchrun --nproc_per_node=3` z DistributedDataParallel na wszystkich 3× RTX 3090 jednocześnie, dzieląc minibatch na 3 karty).*

### Bezpieczne ustawienia pod 24 GB VRAM na pojedynczej RTX 3090:
- Precyzja: **`torch.bfloat16` (`autocast(dtype=torch.bfloat16)`)** — architektura Ampere (RTX 3090) wspiera natywnie `BF16` na rdzeniach Tensor bez ryzyka przepełnienia zakresów znanego z `FP16` (uwaga z `issues.txt`: wyłączyć `GradScaler` przy `BF16`!).
- Rozmiar minibatcha grafowego na jedną kartę: **64–128 grafów** + `gradient_accumulation_steps=2..4` (zamiast 500+ pełnych grafów naraz).
- Wycięte krawędzie eksplodujące: `Hex_BecomesMeleeTargetAfter_Action` oraz `Hex_BecomesShootTargetAfter_Action`.

---

## 6. Metodyka treningu odkrywającego nowe strategie

1. **Funkcja nagrody (Reward Shaping bez narzucania ludzkich dogmatów):**
   - Nagroda główna na końcu bitwy: zwycięstwo/porażka (`±1.0`) + różnica ocalałej względnej wartości armii (`(our_value_left - enemy_value_left) / initial_total_value`). Dzięki temu AI naturalnie uczy się wygrywać **bez strat** (np. poświęcić 1 chochlika, by uratować 20 archaniołów).
   - Bardzo delikatny sygnał gęsty w trakcie walki (mała waga `0.01`, zanikająca w późnym treningu do `0`), oparty na zmianie wartości armii, aby nie blokować wieloturowych poświęceń!
2. **Mirrored Matchups (Lustrzane bitwy):**
   - Każdą wygenerowaną losowo parę armii i przeszkód rozgrywamy **dwa razy**: Agent jako strona Lewa przeciwko Przeciwnikowi jako Prawej oraz odwrotnie (z tym samym ziarnem generatora lub uśrednieniem). Eliminuje to wariancję wynikającą z losowania silniejszej armii.
3. **Curriculum Learning (3 etapy):**
   - **Etap 1 (Rozruch — 1–2 dni):** walka samych oddziałów na otwartym polu przeciwko `BattleAI`, `VIPBot`, `HARBot` (boty już gotowe w `vcmi-gym/rl/v15/config.py`). Sieć uczy się geometrii heksów, kontrataków, osłaniania strzelców, *Wait* i *kitingu*.
   - **Etap 2 (Oblężenia i Taktyka):** włączenie murów, fosy, wieżyczek, katapulty (`town_chance=30..50%`) oraz rozstawienia początkowego w fazie taktyki.
   - **Etap 3 (Pełna Magia i Bohaterowie):** losowi bohaterowie, statystyki pierwszorzędne, mana i księgi czarów.
4. **Liga PFSP (Prioritized Fictitious Self-Play — wzorzec z AlphaStar):**
   - Agent główny (*Main Agent*) gra:
     - **50% gier** z najnowszą wersją samego siebie,
     - **30% gier** z pulą historycznych checkpointów (ze zwiększonym prawdopodobieństwem losowania tych starszych wersji, z którymi ma najniższy win-rate!),
     - **20% gier** z botami heurystycznymi (`BattleAI` + port heurystyk z `homm3-decomp/src/ai_tactical.cpp`) oraz z **Main Exploiterem** (osobną siecią trenowaną wyłącznie do znajdowania kontr na aktualnego *Main Agenta*).
   - To właśnie obecność *Exploitera* i puli historycznej wymusza odkrywanie nieszablonowych, odpornych strategii.

---

## 7. Checklista startowa krok po kroku (Od zera do pierwszego treningu)

### Krok 1: Przygotowanie katalogu roboczego i repozytoriów
```bash
mkdir -p ~/homm3-ai && cd ~/homm3-ai

# 1. Środowisko RL i skrypty treningowe
git clone https://github.com/smanolloff/vcmi-gym.git
cd vcmi-gym

# 2. Podmoduł VCMI (fork treningowy mmai-ml z obsługą szybkich resetów areny)
git submodule update --init --recursive

# 3. Opcjonalnie obok: dekompilacja HoMM3 jako referencja wzorów walki i AI
git clone --depth 1 https://github.com/sushi-shi/homm3-decomp.git ~/homm3-ai/homm3-decomp
```

### Krok 2: Podpięcie posiadanych zasobów Heroes 3
Zasoby gry znajdują się już na dysku w `<katalog-HoMM3>/{Data,Maps,Mp3}` — wystarczy podlinkować je do katalogu danych VCMI użytkownika:
```bash
mkdir -p ~/.local/share/vcmi
ln -sfn <katalog-HoMM3>/Data ~/.local/share/vcmi/Data
ln -sfn <katalog-HoMM3>/Maps ~/.local/share/vcmi/Maps
ln -sfn <katalog-HoMM3>/Mp3  ~/.local/share/vcmi/Mp3
```

### Krok 3: Zbudowanie silnika treningowego VCMI (`mmai-ml`) oraz konektora C++
Wymagane pakiety systemowe Ubuntu (CMake, Boost, SDL2, Qt, ONNX Runtime, Ninja, kompilator C++20) oraz środowisko Python (np. `conda` / `venv` z PyTorch pod CUDA + `torch_geometric` + `torch_scatter` + `onnx` + `onnxruntime-gpu`):
```bash
# Kompilacja forka VCMI w vcmi-gym/vcmi (w trybie Release, bez zbędnych komponentów GUI jeśli tylko pod trening)
cmake -S vcmi -B vcmi/rel -DCMAKE_BUILD_TYPE=Release -DENABLE_MMAI=ON
cmake --build vcmi/rel -- -j$(nproc)

# Kompilacja szybkiego konektora C++ -> Python (pybind11)
make vastai-build-connector
```

### Krok 4: Weryfikacja przepustowości środowiska na CPU i pierwszego treningu GNN (`v15`)
1. Przetestuj czysty throughput środowiska na rdzeniach CPU (skrypt testowy z `vcmi_gym`), celując w `24–32` równoległe środowiska w `DualVecEnv`.
2. Dostosuj `rl/v15/config.py` pod **3× RTX 3090**:
   - wyłącz pobieranie zewnętrznych modeli S3 (`VASTAI` / `s3` w `config.py`), żeby zapisywać checkpointy lokalnie na dysk NVMe,
   - włącz `BF16` bez `GradScaler`,
   - ustaw sumaryczną liczbę środowisk treningowych na wielokrotność liczby wątków CPU (np. `32` lub `40`) i bezpieczny rozmiar minibatcha (`64–128` grafów na GPU).
3. Uruchom bazowy trening `dna_gnn.py` przeciwko miksowi `BattleAI` + `VIPBot` + `HARBot` + *self-play*, aby potwierdzić stabilny wzrost *win-rate* i *net army value*.

### Krok 5: Eksport do `.onnx` i sparing z własnym AI w zainstalowanym VCMI 1.7.5!
1. Użyj `rl/v15/export.py`, aby wyeksportować wytrenowany checkpoint PyTorch do pliku `.onnx` ze zgodnymi metadanymi schematu `v15`.
2. Wrzuć wyeksportowany plik `.onnx` jako mod `MMAI` do `~/.var/app/eu.vcmi.VCMI/data/vcmi/Mods/`, wybierz `MMAI` jako AI bitewne w ustawieniach launchera VCMI 1.7.5 i rozegraj własnoręcznie testowe bitwy w rozdzielczości HD!

### Krok 6: Rozbudowa do pełnego poziomu „AlphaGo” (Iteracja 2 i 3)
1. **Iteracja 2 (Pełna przestrzeń akcji):** rozszerzenie schematu `AI/MMAI/schema/v15` oraz `BAI_v15.cpp` o hierarchiczne akcje rzucania czarów (`HERO_SPELL`, `MONSTER_SPELL`) i fazy taktyki; dodanie cech z `homm3-decomp` (`ai_tactical.h`, `ai_spellvalue.h`).
2. **Iteracja 3 (Planowanie wieloturowe MCTS w VRAM):** podpięcie nad wyuczonym enkoderem GNN algorytmu **Gumbel Stochastic MuZero** (np. z wykorzystaniem biblioteki `mctx` działającej wyłącznie w ukrytej przestrzeni wektorowej `latent`, z podziałem `1× RTX 3090 Learner + 2× RTX 3090 Batched MCTS Actors`).

---

## 8. Dodatkowe uwagi techniczne i pułapki wdrożeniowe (na start implementacji)

1. **Miejsce na dysku (WAŻNE przy kompilacji i checkpointach):**
   - Partycja z plikami HoMM3 jest zapełniona w ~99% (po wypakowaniu `lubuntu.vdi` zostało ok. 23 GB wolnego miejsca).
   - Główny dysk systemowy NVMe (`/`, `~`) ma **~190 GB wolnego miejsca** — cały kod roboczy (`~/homm3-ai`), pliki kompilacji C++ (`build/` / `rel/`) oraz checkpointy modeli należy trzymać na dysku NVMe w katalogu domowym, a z katalogu z plikami HoMM3 jedynie linkować zasoby `Data/`, `Maps/`, `Mp3/`.

2. **Pułapka 4: Stabilność konektora C++ i odporność na `SIGSEGV` (`rl/v15/issues.txt`):**
   - W notatkach `vcmi-gym` odnotowano sporadyczne błędy `SIGSEGV` po ~70 tys. kroków w trybie wielowątkowym (`threadconnector`) oraz ostrzeżenia serwera VCMI o nieosiągalnych polach (`Given destination is not reachable!`).
   - **Zalecenie:** uruchamiać środowiska VCMI w **izolowanych procesach potomnych** (zamiast wielu wątków w jednej przestrzeni adresowej procesu treningowego PyTorch) i dodać w wrapperze wektorowym *watchdog* automatycznie restartujący pojedynczy proces workera w razie crasha lub timeoutu — tak, aby wielodniowy trening na 3× RTX 3090 nigdy się nie przerwał.

3. **Pułapka 5: Spójność nazw krawędzi w `vcmi-gym/Makefile` (`edge-typos`):**
   - W `Makefile` znajduje się cel pomocniczy `edge-typos`, który podmienia nazwy krawędzi (`"To"` ↔ `"Has"`, `"Has"` ↔ `"By"`) wyłącznie dla kompatybilności ze starymi modelami autora.
   - **Zalecenie:** przy trenowaniu własnych modeli od zera **nie uruchamiać `make edge-typos`** — trzymać czysty, spójny schemat `v15` pomiędzy `AI/MMAI/schema/v15/constants.h` i plikami Pythona w `rl/v15/`, tak aby wyeksportowany plik `.onnx` był od razu zgodny z oficjalnym `libMMAI.so` w VCMI 1.7.5.

4. **Pułapka 6: ONNX Runtime dla C++ (`AI/MMAI/CMakeLists.txt`):**
   - Kompilacja `MMAI` w C++ wymaga nagłówka `onnxruntime_cxx_api.h` i biblioteki `libonnxruntime.so` (domyślnie szukanych przez CMake lub w `/opt/onnxruntime`).
   - Najczyściej pobrać oficjalne wydanie binarne `onnxruntime-linux-x64-gpu` z GitHuba Microsoftu, rozpakować np. do `~/homm3-ai/deps/onnxruntime` i przekazać do CMake flagę `-DONNXRUNTIME_ROOT=$HOME/homm3-ai/deps/onnxruntime`.

5. **Lokalny sprzęt vs maszyna docelowa 3× RTX 3090:**
   - Lokalna stacja (`i9-13900K` 24 rdzenie / 32 wątki, `125 GiB RAM`, `RTX 2060 6 GB`) świetnie nadaje się do **napisania kodu, kompilacji C++, testów jednostkowych enkodera/symulatora, uruchomienia małego treningu testowego (smoke-test) oraz grania testowych bitew w GUI VCMI 1.7.5**.
   - Docelowy ciężki trening wielodniowy przenosimy przez `git` / Docker na maszynę z **3× RTX 3090 + 128 GB RAM**.

---

## 9. Proponowany plan prac na Dzień 1 implementacji

1. **Etap 1 — Środowisko i kompilacja bazowa:**
   - Utworzenie `~/homm3-ai`, pobranie zależności C++ i `onnxruntime`, kompilacja forka `vcmi` (`mmai-ml`) oraz konektora `pybind11` z `vcmi-gym`.
   - Uruchomienie benchmarku przepustowości `VcmiEnv` na 24–32 wątkach CPU i potwierdzenie poprawnego ładowania zasobów `Data/Maps/Mp3`.
2. **Etap 2 — Pierwszy pełny cykl *Train → Export ONNX → Gra w VCMI 1.7.5*:**
   - Odpalenie krótkiego przebiegu treningowego z poprawioną konfiguracją pamięciową (`BF16`, odcięte gęste krawędzie, lokalne checkpointy bez S3).
   - Eksport modelu testowego do `.onnx` i weryfikacja, że ładuje się w zainstalowanym lokalnie VCMI 1.7.5 (`libMMAI.so`) podczas prawdziwej bitwy.
3. **Etap 3 — Rozpoczęcie właściwych rozszerzeń pod „AlphaGo”:**
   - Projekt rozszerzenia przestrzeni akcji `MMAI` o czary bohatera/stworzeń i fazę taktyki oraz przygotowanie architektury pod **Gumbel Stochastic MuZero**.
