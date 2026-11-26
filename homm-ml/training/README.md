# HoMM3 VCMI v15 — Trening Multi-GPU (3× RTX 3090) i Symulacja Bitew

Pakiet produkcyjny przygotowany pod maszynę **AMD Threadripper PRO 3945WX (24 wątki) + 123 GiB RAM + 3× NVIDIA RTX 3090 (3× 24 GB = 72 GB VRAM)**.

Zawiera dwie kompletne generacje potoku treningowego kompatybilne w 100% ze schematem C++ `MMAI v15` (`libMMAI.so` + ONNX Runtime):
1. **Wersja docelowa (`EHGT` + Async Actor-Learner + Elastic RAM Replay + Liga Self-Play)** — [ehgt_model.py](ehgt_model.py), [async_collector.py](async_collector.py), [replay_buffer.py](replay_buffer.py), [train_async.py](train_async.py), [launch_train_target.sh](launch_train_target.sh):
   - **Entity-Hex Graph Transformer (`EHGT`):** 2 warstwy taktycznego rdzenia relacyjnego (`MeleeDmg`, `ShootDmg`, `ActsBefore`, `Blocks`, `Occupies`, `Adjacent`) + **6-warstwowy globalny Transformer (`d=256, nhead=8`)** widzący jednocześnie wszystkie `165` heksów, oddziały i graczy + dekoder akcji z **Intra-Candidate Self-Attention** na legalnych ruchach.
   - **Asynchroniczna pula `60` aren C++ VCMI (`cuda:2`) + ciągły 2-GPU DDP Learner (`cuda:0 + cuda:1`):** całkowity brak bariery *lockstep* na wolnych turach oraz zero przestojów CPU w trakcie backpropu GPU.
   - **Zero-FD / Zero-Pickle `SharedMemory` Ring:** segmenty trajektorii (`64` kroki) oraz aktualizacje wag przesyłane są przez stałe bufory POSIX `SharedMemory` bez wycieków deskryptorów plików.
   - **Elastyczny bufor powtórek w RAM (`49 152` stanów bitew, ~16 GB RAM) + Dual-Clip PPO + destylacja PPG + Liga Self-Play (`MMAI_MODEL`).**
2. **Wersja bazowa (`GENConv GNN` + synchroniczny 3-GPU DDP)** — [train_ddp.py](train_ddp.py), [launch_train_3gpu.sh](launch_train_3gpu.sh).

---

## Najważniejsze komendy

```bash
source $HOMM_ROOT/activate.sh
cd $HOMM_ROOT
```

### 1. Uruchomienie / wznowienie docelowego treningu 11,5 h (`EHGT` Async, 3× RTX 3090)
```bash
$HOMM_ROOT/training/launch_train_target.sh
```
*(Skrypt automatycznie wznawia z ostatniego atomowego checkpointu dzięki `--auto-resume` i instaluje najnowsze modele ONNX jako `homm_target_v15_latest.onnx` oraz `homm_target_v15_best.onnx`).*

### 2. Sprawiedliwy turniej na lustrzanych armiach (`--mirror-armies`) — w tym vs oficjalny GNN `vcmi-gym` (`v2.1`)
```bash
python -m training.simulate_battles \
    --mode benchmark \
    --config $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/config.json \
    --weights $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/checkpoints/best/model_weights.pt \
    --opponents StupidAI,VIPBot,HARBot,BattleAI,vcmi_gym_v21,SAVES/ai_models/homm_simple_v15_best.onnx \
    --mirror-armies \
    --episodes 80 \
    --num-envs 8
```

### 3. Wizualny zapis przebiegu bitwy tura po turze (`replay` ANSI)
```bash
python -m training.simulate_battles \
    --mode replay \
    --config $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/config.json \
    --weights $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/checkpoints/best/model_weights.pt \
    --opponents BattleAI \
    --mirror-armies \
    --episodes 2 \
    --replay-out $HOMM_ROOT/checkpoints/target_ehgt_v15_12h/sample_replay.txt
```

### 4. Natywna symulacja w silniku C++ VCMI (`mlclient-cli` + ONNX Runtime)
```bash
python -m training.simulate_battles \
    --mode vcmi-cli \
    --onnx-model SAVES/ai_models/homm_target_v15_best.onnx \
    --opponents BattleAI \
    --episodes 10
```
