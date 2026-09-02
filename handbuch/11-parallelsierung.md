# Kapitel 11: Verteilte Parallelisierung

## 11.1 Zweck

Große Modelle und hohe Durchsätze erfordern Parallelisierung über mehrere GPUs/Nodes. vLLM
unterstützt fünf orthogonal kombinierbare Dimensionen, verwaltet über `vllm/distributed/parallel_state.py`:

| Dimension | Gruppe (Accessor) | Semantik |
|---|---|---|
| Tensor Parallelism (TP) | `get_tp_group()` (Zeile 1389) | Modell-Schichten horizontal aufgespalten; AllReduce pro Layer |
| Pipeline Parallelism (PP) | `get_pp_group()` (Zeile 1405) | Layer-Sequenz in Stufen; IntermediateTensors zwischen Stufen |
| Data Parallelism (DP) | `get_dp_group()` (Zeile 1413) | Identische Replikate, Request-Verteilung (DPEngineCoreProc, Kapitel 2) |
| Expert Parallelism (EP) | `get_ep_group()` (Zeile 1421) | MoE-Experten auf GPUs verteilt; All-to-All Dispatch |
| Elastic EP / EPLB | `get_eplb_group()` (Zeile 1433) | Lastverteilung für Experten zur Laufzeit (elastic_ep/, eplb/) |
| Context/PCP | `get_pcp_group()` (Zeile 1445) | Kontext-Parallelism für sehr lange Sequenzen |

Zusätzlich: `get_world_group()` (Zeile 1293), `get_inner_dp_world_group()` (Zeile 1298);
Initialisierung via `init_distributed_environment()` (Zeile 1586) und
`init_model_parallel_group()` (Zeile 1315). `GroupCoordinator` (Zeile 380) kapselt eine
Kommunikationsgruppe (Ranks, Backend, collective-Operationen).

## 11.2 Device Communicators

`vllm/distributed/device_communicators/` wählt die konkrete Kommunikationsimplementierung:
- `pynccl.py` / `cuda_communicator.py`: NCCL-basiert (Standard Multi-GPU/Multi-Node).
- `custom_all_reduce.py`, `quick_all_reduce.py`, `flashinfer_all_reduce.py`: Optimierte
  AllReduce-Varianten für kleine Nachrichten (Intra-Node, NVLink).
- `symm_mem.py`: Symmetric-Memory-Kollektive (CUDA IPC).
- `ray_communicator.py`: Ray-basiert (Multi-Node ohne direkte GPU-Zugriffe).
- `all2all.py`: Für EP-Dispatch.
- `shm_broadcast.py`: Shared-Memory-RingBuffer — hier aber als Prozesskommunikation (Kapitel 5),
  nicht als GPU-Kollektiv.

## 11.3 Kommunikationsschicht

- Intra-Node: NVLink + pynccl/custom all-reduce.
- Inter-Node: TCP/RDMA über NCCL; `vllm/ray/` für Cluster-Orchestrierung.
- Gewichtetransfer: `weight_transfer/` (z. B. für Sleep/Wake-Up und dynamisches Model-Sharing).

## Abbildung A20 — Parallelisierungsgruppen (Layout-Diagramm)

- **Typ**: Layout-Diagramm einer GPU-Matrix (Beispiel: TP=2, PP=2, DP=2 → 8 GPUs).
- **Elemente**:
  - Raster 2×2×2 dargestellt als drei gestapelte Ebenen "DP rank 0" und "DP rank 1"; jede Ebene ein
    2×2-Raster aus GPU-Boxen "GPU (tp_rank, pp_rank)".
  - Farbige Überlagerungen: TP-Gruppen = horizontale Paare (blau umrandet), PP-Gruppen = vertikale
    Paare (rot umrandet), EP-Gruppe = punktierte Umrandung quer über alle GPUs einer DP-Ebene
    (nur bei MoE-Modellen aktiv — Fußnote).
  - Unten: Rahmen "GroupCoordinator-Instanzen" mit kleinen Boxen "tp_group", "pp_group", "dp_group",
    "ep_group", "world_group" — je eine gepunktete Kante zur jeweiligen GPU-Gruppe.
  - Rechts: kleine Legende der Kommunikationsarten: "AllReduce (TP, dick)", "Send/Recv IntermediateTensors (PP, Pfeilpaar)", "Request-Verteilung (DP, gestrichelt)".
- **Kanten**: dicker Doppelpfeil innerhalb der TP-Paare; Pfeilpaar senkrecht für PP; gestrichelte
  Kante von "DPEngineCoreProc" (oben rechts, kleine Box) zu beiden DP-Ebenen.
- **Layout**: DP-Ebenen nebeneinander (links/rechts), je 2×2-Raster darunter; Coordinator-Rahmen
  unten quer. Max. 12 primäre Elemente.
- **Farbcodierung**: TP blau, PP rot, EP orange-punktiert, DP grau-gestrichelt.
- **Besonderheit**: Fußnotenzeile: "Bei EP: zusätzlich All-to-All zwischen Expert-Platzierungen;
  EPLB balanciert Expertenlast zur Laufzeit."
