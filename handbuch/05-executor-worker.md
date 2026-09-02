# Kapitel 5: Executor & Worker

## 5.1 Zweck

Der `Executor` ist die Brücke zwischen EngineCore (CPU-Prozess) und den GPU-Workern. Er kapselt
die Prozess-/Cluster-Architektur hinter einer einheitlichen Schnittstelle (`vllm/v1/executor/abstract.py`):
`execute_model()`, `sample_tokens()`, `collective_rpc()`, `check_health()`.

Implementierungen:
- `UniprocExecutor`: Ein Prozess, eine GPU — Entwicklung/Tests.
- `MultiprocExecutor` (multiproc_executor.py, Zeile 111): Standard für Multi-GPU. Startet N Worker-Prozesse
  (N = TP×PP), kommuniziert über `MessageQueue` auf Shared-Memory-RingBuffer-Basis
  (`vllm/distributed/device_communicators/shm_broadcast.py`: `ShmRingBuffer` Zeile 250, `MessageQueue` Zeile 464).
  `FutureWrapper` (Zeile 78) implementiert asynchrone Ergebnisabholung; ein separater Monitor-Thread
  (`start_worker_monitor`, Zeile 298) überwacht Worker-Lebensfähigkeit und löst Failure-Callbacks aus.
- `RayExecutor` / `RayExecutorV2`: Ray-Actor-basiert, für Multi-Node-Setups.

## 5.2 Worker-Lebenszyklus (GPU-Worker)

`Worker(WorkerBase)` in `vllm/v1/worker/gpu_worker.py` (Zeile 143) durchläuft pro Prozess:
1. `init_device()` (Zeile 318): CUDA-Context, Parallelism-Gruppen beitreten (TP/PP/DP/EP via
   `vllm/distributed/parallel_state.py`), Device-Communicator initialisieren.
2. `load_model()` (Zeile 458): Modellgewichte laden (Sharded per TP-Rank), optional dummy weights
   für Profiling-Läufe.
3. `determine_available_memory()` (Zeile 483): Profiling-Forward mit maximaler Batch → freier
   Speicher messen → KV-Cache-Größe ableiten (Kapitel 4).
4. `compile_or_warm_up_model()` (Zeile 707): torch.compile-Pass + CUDA-Graph-Captures (Kapitel 10).
5. Betriebsmodus: `execute_model()` (Zeile 1066) und `sample_tokens()` (Zeile 1059) werden als
   RPCs vom Executor aufgerufen; dazwischen bleibt der Worker-Thread im Idle-Wait auf der MessageQueue.

Wichtig: Der Worker besitzt das Model Runner-Objekt (Kapitel 6); alle GPU-Zustände (KV-Pools,
Input-Buffers, BlockTables) leben ausschließlich im Worker-Prozess. Der EngineCore kennt nur
serialisierte SchedulerOutputs.

## 5.3 Collective RPC-Semantik

`collective_rpc(method, args)` sendet die Methode an alle Worker; Ergebnisse werden aggregiert
(`_aggregate`, Zeile 402 — typisch: nur Rank 0 liefert Daten, z. B. Sample-Ergebnisse). Bei PP
(Pipeline Parallelism) werden IntermediateTensors zwischen Stufen transportiert
(`AsyncIntermediateTensors`, gpu_worker.py Zeile 111).

## 5.4 Fehlerbehandlung

Worker-Crash → Monitor-Thread erkennt Dead-Handle → FailureCallback → EngineCore stoppt kontrolliert
und meldet den Fehler zum Client (statt zu hängen). `register_failure_callback` (Zeile 334) ist der
Hook dafür.

## Abbildung A10 — Executor-Architektur (Multiproc)

- **Typ**: Kontextdiagramm mit Prozessrahmen.
- **Scope**: EngineCore-Prozess, MultiprocExecutor, N Worker-Prozesse; GPU ausgeblendet (kommt in A11).
- **Elemente**:
  - Rahmen "EngineCore-Prozess": Box "EngineCore".
  - Rahmen "MultiprocExecutor" (im EngineCore-Prozess): Boxen "collective_rpc()", "FutureWrapper", "Monitor-Thread (worker liveness)".
  - N gestapelte Rahmen "Worker-Prozess rank i" (i=0..N-1): je eine Box "Worker (gpu_worker.py)" mit Methodenliste init_device · load_model · execute_model · sample_tokens.
  - Zwischenrahmen: "Shared Memory: ShmRingBuffer × 2 (request/response) pro Worker" als kleine Symbole auf den Kanten.
- **Kanten**:
  - EngineCore → collective_rpc: fest "execute_model(SchedulerOutput) / sample_tokens()"
  - collective_rpc → Worker i: gestrichelt "MessageQueue.put((method, args))" [SHM]
  - Worker i → FutureWrapper: gestrichelt "MessageQueue.put(result)" [SHM]
  - Monitor-Thread → Worker i: gepunktet "health check (periodisch)"
  - Monitor-Thread → EngineCore: gepunktet "failure callback (bei Crash)"
- **Layout**: EngineCore links, Executor Mitte, Worker-Stapel rechts (vertikal, 3 sichtbar + "…").
  SHM-Symbole als kleine Rechtecke mit Doppelkopf-Pfeil auf jeder Kante.
- **Farbcodierung**: CPU-Prozesse grau, SHM orange, Worker blau.

## Abbildung A11 — Worker-Innenaufbau (ein GPU-Prozess)

- **Typ**: Komponenten-Diagramm innerhalb eines Prozessrahmens.
- **Elemente** (alle exakte Klassennamen):
  - Rahmen "OS-Prozess: worker rank r" enthält:
    - "Worker (WorkerBase)" — Einstiegspunkt für RPCs.
    - "ModelRunner (GPUModelRunner, v1/worker/gpu/model_runner.py)" mit Teilboxen: "RequestState", "InputBatch/InputBuffers", "BlockTables", "ModelState (Default/EncoderDecoder/MambaHybrid)", "Sampler", "Speculator (optional)", "CudaGraphManager".
    - "Parallel State: TP/PP/DP/EP Gruppen" (kleine Box unten).
    - "Device Communicator (pynccl/custom all-reduce)" (kleine Box unten).
  - Rechts daneben: Rahmen "GPU r" mit drei gestapelten Rechtecken: "Model-Weights (sharded)", "KV-Cache Pools (paged)", "CUDA Graphs + Input-Buffers".
- **Kanten**:
  - Worker → ModelRunner: fest "execute_model(sched_out)"
  - ModelRunner → Sampler: fest "logits → tokens"
  - ModelRunner → Speculator: gepunktet {speculative_config != null} "propose()/verify()"
  - ModelRunner → CudaGraphManager: fest "dispatch(batch_desc)"
  - Device Communicator ↔ GPU: dick "NCCL kernels"
  - ModelRunner → GPU-Rechtecke: fest "Tensor-Operationen"
- **Layout**: Prozessrahmen links (2/3), GPU-Rechteck rechts (1/3). Innerhalb ModelRunner: horizontale
  Reihe der Teilboxen; Speculator und CudaGraphManager unterhalb.
- **Legende**: gepunktete Kante = optionaler Pfad. Fußnote: "Bei PP: zusätzlich AsyncIntermediateTensors
  zur Nachbarstufe."
