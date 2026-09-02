# Kapitel 10: CUDA Graphs & Kompilierung

## 10.1 Zweck

Kernel-Launch-Overhead dominiert kurze Decode-Steps. vLLM eliminiert ihn zweistufig:
1. **torch.compile** (`vllm/compilation/`): Der Modell-Forward wird zu optimierten Graphen
   kompiliert (Inductor-Codegen, Fusion-Passes in `passes/`, Caching in `caching.py`).
2. **CUDA Graphs**: Die kompilierten Pfade werden als CUDA-Graph-Captures replanbar gemacht —
   ein Replay ersetzt Dutzende Kernel-Launches durch einen einzigen Graph-Start.

## 10.2 Moden & Dispatcher

`CudagraphDispatcher` (`vllm/v1/cudagraph_dispatcher.py`, Zeile 15) berechnet bei Init die
Capture-Menge: `initialize_cudagraph_keys()` (Zeile 166) erzeugt gepaddete Batch-Größen (aus
`_compute_bs_to_padded_graph_size()`, Zeile 72) plus LoRA-Fälle (`_get_lora_cases()`, Zeile 111).
Modi (`CUDAGraphMode`):
- `FULL`: Ganzer Forward als ein Graph (nur decode-tauglich, feste Buffer).
- `PIECEWISE`: Forward in Segmente aufgeteilt; nur die graph-kompatiblen Segmente werden gecastet,
  dynamische Teile (z. B. variable Attention-Längen) laufen eager dazwischen
  (`breakable_cudagraph.py`, `piecewise_backend.py`).
- `NONE`: kein Capture.

Pro Worker: `CudaGraphManager` (`vllm/v1/worker/gpu/cudagraph_utils.py`, Zeile 108) mit
`capture()` (Zeile 312), `dispatch(desc)` (Zeile 404 → wählt den kleinsten passenden gepaddeten
Graph), `run_fullgraph()` / `run_pw_graph()` (Zeilen 434/455). `ModelCudaGraphManager` (Zeile 463)
ist die Modell-spezifische Variante; Speculatoren besitzen eigene Manager
(`SpeculatorCudaGraphManager`, autoregressive/cudagraph_utils.py).

DP-Synchronisation: Vor jedem Dispatch synchronisieren alle DP-Ranks ihre Token-Zahl
(AllReduce), damit jeder Rank denselben Graph replant (`dispatch_cg_and_sync_dp`,
gpu/cudagraph_utils.py).

## 10.3 Memory-Profilierung

`profile_cudagraph_memory()` (Zeile 707) misst den zusätzlichen Speicherbedarf der Captures vor
der KV-Cache-Allokation — deshalb läuft das Profiling (Kapitel 4/5) nach dem Graph-Capture.

## 10.4 Grenzen

- Datenabhängige Kontrolle (z. B. F.embedding mit dynamischen Indizes) bricht Captures — deshalb
  werden solche Operationen bewusst außerhalb des kompilierten Forwards ausgeführt
  (DFlash2-Erlebnis, Commit 8704d5fea).
- Encoder-Decoder-Modelle mit dynamischen Encoder-Inputs laufen im Eager-Modus
  (`skip_compiled` in execute_model, Kapitel 6).

## Abbildung A19 — CUDA-Graph-Dispatch (Aktivitätsdiagramm)

- **Typ**: Aktivitätsdiagramm mit zwei Schwimmbahnen ("Init" oben, "Betrieb" unten).
- **Schwimmbahn Init** (sequenziell):
  - "VllmConfig: cudagraph_mode + capture-größen bestimmen"
  - "CudagraphDispatcher.initialize_cudagraph_keys(): gepaddete Batch-Deskriptoren (+LoRA-Fälle)"
  - "Profile-Run: forward mit max-Batch (Speicher messen)"
  - "CudaGraphManager.capture(): FULL- und/oder PIECEWISE-Captures je Größe"
  - "KV-Cache-Größe aus Restspeicher ableiten"
- **Schwimmbahn Betrieb** (pro Iteration):
  - Start: "execute_model: num_reqs, num_toks bekannt"
  - "dispatch(batch_desc): kleinsten gepaddeten Graph wählen"
  - Entscheidung "FULL möglich?" → Ja: "run_fullgraph() (ein Replay)"; Nein: "PIECEWISE: Graph-Segmente replayen, dynamische Segmente eager"
  - "DP-Ranks synchronisieren Token-Zahl (AllReduce)" [vor der Ausführung]
  - Endzustand: "Forward-Ergebnis"
- **Kanten**: fest = sequenziell; Entscheidungsdiamant mit Ja/Nein; AllReduce als paralleles Symbol
  (gestapelte Rechtecke) neben der Dispatch-Kante.
- **Layout**: Init-Bahn horizontal oben (5 Schritte), Betrieb-Bahn horizontal unten (5 Schritte);
  vertikale Verbindungslinie "Init → Betrieb" zwischen den Bahnen.
- **Farbcodierung**: Init grau, Betrieb blau, Synchronisation orange.
