# Kapitel 1: Systemüberblick & Einstiegspunkte

## 1.1 Zweck

vLLM ist ein hochperformantes LLM-Inferenz-Framework. Auf Architekturebene besteht es aus
zwei grundlegenden Nutzungsmodi, die auf derselben Engine aufsetzen:

1. **Offline-Inferenz** über die Python-Klasse `LLM` (`vllm/entrypoints/llm.py`) — der Aufrufer
   lebt im selben Prozess wie die Engine.
2. **Online-Serving** über `vllm serve` — ein FastAPI/Uvicorn-Server (`vllm/entrypoints/openai/api_server.py`,
   Router-Registrierung in `vllm/entrypoints/serve/__init__.py::register_vllm_serve_api_routers`)
   spricht OpenAI-kompatible Endpoints (/v1/chat/completions, /v1/completions, /v1/responses,
   /v1/models u. a.) sowie gRPC (`vllm/entrypoints/grpc_server.py`).

Beide Modi landen bei einer Instanz von `VllmConfig` (`vllm/config/`), die alle Teilkonfigurationen
(Model, Parallelism, Cache, Compilation, Speculative Decoding, KV-Transfer, LoRA, Plugins …) bündelt
und als Single Source of Truth durch alle Ebenen propagiert wird.

## 1.2 Komponenten

| Komponente | Pfad | Rolle |
|---|---|---|
| `LLM` | vllm/entrypoints/llm.py | Offline-API, erzeugt intern eine `LLMEngine` |
| `LLMEngine` | vllm/v1/engine/llm_engine.py | Synchroner Engine-Client (Blocking) |
| `AsyncLLM` | vllm/v1/engine/async_llm.py | Asynchroner Engine-Client, asyncio-basiert, Output-Handler-Task |
| `EngineCoreClient` | vllm/v1/engine/core_client.py | Abstrakte Schnittstelle zwischen Client und EngineCore (In-Prozess oder MP via ZMQ) |
| `EngineCore` | vllm/v1/engine/core.py | Herzstück: Scheduler + Executor, läuft in eigenem Prozess |
| `OutputProcessor` | vllm/v1/engine/output_processor.py | Aggregiert Token-Updates zu RequestOutputs, Stop-Condition-Check |
| `IncrementalDetokenizer` | vllm/v1/engine/detokenizer.py | Inkrementelle Token→Text-Umwandlung |
| `InputProcessor` | vllm/v1/engine/input_processor.py | Prompt-Tokenisierung, MM-Prüfung, EngineCoreRequest-Erzeugung |
| FastAPI-App | vllm/entrypoints/openai/api_server.py | HTTP-Endpunkte, SSE-Streaming |
| `VllmConfig` | vllm/config/ | Konfigurationsbaum, wird an alle Subsysteme verteilt |

## 1.3 Datenfluss (Online-Pfad)

HTTP-Request → FastAPI-Router → `ServingChat`/`ServingCompletion` → `InputProcessor`
(Tokenisierung, SamplingParams-Validierung) → `AsyncLLM.generate()` → `EngineCoreClient.add_request()`
(ZMQ-Dealer-Socket zum EngineCore-Prozess) → [Kapitel 2] → `EngineCoreOutputs` per ZMQ zurück →
`OutputProcessor.process_outputs()` (Detokenisierung, Stop-Check) → `RequestOutputCollector`
(asyncio.Queue pro Request) → SSE-Chunks zurück zum Client.

Der Offline-Pfad unterscheidet sich nur dadurch, dass `LLMEngine` synchron wartet statt eines
asyncio-Eventloops zu nutzen; die Engine-Seite ist identisch.

## 1.4 Grenzen & Invarianten

- Exakt eine EngineCore-Instanz pro Server-Prozess; Worker-Prozesse existieren nur unterhalb des Executors.
- `VllmConfig` ist nach Initialisierung unveränderbar (frozen); Änderungen erfordern Neustart.
- Alle Token-IDs bleiben ganzzahlig bis zur Detokenisierung — Text erscheint erst auf Client-Seite.

## Abbildung A1 — Systemkontextdiagramm (Level 100/200-Grenze)

- **Typ**: Kontextdiagramm (C4-Level-2-artig), Hauptfluss links→rechts.
- **Scope**: Prozesse und externe Akteure sichtbar; interne Klassen ausgeblendet (die kommen in A2/A3).
- **Elemente** (Boxen mit exakter Beschriftung):
  - "Client-Anwendung" (extern, grau)
  - "API-Server-Prozess" (Rahmen, hellgrau) enthält: "FastAPI/Uvicorn", "OpenAI-Router (chat, completion, responses, models)", "gRPC-Server (optional)"
  - "EngineCore-Prozess" (Rahmen, hellblau) enthält: "EngineCore", "Scheduler", "Executor"
  - "Worker-Prozesse (N = TP×PP×DP)" (gestapelte Boxen, blau) enthalten: "GPU-Worker", "Model Runner", "KV-Cache (GPU-Memory)"
  - "HuggingFace Hub / Modell-Repository" (extern, grau)
  - "Prometheus-Scrape-Ziel" (extern, grau)
- **Kanten**:
  - Client → API-Server: fest, "HTTP/SSE · POST /v1/chat/completions"
  - API-Server → EngineCore: gestrichelt, "ZMQ (add_request / get_output)"
  - EngineCore → Worker(n): fest, "collective_rpc (execute_model, sample_tokens)"
  - Worker ↔ Worker: dick, "NCCL AllReduce (TP)"
  - HF-Hub → API-Server: gepunktet, "Modell-/Tokenizer-Download (einmalig)"
  - API-Server → Prometheus: gepunktet, "Metrics-Endpoint :8000/metrics"
- **Layout**: 5 Spalten; Client ganz links, HF-Hub oben rechts, Prometheus unten rechts. Rahmen
  umfassen ihre Kinder strikt. Pfeile kreuzen sich nicht (Kantenführung über/unter Boxen).
- **Legende**: grau = extern, hellblau = Engine, blau = GPU-Nähe, gestrichelt = asynchron/ZMQ,
  dick = hoher Datendurchsatz. Legendenfeld unten rechts, 6 Einträge.
- **Maßstab**: Vektor-SVG, Mindestbreite 24 cm bei Druck.

## Abbildung A2 — Prozess- & Thread-Landschaft

- **Typ**: Layout-Diagramm mit Prozessrahmen und Threads als Linien darin.
- **Scope**: Einzelner `vllm serve`-Start mit TP=2, DP=1. Sichtbar: alle OS-Prozesse und deren
  Haupt-Threads; GPU-Speicherblöcke als Rechtecke am unteren Rand.
- **Elemente**:
  - Rahmen "OS-Prozess: api_server" enthält Threads: "main (uvicorn)", "output_handler (asyncio-Task)", "ZMQ-I/O-Thread".
  - Rahmen "OS-Prozess: engine_core" enthält: "main-thread: run_busy_loop()" mit drei sequenziellen Phasen-Boxen "input_queue drain" → "step() (schedule+execute)" → "output_queue publish".
  - Rahmen "OS-Prozess: worker rank 0" und "worker rank 1" (identisch aufgebaut): "main-thread: Worker.execute_model()", daneben GPU-Rechteck "GPU 0: Model-Weights | KV-Cache Pools | CUDA Graphs" bzw. "GPU 1: …".
  - Optionaler Rahmen "OS-Prozess: detokenizer" (wenn konfiguriert) — hier: ausgeblendet, Fußnote.
- **Kanten**:
  - api_server → engine_core: gestrichelt "ZMQ DEALER/ROUTER (ipc:///…)"
  - engine_core → worker 0/1: fest "multiprocessing.Pipe / MessageQueue (SHM RingBuffer)"
  - worker 0 ↔ worker 1: dick "NCCL communicator (TP-Gruppe)"
  - jeder Worker → eigenes GPU-Rechteck: fest "CUDA context"
- **Layout**: horizontal: api_server (links), engine_core (Mitte), workers (rechts, vertikal gestapelt),
  GPU-Rechtecke direkt unter ihrem Worker. SHM-RingBuffer als kleines Symbol auf der Kante engine_core→worker.
- **Farbcodierung**: Prozessrahmen grau, Threads schwarz, GPU grün, Netzwerk orange.
- **Besonderheit**: Fußnotenzeile: "Bei DP>1 existiert pro DP-Rank ein eigener engine_core-Prozess (DPEngineCoreProc)."
