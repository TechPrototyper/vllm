# Kapitel 13: API-Ebene & Protokolle

## 13.1 Zweck

Die API-Schicht (`vllm/entrypoints/`) übersetzt externe Protokolle in Engine-Aufrufe und zurück.
Sie ist bewusst dünn: Validierung, Tokenisierung (via InputProcessor), Streaming-Verpackung —
keine Inferenzlogik.

## 13.2 HTTP-Server

- `openai/api_server.py` (59 Zeilen): Erzeugt die FastAPI-App; der eigentliche Aufbau erfolgt über
  `register_vllm_serve_api_routers(app)` (`entrypoints/serve/__init__.py`, Zeile 19), das alle
  Router registriert — OpenAI-kompatible Endpoints:
  - `/v1/chat/completions` (chat_completion/, inkl. Tool-Calling-Parsing via tool_parsers)
  - `/v1/completions` (completion/)
  - `/v1/responses` (responses/, neues Responses-API-Format)
  - `/v1/models`, `/v1/embeddings` (pooling/), Speech-to-Text (speech_to_text/), Anthropic- und
    Cohere-kompatible Varianten (anthropic/, cohere/).
- **Streaming**: SSE (Server-Sent Events) pro Request; `sse_keep_alive.py` hält Leerverbindungen
  lebendig. Jeder Chunk = ein `EngineCoreOutputs`-Update → detokenisiertes Delta.
- **Batch-Verarbeitung**: `run_batch.py` für Offline-Batch-Läufe über die API.
- **MCP-Integration**: `entrypoints/mcp/` stellt vLLM als MCP-Tool-Provider bereit.

## 13.3 gRPC

`grpc_server.py`: Alternative zu HTTP für latenzkritische Clients (binäre Protokolle statt JSON/SSE);
gleiche Engine-Anbindung, eigene Serialisierung.

## 13.4 Request-Lebenszyklus auf API-Ebene

1. HTTP-Handler validiert Payload (Schema-Checks, Auth-Header falls konfiguriert).
2. `InputProcessor` tokenisiert Prompt, prüft MM-Inhalte, erzeugt `EngineCoreRequest`.
3. `AsyncLLM.generate()` öffnet eine `RequestOutputCollector` (asyncio.Queue) und registriert die
   Request beim OutputProcessor.
4. Der Output-Handler-Task (Kapitel 1) konsumiert `EngineCoreOutputs`, wendet Stop-Conditions an,
   push't Deltas in die Collector-Queue.
5. HTTP-Handler streamt aus der Queue (SSE) bzw. wartet synchron (gRPC/non-streaming).
6. Bei Abbruch (Client disconnect): `abort_requests()` propagiert bis zum Scheduler.

## 13.5 Skalierung

`entrypoints/scale_out/`: Horizontale Skalierung mehrerer Engine-Instanzen hinter einem Router
(DP-auf-Cluster-Ebene, komplementär zum internen DP des EngineCores).

## Abbildung A23 — API-Ebenen-Stapel (Schichtendiagramm)

- **Typ**: Schichten-Diagramm (horizontal gestapelt), Hauptfluss vertikal.
- **Elemente** (Schichten von oben nach unten, exakte Namen):
  - "Client" (extern)
  - "Transport: HTTP/SSE | gRPC" (mit zwei Unterboxen "FastAPI/Uvicorn" und "grpc_server")
  - "Router: chat · completion · responses · models · embeddings · stt · anthropic · cohere"
  - "Serving-Logik (ServingChat/ServingCompletion): Validierung, Chat-Template, Tool-Parser"
  - "InputProcessor: Tokenisierung, MM-Prüfung → EngineCoreRequest"
  - "AsyncLLM / LLMEngine (EngineClient)"
  - "EngineCoreClient (ZMQ-Grenze)" ← hier endet die API-Schicht; darunter Verweisbox "[→ Kapitel 2]"
  - Rückweg (rechts, aufwärts gerichtet): "EngineCoreOutputs → OutputProcessor → Detokenizer → RequestOutputCollector → SSE-Chunks"
- **Kanten**: fester absteigender Pfeil links (Hauptpfad), fester aufsteigender Pfeil rechts
  (Rückpfad); beide mit Beschriftung je Übergang. Gepunktete Kante "abort()" vom Client-Rand quer
  zur AsyncLLM-Box.
- **Layout**: 7 horizontale Bänder; Rückpfad als separate rechte Spalte. Max. 8 Bänder.
- **Farbcodierung**: Transport grau, Logik blau, Engine-Grenze orange (dicke Linie mit Label
  "Prozessgrenze (ZMQ)").
