# Kapitel 14: Konfiguration, Plugins & Betrieb

## 14.1 VllmConfig — der Konfigurationsbaum

`vllm/config/` bündelt alle Subsysteme in einem unveränderlichen Objekt, das bei Server-Start aus
CLI-Flags/JSON/YAML gebaut wird und an jede Komponente propagiert wird (EngineCore, Worker,
Executor, Connector). Wichtige Teilbäume:
- `ModelConfig`: Modell-ID, Quantisierung (AWQ/GPTQ/FP8/NVFP4/…), dtype, Max-Seq-Länge.
- `ParallelConfig`: TP/PP/DP/EP-Grade, Pipeline-Scheduling.
- `CacheConfig`: Block-Größe, GPU-Memory-Fraktion, Prefix-Caching, KV-Quantisierungsmodus.
- `CompilationConfig`: torch.compile-Level, CUDAGraphMode, Capture-Größen.
- `SpeculativeConfig`: Draft-Modell, num_speculative_tokens, Method (eagle/mtp/dflash2/…).
- `KVTransferConfig`, `LoRAManager`-Konfig, `StructuredOutputConfig`, `ObservabilityConfig`.

## 14.2 Plugin-System

`vllm/plugins/` + docs/design/plugin_system.md: Extension-Punkte ohne Fork:
- **Attention-Backend-Overrides** (Registry-Override, Kapitel 7).
- **Logits-Processors** (Kapitel 8), **IO-Processors** (mm_processing), **Endpoint-Plugins**
  (zusätzliche HTTP-Routen, endpoint_plugins.md), **LoRA-Resolver-Plugins**.
- Registrierung über Entry-Points; Ladezeitpunkt: Server-Init vor Engine-Start.

## 14.3 Betrieb & Observability

- **Metriken**: Prometheus-Format auf `/metrics`; `vllm/v1/metrics/loggers.py` (PrometheusStatLogger)
  + SchedulerStats pro Iteration (Queue-Längen, Token-Zahlen, Cache-Treffer).
- **Health**: `/health`-Endpoint; Executor-Monitoring (Kapitel 5) meldet Worker-Crashes.
- **Sleep/Wake-Up**: `sleep(level)`/`wake_up(tags)` (EngineCoreClient, core_client.py Zeilen 167–173):
  Level 1 parkt KV-Cache, Level 2 zusätzlich Gewichte — für Multi-Model-Sharing einer GPU.
- **Tracing**: `vllm/tracing/` (OpenTelemetry-Integration); **Profiling**: `vllm/profiler/`
  (Torch-Profiler-Anbindung, Profiler-Events via API).
- **Fehlerdiagnose**: `collect_env.py` sammelt Umgebungs-/Hardware-Info für Bug-Reports;
  `fault_tolerance/` (v1/fault_tolerance/) für Recovery-Pfade.

## 14.4 Lokale Betriebsmerkmale dieses Checkouts

Branch `integrate/dflash2-nvfp4-v4-lmhead` trägt drei lokale Fixes (Commits 2cf8b8ae0, 3dbdd30d1,
8704d5fea) im Bereich DFlash2/NVFP4 — siehe Kapitel 7.4 und 9.3. Für die Architektur gilt: keine
Abweichung von der Upstream-Struktur, nur Kernel-/Wrapper-Ebene.

## Abbildung A24 — Konfigurationsfluss & Plugin-Punkte (Kontextdiagramm)

- **Typ**: Kontextdiagramm mit zentralem Konfigurationsobjekt.
- **Elemente**:
  - Zentral: "VllmConfig (frozen)" als große Box mit sechs Teilboxen: "ModelConfig", "ParallelConfig", "CacheConfig", "CompilationConfig", "SpeculativeConfig", "KVTransferConfig".
  - Links: "CLI / JSON / YAML" → Pfeil zu VllmConfig ("bauen").
  - Rechts (Verbraucher, je eine Box): "EngineCore", "Worker", "Executor", "KVConnector", "API-Server" — feste Kanten von VllmConfig ("propagieren, read-only").
  - Unten: Rahmen "Plugin-System" mit fünf kleinen Boxen: "Attention-Backend-Override", "Logits-Processor", "IO-Processor", "Endpoint-Plugin", "LoRA-Resolver" — gepunktete Kanten zu den jeweiligen Verbrauchern (z. B. Backend-Override → Worker).
  - Oben rechts: kleine Boxen "/metrics (Prometheus)", "/health", "tracing (OTel)" mit gepunkteten Kanten vom API-Server bzw. EngineCore.
- **Layout**: VllmConfig exakt in der Mitte; Verbraucher in einem Bogen rechts; Plugin-Rahmen unten
  quer; Quellen links. Max. 14 primäre Elemente.
- **Farbcodierung**: Config blau, Verbraucher grau, Plugins orange, Observability grün.
- **Besonderheit**: Fußnote: "VllmConfig ist nach Init unveränderbar — Änderungen erfordern Neustart."
