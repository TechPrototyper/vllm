# vLLM Architektenhandbuch — Struktur & Stilrichtlinie

Stand: 28.08.2026 · Basis: Branch `integrate/dflash2-nvfp4-v4-lmhead` (Commit 2cf8b8ae0)
Zielgruppe: Softwarearchitekten und erfahrene ML-Infrastrukturingenieure (Level 200).
Abbildungssprache: Spezifikationen für High-End-Profi-Zeichner; Abbildungen werden separat gebaut.

## Ziel & Abgrenzung

Das Handbuch beschreibt die Architektur des vorliegenden vLLM-Checkout auf Level 200:
Komponenten, Datenflüsse, Prozess-/Thread-Grenzen, Zustandsmaschinen und Schnittstellen.
Es wird bewusst KEIN PyTorch- oder CUDA-Quellcode erörtert. Kernel-Details erscheinen nur
als benannte Bausteine mit Funktionsbeschreibung (z. B. "Rejection-Sampling-Kern"), nicht als
Implementierung.

## Kapitelplan

| # | Titel | Kerninhalt | Abbildungen |
|---|-------|-----------|-------------|
| 1 | Systemüberblick & Einstiegspunkte | LLM-Klasse vs. Online-Server, Prozesslandschaft, VllmConfig | A1, A2 |
| 2 | EngineCore: Herzstück der Inferenz | EngineCore/-Proc, Busy-Loop, Input-Queue, DP-Varianten | A3, A4 |
| 3 | Scheduling | Scheduler, Chunked Prefill, Preemption, Async Scheduling | A5, A6 |
| 4 | KV-Cache-Management | PagedAttention, BlockPool, Prefix-Caching, KVCacheSpecs | A7, A8, A9 |
| 5 | Executor & Worker | Multiproc/Ray/Uniproc, Worker-Lebenszyklus, GPU-Worker | A10, A11 |
| 6 | Model Runner V2 | execute_model-Pipeline, RequestState/InputBatch/BlockTables, ModelState | A12, A13 |
| 7 | Attention-Backends | Backend-Auswahl, Registry, FlashAttention/FlashInfer/MLA/Mamba | A14 |
| 8 | Sampling & Logits-Verarbeitung | Sampler, Penalties, Logits-Processors, Structured Output | A15 |
| 9 | Spekulatives Dekodieren | Speculator-Hierarchie, DFlash/DFlash2/DSpark/Eagle/MTP, Rejection Sampling | A16, A17, A18 |
| 10 | CUDA Graphs & Kompilierung | CudagraphDispatcher, FULL/PIECEWISE, torch.compile-Integration | A19 |
| 11 | Verteilte Parallelisierung | TP/PP/DP/EP, GroupCoordinator, Device Communicators | A20 |
| 12 | KV-Transfer & Disaggregation | KVConnector-V1, NIXL Push/Pull, Offloading, KV-Events | A21, A22 |
| 13 | API-Ebene & Protokolle | FastAPI/Uvicorn, OpenAI-kompatible Endpoints, gRPC, Streaming | A23 |
| 14 | Konfiguration, Plugins & Betrieb | VllmConfig-Baum, Plugin-System, Metriken, Health, Sleep/Wake | A24 |

Jedes Kapitel folgt dem Schema: Zweck → Komponenten (mit Pfad-Referenzen) → Datenfluss →
Zustände/Grenzen → Abbildungsspezifikation(en) → Anmerkungen für den Zeichner.

## Stilrichtlinie für Abbildungsbeschreibungen

Jede Abbildungsspezifikation enthält zwingend:
1. **ID & Titel** (A1 … A24).
2. **Typ**: Kontextdiagramm / Sequenzdiagramm / Zustandsautomat / Klassenmodell /
   Flussdiagramm / Layout-Diagramm / Aktivitätsdiagramm.
3. **Sichtweite (Scope)**: welche Prozesse/Module sichtbar sind, welche bewusst ausgeblendet.
4. **Elemente**: vollständige Liste aller Boxen/Knoten inkl. exakter Beschriftungstexte
   (Klassennamen wie im Code, keine Erfindungen), Attributzeilen optional.
5. **Kanten**: Quelle → Ziel, Pfeilart (fest = synchrone Kontrolle, gestrichelt = asynchrone
   Nachricht/ZMQ, dick = Datenstrom > 1 MB/Iteration, gepunktet = optionaler Pfad),
   Beschriftung jeder Kante mit Methode/Nachrichtentyp.
6. **Layoutvorgabe**: Spalten/Zeilen-Anordnung, Gruppierungen (Rahmen mit Beschriftung),
   Richtung des Hauptflusses (links→rechts oder oben→unten).
7. **Legende & Farbcodierung**: semantische Farben (z. B. CPU-Prozess grau, GPU-Worker blau,
   Netzwerk orange, GPU-Speicher grün), Legendenfeld unten rechts.
8. **Maßstab & Auflösung**: Mindestauflösung 300 dpi bei A3-Druck, Vektorformat (SVG) als Master.
9. **Besonderheiten**: ggf. Mehrfachinstanz-Darstellung (z. B. "N Worker-Prozesse" als gestapelte
   Boxen), zeitliche Phasen als horizontale Bänder (Sequenz), Guard-Bedingungen in {klammern}.

Konventionen:
- Klassennamen immer exakt wie im Quellcode (CamelCase), Pfade in Fußnote, nicht in der Box.
- Nachrichten an Kanten: `methode(Argumenttyp)` ohne Signaturdetails.
- Pro Abbildung max. 15 primäre Elemente; mehr → Aufteilen und per Referenz verlinken.
- Keine dekorativen Elemente; jede Linie trägt Information.
