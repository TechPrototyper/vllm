# Kapitel 12: KV-Transfer & Disaggregation

## 12.1 Zweck

KV-Transfer ermöglicht, dass KV-Cache-Blöcke zwischen Instanzen wandern — Grundlage für:
- **Disaggregated Prefill/Decode**: Separate Prefill- und Decode-Cluster; nach dem Prefill wird der
  KV-Cache zum Decode-Node übertragen (Workflows in `vllm/distributed/kv_transfer/`, inkl.
  Referenzdiagramm disagg_prefill_workflow.jpg im Repo).
- **KV-Cache-Offloading** (Kapitel 4): CPU/Disk-Tiers.
- **Cross-Instanz-Prefix-Sharing**: Gecachte Präfixe stehen mehreren Engines zur Verfügung.

## 12.2 Architektur (KVConnector V1)

`vllm/distributed/kv_transfer/kv_connector/` implementiert die Connector-Schnittstelle in zwei
Rollen (s. factory.py, base.py):
- **Scheduler-Rolle** (läuft im EngineCore-Prozess): Plant Transfers, meldet Bedarf, verwaltet
  Block-Leases. Wichtig: Sie führt KEINE Netzwerkkommunikation durch — sie übergeben Transfermetadaten
  rein lokal an ihren Worker (`build_connector_meta`) und wertet Worker-Ergebnisse aus
  (`update_connector_output`).
- **Worker-Rolle** (läuft im GPU-Worker): Führt die eigentlichen Kopien aus (GPU→NIC, NIC→GPU).
  Sämtliche P2P-Handshakes (NIXL-Notifikationen wie `PUSH_REG`) und RDMA-Transfers laufen autonom
  zwischen den Worker-Prozessen über einen dedizierten Writer-Thread — es gibt keine
  Scheduler-zu-Scheduler-Netzwerkkante.

Referenzimplementierung **NIXL** (`kv_connector/v1/nixl/`):
- `connector.py`: Gesamt-Connector; `scheduler.py` + `base_scheduler.py` mit zwei Strategien:
  `pull_scheduler.py` (Decode-Node zieht Blöcke vom Prefill-Node) und `push_scheduler.py`
  (Prefill-Node schiebt aktiv).
- `worker.py` / `base_worker.py` + `pull_worker.py` / `push_worker.py`: Transfer-Ausführung über
  NIXL-Memory-Registration (GPU-Speicher direkt per RDMA adressierbar).
- `tp_mapping.py`: Übersetzung der TP-Layouts zwischen Sender- und Empfänger-Instanz (unterschiedliche
  TP-Grades möglich!).
- `metadata.py`, `stats.py`, `utils.py`: Metadatenprotokoll, Transfer-Statistiken.

Zustandsverwaltung global: `kv_transfer_state.py`; Events fließen über
`vllm/distributed/kv_events.py` (Block-Stored/Removed-Events aus dem BlockPool, Kapitel 4).

## 12.3 Offloading-Connectors

- `kv_connector/v1/offloading/`: Tiered-Offloading-Connector (config, events, metrics, worker) —
  verbindet mit `vllm/v1/kv_offload/` (Tiering-Strategien, file_mapper).
- Lease-Mechanismus (docs/design/nixl_kv_cache_lease.md): Blöcke werden gegen vorzeitige Eviction
  "geleaset", solange ein Transfer läuft.

## 12.4 Datenfluss (Push-Modus, Disaggregated P/D)

Wichtig: Im Push-Modus initiiert die DECODE-Seite die Registrierung — der Decode-Scheduler stasht
lokale Pufferdaten in den Connector-Metadaten, der Decode-Worker sendet eine `PUSH_REG`-Notifikation
an den Prefill-Worker; der Prefill-Worker führt den RDMA-Write aus, sobald die Blöcke fertig sind.

1. Prefill-Engine beendet Prefill einer Request → Scheduler-Rolle markiert Blöcke als transfer-ready
   (lokal, via Metadaten an den eigenen Worker).
2. Decode-Scheduler allokiert lokale Zielslots; Decode-Worker registriert sie und sendet `PUSH_REG`
   an den Prefill-Worker (NIXL-Notifikation, Worker-zu-Worker).
3. Prefill-Worker startet RDMA-Write der KV-Blöcke (Batched, asynchron zum Forward).
4. Completion-Event erreicht den Decode-Worker → Decode-Scheduler setzt die Request in RUNNING
   ohne erneuten Prefill (Push). Im Pull-Modus wartet die Request stattdessen im Zustand
   `WAITING_FOR_REMOTE_KVS`, bis der Decode-Worker den asynchronen READ aus den Prefill-Blöcken
   abgeschlossen hat.

## Abbildung A21 — KV-Transfer-Komponentendiagramm (Disaggregated P/D)

- **Typ**: Kontextdiagramm mit zwei Cluster-Rahmen.
- **Elemente**:
  - Rahmen "Prefill-Cluster" enthält: "Prefill-EngineCore (Scheduler-Rolle des Connectors)", "Prefill-Worker (Push-Worker)", "KV-Cache (GPU)" mit markierten Blöcken "transfer-ready".
  - Rahmen "Decode-Cluster" enthält: "Decode-EngineCore (Scheduler-Rolle)", "Decode-Worker (Pull-/Push-Ziel)", "KV-Cache (GPU)" mit Zielslots.
  - Dazwischen: Rahmen "NIXL-Transport" mit Boxen "RDMA Memory Registration", "TP-Mapping (Layout-Übersetzung)", "Metadatenkanal (Metadata)".
  - Oben quer: kleine Box "KV-Events (Block Stored/Removed)" mit gepunkteten Kanten zu beiden Clustern.
- **Kanten** (sequenziell nummeriert; alle Netzwerkkanten laufen ausschließlich Worker-zu-Worker):
  - ① Prefill-EngineCore → Prefill-Worker: "transfer-ready-Metadaten (build_connector_meta)" [lokal]
  - ② Decode-EngineCore → Decode-Worker: "lokale Slots allokieren" [lokal]
  - ③ Decode-Worker → Prefill-Worker: "PUSH_REG-Notifikation (Ziel-Adressen)" [NIXL, dünn gestrichelt]
  - ④ Prefill-Worker → Decode-Worker: dick "RDMA Write (KV-Blöcke, batched)" [über NIXL-Rahmen]
  - ⑤ Prefill-Worker → Decode-Worker: "completion event" [NIXL, dünn gestrichelt]
  - ⑥ Decode-Worker → Decode-EngineCore: "update_connector_output() → Request → RUNNING" [lokal]
- **Layout**: Prefill links, Decode rechts, NIXL-Rahmen in der Mitte vertikal; Event-Box oben.
  Dick = hoher Datendurchsatz (KV-Daten), dünn gestrichelt = Steuerungs-/Metadaten; lokale
  Kanten als durchgezogene kurze Pfeile innerhalb der Cluster-Rahmen.
- **Farbcodierung**: Prefill blau, Decode grün, Transport orange.
- **Besonderheit**: Fußnote: "Pull-Modus: Decode-Scheduler allokiert Zielslots, Request wartet in
  WAITING_FOR_REMOTE_KVS; Decode-Worker initiiert RDMA READ aus den Prefill-Blöcken. Push-Modus:
  Decode-Worker sendet PUSH_REG, Prefill-Worker führt RDMA WRITE aus. Scheduler kommunizieren nie
  direkt über das Netzwerk."

## Abbildung A22 — Sequenzdiagramm: Push-Transfer einer Request

- **Typ**: Sequenzdiagramm.
- **Lifelines**: "Prefill-Scheduler", "Prefill-Worker", "NIXL (Worker-zu-Worker)", "Decode-Scheduler", "Decode-Worker".
- **Nachrichten** (exakt; Scheduler kommunizieren nur lokal mit ihrem Worker):
  1. Prefill-Scheduler → Prefill-Worker: "build_connector_meta: Blöcke transfer-ready" [lokal]
  2. Decode-Scheduler → Decode-Worker: "lokale Zielslots allokieren, in Metadaten stashten" [lokal]
  3. Decode-Worker → NIXL: "PUSH_REG an Prefill-Worker (Ziel-Adressen)"
  4. NIXL → Prefill-Worker: "PUSH_REG empfangen"
  5. Prefill-Worker → NIXL: "start_push(block_ids → targets) [Blöcke fertig]"
  6. NIXL → Decode-Worker: "RDMA writes (asynchron, batched)"
  7. NIXL → Decode-Worker: "completion event"
  8. Decode-Worker → Decode-Scheduler: "update_connector_output(): Transfer vollständig" [lokal]
  9. Decode-Scheduler → Decode-Scheduler: "request → RUNNING (kein Prefill nötig)"
- **Layout**: 5 Lifelines; Phase-Bänder: "Planung" (1–4) hellgrau, "Transfer" (5–7) orange,
  "Wiederaufnahme" (8–9) hellgrün. Max. 9 Nachrichten.
- **Besonderheit**: Guard an Kante 1: {disagg_prefill aktiv}; gepunktete Selbstkante am
  Prefill-Worker: "Forward läuft parallel weiter (keine Blockade)". Fußnote: "Keine
  Scheduler-zu-Scheduler-Kante existiert — alle P2P-Pfade laufen über die Worker."
