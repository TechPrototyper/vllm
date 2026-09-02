# Kapitel 3: Scheduling

## 3.1 Zweck

Der `Scheduler` (`vllm/v1/core/sched/scheduler.py`, Klasse `Scheduler(SchedulerInterface)`, Zeile 73)
entscheidet pro Iteration, welche Requests wie viele Tokens erhalten. Er implementiert:
- **Continuous Batching**: Jede Iteration kann neue Requests aufnehmen und abgeschlossene entfernen.
- **Chunked Prefill**: Lange Prompts werden in Chunken (max. `long_prefill_token_threshold` bzw.
  konfigurierte Token-Budgets) geschnitten und mit Decode-Tokens anderer Requests gemischt —
  dadurch bleiben Decode-Latenzen niedrig, während große Prefills schrittlich abgearbeitet werden.
- **Preemption**: Bei KV-Speicherdruck werden Running-Requests preemptiert: ihre KV-Blöcke werden
  freigegeben, `num_computed_tokens` geht auf 0 und der Request wird an den Anfang der `waiting`-Queue
  gestellt (Recompute bei Wiederaufnahme; intakte Präfix-Blöcke bleiben über das Prefix-Caching
  erhalten). V1 kennt keinen CPU-Swap-Modus — Preemption ist ausnahmslos recompute-basiert.
  Details: `_preempt_request()` (Zeile 1365) gibt zusätzlich Encoder-Cache-Blöcke frei, verwirft
  ausstehende Spec-Tokens, markiert in-flight Outputs als stale (`drop_stale_output`) und zählt
  `num_preemptions`; die Pop aus der running-Liste erfolgt außerhalb der Methode.
- **Prefix-Caching-Anbindung**: Über `KVCacheManager.get_computed_blocks()` erkennt der Scheduler
  bereits vorhandene KV-Blöcke und plant nur die fehlenden Tokens.
- **Spekulatives Dekodieren**: Der Scheduler hält Draft-Token-Erwartungen pro Request und passt die
  geplante Token-Zahl an akzeptierte/abgelehnte Draft-Tokens an (`update_draft_token_ids`).

## 3.2 Schlüsselmethoden

| Methode | Zeile | Funktion |
|---|---|---|
| `schedule(throttle_prefills)` | 500 | Hauptplanung; liefert `SchedulerOutput` mit num_scheduled_tokens pro Request, Block-IDs, Encoder-Inputs, Spec-Metadaten |
| `update_from_output(sched_out, model_out)` | 1762 | Verarbeitet ModelRunnerOutput: Finish-Checks (EOS/StopStrings/MaxTokens), Freigabe von Blöcken, Prefix-Cache-Statistik, KV-Events |
| `get_grammar_bitmask(sched_out)` | — | Bitmasken für Structured Output (xgrammar) je Batch-Position |
| `finish_requests(ids, finished_status)` | 2377 | Externe Abbruch-/Finish-Signale verarbeiten (z. B. Client-Disconnect → FINISHED_ABORTED); wird vom EngineCore.abort_requests() delegiert |
| `has_requests()` / `update_draft_token_ids()` | — | Zustandsabfragen; Draft-Token-Erwartungen aus spekulativem Dekodieren einspielen |

Interne Warteschlangen: `waiting` (neu + preempted), `running`. Planungsalgorithmus:
Zuerst alle Running-Requests so weit wie möglich (bestehende Requests — Decode und fortgesetzte
Prefill-Chunks — haben Vorrang vor Neuankömmlingen aus `waiting`), dann aus `waiting` so viel
Prefill, wie das Token-Budget erlaubt. `throttle_prefills` dient dem Data-Parallel-Prefill-Balancing:
Auf nicht-kadenz-ausgerichteten Schritten stellt der DP-EngineCore neuer Prefill-Compute zurück,
damit die Prefill-Phasen über alle DP-Ranks synchron bleiben (automatisch außer Kraft gesetzt,
wenn ein Rank gesättigt ist).

## 3.3 SchedulerOutput (Schnittstelle zum Worker)

Enthält pro Request: request_id, num_scheduled_tokens, Block-IDs je KV-Gruppe, Slot-Mapping-Modus,
Encoder-Input-Referenzen, LoRA-IDs, Speculative-Decoding-Parameter (Draft-Token-IDs, Num_Spec_Tokens).
Dieses Objekt ist der einzige Vertrag zwischen EngineCore-Prozess und GPU-Workern — es wird
serialisiert über den Executor transportiert.

## 3.4 Async Scheduling (EngineCore-Seite)

Bei aktivierter Option läuft die Planung des Folge-Batches parallel zur Ausführung des aktuellen
(EngineCore.step_with_batch_queue). Konsequenz: Draft-Token-Updates kommen erst nachträglich im
Worker-Prozess an (post_step verzichtet dann auf take_draft_token_ids).

## Abbildung A5 — Scheduler-Innenaufbau & Datenfluss

- **Typ**: Flussdiagramm mit zwei Hauptsäulen (Planung links, Auswertung rechts).
- **Scope**: Nur Scheduler-Klasse und ihre direkten Abhängigkeiten; Worker ausgeblendet.
- **Elemente**:
  - "Scheduler" (Rahmen) enthält: "waiting-Queue", "running-Liste", "KVCacheManager", "GrammarBitmask-Generator", "SpeculativeDecoding-State".
  - Eingangsboxen: "EngineCoreRequest (ADD)", "ModelRunnerOutput", "Abort-Liste".
  - Ausgangsboxen: "SchedulerOutput", "EngineCoreOutputs", "KVCacheEvents".
  - Schwarze Boxen: "BlockPool (via KVCacheManager)", "StructuredOutputBackend (xgrammar)".
- **Kanten** (feste Pfeile, beschriftet):
  - ADD → waiting ("add_request")
  - waiting → running ("allocate_slots() · Prefix-Cache-Treffer prüfen")
  - running → SchedulerOutput ("Token-Budget-Verteilung (chunked prefill)")
  - ModelRunnerOutput → running ("update_from_output(): Finish-Check, Block-Freigabe")
  - running → waiting ("preempt (recompute; Blöcke frei, num_computed_tokens=0)")
  - SpeculativeDecoding-State ↔ running ("draft token ids")
  - GrammarBitmask-Generator → SchedulerOutput ("bitmasks")
- **Layout**: zweispaltig; linke Spalte = Lebenszyklus einer Request (oben→unten: waiting→running→fertig),
  rechte Spalte = Auswertungs-Pfad. Preempt als gepunktete Rückkante nach unten.
- **Farbcodierung**: Queues gelb, Manager blau, Events orange.

## Abbildung A6 — Zustandsautomat einer Request

- **Typ**: Zustandsautomat (UML Statechart).
  - "WAITING", "RUNNING", "PREEMPTED", "FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED", "FINISHED_ABORTED".
- **Übergänge** (mit Guard in {klammern}):
  - WAITING → RUNNING: {Slots allokiert}
  - RUNNING → PREEMPTED: {KV-Speicherdruck, evict()}
  - PREEMPTED → RUNNING: {Slots erneut allokiert}
  - RUNNING → FINISHED_STOPPED: {stop_string/EOS erreicht}
  - RUNNING → FINISHED_LENGTH_CAPPED: {max_tokens erreicht}
  - WAITING/PREEMPTED/RUNNING → FINISHED_ABORTED: {abort_request() → finish_requests(FINISHED_ABORTED)}
  - FINISHED_* → (Endzustand, schwarzer Punkt)
- **Aktivitäten**: In RUNNING: Aktivität "Tokens werden pro Step geplant"; in PREEMPTED: Aktivität
  "KV-Blöcke freigegeben, Request an waiting-Vorstand (Recompute bei Wiederaufnahme)".
- **Layout**: horizontaler Hauptpfad WAITING→RUNNING→FINISHED_STOPPED; PREEMPTED unterhalb von RUNNING
  mit Hin-/Rückpfeilen; Abort-Zustand unten mittig, alle drei Nicht-Endzustände zeigen gepunktet darauf.
- **Besonderheit**: Transition RUNNING→RUNNING (Self-Loop) beschriftet "pro Step: N Tokens geplant"
  (N = 1 bei reinem Decode, >1 bei Prefill-Chunks oder spekulativem Dekodieren).
