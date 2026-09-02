# Kapitel 2: EngineCore — Herzstück der Inferenz

## 2.1 Zweck

`EngineCore` (`vllm/v1/engine/core.py`) ist die zentrale Steuerungseinheit: Es besitzt den
`Scheduler`, den `ModelExecutor` und die Request-Verwaltung, und treibt in einer Endlosschleife
die Iteration "einplesen → planen → ausführen → auswerten" an. Jede Iteration (ein "step")
produziert für jede aktive Request mindestens einen Token.

Klassenlandschaft (alle in core.py):
- `EngineCore` (Zeile 105) — Basislogik, geräteunabhängig.
- `EngineCoreProc(EngineCore)` (Zeile 1027) — Prozess-Variante mit `input_queue`/`output_queue`
  (queue.Queue) und `run_busy_loop()`; wird über `run_engine_core()` als separater Prozess gestartet.
- `DPEngineCoreProc(EngineCoreProc)` (Zeile 2004) — Data-Parallel-Variante: koordiniert mehrere
  DP-Ranks über einen ZMQ-Coordinator (Handshake-Socket, DEALER-Sockets), verteilt Requests auf
  DP-Instanzen (`add_request` mit request_wave).
- `EngineCoreActorMixin` / `EngineCoreActor` / `DPMoEEngineCoreActor` — Ray-basierte Varianten
  für Ray-Cluster-Betrieb.

## 2.2 Der Busy Loop

`run_busy_loop()` (Zeile 1411) wiederholt drei Phasen:
1. `_process_input_queue()` (Zeile 1437): Alle wartenden `EngineCoreRequestType`-Meldungen
   (ADD, ABORT, WAKEUP, SHUTDOWN …) werden abgearbeitet — add_request() (Zeile 452) validiert und
   registriert die Request im Scheduler; abort_requests() (Zeile 498) markiert Abbrüche.
   Dazwischen publiziert der Loop bei Bedarf Request-Counts für das DP-Load-Balancing
   (`_maybe_publish_request_counts()`).
2. `_process_engine_step()` (Zeile 1468) → `step()` (Zeile 597):
   - `scheduler.schedule(throttle_prefills)` → `SchedulerOutput` (welche Requests, wie viele Tokens je Request).
   - `model_executor.execute_model(scheduler_output, non_block=True)` → Future.
   - `scheduler.get_grammar_bitmask(scheduler_output)` für Structured Output.
   - `future.result()` → `ModelRunnerOutput`; falls None: `sample_tokens(grammar_output)` separat.
   - `_process_aborts_queue()` — Abbrüche, die während der Ausführung eingetroffen sind.
   - `scheduler.update_from_output(scheduler_output, model_output)` → `EngineCoreOutputs`.
3. `post_step()`: Bei aktivem spekulativem Dekodieren ohne Async-Scheduling: `take_draft_token_ids()`
   vom Executor holen und in den Scheduler einspielen (`update_draft_token_ids`).

Varianten: `step_with_batch_queue()` (Zeile 638) implementiert **Async Scheduling** — wird bei
`max_concurrent_batches > 1` aktiv. Der EngineCore plant den nächsten Batch (`scheduler.schedule()`)
und übergibt ihn nicht-blockierend an den Executor (`execute_model(…, non_block=True)`), während ein
vorheriger Batch in der `batch_queue` noch auf Fertigstellung wartet (Pipelining von Planung und
Ausführung; die Batch-Queue-Auffüllung hat Vorrang vor dem Abrufen von Outputs). Das Sampling kann
sofort oder — bei ausstehenden Structured-Output-Tokens des Vorsteps — verzögert erfolgen.

## 2.3 Kommunikation nach außen

- Eingänge: `input_queue` (in-Prozess queue.Queue); im MP-Modus füllt ein ZMQ-Thread die Queue.
- Ausgänge: `output_queue` → `EngineCoreOutputs` (Token-IDs, Finish-Flags, Logprobs, SchedulerStats)
  per ZMQ zum Client-Prozess.
- Fehler: Executor-Fehler erzeugen eine Callback-Meldung in der input_queue (executor_fail_callback),
  damit der Loop sauber stoppt statt zu hängen.

## 2.4 Zustandsmaschine des Prozesses

Zustände (EngineShutdownState, Zeile 1021): RUNNING → DRAINING → STOPPED. Sleep/Wake-Up
(`sleep(level)`, `wake_up(tags)`) erlaubt das Parken von GPU-Speicher (Level 1: KV-Cache,
Level 2: auch Gewichte) — relevant für Multi-Model-Sharing auf derselben GPU.

## Abbildung A3 — EngineCore-Klassenmodell

- **Typ**: Klassenmodell (UML-artig, aber reduziert: nur Klassen + Vererbung + Schlüsselmethoden).
- **Scope**: Nur core.py; Scheduler/Executor als schwarze Boxen mit Namen.
- **Elemente** (Boxen, Methodenliste max. 5 Einträge pro Box, exakt wie im Code):
  - "EngineCore" mit Methoden: add_request(request), abort_requests(ids), step(), post_step(), step_with_batch_queue(); Attribute: scheduler, model_executor, log_stats.
  - "EngineCoreProc(EngineCore)" mit: run_busy_loop(), _process_input_queue(), input_queue, output_queue.
  - "DPEngineCoreProc(EngineCoreProc)" mit: add_request(request, request_wave), run_busy_loop().
  - "EngineCoreActorMixin" mit: wait_for_init(), run(), _perform_handshakes(); "EngineCoreActor(Mixin, EngineCoreProc)"; "DPMoEEngineCoreActor(Mixin, DPEngineCoreProc)".
  - Schwarze Boxen: "Scheduler", "Executor (Multiproc/Ray/Uniproc)".
- **Kanten**: Vererbungspfeile (hohler Dreieckspfeil) Proc→Core, DPPROC→Proc, Actors→Mixin+Proc.
  Assoziation Core—Scheduler ("1"), Core—Executor ("1").
- **Layout**: vertikal hierarchisch, Core oben, Proc Mitte, DP unten links, Actor-Reihe unten rechts.
- **Legende**: hohl = Vererbung, fest = Assoziation. Keine Farben außer Rahmenlinien schwarz.

## Abbildung A4 — Sequenzdiagramm eines Steps (mit Async Scheduling)

- **Typ**: Sequenzdiagramm, Zeitachse senkrecht nach unten.
- **Lifelines** (links→rechts): "Client-Prozess (AsyncLLM)", "ZMQ", "EngineCore.run_busy_loop", "Scheduler", "Executor", "Worker(n) [GPU]".
- **Phasenbänder** (horizontal, hellgrau hinterlegt, beschriftet): "Phase 1: Input drain", "Phase 2: Step k", "Phase 3: Step k+1 (overlapped)".
- **Nachrichten** (exakte Beschriftung):
  - Client → ZMQ: "add_request(EngineCoreRequest)"
  - ZMQ → busy_loop: "input_queue.put(ADD)"
  - busy_loop → Scheduler: "schedule(throttle_prefills)"
  - Scheduler → busy_loop: "SchedulerOutput"
  - busy_loop → Executor: "execute_model(scheduler_output, non_block=True)"
  - Executor → Worker(n): "collective_rpc('execute_model')"
  - Worker(n) → Worker(n): "forward(batch) · attention · sample"
  - Worker(n) → Executor: "ModelRunnerOutput"
  - Executor → busy_loop: "Future.result()"
  - busy_loop → Scheduler: "update_from_output(sched_out, model_out)"
  - Scheduler → busy_loop: "EngineCoreOutputs"
  - busy_loop → ZMQ: "output_queue.put(outputs)"
  - ZMQ → Client: "get_output()"
  - Überlagerung: gestrichelte Kante busy_loop → Scheduler/Executor "nächsten Batch planen und
    nicht-blockierend an Executor übergeben (step_with_batch_queue)" quer durch Phase 3.
- **Kantenarten**: feste Pfeile = synchrone Aufrufe, gestrichelt = asynchron/overlap.
- **Layout**: Lifelines gleichmäßig, Bänder überspringen keine Lifelines. Max. 15 Nachrichten —
  bei Bedarf Phase 3 auf Folgekürzel verweisen.
- **Besonderheit**: Guard-Bedingung {total_num_scheduled_tokens > 0} als Note an der execute_model-Kante.
