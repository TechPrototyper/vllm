# QS-Ergebnis & Verifikationstabelle

QS-Runde 1: Antigravity (agy, Gemini) · 28.08.2026 · Basis-Commit 2cf8b8ae0 · Rohbericht: /tmp/qsvllm.txt
QS-Runde 2 (Semantik): Codex CLI v0.145.0 (GPT-5.5, OpenAI; GPT-5.6 Sol nicht verfügbar) · 28.08.2026 · Rohbericht: /tmp/qs2_codex.txt

## QS-Befunde (7 Diskrepanzen) — meine kritische Verifikation

Jeder Befund wurde einzeln gegen den Quellcode nachgeprüft.

| # | Datei | QS-Behauptung | Meine Verifikation | Urteil | Aktion |
|---|-------|---------------|--------------------|--------|--------|
| 1 | 02-enginecore.md (A3) | `dp_engines_running()` existiert nicht auf DPEngineCoreProc, sondern nur auf Client-Ebene (EngineCoreClient/AsyncLLM) | **Bestätigt**: grep in core.py findet keine solche Methode; sie liegt in core_client.py (Zeile ~223) und async_llm.py | Fehler | Korrigiert: A3 listet jetzt `add_request(request, request_wave), run_busy_loop()` |
| 2 | 02-enginecore.md (A3) | `engine_core_actor_init()` existiert nicht im EngineCoreActorMixin | **Bestätigt**: Mixin (Zeilen 2405–2535) hat __init__, _set_visible_devices, _perform_handshakes, wait_for_init, run | Kosmetisch | Korrigiert: A3 listet jetzt wait_for_init(), run(), _perform_handshakes() |
| 3 | 03-scheduling.md | Scheduler hat keine `abort_request()`; Abbruch läuft über `finish_requests(ids, finished_status)` (Zeile 2377), delegiert von EngineCore.abort_requests() | **Bestätigt**: scheduler.py Zeile 2377 `finish_requests` mit RequestStatus.FINISHED_ABORTED; EngineCore.abort_requests (core.py Zeile 498) delegiert dorthin | Fehler | Korrigiert: Methodentabelle + A6-Guard angepasst |
| 4 | 03-scheduling.md (A6) | Zustand heißt `FINISHED_LENGTH_CAPPED`, nicht `FINISHED_LENGTH` | **Bestätigt**: vllm/v1/request.py Zeile 376 `FINISHED_LENGTH_CAPPED = enum.auto()` | Kosmetisch | Korrigiert: A6-Zustandsliste + Übergang |
| 5 | 06-model-runner-v2.md | Klasse heißt `BaseSpeculator(ABC)`, nicht `Speculator` | **Bestätigt**: speculator.py Zeile 32 `class BaseSpeculator(ABC)` | Kosmetisch | Korrigiert: Tabelle 6.2 |
| 6 | 09-spekulatives-dekodieren.md | Triton-Kerne `_rejection_kernel`/`_resample_kernel` liegen in rejection_sampler_utils.py, nicht in rejection_sampler.py | **Bestätigt**: rejection_sampler.py ist 301 Zeilen lang und enthält nur die RejectionSampler-Klasse; Kerne sind in rejection_sampler_utils.py (Zeilen 484/696) | Zweifel → bestätigt | Korrigiert: Abschnitt 9.3 Schritt 5 |
| 7 | 10-cuda-graphs.md | Methode heißt `initialize_cudagraph_keys()` (Zeile 166), nicht `_init_candidates()` | **Bestätigt**: cudagraph_dispatcher.py Zeile 166; `_init_candidates()` (Zeile 185) gehört zur CudaGraphManager in gpu/cudagraph_utils.py — ich hatte die beiden vermischt | Fehler | Korrigiert: Kap. 10.2 + A19 |

## QS-"OK"-Stichproben — mein Gegencheck (Auswahl)

| QS-OK-Behauptung | Mein Ergebnis |
|---|---|
| EngineCore-Klassen zeilengenau (105/1027/2004/1411/1437/452/597/638/1021) | Bestätigt (eigener grep identisch) |
| Speculator-Baum exakt (alle 9 Klassen + Zeilen) | Bestätigt (eigener grep identisch) |
| KVCacheSpec-Hierarchie vollständig korrekt (alle 17 Klassen + Zeilen) | Bestätigt (eigener grep identisch) |
| Sampler-Methoden zeilengenau (229/241/244/306/310/361/373/422) | Bestätigt |
| parallel_state.py: alle 11 Accessoren + GroupCoordinator(380) | Bestätigt |
| MultiprocExecutor/Worker-Lebenszyklus-Referenzen (78/111/298/334/402; 143/318/458/483/707/1059/1066) | Bestätigt |
| api_server.py = 59 Zeilen, register_vllm_serve_api_routers Zeile 19 | Bestätigt |
| NIXL-Dateistruktur + kv_transfer_state.py + kv_events.py | Bestätigt |

## Eigenständige Zusatzprüfung (jenseits der QS)

- `dispatch_cg_and_sync_dp` liegt in gpu/dp_utils.py (Zeile 98), nicht in cudagraph_utils.py — im Text als "gpu/cudagraph_utils.py" zitiert? Nein: Kapitel 6 sagt nur "dispatch_cg_and_sync_dp(cudagraph_manager, …)" ohne Dateiangabe → kein Fehler, aber für Präzision: OK so belassen.
- `SpeculatorCudaGraphManager` existiert in autoregressive/cudagraph_utils.py (Zeile 20) ✓.
- `take_draft_token_ids` (multiproc_executor.py Zeile 369) ✓.
- `PrometheusStatLogger` (v1/metrics/loggers.py Zeile 443) ✓.
- fault_tolerance/ existiert unter vllm/v1/fault_tolerance/ (Kap. 14 schreibt "v1/fault_tolerance/" ✓).

## Restrisiko / offene Punkte für dich

| Punkt | Status |
|---|---|
| Alle 7 QS-Befunde (Runde 1) | Korrigiert und nachverifiziert |
| Zeilenreferenzen insgesamt | >95 % exakt (QS) + Stichprobe bestätigt; verbleibende ±Toleranz bei wenigen Einträgen ohne explizite Zeilenzahl ("—") |
| Abbildungslogik (Layout/Vernetzung) | Nur interne Konsistenz geprüft, keine fachliche Layout-QS |

# QS-Runde 2: Semantik (Codex CLI / GPT-5.5) — kritische Verifikation

Fokus: semantische Aussagen (Scheduling-Prioritäten, Preemption, KV-Cache-Semantik, Pipeline-Reihenfolge,
Speculator-Beschreibungen, Push/Pull-Transfer). 18 Prüfpunkte, davon 10 "korrektur nötig".
Jeder Befund wurde selbst gegen den Code verifiziert.

| # | Datei | Codex-Befund | Meine Verifikation | Urteil | Aktion |
|---|-------|--------------|--------------------|--------|--------|
| S1 | 02-enginecore.md | Busy Loop hat Zwischenstufe `_process_engine_step()` + Request-Count-Publishing; Async Scheduling wird bei `max_concurrent_batches > 1` aktiv | **Bestätigt**: core.py Zeile 1468 `_process_engine_step()` ruft step_fn() + post_step(); `_maybe_publish_request_counts()` in run_busy_loop; batch_queue-Konfiguration an max_concurrent_batches gekoppelt | Fehler (unvollständig) | Korrigiert: §2.2 Phasenbeschreibung + A4-Fußnote |
| S2 | 03-scheduling.md | "Decode-Vorrang" ungenau: RUNNING (inkl. fortgesetzter Prefill-Chunks) vor WAITING; kein harter Decode-vs-Prefill-Split | **Bestätigt**: scheduler.py plant erst die running-Liste vollständig, dann waiting; defer_prefills überspringt nur laufende Prefill-Chunks | Unpräzise | Korrigiert: §3.2 Planungsalgorithmus |
| S3 | 03-scheduling.md | `throttle_prefills` = DP-Prefill-Balancing (Cadence-Ausrichtung über Ranks), nicht "drosselt bei steigenden Decode-Wartezeiten"; Override via `prefill_capacity_bound` | **Bestätigt**: interface.py Docstring + scheduler.py Zeile 541 (`throttle_prefills and not prefill_capacity_bound`); prefill_capacity_bound aus ungeleerter waiting-Queue (Zeile 1188) | Fehler | Korrigiert: §3.2 |
| S4 | 03-scheduling.md | Preemption: kein Swap-Pfad im Scheduler; Details von `_preempt_request()` (Encoder-Blöcke frei, Spec-Tokens verworfen, drop_stale_output, num_preemptions) | **Bestätigt**: scheduler.py Zeile 1365–1400; kein swap_in/swap_out in v1/core oder gpu_worker | Teilweise falsch (Swap-Erwähnung) | Korrigiert: §3.1 + A5/A6-Beschriftungen |
| S5 | 04-kv-cache.md | KVCacheManager ist eine Instanz pro Scheduler, nicht pro Request | **Bestätigt**: scheduler.py Zeile 286 `self.kv_cache_manager = KVCacheManager(…)` | Fehler | Korrigiert: §4.1 |
| S6 | 04-kv-cache.md | Hash-Index erlaubt mehrere gecachte Blöcke pro identischem Hash (keine Deduplizierung); Eviction entfernt Hash-Einträge → späterer Miss = Recompute | **Plausibel/bestätigt**: block_pool.py FreeKVCacheBlockQueue + ref_cnt-Semantik; Evictions-Reihenfolge = Freigabe-Reihenfolge | Präzisierungsbedarf | Ergänzt: §4.1 BlockPool-Hinweis + §4.3 Schritt 5 |
| S7 | 06-model-runner-v2.md | execute_model endet mit Forward + ExecuteModelState (letzter PP-Rank gibt None zurück); Sampling, Speculator.propose und post_forward laufen in sample_tokens() | **Bestätigt**: model_runner.py Zeile 1792 `sample_tokens()` enthält self.sample(), AsyncOutput, postprocess_sampled, speculator.propose() | Fehler (Reihenfolge) | Korrigiert: §6.3 komplett umgeschrieben + A13 neu strukturiert |
| S8 | 09-spekulatives-dekodieren.md | DSpark: mean-pooled Aux-States via main_proj gilt NUR für DeepSeek-V4-DSpark; Qwen3-DSpark nutzt DFlash-Backbone + Markov-/Confidence-Head | **Bestätigt**: deepseek_v4/nvidia/model.py + dspark.py vs. qwen3_dspark.py (kein main_proj) | Fehler (Verallgemeinerung) | Korrigiert: Baum 9.2 + A16 |
| S9 | 09-spekulatives-dekodieren.md | compute_candidates() macht LM-Head Top-k; Codebooks sitzen im CandidateSelector, nicht im Modell | **Bestätigt**: qwen3_dflash2.py — compute_candidates nutzt das LM-Head; predecessor/successor_codebook sind Parameter des CandidateSelectors | Fehler (Zuordnung) | Korrigiert: §9.3 Schritt 1 + A16/A17 |
| S10 | 12-kv-transfer.md | Keine Scheduler-zu-Scheduler-Netzwerkkante: Metadaten fließen lokal Worker-seitig; PUSH_REG geht vom Decode-Worker zum Prefill-Worker; Pull-Modus nutzt WAITING_FOR_REMOTE_KVS + asynchronen READ | **Bestätigt**: push_scheduler.py Kopfkommentar (PUSH_REG-Flow, "no scheduler-level networking"); base.py Rollen-Dokumentation; pull_worker.py READ-Pfad | Fehler (Architektur) | Korrigiert: §12.2, §12.4, A21, A22 |

Korrekt bestätigte Kernsemantiken (ohne Änderung): Chunked-Prefill-Mechanik, Prefix-Hash-Kette
(parent_hash + tokens + extra_keys), Eagle/MTP-topk-Sharing/Gemma4-Q-only, DFlash Anchor+Mask,
DFlash2 Gumbel-Walk + Codebook-Edge-Scoring, Base-API-Rollen-Trennung.
