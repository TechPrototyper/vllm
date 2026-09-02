# Kapitel 6: Model Runner V2

## 6.1 Zweck

`GPUModelRunner` (`vllm/v1/worker/gpu/model_runner.py`, Zeile 166, Mixin `LoRAModelRunnerMixin`)
ist die Orchestrierungsebene innerhalb des GPU-Workers: Es wandelt den SchedulerOutput in konkrete
GPU-Tensor-Operationen um und verwaltet alle persistenten Batch-Zustände. Der Ordner
`vllm/v1/worker/gpu/` ist der aktuelle ("V2") Runner — experimentell markiert (README.md dort),
aktiv in Entwicklung; der ältere `gpu_model_runner.py` existiert parallel für Fallback-Pfade.

## 6.2 Zustandsobjekte (persistent pro Worker)

| Objekt | Pfad | Rolle |
|---|---|---|
| `RequestState` | gpu/states.py (Zeile 9) | Pro Request: all_token_ids, prompt_len, prefill_len, total_len als StagedWriteTensor/UvaBackedTensor — GPU-resident, staged writes minimieren CPU→GPU-Kopien |
| `InputBatch` / `InputBuffers` | gpu/input_batch.py (Zeilen 42/17) | Padded Token-ID-Buffers für den aktuellen Batch (max_num_tokens × max_width), Slot-Mapping |
| `BlockTables` | gpu/block_table.py (Zeile 17) | Physikalische Block-Indizes je KV-Gruppe, inkl. `apply_staged_writes()` |
| `ModelState` (ABC) | gpu/model_states/interface.py (Zeile 45) | Modell-spezifische Metadaten: `DefaultModelState` (RoPE, Encoder-Caches), `EncoderDecoderModelState`, `MambaHybridModelState`, `PromptEmbedsState` |
| `Sampler` | v1/sample/sampler.py (Zeile 21) | Logits → Tokens (Kapitel 8) |
| `BaseSpeculator` (ABC) | v1/worker/gpu/spec_decode/speculator.py (Zeile 32) | Spekulatives Dekodieren (Kapitel 9); konkrete Implementierungen: Eagle/MTP/Gemma4/DFlash-Familie |
| `CudaGraphManager` | gpu/cudagraph_utils.py (Zeile 108) | CUDA-Graph-Verwaltung (Kapitel 10) |

## 6.3 execute_model- und sample_tokens-Pipeline

Die Ausführung ist in zwei Methoden getrennt (Worker-RPC-Schnittstelle):

**`execute_model()` (Zeile 1494)** — Input-Vorbereitung + GPU-Forward:
1. **Request-Sync**: `update_pp_decode_requests()`, `finish_requests(sched_out)`, `free_states()`,
   `add_requests()`, `update_requests()` — Request-Lebenszyklus in den persistenten States spiegeln.
2. `block_tables.apply_staged_writes()` — ausstehende BlockTable-Updates auf GPU schieben.
3. **Frühabbruch**: Falls `total_num_scheduled_tokens == 0`: `kv_connector.no_forward()` und Return.
4. **Batch-Beschreibung**: `gather_batch_req_state()` → num_reqs, num_toks, max_query_len; bei PCP
   (Pipeline-Context-Parallelism) über `pcp_manager` dispatchen.
5. **CUDA-Graph-Dispatch**: `dispatch_cg_and_sync_dp(cudagraph_manager, …)` → `BatchExecutionDescriptor`
   (welcher Graph: FULL / PIECEWISE / NONE, gepaddete Größe); DP-Ranks synchronisieren via AllReduce
   der Token-Zahl (alle Ranks müssen denselben Graph ausführen).
6. **Forward**: Kompiliertes Modell-Forward (torch.compile + piecewise CUDA Graphs) mit Attention-
   Metadaten aus ModelState. Zwischenzustände landen in `ExecuteModelState`; auf dem letzten PP-Rank
   gibt die Methode `None` zurück (Sampling erfolgt separat), davor IntermediateTensors.

**`sample_tokens(grammar_output)` (Zeile 1792)** — Sampling + Draft-Vorschlag:
1. `self.sample(hidden_states, input_batch, grammar_output)` — Sampler/Rejection-Verifikation
   (Kapitel 8/9); liefert sampled_token_ids, num_sampled, num_rejected.
2. AsyncOutput starten (asynchroner D2H-Kopierstream, überlappt mit Folgeschritten).
3. `postprocess_sampled()` — Request-States aktualisieren.
4. **Speculator propose** {speculator != null}: `self.speculator.propose(input_batch, attn_metadata,
   slot_mappings, hidden_states, aux_hidden_states, num_sampled, num_rejected, …)` erzeugt die
   Draft-Tokens für den NÄCHSTEN Step (Kapitel 9) — erst nach Verifikation, nicht davor.
5. Rückgabe `ModelRunnerOutput` (Token-IDs, Logprobs, Spec-Akzeptanzstatistik) zum Executor.

Wichtig für das Verständnis: Der Speculator schlägt immer für den Folgeschritt vor; die
Verifikation der VORRUNDEN-Draft-Tokens passiert im Sampler dieses Steps.

## 6.4 Invarianten

- Alle Buffers sind vorab allokiert (max_num_reqs/max_num_tokens aus Config) — keine Allokation im Hot Path.
- Request-Reihenfolge im Batch = Reihenfolge in InputBatch; Positionsmapping bleibt stabil über
  CUDA-Graph-Captures hinweg (deshalb Padding statt kompakter Re-Packing im Graph-Modus).
- ModelState wird pro Modellarchitektur gewählt; Hybrid-Modelle (Attention+SSM) kombinieren beide Metadaten.

## Abbildung A12 — ModelRunner-Komponentendiagramm

- **Typ**: Komponenten-Diagramm (UML Component Style), ein Rahmen "GPUModelRunner".
- **Elemente** (Komponenten-Boxen mit exakten Namen):
  - "GPUModelRunner" (Rahmen) enthält: "RequestState", "InputBatch", "BlockTables", "ModelState", "Sampler", "Speculator", "CudaGraphManager", "KVConnector-Mixin", "LoRA-Mixin".
  - Außen: "SchedulerOutput" (Eingangsdokument), "ModelRunnerOutput" (Ausgangsdokument), "GPU-Tensoren" (Zylinder).
- **Kanten** (feste Pfeile, sequenziell nummeriert ①–⑧ gemäß Pipeline):
  - ① SchedulerOutput → RequestState/InputBatch/BlockTables ("States syncen")
  - ② BlockTables → CudaGraphManager ("apply_staged_writes")
  - ③ CudaGraphManager → GPU-Tensoren ("dispatch(batch_desc)")
  - ④ ModelState → GPU-Tensoren ("Attention-Metadaten")
  - ⑤ GPU-Tensoren → Sampler ("logits")
  - ⑥ Speculator ↔ GPU-Tensoren (gepunktet, "propose/verify")
  - ⑦ Sampler → ModelRunnerOutput ("token ids + logprobs")
- **Layout**: Eingang links, Ausgang rechts; Mixins als kleine Stecker-Boxen am unteren Rand des Rahmens.
  Nummernkreise an den Kanten in Lesereihenfolge.
- **Farbcodierung**: State-Objekte gelb, Manager blau, Mixins grau.

## Abbildung A13 — Sequenzdiagramm: eine Iteration (execute_model + sample_tokens)

- **Typ**: Sequenzdiagramm.
- **Lifelines**: "Executor", "GPUModelRunner", "RequestState", "BlockTables", "CudaGraphManager", "ModelState", "Model (compiled)", "Sampler", "Speculator (optional)".
- **Nachrichten** (exakt, nummeriert):
  1. Executor → Runner: "execute_model(scheduler_output)"
  2. Runner → RequestState: "add/update/finish/free requests"
  3. Runner → BlockTables: "apply_staged_writes()"
  4. Runner → CudaGraphManager: "dispatch(num_reqs, num_toks, loras) → BatchExecutionDescriptor"
  5. Runner → ModelState: "build_attn_metadata(batch)"
  6. Runner → Model: "forward(inputs_embeds, positions, attn_metadata) [CUDA Graph replay]"
  7. Model → Runner: "hidden_states / logits"
  8. Executor → Runner: "sample_tokens(grammar_output)" [zweite RPC-Methode]
  9. Runner → Sampler: "sample(hidden_states, input_batch) → Verifikation der VORRUNDEN-Draft-Tokens"
  10. Sampler → Runner: "sampled_token_ids, num_sampled, num_rejected"
  11. Runner → Speculator (gepunktet, Guard {enabled}): "propose(…) → Draft-Tokens für den NÄCHSTEN Step"
  12. Runner → Executor: "ModelRunnerOutput"
- **Layout**: Lifelines gleichmäßig; Phase-Bänder: "Forward" (Kanten 1–7) hellblau, "Sampling" (8–10)
  hellgrün, "Draft-Vorschlag" (11) hellgelb. Max. 12 Nachrichten.
- **Besonderheit**: Kante 8 als separate RPC markieren (gestrichelte Umrandung), da execute_model
  bereits zurückgegeben hat; Fußnote: "Async Scheduling: nächste execute_model kann parallel laufen."
