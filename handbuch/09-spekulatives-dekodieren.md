# Kapitel 9: Spekulatives Dekodieren

## 9.1 Zweck

Spekulatives Dekodieren beschleunigt die Decode-Phase: Ein kleiner Draft-Modell-Pfad schlägt N Tokens
pro Iteration vor; das Target-Modell verifiziert sie in einem einzigen Forward-Pass (parallel),
akzeptierte Tokens zählen alle, abgelehnte werden verworfen. Erwarteter Gewinn: ~2–3× bei
latenzsensiblen Workloads.

## 9.2 Speculator-Klassenhierarchie (v1/worker/gpu/spec_decode/)

```
BaseSpeculator (speculator.py, Zeile 32)   [ABC: capture(), propose()]
├── DraftModelSpeculator (Zeile 72)       [lädt separaten Draft-Modell, eigene Attention-Metadaten]
│   ├── AutoRegressiveSpeculator (autoregressive/speculator.py, Zeile 29)
│   │   │   [mehrstufiger autoregressiver Draft: current_draft_step, last_token_indices,
│   │   │    fused multi-step decode, separate prefill-/decode-CudaGraphManager]
│   │   ├── EagleSpeculator (eagle/speculator.py, Zeile 12)
│   │   │       [EAGLE-Head: liest Target-Hidden-States, load_eagle_model()]
│   │   ├── MTPSpeculator (mtp/speculator.py, Zeile 12)
│   │   │       [Multi-Token-Prediction-Module; share_mtp_topk_indices-Optimierung:
│   │   │        Step 0 berechnet Top-k, Steps 1+ wiederverwenden (set_skip_topk)]
│   │   └── Gemma4Speculator (gemma4/speculator.py, Zeile 26)
│   │           [Q-only MTP: liest K/V aus Target-Cache, schreibt keine neuen KV-Slots →
│   │            advance_draft_positions == False; _setup_gemma4_kv_sharing()]
│   └── DFlashSpeculator (dflash/speculator.py, Zeile 34)
│       │   [block-wise Drafting: 1 Anchor + N Mask-Queries pro Request (num_query_per_req = 1+N);
│   │    persistente CUDA-graph-stabile Buffer hidden_states/inputs_embeds — Embedding läuft
│   │    bewusst AUSSERHALB des kompilierten Drafter-Forwards (Commit 8704d5fea), da in-compile
│   │    F.embedding einen unbacked SymInt erzeugt und Graph-Mode blockiert]
│       ├── DFlash2Speculator (dflash2/speculator.py, Zeile 109)
│       │       [Codebook-basierter Kandidatenselektor, s.u.]
│       └── DSparkSpeculator (dspark/speculator.py, Zeile 40)
│               [zwei Modellvarianten: DeepSeek-V4-DSpark liest mean-pooled Target-Aux-Hidden-States
│                und kombiniert sie per main_proj; Qwen3-DSpark nutzt dagegen das DFlash-Backbone
│                plus Markov-/Confidence-Head. sample_from_anchor-Modi: anchor-as-first (N Queries)
│                oder 1+N fill-in block]
└── MultiModuleMTPSpeculator (multi_module_mtp/speculator.py, Zeile 27)
        [mehrere MTP-Module kaskadiert; cached_draft_input_ids/embeddings/hidden_states für
         Re-Prefill von Token zur Aktualisierung veralteter KV-Slots in späteren Modulen;
         draft_input_id_overrides für Chunked-Prefill-Requests]
```

Zusätzlich: `adaptive_verification.py` (`AdaptiveVerificationManager`, Zeile 116) — misst pro Batch
die Kostenkurven von Draft vs. Verifikation und allokiert dynamisch Draft-Budgets je Request
(`reallocate_drafts()`, Zeile 379), statt ein festes N für alle zu nutzen.

## 9.3 DFlash2 im Detail (lokale Kernarbeit dieses Checkouts)

Pro Decode-Iteration pro Request:
1. **Kandidatengenerierung**: Der DFlash2-Draft-Forward (non-causal; im lokalen NVFP4-Setup über
   FlashInfer-FA2-Wrappers) liefert Hidden States für 1 Anchor + N Mask-Positionen.
   `model.compute_candidates(hidden_states)` (qwen3_dflash2.py) erzeugt per LM-Head die Top-k
   Kandidaten-Tokens pro Position plus Unary-Logits — die Codebooks sitzen NICHT hier, sondern im
   CandidateSelector (Schritt 2).
2. **Scoring**: `CandidateSelector` (qwen3_dflash2.py, Zeile 202) mit lernbaren
   `predecessor_codebook` / `successor_codebook` (nn.Parameter) bewertet Kanten zwischen
   aufeinanderfolgenden Kandidaten: `_score_edges()` (Zeile 164) rechnet
   `bilinear(predecessors, successors)` gegen die Hidden States → Score-Matrix
   [num_reqs × num_steps × top_k × top_k].
3. **Pfadwahl**: Triton-Kern `_selector_walk_kernel` (Zeile 16): Pro Request ein Walk durch die
   Schritte; jeder Schritt wählt den nächsten Kandidaten via Gumbel-noised argmax
   (`gumbel_noised_argmax`, seed deterministisch aus Request + Position — konsistent mit dem
   Target-Sampling). Ergebnis: eine Draft-Sequenz von bis zu N Tokens.
4. **Logit-Caching**: `_cache_draft_logits_kernel` (Zeile 77) schreibt die Draft-Logits der
   gewählten Kandidaten in einen fp32-Buffer (`draft_logits_spec`: fp32, -inf-Füllung — damit Walk
   und Rejection dieselbe Distribution lesen).
5. **Verifikation**: Target-Modell forward über Anchor + Draft-Tokens; `RejectionSampler`
   (rejection_sampler.py, Zeile 75) akzeptiert/verwirft Token-for-token unter Berücksichtigung der
   Temperature-Semantik. Die eigentlichen Triton-Kerne liegen in rejection_sampler_utils.py:
   `_rejection_kernel` (Zeile 484), `_resample_kernel` (Zeile 696) sowie Logsumexp-Hilfskerne.
   Akzeptierte Sequenzlänge wird an den Scheduler gemeldet
   (`take_draft_token_ids` → `update_draft_token_ids`).

Lokale Fixes dieses Branches: Clamp der Codebook-Gather-IDs (tp==1 Warmup OOB, Commit 3dbdd30d1);
Embedding außerhalb des kompilierten Forwards (8704d5fea); FA2-NVFP4 non-causal Prefill-Wrapper
für den Drafter (2cf8b8ae0).

## 9.4 Interaktion mit Scheduling & CUDA Graphs

- Der Scheduler plant `num_scheduled_tokens = 1 + akzeptierte_Draft_Tokens` pro Request.
- Jeder Speculator besitzt eigene CudaGraphManager (Prefill/Decode getrennt bei AutoRegressive;
  `SpeculatorCudaGraphManager`); Draft-Forward und Target-Forward replanieren unterschiedliche
  Graph-Größen — deshalb gepaddete Batch-Deskriptoren.
- Adaptive Verification kann pro Batch unterschiedliche N je Request erzwingen → kompaktere Batches
  (`compact_batch()`, Zeile 339).

## Abbildung A16 — Speculator-Klassenmodell

- **Typ**: Klassenmodell (UML-Vererbungsbbaum), exakte Klassennamen.
- **Elemente** (Boxen mit 1–2 Schlüsselattributen/-Methoden):
  - "BaseSpeculator" (capture(), propose())
  - "DraftModelSpeculator" (load_draft_model(), sample_draft(), attn_vllm_config)
  - "AutoRegressiveSpeculator" (current_draft_step, last_token_indices, use_fused_multi_step_decode)
  - "EagleSpeculator", "MTPSpeculator" (share_mtp_topk_indices), "Gemma4Speculator" (advance_draft_positions=False)
  - "DFlashSpeculator" (num_query_per_req=1+N, inputs_embeds [außerhalb compile])
  - "DFlash2Speculator" (selector_top_k, _selector_scores, _cached_candidate_ids) [LM-Head Top-k; Codebooks im CandidateSelector]
  - "DSparkSpeculator" (sample_from_anchor; DeepSeek-V4: main_proj, Qwen3: DFlash-Backbone + Markov-/Confidence-Head)
  - "MultiModuleMTPSpeculator" (cached_draft_input_ids, draft_input_id_overrides)
  - Seitlich: "AdaptiveVerificationManager" (keine Vererbung — Assoziation zu allen Leaf-Klassen)
- **Kanten**: hohle Vererbungspfeile gemäß Baum oben; Assoziation AdaptiveVerificationManager ↔
  Runner als gepunktete Kante mit Label "budget-Allokation".
- **Layout**: zweispaltiger Baum (AutoRegressive-Zweig links, DFlash-Zweig rechts), Base oben mittig.
  Fußnote unter DFlash2: "Lokaler Fokus-Branch: NVFP4 + Codebook-Selector".
- **Farbcodierung**: AutoRegressive-Familie blau, DFlash-Familie grün, Adaptive orange.

## Abbildung A17 — Sequenzdiagramm: spekulativer Decode-Step (DFlash2)

- **Typ**: Sequenzdiagramm.
- **Lifelines**: "Scheduler", "GPUModelRunner", "DFlash2Speculator", "Draft-Modell (NVFP4)", "CandidateSelector", "Target-Modell", "RejectionSampler".
- **Nachrichten** (exakt):
  1. Scheduler → Runner: "SchedulerOutput (N_draft erwartet)"
  2. Runner → DFlash2Speculator: "propose(num_reqs)"
  3. DFlash2 → Draft-Modell: "_run_model() [CUDA Graph replay, non-causal]"
  4. Draft-Modell → DFlash2: "hidden_states (Anchor + N Mask)"
  5. DFlash2 → CandidateSelector: "compute_candidates(hidden_states) [LM-Head Top-k]"
  6. CandidateSelector → DFlash2: "candidate_ids [R×N×K], unary_logits"
  7. DFlash2 → DFlash2 (Selbstaufruf): "_selector_walk_kernel (Gumbel-Walk) → draft token ids"
  8. DFlash2 → DFlash2 (Selbstaufruf): "_cache_draft_logits_kernel → draft_logits (fp32)"
  9. Runner → Target-Modell: "forward(Anchor + Draft-Tokens) [ein Parallel-Pass]"
  10. Target-Modell → Runner: "logits für R×(1+N) Positionen"
  11. Runner → RejectionSampler: "verify(target_logits, draft_logits, tokens)"
  12. RejectionSampler → Runner: "accept_lengths[R], sampled bonus token"
  13. Runner → Scheduler: "ModelRunnerOutput (Token-IDs, accept stats)"
- **Layout**: 7 Lifelines; Selbstaufrufe 7/8 als kleine Boxen an der DFlash2-Lifeline. Guard-Note
  an Kante 2: {speculative_config != null}. Max. 13 Nachrichten.
- **Besonderheit**: Phase-Bänder: "Draft-Phase" (Kanten 2–8) hellgrün, "Verify-Phase" (9–12) hellblau.

## Abbildung A18 — DFlash2-Kandidaten-Graph (konzeptionelles Datenlayout)

- **Typ**: Layout-Diagramm (Matrix/Schematik), kein UML.
- **Scope**: Eine Request, num_speculative_steps = N, selector_top_k = K.
- **Elemente**:
  - Spalte 0: ein Quadrat "Anchor-Token" (schwarz umrandet).
  - Spalten 1..N: je K kleine Quadrate "Kanditat k₁ … k_K" (gestapelt), verbunden mit dem vorherigen
    gewählten Knoten durch K² Kanten (gestrichelte dünne Linien) — Beschriftung einer Beispielkante:
    "score = bilinear(pred_codebook, succ_codebook, hidden)".
  - Dick markierter Pfad: ein Knoten pro Spalte, verbunden durch dicke Pfeile — Label "gewählter
    Draft-Pfad (Gumbel-Walk)".
  - Unten: Rechteck "draft_logits-Buffer (fp32, -init -inf)" mit Pfeilen von den gewählten Knoten
    ("nur gewählte Kandidaten werden geschrieben").
  - Rechts daneben: kleines Diagramm "Codebooks": zwei gestapelte Matrizen "predecessor_codebook"
    und "successor_codebook" (nn.Parameter, learnbar).
- **Kanten**: dünn gestrichelt = mögliche Übergänge; dick = realisierte Wahl; Pfeil nach unten in
  den Logit-Buffer.
- **Layout**: horizontaler Pfad von links (Anchor) nach rechts; Codebook-Rechtecke oben rechts;
  Logit-Buffer unten quer. Legende: dünn/dick/Puffer-Farbe.
- **Maßstab**: K und N als Parameter sichtbar halten (Labels "K Kandidaten", "N Schritte"), nicht
  auf konkrete Zahlen fixieren.
