# Kapitel 4: KV-Cache-Management

## 4.1 Zweck

Der KV-Cache ist der dominante GPU-Speicherbedarf bei LLM-Inferenz. vLLM verwaltet ihn über
**PagedAttention**: Der Cache besteht aus festen Blöcken (typisch 16 Token/Block), die wie
Seitentabellen-Einträge per BlockTable indiziert werden — statt einem kontinuierlichen Puffer pro
Request. Das eliminiert Fragmentierung und ermöglicht Sharing (Prefix-Caching).

Kernkomponenten (alle in `vllm/v1/core/`):
- `KVCacheManager` (kv_cache_manager.py, Zeile 118): Zentrale Fassade im Scheduler zur Verwaltung
  aller KV-Caches und Block-Allokationen über alle Requests hinweg (eine Instanz pro Scheduler,
  angelegt in scheduler.py Zeile 286).
  Methoden: `get_computed_blocks()` (Zeile 232, Prefix-Cache-Lookup), `allocate_slots()` (Zeile 347),
  `free()` (Zeile 570), `evict_blocks()` (Zeile 622), `take_events()` (Zeile 680, KV-Events für Transfer).
- `BlockPool` (block_pool.py, Zeile 143): Zentrale Blockverwaltung — Free-Liste (`free_block_queue`,
Freigabe-Reihenfolge = Evictions-Reihenfolge), Referenzzählung, Hash-Index `BlockHashToBlockMap`
(Zeile 33) für Prefix-Caching: Vollbelegte Blöcke werden mit dem Hash ihrer Token-Sequenz
(+ Eltern-Hash-Kette) indiziert; Treffer werden referenzzählt statt kopiert. Hinweis: Der Index
erlaubt mehrere gecachte Blöcke pro identischem Hash (keine Deduplizierung).
- `KVCacheCoordinator` / `SingleTypeKVCacheManager`: Koordinieren mehrere KV-Gruppen (Hybrid-Modelle
  mit gemischten Attention-Typen, z. B. Mamba+Attention).
- `EncoderCacheManager`: Verwaltet Encoder-Outputs multimodaler Modelle analog (separater Pool).

## 4.2 KVCacheSpecs (Speicherlayout-Vertrag)

`vllm/v1/kv_cache_interface.py` definiert die Spec-Hierarchie, die das physische Layout des Caches
pro Modell festlegt:
- `KVCacheSpec` (Basis, Zeile 144) → `AttentionSpec` (Zeile 374) →
  - `FullAttentionSpec` (Zeile 434): klassisches GQA/MHA-Layout [num_blocks, num_heads, block_size, head_dim].
  - `MLAAttentionSpec` (Zeile 541): DeepSeek-MLA-Layout (komprimierte Latents + RoPE-Komponente).
  - `SlidingWindowSpec` (Zeile 687) / `SlidingWindowMLASpec` (Zeile 745): Ring-Puffer-Semantik.
  - `ChunkedLocalAttentionSpec` (Zeile 647), `RSWASpec` (Zeile 605), `SinkFullAttentionSpec` (Zeile 897).
- `MambaSpec` (Zeile 811): SSM-Zustände statt KV-Blöcke.
- `CrossAttentionSpec` (Zeile 884), `HiddenStateCacheSpec` (Zeile 598).
- `KVCacheGroupSpec` (Zeile 1134) gruppiert Specs zu Layern; `KVCacheConfig` (Zeile 1149) bündelt
  alles inkl. `KVCacheTensor`-Zuweisungen (Zeile 1110) an konkrete GPU-Speicherregionen.
- Quantisierung: `KVQuantMode` (Zeile 38) — FP8/INT8/INT4-Modi für den Cache selbst.

Die Profiling-Phase (`Worker.determine_available_memory`, gpu_worker.py Zeile 483) misst frei
verbleibenden Speicher nach Weight-Load und leitet daraus Block-Anzahl und Gruppengrößen ab.

## 4.3 Datenfluss pro Iteration

1. Scheduler ruft `get_computed_blocks(request)` → längster gecachter Präfix (via Hash-Kette).
2. `allocate_slots(request, num_tokens)` → neue Block-IDs; bei Mangel: Preempt-Auslösung.
3. Worker schreibt K/V in die Slots gemäß Slot-Mapping (BlockTable → physikalische Adresse).
4. Nach Belegung eines Blocks: `cache_full_blocks()` im BlockPool → Hash-Index-Eintrag (Sharing möglich).
5. Bei Request-Ende: `free()` → Referenzzahl runter; ungeteilte Blöcke zur Free-Liste, geteilte bleiben gecacht.
   Evictierte (evicted) Blöcke verlieren ihren Hash-Index-Eintrag — ein späterer Treffer auf dieselbe
   Sequenz ist dann ein Miss und wird neu berechnet (Recompute).

## 4.4 Hybrid & Offloading

- `vllm/v1/kv_offload/` (base/factory/tiering/cpu): Tiered Offloading von KV-Blöcken nach CPU-RAM
  oder Datei (file_mapper) — transparente Auslagerung bei Speicherdruck.
- `vllm/v1/simple_kv_offload/`: Einfachere Copy-/Disk-Backends (copy_backend, disk_backend, manager).
- KV-Events (`take_events()`) speisen den KV-Transfer (Kapitel 12) über `vllm/distributed/kv_events.py`.

## Abbildung A7 — KV-Cache-Physisches Layout (PagedAttention)

- **Typ**: Layout-Diagramm (Gedächtniskarte), keine Klassen.
- **Scope**: Ein GPU-Speichersegment; zwei Requests (R1: 5 Blöcke, R2: 3 Blöcke, davon 2 geteilter Präfix).
- **Elemente**:
  - Großes Rechteck "GPU-KV-Speicher" mit Gitter aus 16 kleinen Quadraten = "KV-Blöcke (je 16 Token)".
  - Farbige Zuordnung: R1-Blöcke blau (5), R2-Blöcke rot (1 eigen + 2 geteilt), geteilte Blöcke lila mit Symbol "refcount=2".
  - Daneben zwei kleine Tabellen "BlockTable R1" und "BlockTable R2": Zeilen = logische Sequenzposition, Werte = Block-ID (z. B. [b3, b7, b1, b9, b2] / [b5, b5→gemeinsam…]).
  - Geteilter Präfix als gestrichelte Verbindungslinie zwischen beiden BlockTables auf dieselben lila Blöcke.
- **Kanten**: BlockTable-Zeile → physikalisches Block-Quadrat (fester dünner Pfeil, Beschriftung "Slot-Mapping").
- **Layout**: Speichergitter links (2/3 Breite), BlockTables rechts übereinander. Legende unten: Farben + refcount-Symbol.
- **Besonderheit**: Ein freies Block-Quadrat grau schraffiert mit Label "Free List"; ein evitiertes
  Block-Quadrat mit Uhr-Symbol "evicted (recompute)".

## Abbildung A8 — KVCacheSpec-Klassenmodell

- **Typ**: Klassenmodell, nur Klassennamen + Schlüsselattribute (kein Code).
- **Elemente** (exakte Namen):
  - "KVCacheSpec" (Attribute: page_size_bytes, kind)
  - "AttentionSpec(KVCacheSpec)" (num_kv_heads, head_size, dtype)
  - "FullAttentionSpec(AttentionSpec)", "MLAAttentionSpec(FullAttentionSpec)" (latent_dim, rope_dim), "SlidingWindowSpec(AttentionSpec)" (window_size), "SlidingWindowMLASpec(SlidingWindowSpec)", "ChunkedLocalAttentionSpec(AttentionSpec)", "RSWASpec(FullAttentionSpec)", "SinkFullAttentionSpec(FullAttentionSpec)"
  - "MambaSpec(KVCacheSpec)" (state_dtype, state_shape)
  - "CrossAttentionSpec(AttentionSpec)", "EncoderOnlyAttentionSpec(AttentionSpec)", "HiddenStateCacheSpec(MLAAttentionSpec)"
  - "KVCacheGroupSpec" (layers[], specs[]), "KVCacheConfig" (groups[], tensors[]), "KVCacheTensor" (name, shape, dtype)
- **Kanten**: Vererbung (hohl), Komposition GroupSpec—Spec ("1..n"), Config—GroupSpec ("1..n"), Config—Tensor ("1..n").
- **Layout**: Baum von oben (KVCacheSpec) nach unten; MambaSpec als separater Ast links; Config-Reihe unten quer.
- **Legende**: hohler Pfeil = Vererbung, fester = Komposition.

## Abbildung A9 — Block-Lebenszyklus (Aktivitätsdiagramm)

- **Typ**: Aktivitätsdiagramm (UML Activity), Zeitachse vertikal.
- **Schwimmbahnen**: "Scheduler", "BlockPool", "Worker (GPU)".
- **Aktivitäten** (exakte Beschriftungen):
  - Start: "Request eintreffen"
  - Scheduler: "get_computed_blocks() → Präfix-Treffer?" (Entscheidungsdiamant)
    - Ja: "Referenzzahl erhöhen (Shared Blocks)"
    - Nein: "allocate_slots(): freie Blöcke reservieren"
  - Entscheidung "Genug Blöcke?" — Nein → "Preemption: Running-Requests evicten" → zurück zu allocate.
  - Worker: "K/V in Slots schreiben (forward)"
  - BlockPool: "Block voll? → cache_full_blocks(): Hash-Index-Eintrag (Token-Hash + Eltern-Hash)"
  - Endpunkt Request: "free(): refcount--" → Entscheidung "refcount == 0?"
    - Ja → "Free List (neu allokiert)" ODER "als Cached-Block behalten (Prefix-Caching)"
    - Nein → "weiterhin geteilt"
  - Endzustand: "Block evictet (LRU/Druck) → Free List"
- **Layout**: drei vertikale Bahnen, Entscheidungen als Diamanten mit Ja/Nein-Kanten; Eviction als gepunktete
  Querkante von oben (Druck-Ereignis). Max. 12 Aktivitäten.
- **Farbcodierung**: Scheduler-Aktivitäten gelb, BlockPool blau, Worker grün.
