# Kapitel 7: Attention-Backends

## 7.1 Zweck

Attention ist der dominante Kernel in LLM-Forward-Pässen. vLLM kapselt die konkrete Implementierung
hinter einer Backend-Schnittstelle, sodass Hardware (NVIDIA/AMD/Intel/CPU), Modellarchitektur
(MHA/GQA/MLA/Mamba) und Betriebsmodus (prefill/decode, CUDA Graphs) unabhängig austauschbar sind.

Kernbestandteile (`vllm/v1/attention/`):
- `backend.py`: Abstrakte Backend-Basis — definiert Metadaten-Strukturen (separat für prefill und
  decode) und den Forward-Vertrag.
- `backends/registry.py`: `AttentionBackendEnum` (Zeile 34) + `MambaAttentionBackendEnum` (Zeile 176)
  als Registry mit Meta-Klasse `_AttentionBackendEnumMeta` (Zeile 18); Einträge können per
  Konfiguration/Plugin auf andere Klassenpfade umgeleitet werden ("respects overrides").
- `selector.py`: `AttentionSelectorConfig` (Zeile 21) — Auswahl nach Plattform, Head-Dimension,
  GQA-Faktor, KV-Datatype, CUDA-Graph-Unterstützung.

## 7.2 Verfügbare Backends (Auswahl, exakte Module)

| Backend | Modul | Einsatz |
|---|---|---|
| FlashAttention | backends/flash_attn.py | Standard NVIDIA (Hopper/Ada), MHA/GQA |
| FlashInfer | backends/flashinfer.py | NVIDIA, stark bei decode-lastigen Workloads; FA2-NVFP4-Pfade (lokaler Branch: DFlash2-Drafter non-causal prefill) |
| FlexAttention | backends/flex_attention.py | torch.compile-nativ, experimentell |
| Triton | backends/triton_attn.py | Fallback/Referenz |
| ROCm AITER | backends/rocm_aiter_fa.py, rocm_aiter_unified_attn.py | AMD-GPUs |
| HPC / CPU | backends/hpc_attn.py, cpu_attn.py | Spezialfälle |
| MLA | backends/mla/ (Unterverzeichnis) | DeepSeek-MLA-Layouts |
| Mamba/Ssm | backends/mamba_attn.py, mamba1_attn.py, mamba2_attn.py, gdn_attn.py, linear_attn.py, recoverssm_metadata.py | SSM-/Hybrid-Modelle |
| Sonstige | short_conv_attn.py, turboquant_attn.py, flash_attn_diffkv.py, triton_attn_diffkv.py | Nischenlayouts |

## 7.3 Auswahl & Lifecycle

1. Bei Worker-Init: Selector bestimmt Backend je Layer-Typ (per `KVCacheSpec`-Kind).
2. ModelState (Kapitel 6) baut pro Iteration die Backend-spezifische Metadatenstruktur
   (z. B. BlockTable-Indizes, cu_seqlens für variable Längen, slot mappings).
3. Der kompilierte Forward ruft das Backend-Op auf; bei CUDA-Graph-Modus muss das Backend
   graph-kompatibel sein (feste Buffer-Größen, keine Datenabhängige Kontrolle) — deshalb existieren
   getrennte prefill-/decode-Metadaten und gepaddete Batch-Deskriptoren.

## 7.4 Lokale Besonderheit (dieser Checkout)

Branch `integrate/dflash2-nvfp4-v4-lmhead`: Die FlashInfer-FA2-NVFP4-Wrappers wurden für den
DFlash2-Drafter geöffnet (Commit 2cf8b8ae0 "open FA2-NVFP4 non-causal prefill wrapper for DFlash2
drafter") — relevant, weil der DFlash2-Draft-Modell-Forward einen non-causal Prefill-Pfad über
NVFP4-quantisierte Gewichte nutzt. Zusätzlich: Clamp-Fix für Codebook-Gather-IDs bei tp==1
(Commit 3dbdd30d1) und Embedding-Auslagerung aus dem kompilierten Drafter-Forward (8704d5fea).

## Abbildung A14 — Backend-Auswahl & -Registry

- **Typ**: Flussdiagramm mit Entscheidungsbäumen.
- **Scope**: Auswahlzeitpunkt (Worker-Init) + Laufzeit-Metadatenfluss; GPU ausgeblendet.
- **Elemente**:
  - Startbox "Worker-Init: Layer-Typ bestimmen (via KVCacheSpec)"
  - Entscheidungen (Diamanten): "Plattform? (CUDA/ROCm/XPU/CPU)", "Architektur? (MHA/GQA · MLA · SSM/Hybrid)", "CUDA-Graph-Modus aktiv?"
  - Ergebnisboxen (eine pro Pfad, exakte Namen): "FlashAttention", "FlashInfer", "FlexAttention", "TritonAttn", "AITER (ROCm)", "MLA-Backend", "Mamba-Backend", "CPU-Backend"
  - Untere Reihe: Box "AttentionSelectorConfig" → Box "Backend-Instanz (pro Layer-Gruppe)" → Box "ModelState.build_attn_metadata()" → zwei Dokument-Boxen "PrefillMetadata" und "DecodeMetadata".
- **Kanten**: Diamant→Ergebnis beschriftet mit Bedingung (z. B. "NVIDIA + GQA + graphs");
  Registry-Box "AttentionBackendEnum (overrides möglich)" als seitliche Anmerkung an die Ergebnisboxen
  (gepunktete Kante: "Konfig-/Plugin-Override").
- **Layout**: Baum von oben nach unten, Ergebnisboxen in einer Zeile; darunter horizontaler
  Metadatenfluss links→rechts. Max. 12 Elemente.
- **Farbcodierung**: Entscheidungen orange, Ergebnisse blau, Metadaten gelb.
