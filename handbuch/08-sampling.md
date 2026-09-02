# Kapitel 8: Sampling & Logits-Verarbeitung

## 8.1 Zweck

Nach dem Forward-Pass wandelt der `Sampler` (`vllm/v1/sample/sampler.py`, Zeile 21, ein nn.Module)
die Logits in Token-IDs um — inklusive aller pro-Request-Parameter (temperature, top_p, top_k,
min_p, repetition/frequency penalties, bad_words, logprobs-Anforderungen).

## 8.2 Pipeline innerhalb von Sampler.forward (Zeile 73)

Sequenz (exakte Methoden):
1. `apply_penalties()` (Zeile 422): Repetition-/Frequency-Penalties aus `PenaltiesState` auf die
   Logits anwenden (GPU-Kern, batched).
2. `apply_logits_processors()` (Zeile 373): Benutzerdefinierte Logits-Processors (Plugin-Schnittstelle).
3. Temperatur/Top-k/Top-p/Min-p: `apply_temperature()` (Zeile 229), dann Masking-Kerne.
4. `sample()` (Zeile 244): Kernsampling — bei temperature=0: `greedy_sample()` (Zeile 241, argmax);
   sonst Gumbel-basiertes probabilistisches Sampling (deterministisch reproduzierbar via Seed).
5. `compute_logprobs()` / `gather_logprobs()` (Zeilen 306/310): Logprob-Berechnung nur für angeforderte
   Token (Effizienz: kein vollständiger Vocab-Logsumexp je Request).
6. `_combine_outputs_with_spec_tokens()` (Zeile 361): Bei spekulativem Dekodieren werden die
   akzeptierten Draft-Tokens mit den Target-Samples kombiniert.

Zustandsobjekte (v1/sample/metadata.py, ops/): `SamplingMetadata`, `PenaltiesState`, `LogitBiasState` —
alle als GPU-residente Buffer organisiert, analog zu RequestState (Kapitel 6).

## 8.3 Structured Output

`vllm/v1/structured_output/`: xgrammar-basierte Grammatik-Einschränkung. Der Scheduler erzeugt pro
Iteration Bitmasken (`get_grammar_bitmask`), die im Sampler vor dem eigentlichen Sample auf die
Logits maskiert werden — garantiert valide JSON/Regex-Ausgaben ohne Retry-Loops.

## 8.4 Thinking-Budgets

`vllm/v1/sample/thinking_budget_state.py`: Verwaltet Budgets für Reasoning-Modelle (Token-Limit für
Thinking-Phasen) — wirkt als zusätzliche Stop-Condition neben EOS/MaxTokens.

## Abbildung A15 — Sampling-Pipeline (Flussdiagramm)

- **Typ**: Flussdiagramm, horizontal links→rechts.
- **Elemente** (Boxen, exakte Beschriftungen):
  - Eingangsdokument "Logits [num_tokens × vocab]"
  - "apply_penalties() (PenaltiesState)"
  - "apply_logits_processors()"
  - "apply_temperature()"
  - Entscheidung "temperature == 0?" → Ja: "greedy_sample() (argmax)"; Nein: "top_k/top_p/min_p Masking" → "Gumbel-Sampling (seeded)"
  - "Structured-Output-Bitmask {aktiv}" (gepunktete Eingangsbox von oben)
  - "compute_logprobs() / gather_logprobs()"
  - "_combine_outputs_with_spec_tokens() {spec-decode aktiv}"
  - Ausgangsdokument "Token IDs + Logprobs + Spec-Akzeptanz"
- **Kanten**: feste Pfeile in Reihenfolge; gepunktete Kanten für optionale Pfade (Bitmask, Spec-Kombination).
- **Layout**: Hauptpfad als horizontale Linie; Verzweigung temperatur==0 als kleiner Aufzweig nach oben;
  optionale Boxen über/unter der Hauptlinie mit gepunkteten Einsteigkanten. Max. 10 primäre Elemente.
- **Farbcodierung**: Pflichtschritte blau, optionale Schritte grau, Dokumente weiß mit doppeltem Rand.
