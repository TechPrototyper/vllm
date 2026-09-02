# vLLM Architektenhandbuch

Stand: 28.08.2026 · Basis: Branch `integrate/dflash2-nvfp4-v4-lmhead` (Commit 2cf8b8ae0)
Niveau: Level 200 (Architektenebene — Komponenten, Datenflüsse, Schnittstellen; kein Quellcode)

## Inhaltsverzeichnis

| Datei | Kapitel | Abbildungen |
|---|---|---|
| 00-struktur.md | Struktur & Stilrichtlinie für Abbildungen | — |
| 01-systemueberblick.md | 1. Systemüberblick & Einstiegspunkte | A1, A2 |
| 02-enginecore.md | 2. EngineCore — Herzstück der Inferenz | A3, A4 |
| 03-scheduling.md | 3. Scheduling | A5, A6 |
| 04-kv-cache.md | 4. KV-Cache-Management | A7, A8, A9 |
| 05-executor-worker.md | 5. Executor & Worker | A10, A11 |
| 06-model-runner-v2.md | 6. Model Runner V2 | A12, A13 |
| 07-attention-backends.md | 7. Attention-Backends | A14 |
| 08-sampling.md | 8. Sampling & Logits-Verarbeitung | A15 |
| 09-spekulatives-dekodieren.md | 9. Spekulatives Dekodieren | A16, A17, A18 |
| 10-cuda-graphs.md | 10. CUDA Graphs & Kompilierung | A19 |
| 11-parallelsierung.md | 11. Verteilte Parallelisierung | A20 |
| 12-kv-transfer.md | 12. KV-Transfer & Disaggregation | A21, A22 |
| 13-api-ebene.md | 13. API-Ebene & Protokolle | A23 |
| 14-konfiguration-betrieb.md | 14. Konfiguration, Plugins & Betrieb | A24 |

Insgesamt 24 Abbildungsspezifikationen (A1–A24), jeweils mit Typ, Scope, Elementliste, Kanten,
Layout, Legende und Maßstab — siehe 00-struktur.md für die verbindliche Stilrichtlinie.
