# QS-Rückmeldung an die Autoren: Abbildungsspezifikationen A1–A24

Stand: 2026-08-28. Alle 24 Abbildungen wurden über die DiagramSmith-Pipeline
(`~/Projects/DiagramSmith`, `examples/vllm-handbuch/`) als Semantic-IR erfasst,
gelayoutet und nativ als `.drawio`/PNG gerendert; die Bilder sind im
Obsidian-Handbuch eingebettet. Beim zeichengenauen Intake sind 40 dokumentierte
Befunde angefallen (vollständig als `ingress.open_questions` in den
IR-Dateien). Hier die Punkte, die eine **Autoren-Entscheidung** brauchen:

## Inhaltliche Inkonsistenzen (bitte klären)

1. **A1 (Systemkontext):** Legende nennt 5 Semantiken, verlangt aber
   „6 Einträge". Als sechster wurde „gepunktet = optionaler Pfad" ergänzt
   (aus der Stilrichtlinie, in A1 zweimal verwendet) — bitte bestätigen.
2. **A5 (Scheduler):** Ein-/Ausgangsboxen und schwarze Boxen (Abort-Liste,
   EngineCoreOutputs, KVCacheEvents, BlockPool, StructuredOutputBackend)
   haben **keine Kanten** — sie hängen im Diagramm folgerichtig unverbunden.
   Kanten ergänzen oder Boxen streichen.
3. **A7 (KV-Cache-Layout):** Die R1/R2-Blockzählung (5 blau / 3 rot, davon
   2 geteilt) lässt offen, ob geteilte Blöcke in R1s Zählung enthalten sind.
   Umgesetzt nach Prefix-Caching-Semantik (geteilte Blöcke als eigener,
   doppelt referenzierter Bestand).
4. **A9 (Block-Lebenszyklus):** a) Nach „Genug Blöcke?" ist nur der
   Nein-Zweig spezifiziert — Ja-Zweig wurde als Komplement ergänzt.
   b) „Block voll?" ist nicht als Entscheidungsdiamant markiert und hat
   keine Zweige — als Aktivität modelliert. c) `free()` wird fachlich durch
   Request-Abschluss ausgelöst, steht aber in der Aufzählung linear.
5. **A12 (ModelRunner):** Text kündigt ①–⑧ an, listet aber nur ①–⑦.
6. **A14 (Backend-Registry):** Spezifikation fordert „max. 12 Elemente",
   listet aber 18 Boxen. Zwei Zusammenfassungen wurden vorgenommen
   (AttentionBackendEnum+SelectorConfig; Metadata-Trio) → 15 Elemente.
7. **A15 (Sampling):** „Max. 10 primäre Elemente" als Zielvorgabe, die
   eigene Elementliste ergibt 12. Alle 12 wurden behalten („nichts
   weglassen" hatte Vorrang).
8. **A16 (Speculator):** Kantenliste nennt „Assoziation
   AdaptiveVerificationManager ↔ **Runner**" — Runner ist kein Element
   dieser Abbildung (Elementliste sagt „zu allen Leaf-Klassen"). Umgesetzt
   als dependency-Kanten zu den sechs Leaf-Klassen. Vererbungsbaum wurde
   gegen den Code verifiziert (vllm/v1/worker/gpu/spec_decode/) und stimmt.
9. **A8 (KVCacheSpec):** 16 Primärelemente überschreiten das eigene
   15er-Limit der Stilrichtlinie („mehr → Aufteilen") — umgesetzt als
   **zwei** Diagramme (Vererbungshierarchie + Config-Komposition). Bitte
   bestätigen oder Elementliste kürzen. Hierarchie gegen
   vllm/v1/kv_cache_interface.py verifiziert — stimmt.
10. **A19 (CUDA-Graphs):** „DP-Ranks synchronisieren (AllReduce)" steht in
    der Aufzählung nach den Zweigen, trägt aber „[vor der Ausführung]" —
    vor `dispatch()` eingeordnet (gestützt durch Abschnitt 10.2).
11. **A22 (KV-Transfer):** Keine der 9 Nachrichten ist als Rückgabe
    beschrieben — alle als `call` modelliert; die unnummerierte
    „Forward läuft parallel weiter"-Selbstkante wurde ergänzt.
12. **A23 (API-Stapel):** „Beschriftung je Übergang" gefordert, aber nicht
    jeder Text benannt — Labels aus Kapitel 13.4 übernommen.

13. **Kapitel 9, Abschnitt 9.2:** Der Abschnitt enthält einen direkt
    gezeichneten **ASCII-Klassenbaum** — entgegen der eigenen Vorgabe
    „Abbildungen nur beschreiben". Da er nie als Abbildungsspezifikation
    erfasst war, lief er nicht durch die Pipeline. Nachträglich als
    **A25** (Klassenmodell mit Implementierungsnotizen, zeichengenau)
    gebaut und im Kapitel eingebettet — bitte entscheiden, ob der
    ASCII-Block durch einen Verweis auf A25 ersetzt wird.

## Farbsystematik (globale Entscheidung nötig)

Mehrere Abbildungen verlangen Farben außerhalb der verbindlichen
unified-v2-Palette (Blau/Bernstein/Grün/Grau + Strukturgrau):
**Gelb** (A5 Queues, A9 Scheduler-Bahn, A14 Metadaten), **Rot** (A7
R2-Blöcke, A20 PP), **Lila** (A7 geteilte Blöcke), **Familienfarben**
(A16 blau/grün/orange). Umgesetzt wurde jeweils der nächstliegende
Palette-Token; die Legenden zitieren den wörtlichen Spec-Text und weichen
damit vom tatsächlichen Rendering ab. Entweder die Farbvorgaben der
Abbildungen an die Palette anpassen — oder die Palette bewusst erweitern
(Design-Entscheidung im DiagramSmith-Projekt, nicht still im Einzelbild).

## Für die Zeichner-Pipeline bereits gelöst (nur zur Kenntnis)

- Aktivitätsdiagramme (A9/A15/A19) sind als Graph-Flussdiagramme
  modelliert (EPC-Alternanz-Regel), Sequenzen (A4/A13/A17/A22) über die
  neue Sequenz-Projektion, Klassenmodelle (A3/A8/A16) über das neue
  UML-Profil, A6 über das Statechart-Profil.
- Parametrische Gitter (A7, A18) sind als gestapelte Kategorie-Knoten
  verdichtet (keine 16 Einzel-Quadrate) — Multiplizität steht im Label.

Quellen: `DiagramSmith/examples/vllm-handbuch/ir/*.yaml`
(`ingress.open_questions` je Element), gerenderte Master unter
`DiagramSmith/examples/vllm-handbuch/out/`.
