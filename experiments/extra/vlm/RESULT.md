# Zusatzexperiment: Vision-LLM zählt Kolonien (allgemeine KI gegen spezialisiertes CNN)

Stand 22.12.2026. Skript: `scripts/extra/vlm_count.py`. Nur Val-Daten, das Testset wurde nicht verwendet.

## Hypothese (vor dem Lauf festgehalten)

Vision-LLMs zählen dünne Platten (unter 20 Kolonien) brauchbar, unterzählen ab etwa 50 Kolonien stark;
das spezialisierte CNN ist klar besser.

## Aufbau

- **Stichprobe:** 50 Bilder aus `split == val` von `grouped_v1`, nur Subset lower-res, höchstens ein Bild
  pro Schalen-Gruppe, Seed 42, geschichtet nach Dichteklasse: 0: 11, 1-10: 12, 11-50: 12, 51-100: 12, >100: 3
  (Val lower-res hat nur 3 Schalen mit über 100 Kolonien, alle genommen). Bewusst nicht proportional zur
  Val-Verteilung, damit jede Klasse einen eigenen MAE bekommt. Liste: `sample.csv`.
- **Bilder:** dieselben 1024-px-JPGs, die die CNNs sehen (`agar_lowres_1024`), unverändert als base64 gesendet.
- **Vision-LLMs** über den LiteLLM-Proxy (`/v1/chat/completions`): `gpt-6.1-sol` (stärkstes Vision-Modell
  im Proxy) und `azure_ai/claude-haiku-5-5` (anderer Anbieter, günstig). Ein fester englischer Prompt
  (im Skript): nur Kolonien zählen, keine Luftblasen, Kratzer, Defekte, Rand oder Schrift, Antwort
  `{"count": int}`. Alle 100 Antworten waren lesbares JSON (kein Retry nötig).
- **temperature 0 nicht möglich:** beide Modelle lehnen den Parameter ab (nur 1 erlaubt, GPT wegen aktivem
  Reasoning). Deshalb ein zweiter, unabhängiger Durchlauf (`raw/*__r2/`), um die Laufschwankung zu messen.
- **CNNs:** vorhandene Val-Vorhersagen von `E00_baseline_cscs` (ResNet18, Regression) und `E16_density_r50`
  (Dichtekarte, ResNet50, finales Modell), kein neues Training.
- **Metriken** wie `cfu.metrics` (Zähl-Raum). Weil die LLMs ganzzahlig antworten, zusätzlich alle Modelle mit
  gerundeten Vorhersagen; sonst ergibt z. B. 0.02 statt 0 auf einer leeren Platte 200 % sMAPE.
  Gepaartes Bootstrap (2000 Ziehungen, Seed 42) für die MAE-Differenz.

## Zahlen (n = 50, Lauf 1, CNN gerundet)

| Modell | MAE | sMAPE % | Bias | acc@3 % | R² |
|---|---:|---:|---:|---:|---:|
| CNN Baseline E00 | 2.88 | 7.4 | -1.12 | 86 | 0.96 |
| **CNN Dichtekarte E16** | **1.90** | **3.6** | -1.10 | **96** | **0.97** |
| gpt-6.1-sol | 2.80 | 5.4 | -2.72 | 92 | 0.93 |
| claude-haiku-5-5 | 5.78 | 19.1 | -5.66 | 80 | 0.72 |

Ungerundet (wie in `cfu.metrics` direkt): E00 MAE 2.90 / sMAPE 29.2, E16 1.97 / 33.3 (sMAPE nur wegen der
leeren Platten so hoch). Ohne leere Platten (n = 39): E16 2.44, GPT 3.59, E00 3.69, Haiku 7.41.

**MAE pro Dichteklasse** (CNN ungerundet; `mae_by_density.png`, bei MAE 0 fehlt der Balken auf der log-Achse):

| Klasse (n) | E00 | E16 | gpt-6.1-sol | claude-haiku-5-5 |
|---|---:|---:|---:|---:|
| 0 (11) | 0.01 | 0.09 | 0.00 | 0.00 |
| 1-10 (12) | 0.65 | 0.39 | **0.17** | 0.25 |
| 11-50 (12) | 1.39 | **0.91** | 1.83 | 2.67 |
| 51-100 (12) | 4.45 | **2.18** | 2.50 | 6.83 |
| >100 (3) | 22.4 | **18.5** | 28.7 | 57.3 |

Bias pro Klasse: GPT 51-100 -2.5 (-4 %), >100 -28.7 (-27 %); Haiku 51-100 -6.8 (-11 %), >100 -57.3 (-55 %).

**MAE-Differenz LLM minus CNN, 95-%-Bootstrap-KI:** GPT - E16 +0.90 [0.14, 1.86];
GPT - E00 -0.08 [-0.90, 0.84]; Haiku - E16 +3.88 [1.46, 7.00]; Haiku - E00 +2.90 [0.66, 6.00].

**Laufschwankung (Lauf 2):** GPT MAE 2.82 (Lauf 1: 2.80), Haiku 5.82 (5.78); 72 % bzw. 74 % der Zählungen
identisch, mittlere Abweichung zwischen den Läufen 0.7 bzw. 0.6 Kolonien.

**Kosten und Zeit** (Proxy-Angabe, beide Läufe zusammen): GPT 0.63 USD (im Mittel 11.5 s pro Bild, etwa
1'360 Eingabe- und 460 Ausgabe-Tokens, meist Reasoning), Haiku 0.03 USD (2.5 s pro Bild).

Dateien: `predictions.csv` (image_id, wahr, alle Modelle, Lauf 2), `metrics.json`, `scatter_true_vs_pred.png`,
`mae_by_density.png`, `examples.png` (pro Klasse 1-10 bis >100 das Bild mit dem grössten LLM-Fehler), `raw/` (Rohantworten).

## Interpretation

- **Hypothese teilweise widerlegt.** Dünne Platten zählen beide LLMs sehr gut (1-10: GPT besser als beide CNNs,
  leere Platten fehlerfrei). Das starke Unterzählen setzt aber erst über 100 Kolonien ein; bei 51-100 liegt
  GPT mit -4 % fast gleichauf mit E16.
- **«CNN klar besser» gilt nur für das finale Modell.** E16 ist signifikant besser als GPT (KI der Differenz
  ganz über 0), die Baseline E00 dagegen ist ungefähr gleich gut wie GPT (KI um 0). Ohne ein einziges
  Trainingsbild erreicht ein allgemeines Vision-LLM also das Niveau unseres ersten spezialisierten Modells.
- **Modellgrösse zählt:** Haiku ist bei allen Dichten schlechter und bricht bei dichten Platten ein (-55 %).
  Es übersieht vor allem kleine, blasse Kolonien (Beispiel 17346: 42 statt 61).
- **Systematisches Unterzählen bei beiden LLMs** (Bias -2.7 und -5.7), nie Überzählen auf leeren Platten.
  Die CNNs schwanken symmetrischer. Typischer LLM-Fehler: grosse, verschwommene, sich berührende Kolonien
  (13866, 14665) werden zusammengefasst; die Schrift auf dem Agar wurde nicht mitgezählt.
- **Bei über 100 Kolonien versagen alle Modelle** (auch E16 unterzählt um 17 %); mit n = 3 ist diese Klasse
  aber nur ein Hinweis.
- **Praxis:** E16 ist genauer, deterministisch, läuft lokal und kostet pro Bild praktisch nichts. GPT kostet
  etwa 0.006 USD und 11 s pro Bild, antwortet nicht reproduzierbar (28 % der Zählungen ändern sich beim
  zweiten Lauf) und schickt Laborbilder an einen externen Dienst. Ein LLM taugt als schnelle Zweitmeinung
  oder für Platten ohne Trainingsdaten, nicht als Ersatz des spezialisierten Modells.

## Grenzen

- n = 50 (davon nur 3 Bilder über 100 Kolonien), nur lower-res, nur Val; die Stichprobe ist nach Dichte
  geschichtet und nicht proportional, die Gesamtwerte sind daher nicht mit dem Val-MAE der Hauptexperimente
  (alle 621 Bilder) vergleichbar, nur untereinander.
- Ein einziger Prompt, kein Prompt-Tuning, keine Beispielbilder (few-shot); andere Prompts oder Kacheln
  (Bild in Viertel zerlegen) könnten dichte Platten deutlich verbessern.
- Modellversionen so, wie der Proxy sie am 22.12.2026 auslieferte (`gpt-6.1-sol`, `azure_ai/claude-haiku-5-5`);
  temperature 1 erzwungen, interne Bildskalierung der Anbieter unbekannt.
- AGAR ist öffentlich: Dass die Bilder in Trainingsdaten der LLMs vorkamen, ist nicht auszuschliessen
  (die Zahlen stehen aber nicht im Bild).
- Kosten sind Proxy-Angaben (Listenpreise), ohne Fixkosten oder Rabatte.
