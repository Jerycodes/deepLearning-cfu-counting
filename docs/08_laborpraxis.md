# Hintergrund aus der Laborpraxis

Aussagen von Jeremy Nathan, früher Biologielaborant, am 15.12.2026 aus der Erinnerung diktiert und von Claude geordnet.
Es sind Erfahrungswerte aus der Laborarbeit, keine Norm und keine Literatur. Die Bilder in AGAR und Makrai stammen nicht von
Jeremy, sondern aus den öffentlichen Datensätzen (Quellen im Notebook, Teil 15). Verwendet im Notebook (Motivation, Fehleranalyse,
Erklärbarkeit, Fazit) und als Quelle für zwei Hypothesen, die wir an den AGAR-Daten geprüft haben.

## Wozu Kolonien gezählt werden

- Ziel: die Zahl der koloniebildenden Einheiten (KBE, engl. CFU) in einer Probe, zum Beispiel eines Lebensmittels, aber auch
  in der Forschung.
- Ablauf:
  1. Probe mit isotonischer Lösung verflüssigen
  2. Verdünnungsreihe herstellen
  3. pro Verdünnungsstufe als Dreifachbestimmung ausplattieren (technische und biologische Replikate)
  4. über Nacht oder nach Protokoll bebrüten
  5. Kolonien von Hand zählen
  6. Mittelwert der Dreifachbestimmung mit dem Verdünnungsfaktor hochrechnen → KBE in der Probe

## Wie von Hand gezählt wird

- Von Auge, mit Stift und Handzähler: Jede gezählte Kolonie bekommt auf dem Plattenboden einen Punkt, gleichzeitig wird der
  Zähler in der anderen Hand gedrückt. So sieht man, was schon gezählt ist.
- Menge: je nach Versuch rund 300 Platten, teils deutlich mehr.
- Zeit pro Platte:
  - leere Platte: etwa 1 Sekunde
  - bis etwa 10 Kolonien: unter 20 Sekunden
  - 10 bis 100 Kolonien: je nach Platte 10 Minuten bis eine halbe Stunde
- Obergrenze: bis etwa 100 Kolonien zählbar, 100 ist schon knapp. Darüber wird die Platte halbiert oder geviertelt und
  hochgerechnet (×2, ×4) – das ist ungenauer. Ab einer gewissen Dichte ist eine Platte unzählbar.

## Warum ein automatischer Zähler nützlich wäre

- **Zeit:** Das Zählen kostet je nach Versuch einen ganzen oder zwei ganze Arbeitstage.
- **Platten verändern sich:** Wer nicht fertig wird, stellt die Platten zurück in den Kühlraum. Dort können sie
  weiterwachsen, die Kolonien werden grösser – das erschwert das Zählen später (mehr verwachsene Kolonien).
- **Dokumentation:** Ein Foto ist schnell gemacht und hält den Zustand der Platte fest; gezählt werden kann danach am Bild.
- **Genauigkeit:** weniger Zählfehler als beim Zählen von Hand – wenn das Modell gut genug ist.

## Warum Zählfehler teuer sind

- Jeder Fehler wird mit dem Verdünnungsfaktor multipliziert. Beispiel 1:1000-Verdünnung: 1 Kolonie entspricht 1'000 KBE,
  2 Kolonien schon 2'000 – ein einziger Zählfehler verdoppelt das Resultat.
- Am kritischsten sind darum die stark verdünnten Platten mit wenigen Kolonien. Je mehr Kolonien, desto kleiner der
  relative Fehler.

## Typische Fehlerquellen beim Zählen von Hand

- Zwei Kolonien liegen so nah beieinander, dass sie wie eine aussehen (macht am meisten Mühe).
- Bewegliche Bakterien breiten sich schnell aus, werden gross und verwachsen miteinander.
- Je nach Nährboden sind Kolonien besser oder schlechter zu sehen.
- Bakterien, die in den Agar hineinwachsen, sehen nicht mehr wie Kolonien aus und sind schwer von Partikeln im Nährboden
  zu unterscheiden (persönlich am kritischsten).
- Eine Luftblase wird für eine Kolonie gehalten oder umgekehrt; Kontamination wird mitgezählt.
- Kolonien am Rand und sehr kleine Kolonien.
- Sich verzählen oder beim Hochrechnen einen Fehler machen.

## Einschätzung der Fehlerfälle 15009 und 15844 (am Foto, ohne Angaben gezeigt)

- Am Foto schwer zu sagen: Man müsste die Platte live sehen und die Bakterienart kennen.
- Was gezählt wird, hängt vom Zweck ab:
  - Reinkultur erwartet (z.B. nur *E. coli*): Kolonien einer anderen Art sind Kontamination und werden nicht gezählt.
  - Gemischte Probe (z.B. Lebensmittel): Man kann nicht von Kontamination ausgehen, also zählen alle.
- Grosse, flache Kolonien: je drei pro Platte (laut AGAR je drei *E. coli*).
- Kleine gelbe Kolonien: teils zusammengewachsen. Manche Bakterien wachsen aber so, dass eine Kolonie wie mehrere aussieht;
  andere liegen tatsächlich zu nah beieinander. Ohne die Art zu kennen und es selbst auszuprobieren, nicht klar zu entscheiden.
  Im Zweifel gilt das Label des Datensatzes.

## Wenn zwei Personen dieselbe Platte zählen

- Kam selten vor; eine Regel zur zulässigen Abweichung ist nicht mehr in Erinnerung.

## Wie die Platten angeschaut werden

- Meist mit dem Deckel nach unten, gezählt und markiert am Boden: Dort sieht man besser (beim Deckel gibt es einen Abstand zum
  Agar), und die Punkte verrutschen nicht (ein Deckel kann sich drehen – dann weiss man nicht mehr, was gezählt ist).
- Nach dem Desinfizieren der Hände können Stiftpunkte verwischen – eine weitere Fehlerquelle.
- Meist ohne Lampe oder Lupe. Je nach Kolonie, Bakterien und Agar vor hellem oder dunklem Hintergrund, teils abwechselnd –
  was gerade besser zu sehen war.

## Was ein automatischer Zähler können müsste (persönliche Sicht)

- Die Genauigkeit zeigen: Precision, Recall, F1.
- Erklärbarkeit: sehen, was genau gezählt wurde.
- Testresultate für verschiedene Szenarien, z.B. Kolonien, die wie mehrere aussehen, aber eine sind.
- Eventuell einstellbar je Anwendung: gemischte Probe oder gezielt eine Spezies (z.B. ein auf *E. coli* optimiertes Modell),
  damit man weiss, dass es für diesen Zweck gut funktioniert.
- Andere Laborfachleute hätten eventuell weitere Anforderungen.

## Idee: nach Spezies zählen (22.12.2026)

- Mischplatten nach Bakterium getrennt zählen, also pro Platte ein Etikett je Spezies: eine Zahl für die eine Art, eine für
  die andere. Dann gäbe es ein Modell, das auch bei einer Kontamination nur zählt, was gewünscht ist.
- Als Versuch: ein Modell nur auf Platten mit einer Spezies trainieren (z.B. *E. coli*) und prüfen, ob es auf Mischplatten
  mit *E. coli* auch nur die *E. coli* zählt.
- Beides im Projekt als Experiment E18 geprüft (Notebook Teil 11, Journal).

## Was das für unser Projekt heisst

| Aus der Laborpraxis | Im Projekt |
|---|---|
| 10–30 min pro Platte mit 10–100 Kolonien, Hunderte Platten, ein bis zwei Arbeitstage | Nutzen: ein Modell zählt eine Platte in Millisekunden |
| Platten wachsen im Kühlraum weiter | Foto sofort nach der Bebrütung, Zählung am Bild – der Zustand bleibt dokumentiert |
| Fehler × Verdünnungsfaktor, wenige Kolonien am kritischsten | relative Metriken (sMAPE, ±3 Kolonien bzw. ±10 %) und der Fehler bei 1–10 Kolonien zählen; Makrai: genau dort versagt die Dichtekarte am stärksten, sie meldet auf 10 von 39 dünnen Platten null (Teil 12) |
| zwei Kolonien sehen aus wie eine | Hauptfehler der Baseline: sie zählt Klumpen (Teil 11); die Dichtekarte setzt dort an |
| bewegliche Bakterien verwachsen | *B. subtilis* ist die schwierigste Spezies |
| Nährboden, Aussehen; Hintergrund je nach Kolonie hell oder dunkel – nur der besseren Sicht wegen, zählbar bleibt die Platte | Makrai: Die Annotation derselben Platte ist auf Schwarz und Weiss praktisch gleich, das Modell versagt aber auf Weiss → Grenze des Modells, nicht der Bilder; ein robustes Modell müsste beide Hintergründe können |
| Luftblase oder Kontamination mitgezählt | geprüft: Platten mit Defekt- oder Kontaminationsboxen werden bei 1–10 Kolonien überzählt (Teil 11) |
| Kolonien am Rand | geprüft (Näherung): nur die Baseline zeigt auf dünnen Platten einen schwachen Effekt (Teil 11) |
| sehr kleine Kolonien | Auflösung: 224 px schlechter als 384 px; Makrai-Kolonien halb so gross – erklärt das Unterzählen der Dichtekarte auf Makrai aber nicht (auf AGAR zählt sie auch kleine Kolonien richtig) |
| über 100 Kolonien: halbieren, vierteln, unzählbar | auch für die Modelle der schwierigste Bereich (>100 stark unterzählt) |
| Punkt mit dem Stift auf jede gezählte Kolonie | Dichtekarte und Integrated Gradients zeigen ebenfalls Punkte – so liesse sich eine Zählung prüfen |
| Precision, Recall, F1 | vorhanden für Entscheide (leer? Dichteklasse?); pro Kolonie bräuchte es Punkte → Peaks der Dichtekarte mit den Boxen abgleichen (offen) |
| Resultate für verschiedene Szenarien | Fehler nach Dichte, Spezies, Defekt/Kontamination, Rand, Kamera (Cross-Domain), Labor und Hintergrund (Makrai) |
| was gezählt wird, hängt vom Zweck ab | AGAR zählt alle Spezies einer Mischkultur; 15009/15844: Label folgt dem AGAR-Protokoll; E18: nach Spezies zählen geprüft (Teil 11) |
