# Hintergrund aus der Laborpraxis

Aussagen von Jeremy Nathan, früher Biologielaborant, am 15.12.2026 aus der Erinnerung diktiert und von Claude geordnet.
Es sind Erfahrungswerte aus der Laborarbeit, keine Norm und keine Literatur. Verwendet im Notebook (Motivation, Fehleranalyse,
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

## Was das für unser Projekt heisst (Claude, vom Team zu prüfen)

| Aus der Laborpraxis | Im Projekt |
|---|---|
| 10–30 min pro Platte mit 10–100 Kolonien, Hunderte Platten, ein bis zwei Arbeitstage | Nutzen: ein Modell zählt eine Platte in Millisekunden |
| Platten wachsen im Kühlraum weiter | Foto sofort nach der Bebrütung, Zählung am Bild – der Zustand bleibt dokumentiert |
| Fehler × Verdünnungsfaktor, wenige Kolonien am kritischsten | relative Metriken (sMAPE, ±3 Kolonien bzw. ±10 %) und der Fehler bei 1–10 Kolonien zählen |
| zwei Kolonien sehen aus wie eine | Hauptfehler der Baseline: sie zählt Klumpen (Teil 11); die Dichtekarte setzt dort an |
| bewegliche Bakterien verwachsen | *B. subtilis* ist die schwierigste Spezies |
| Nährboden, Aussehen | Cross-Domain und Makrai: Aufnahme und Hintergrund entscheiden |
| Luftblase oder Kontamination mitgezählt | geprüft: Platten mit Defekt- oder Kontaminationsboxen werden bei 1–10 Kolonien überzählt (Teil 11) |
| Kolonien am Rand | geprüft (Näherung): nur die Baseline zeigt auf dünnen Platten einen schwachen Effekt (Teil 11) |
| sehr kleine Kolonien | Auflösung: 224 px schlechter als 384 px; Makrai-Kolonien halb so gross |
| über 100 Kolonien: halbieren, vierteln, unzählbar | auch für die Modelle der schwierigste Bereich (>100 stark unterzählt) |
| Punkt mit dem Stift auf jede gezählte Kolonie | Dichtekarte und Integrated Gradients zeigen ebenfalls Punkte – so liesse sich eine Zählung prüfen |
