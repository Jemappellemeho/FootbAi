# Datenplan: EA FC 27 Videos als Trainingsdaten

Stand: 07.12.2026. Ergebnis einer Chat-Besprechung, als Arbeitsgrundlage fuer die Datensammlung.

## Einordnung in den Gesamtplan

Dieser Plan ergaenzt den Recherche- und Planbericht vom 25.10.2026 (`recherche-prototyp-plan.md`) und `handoff.md`, er ersetzt nichts davon. Dort gilt weiterhin:

- Spur B (Taktik und Vorhersage) startet auf offenen Trackingdaten (SkillCorner), Fokus Viererkette, Zeitfenster 7 s.
- Spur A (Computer Vision: Video -> Detektion -> Tracking -> Kalibrierung -> Koordinaten) wird mit SoccerNet-Clips mit Ground Truth gemessen.

Die EA-FC-27-Videos sind eine **zusaetzliche Videoquelle fuer Spur A** und fuer eine eigene Aufgabe auf Videoebene (Tor / kein Tor). Sie liefern viel Material mit einheitlicher Broadcast-Kamera, aber keine Ground-Truth-Positionen. Alle Regeln aus dem Bericht gelten auch hier: Split nach Spielen bzw. Quellen, keine Videos im Repo, das Modell sieht nur Informationen bis zum Vorhersagezeitpunkt.

## Ziel

- Videos aus EA FC 27 (Broadcast-Kamera) sammeln, labeln und fuer Deep Learning nutzen.
- Fokus: Verhalten der Verteidigungslinie und Klassifikation **Tor / kein Tor**.
- Nur privater Gebrauch. Videos und daraus geschnittene Clips werden nicht veroeffentlicht oder weitergegeben.

## Quellen

- **YouTube**, Suchbegriffe:
  - "FC 27 full match gameplay no commentary"
  - "FC 27 goals compilation"
  - "FC 27 saves compilation"
  - "FC 27 defending"
  - Twitch-VODs von FC-27-Streams
- Videos **ohne Overlay und Facecam** bevorzugen.
- Material von **mehreren Kanaelen** nehmen (verschiedene Spielstile, Einstellungen, Kodierungen).
- Falls es wenig FC-27-Material gibt: **FC 25 / FC 26** zum Vortrainieren verwenden, FC 27 fuer Feintuning und Test.
- **Eigene Aufnahmen** als Ergaenzung: PC per OBS, PS5 per Capture Card.
- Das Spiel exportiert **keine Positionsdaten**. Koordinaten muessen wie bei TV-Bildern ueber Spur A (Detektion, Tracking, Kalibrierung) gewonnen werden.

## Mengen

| Stufe | Matches | Tore | Nicht-Tore |
|---|---|---|---|
| Prototyp | 15-20 | ca. 100-150 | 400-800 |
| Brauchbar | 60-100 | 400-600 | 2000-3000 |
| Gut | 150-300 | entsprechend mehr | entsprechend mehr |

- **Tore sind der Engpass.** Deshalb Goals-Compilations ergaenzen.
- Verhaeltnis Tor zu Nicht-Tor etwa **1:1 bis 1:2** im Trainingsdatensatz.
- **Split nach Video/Quelle, nicht nach Frames.** Clips aus demselben Video landen nie gleichzeitig in Training und Test.
- **10-20 Prozent der Videos komplett als Testmenge** zuruecklegen, bevor trainiert wird.

## Download

Werkzeuge: `yt-dlp` und `ffmpeg`.

`videos.txt` im Repo-Wurzelverzeichnis enthaelt einen Link pro Zeile (Kommentare mit `#`). Download:

```bash
yt-dlp -a videos.txt -f "bv*[height<=1080]+ba/b[height<=1080]" --merge-output-format mp4 -o "data/raw/%(id)s.%(ext)s"
```

Die Video-ID im Dateinamen dient spaeter als Schluessel fuer Metadaten und den Split.

## Automatisches Schneiden

1. **Spieler und Ball erkennen** per YOLO.
2. **Szene** = Ball im letzten ca. 35 Prozent des Feldes (Angriffsdrittel).
3. **Tore** per OCR des Scoreboards erkennen (Standaenderung). Clip ca. 15 s vor der Standaenderung beginnen und **kurz vor dem Abschluss enden lassen**, damit das Modell den Ball nicht im Netz sieht (Leakage vermeiden).
4. **Nicht-Tor** = Szene im Strafraum ohne Standaenderung.
5. **Replays und Zeitlupen entfernen** per PySceneDetect bzw. Erkennung des Replay-Overlays.
6. **Zuschnitt** per `ffmpeg`.
7. **Stichprobenpruefung**: ca. 10 Prozent der Clips manuell ansehen und Fehler notieren.

## Labeling

- Werkzeug: **CVAT** oder **Label Studio**.
- **Vorlabeln** mit YOLO bzw. SAM 2, dann manuell korrigieren.
- **Tracking** mit ByteTrack (Vergleich mit BoT-SORT wie im Recherchebericht beschrieben).
- **Feldlinien** erkennen und Bildpositionen in Feldkoordinaten umrechnen (Kalibrierung wie in Spur A, z. B. PnLCalib).
- Modelle in dieser Reihenfolge:
  1. kleines Modell auf den Tracking-Daten (Koordinaten),
  2. spaeter ein Video-Modell (VideoMAE oder SlowFast) direkt auf den Clips.

## Daten und Git

- **Videos nie ins Repo.** Die `.gitignore` schliesst `data/`, `videos/`, `*.mp4`, `*.mkv`, `*.mov`, `*.avi` sowie uebliche Python-/VS-Code-Eintraege (`__pycache__`, `.venv`, `.ipynb_checkpoints`, `.env`) aus. `data/.gitkeep` haelt den leeren Ordner im Repo.
- **Ins Repo gehoeren:** Skripte, Konfiguration, `videos.txt`, Labels und Metadaten als CSV/JSON (ausserhalb von `data/`, z. B. in `labels/`).
- **Option spaeter: DVC.** Zeigerdateien liegen im Repo, die Videos auf externem Speicher. **Git LFS wird nicht empfohlen** (Speicher- und Bandbreitenlimits).
- **Alternative:** Datenordner ausserhalb des Repos und den Pfad per Config-Datei oder Umgebungsvariable (z. B. `FOOTBAI_DATA_DIR`) setzen.

## Ordnerstruktur

```
data/          # nicht im Repo (nur .gitkeep)
  raw/         # heruntergeladene Videos
  clips/       # automatisch geschnittene Clips
docs/
  datenplan.md
videos.txt     # Quell-Links
```
