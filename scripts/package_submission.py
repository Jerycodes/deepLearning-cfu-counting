"""Abgabeentwurf aus einem sauberen Git-Stand, ohne Notebook-Ausführung.

Benötigt nbformat/nbconvert. Enthält Notebook, HTML-Lesefassung und Projektquellen.
"""
import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

import nbformat
import nbconvert
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{30,})')


def git(*arguments):
    return subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}',
                                    '-C', str(ROOT), *arguments])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--rubric', type=Path)
    args = ap.parse_args()
    if git('status', '--porcelain').strip():
        raise RuntimeError('Vor dem Paketbau alle Projektänderungen committen.')
    output = args.output.resolve()
    archive = output.with_suffix('.zip')
    if output.exists() or archive.exists():
        raise FileExistsError('Ausgabe existiert bereits; neuen Ausgabeordner verwenden.')
    commit = git('rev-parse', 'HEAD').decode().strip()
    branch = git('branch', '--show-current').decode().strip()
    notebook = nbformat.read(ROOT/'notebooks/cfu_counting.ipynb', as_version=4)
    nbformat.validate(notebook)
    errors = [i for i,c in enumerate(notebook.cells) for o in c.get('outputs',[])
              if o.get('output_type') == 'error']
    if errors:
        raise RuntimeError(f'Gespeicherte Notebook-Fehler in Zellen {errors}')
    names = git('ls-files', '-z').decode().split('\0')
    sources = []
    for name in names:
        if not name:
            continue
        path = ROOT/name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.lower() in {'.pt','.pth','.ckpt','.zip','.tar','.jpg','.jpeg'} or path.name=='paths.local.yaml':
            raise RuntimeError(f'Unerwartete Daten/Gewichte/Pfade im versionierten Snapshot: {name}')
        data = path.read_bytes()
        if path.suffix.lower() in {'.py','.ipynb','.md','.txt','.yaml','.yml','.json'} and SECRET.search(data):
            raise RuntimeError(f'Möglicher Zugangsschlüssel in {name}; Paketbau gestoppt.')
        sources.append((name,data))
    output.mkdir(parents=True)
    for name,data in sources:
        destination = output/'projekt'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(data)
    banner = nbformat.v4.new_markdown_cell(
        '# Abgabeentwurf – Koloniezählung auf Agarplatten\n\n'
        '**Stand für Gruppenreview; noch nicht als endgültige Abgabe freigegeben.**\n\n'
        f'Quellstand: `{commit}` auf `{branch}`. Enthält gespeicherte Gruppenresultate und die berechneten Zusatzanalysen. '
        'Das gesamte Notebook wurde nach der Zusammenführung noch nicht vollständig auf der Zielumgebung ausgeführt. '
        'Vor der endgültigen Abgabe sind Gruppenreview, Notebook-Neulauf und Merge auf den Abgabestand erforderlich.\n\n'
        'Diese Kopie ist zusammen mit der HTML-Lesefassung für die Prüfung vorgesehen. Reproduzierbare Projektquellen '
        'liegen im Ordner `projekt/`; Daten und Modellgewichte werden separat bereitgestellt. '
        'Training und finale Testauswertung nicht erneut starten: Das Notebook lädt deren gespeicherte Ergebnisse.\n')
    notebook.cells.insert(0,banner)
    # Die Lesekopie kann neben dem mitgelieferten Projektordner geöffnet werden.
    for cell in notebook.cells:
        if cell.cell_type == 'code' and 'here = Path.cwd()' in cell.source:
            cell.source = cell.source.replace('[here] + list(here.parents)',
                                              '[here / "projekt", here] + list(here.parents)')
    notebook_path = output/'CFU_Projekt_Abgabe_Entwurf.ipynb'
    nbformat.write(notebook,notebook_path)
    # Auch eine isolierte pip --target-Installation enthält die Vorlagen
    # neben site-packages, ausserhalb der üblichen Jupyter-Suchpfade.
    templates = Path(nbconvert.__file__).resolve().parents[1]/'share/jupyter/nbconvert/templates'
    exporter = HTMLExporter(template_name='lab',
                            extra_template_basedirs=[str(templates)] if templates.exists() else [],
                            extra_template_paths=[str(templates)] if templates.exists() else [])
    exporter.exclude_input = True
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    exporter.embed_images = True
    html,_ = exporter.from_notebook_node(notebook,resources={'metadata':{'path':str(ROOT/'notebooks')}})
    html_path = output/'CFU_Projekt_Abgabe_Entwurf.html'
    html_path.write_text(html,encoding='utf-8')
    rubric_name = None
    if args.rubric:
        if not args.rubric.is_file():
            raise FileNotFoundError(args.rubric)
        target = output/'unterlagen/Bewertungsraster.pdf'
        target.parent.mkdir()
        target.write_bytes(args.rubric.read_bytes())
        rubric_name = target.relative_to(output).as_posix()
    instructions = f'''CFU-PROJEKT – ABGABEENTWURF FÜR GRUPPENREVIEW

Quellstand: {commit}
Branch: {branch}
GitHub: https://github.com/Jerycodes/deepLearning-cfu-counting/tree/{branch}

ZUERST ÖFFNEN
CFU_Projekt_Abgabe_Entwurf.html – Lesefassung mit gespeicherten Tabellen und Bildern.
CFU_Projekt_Abgabe_Entwurf.ipynb – Notebook mit Code, gespeicherten Outputs und Entwurfskennzeichnung.
projekt/ – versionierter Projektcode, Konfigurationen, Runs, Journal und Abgleich mit Raster/Folien.

BELEGT
37 dokumentierte Läufe, vorhandene finale Testergebnisse und Zusatzanalysen.
Die technischen Prüfprotokolle liegen unter projekt/experiments/submission_audit/ und extended_bonus/.
Pflicht-/Bonusabgleich: projekt/docs/intern/BEWERTUNGSRASTER_ABGLEICH.txt und FOLIENABGLEICH_W01_W07.txt.

NOCH VOR DER ENDGÜLTIGEN ABGABE
1. Gruppe liest Interpretationen/Fazit; markierte Entwürfe inhaltlich freigeben.
2. Vollständiges Notebook auf der Zielumgebung mit allen erforderlichen Checkpoints ausführen.
   Keine neuen Trainingsläufe und keinen neuen finalen Test starten.
3. Outputs, Teamangaben, formale Vorgaben und freigegebene Gruppengrösse prüfen.
4. Geprüften Stand nach dev/main integrieren und das endgültige Paket neu erstellen.
5. Notebook/Link entsprechend dem Moodle-Auftrag abgeben und Dozentenzugriff sicherstellen.

Dieses Paket ist ein prüfbarer Entwurf. Es ersetzt die ausstehenden Freigaben nicht.
Trainingsbilder, Modellgewichte, Git-Zugangsdaten und lokale Pfadkonfigurationen sind nicht enthalten.
Makrai wurde nicht getestet; dies ist im Notebook erklärt.
'''
    (output/'ZUERST_LESEN.txt').write_text(instructions,encoding='utf-8')
    manifest = {'status':'ENTWURF_ZUR_GRUPPENPRUEFUNG','source_commit':commit,'source_branch':branch,
                'full_notebook_replay_verified':False,'saved_notebook_errors':errors,
                'notebook_schema_valid':True,'project_files':len(sources),'rubric':rubric_name,
                'files':{}}
    for path in sorted(output.rglob('*')):
        if path.is_file():
            data=path.read_bytes()
            manifest['files'][path.relative_to(output).as_posix()]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    (output/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                z.write(path,path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,info in manifest['files'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==info['sha256']
    assert html.count('data:image/') > 0
    print(json.dumps({'folder':str(output),'zip':str(archive),'zip_MiB':round(archive.stat().st_size/1024**2,2),
                      'embedded_images':html.count('data:image/'),'project_files':len(sources),'source_commit':commit},indent=2))


if __name__=='__main__':
    main()
