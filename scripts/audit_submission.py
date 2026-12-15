"""Prüft gespeicherte Artefakte ohne Training oder neue Testvorhersagen."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def metrics(data):
    truth = [float(row['y_true']) for row in data]
    pred = [float(row['y_pred']) for row in data]
    errors = [p-t for p,t in zip(pred,truth)]
    n = len(truth)
    mean = sum(truth)/n
    ss = sum((t-mean)**2 for t in truth)
    return {'mae':sum(abs(e) for e in errors)/n,
            'rmse':math.sqrt(sum(e*e for e in errors)/n),
            'smape':100*sum(2*abs(p-t)/(abs(t)+abs(p)) if abs(t)+abs(p)>0 else 0 for t,p in zip(truth,pred))/n,
            'r2':1-sum(e*e for e in errors)/ss if ss else float('nan'),
            'bias':sum(errors)/n}


def main():
    results = rows(ROOT/'experiments/results.csv')
    issues, checks = [], []
    duplicates = [k for k,n in Counter(row['run'] for row in results).items() if n>1]
    if duplicates: issues.append(f'Doppelte Laufnamen: {duplicates}')
    for row in results:
        name = row['run']
        folder = ROOT/'experiments/runs'/name
        required = ['summary.json','config.yaml','history.csv','val_predictions.csv','plots/learning_curves.png','plots/pred_vs_true.png']
        missing = [p for p in required if not (folder/p).is_file()]
        if missing:
            issues.append(f'{name}: fehlende Artefakte {missing}')
            continue
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        pred = rows(folder/'val_predictions.csv')
        if not pred:
            issues.append(f'{name}: leere Vorhersagen'); continue
        actual = metrics(pred)
        for key,value in actual.items():
            for origin,saved in [('results.csv',row),('summary.json',summary)]:
                field='val_'+key
                if field in saved and abs(value-float(saved[field])) > (0.002 if key=='smape' else 0.0002):
                    issues.append(f'{name}: {origin} {field}={saved[field]} vs {value:.6f}')
        if not summary.get('smoke'):
            if len(pred)!=int(row['n_val']): issues.append(f'{name}: Zahl Val-Vorhersagen stimmt nicht')
            split_path=ROOT/'data/splits'/Path(row['split_file']).name
            expected={x['image_id'] for x in rows(split_path) if x['split']=='val'}
            ids=[p['image_id'] for p in pred]
            if len(set(ids))!=len(ids) or not set(ids)<=expected:
                issues.append(f'{name}: doppelte oder nicht zu Val gehörende Bild-IDs')
        history=rows(folder/'history.csv')
        if len(history)!=int(summary['epochs_run']): issues.append(f'{name}: Historienlänge stimmt nicht')
        checks.append({'run':name,'n_predictions':len(pred),'smoke':summary.get('smoke',False),'mae':actual['mae']})
    final=[]
    for row in rows(ROOT/'experiments/final_test/final_results.csv'):
        p=ROOT/'experiments/final_test'/f"{row['run']}_test_{row['subsets']}_predictions.csv"
        if not p.exists(): issues.append(f'Finaler gespeicherter Test fehlt: {p.name}'); continue
        data=rows(p)
        expected={x['image_id'] for x in rows(ROOT/'data/splits/grouped_v1.csv') if x['split']=='test'}
        if not {x['image_id'] for x in data}<=expected: issues.append(f'{p.name}: Bild-ID nicht im Testsplit')
        for k,v in metrics(data).items():
            if abs(v-float(row['test_'+k]))>0.00001: issues.append(f'{p.name}: gespeicherte Testmetrik {k} stimmt nicht')
        final.append({'run':row['run'],'n':len(data),'mae':metrics(data)['mae']})
    notebook=json.loads((ROOT/'notebooks/cfu_counting.ipynb').read_text(encoding='utf-8'))
    errors=[{'cell':i,'error':o.get('evalue')} for i,c in enumerate(notebook['cells']) for o in c.get('outputs',[]) if o.get('output_type')=='error']
    if errors: issues.append(f'Gespeicherte Notebook-Fehler: {errors}')
    report={'results_rows':len(results),'checked_runs':len(checks),'runs':checks,'saved_final_tests':final,
            'notebook_errors':errors,'issues':issues,
            'limitations':['Nur gespeicherte Vorhersagen nachgerechnet; keine Modelle erneut ausgeführt.',
                            'Kein vollständiger Notebook-Neulauf; benötigte Checkpoints liegen auf CSCS/Mac/Drive.',
                            'Moodle-Projektvorgaben und menschliche inhaltliche Freigabe weiterhin erforderlich.']}
    out=ROOT/'experiments/submission_audit'
    out.mkdir(parents=True,exist_ok=True)
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text=f"ABGABEPRÜFUNG\n{len(results)} Ergebniszeilen, {len(checks)} Läufe geprüft, {len(final)} gespeicherte finale Tests nachgerechnet.\n"
    text+='\nBefunde:\n'+ ('\n'.join(issues) if issues else 'Keine Abweichungen in den geprüften Kennzahlen und Artefakten.')
    text+='\n\nGrenzen:\n'+'\n'.join(report['limitations'])+'\n'
    (out/'audit.txt').write_text(text,encoding='utf-8')
    print(text)
    return bool(issues)


if __name__=='__main__':
    raise SystemExit(main())
