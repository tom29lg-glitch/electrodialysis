#!/usr/bin/env python3
"""Validation du modele en recirculation contre Sugimoto 1978 (J. Nucl. Sci. Technol. 15(10) 753-759).

    python validation_sugimoto.py --tag ref --vitesse 0.02 --rapide            # tous les essais NaCl
    python validation_sugimoto.py --tag ref --figures-seulement

Donnees : ../references/sugimoto1978_tableaux.json (tableaux 1 et 2(a), sel porteur NaCl).

Ce que l'article donne (fig. 2 et p. 755) : 9 compartiments de dilution, 209 cm2 par membrane, 2 mm entre membranes,
section 2,4 cm2 (largeur 12 cm si c'est la section d'un compartiment, d'ou L = 209 / 12 = 17,4 cm), diluat 10 L,
concentrat 1 L de meme composition initiale, 15 a 16 V sur l'empilement (electrodes comprises).
Ce qu'il ne donne pas : debit, courant, epaisseur et charge des membranes (CMV-10, AMT-10).

Hypotheses :
  - fonctionnement a une fraction constante du courant limite du moment (--frac) : a tension constante, le courant
    et le courant limite sont tous deux a peu pres proportionnels a la concentration du diluat, donc leur rapport
    reste a peu pres constant ; le modele ne peut pas depasser le courant limite ;
  - --vitesse (vitesse moyenne reelle dans les compartiments, m/s) est inconnue : c'est le parametre a caler,
    sur la courbe de dessalement d'un seul essai ;
  - membranes : memes valeurs que pour Xie (cMem 8000 / 9000 mol/m3, 0,30 mm), faute de donnees.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'references' / 'sugimoto1978_tableaux.json'
M_NACL = 58.44


def simuler(nom, x, folder, a):
    c0 = x['B0_ppm'] / M_NACL
    args = [sys.executable, str(ROOT / 'recirculation.py'), '--mode', 'frac', '--frac', str(a.frac),
            '--N', str(a.N), '--A', str(a.A), '--Vc', '1e-3', '--VR', '10', '--c0', str(c0), '--species', x['espece'],
            '--cr0', str(1e-4 * c0), '--tmax', str(a.tmax), '--objectif', '1.01', '--saturation', '0',
            '--wch', str(a.wch), '--wm', str(a.wm), '--L', str(a.L), '--vavg', str(a.vitesse / 2),
            '--hydratation', str(a.hydratation), '--pas', str(a.pas), '--dtmax', '5',
            '--cmem', str(a.cmem), '--cmem-aem', str(a.cmem_aem), '--Kcem', str(a.Kcem)]
    if a.rapide:
        args.append('--rapide')
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith('Resultats : ')]
    if not line:
        raise SystemExit(f'{nom} : echec de recirculation.py\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}')
    src = Path(line[-1].split('Resultats : ', 1)[1])
    dst = folder / nom
    if dst.exists():
        for f in dst.iterdir():
            f.unlink()
        dst.rmdir()
    src.rename(dst)


def analyser(nom, x, run, temps):
    rows = list(csv.DictReader((run / 'serie_temporelle.csv').open()))
    t = np.array([float(r['t_h']) for r in rows])
    eta_A = np.array([float(r['decontamination']) for r in rows]) * 100
    eta_B = np.array([float(r['dessalement']) for r in rows]) * 100
    res = json.loads((run / 'resume.json').read_text())
    out = dict(essai=nom, espece=x['espece'], B0_ppm=x['B0_ppm'], arret=res['arret'], fin_h=t[-1])
    for lab, mod, exp in (('B', eta_B, x['eta_B']), ('A', eta_A, x['eta_A'])):
        for th, e in zip(temps, exp):
            out[f'eta_{lab}_{th}h_mod'] = float(np.interp(th, t, mod)) if th <= t[-1] + 1e-9 else np.nan
            out[f'eta_{lab}_{th}h_exp'] = e if e is not None else np.nan
    # rapport des constantes de vitesse apparentes a 1 h : ln(1 - eta_A) / ln(1 - eta_B)
    for k in ('mod', 'exp'):
        a_, b_ = out[f'eta_A_1h_{k}'], out[f'eta_B_1h_{k}']
        out[f'rapport_1h_{k}'] = np.log(1 - a_ / 100) / np.log(1 - b_ / 100)
    return out, (t, eta_A, eta_B)


def figures(folder, data):
    essais = data['essais']
    temps = data['temps_h']
    runs = [n for n in essais if (folder / n).is_dir()]
    if not runs:
        return
    n = len(runs)
    nc = 4
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.6 * nr), squeeze=False)
    table = []
    for ax, nom in zip(axes.ravel(), runs):
        x = essais[nom]
        out, (t, eA, eB) = analyser(nom, x, folder / nom, temps)
        table.append(out)
        ax.plot(t, 100 - eB, 'C0--', label='sel, modèle')
        ax.plot(t, 100 - eA, 'C3-', label=f'{x["espece"]}, modèle')
        eb = np.array([np.nan if v is None else v for v in x['eta_B']], float)
        ea = np.array([np.nan if v is None else v for v in x['eta_A']], float)
        ax.plot(temps, 100 - eb, 's', color='C0', mfc='none', label='sel, Sugimoto')
        ax.plot(temps, 100 - ea, 'o', color='C3', label=f'{x["espece"]}, Sugimoto')
        ax.set(yscale='log', ylim=(0.05, 100), xlim=(0, 6.2), xlabel='Temps (h)', ylabel='Reste dans le diluat (%)',
               title=f'{nom} ({x["B0_ppm"]} ppm NaCl)')
        ax.grid(alpha=.25, which='both')
        ax.legend(fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f'Validation contre Sugimoto 1978 ({folder.name})', fontsize=12)
    fig.tight_layout()
    fig.savefig(folder / 'comparaison_sugimoto.png', dpi=130)
    plt.close(fig)
    with (folder / 'comparaison_sugimoto.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    lines = [f'{"essai":10s} {"sel 1h":>13s} {"sel 2h":>13s} {"sel 3h":>13s} {"ion 1h":>13s} {"ion 2h":>13s} {"k_A/k_B 1h":>12s}']
    for o in table:
        f = lambda k: f'{o[k + "_mod"]:5.1f}/{o[k + "_exp"]:5.1f}'
        lines.append(f'{o["essai"]:10s} {f("eta_B_1h"):>13s} {f("eta_B_2h"):>13s} {f("eta_B_3h"):>13s} '
                     f'{f("eta_A_1h"):>13s} {f("eta_A_2h"):>13s} {o["rapport_1h_mod"]:5.2f}/{o["rapport_1h_exp"]:5.2f}')
    lines.append('taux d elimination (%) modele/mesure ; k_A/k_B = ln(1-eta_A)/ln(1-eta_B) a 1 h')
    (folder / 'comparaison_sugimoto.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--essais', default=None, help='liste separee par des virgules (defaut : tous)')
    ap.add_argument('--tag', default='ref')
    ap.add_argument('--vitesse', type=float, default=0.02, help='vitesse moyenne reelle dans les compartiments (m/s), inconnue')
    ap.add_argument('--frac', type=float, default=0.8, help='fraction du courant limite du moment')
    ap.add_argument('--N', type=int, default=9)
    ap.add_argument('--A', type=float, default=209e-4)
    ap.add_argument('--wch', type=float, default=2e-3)
    ap.add_argument('--L', type=float, default=0.174)
    ap.add_argument('--wm', type=float, default=0.3e-3)
    ap.add_argument('--cmem', type=float, default=8000.)
    ap.add_argument('--cmem-aem', type=float, default=9000.)
    ap.add_argument('--Kcem', type=float, default=1.0)
    ap.add_argument('--hydratation', type=float, default=15.)
    ap.add_argument('--pas', type=float, default=0.05)
    ap.add_argument('--tmax', type=float, default=6.)
    ap.add_argument('--rapide', action='store_true')
    ap.add_argument('--figures-seulement', action='store_true')
    a = ap.parse_args()
    data = json.loads(DATA.read_text())
    folder = ROOT / 'resultats' / f'validation_sugimoto_{a.tag}'
    folder.mkdir(parents=True, exist_ok=True)
    if not a.figures_seulement:
        (folder / 'parametres.json').write_text(json.dumps(vars(a), indent=2) + '\n')
        for nom in (a.essais.split(',') if a.essais else data['essais']):
            print(f'{nom} ...', flush=True)
            simuler(nom, data['essais'][nom], folder, a)
    figures(folder, data)
    print(f'Resultats : {folder}')


if __name__ == '__main__':
    main()
