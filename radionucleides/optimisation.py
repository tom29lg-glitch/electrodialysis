#!/usr/bin/env python3
"""Etude parametrique et recherche des meilleures conditions en recirculation, autour du cas valide sur Xie et al. 2022.

    python optimisation.py --balayage frac --valeurs 0.3,0.4,0.5,0.6,0.7,0.8,0.9 --modes frac,courant
    python optimisation.py --balayage U --valeurs 0.2,0.3,0.4,0.5,0.6 --modes tension
    python optimisation.py --balayage v --valeurs 0.07,0.10,0.14,0.19,0.23,0.30
    python optimisation.py --grille frac=0.4,0.6,0.8 v=0.10,0.14,0.23        # carte a deux parametres
    python optimisation.py --balayage frac --figures-seulement

Un seul parametre varie a la fois (ou deux avec --grille), les autres restent au cas de base
(essai A2 de Xie, parametres figes de la validation du 10/12/2026) :
  frac  fraction du courant limite. Mode courant : courant constant = frac x i_lim initial (comme Xie ;
        dans le cas de base frac x 0,78 A a l'alimentation). Mode frac : courant des cellules = frac x i_lim
        du moment, qui baisse avec le diluat.
  U     tension par cellule (V), mode tension (comme Sugimoto)
  v     vitesse de circulation (m/s)          VR    rapport V_diluat / V_concentrat
  wch   epaisseur des canaux (m)              c0    sel porteur initial (mol/m3)
  cmem  charge fixe de la CEM (mol/m3) ; AEM = cmem x --ratio-aem (9000 / 8000)
  wm    epaisseur de la CEM (m) ; AEM = wm x --ratio-wm (0,25 / 0,30)
  cr0   Cs initial (mol/m3) : traceur, ne doit rien changer (controle de linearite)

Parametres de la validation : rendement de courant 0,79 (cale sur les 9 essais de Xie), vitesse effective
= 2,23 x rendement^3 x v, membranes 0,30 / 0,25 mm, cMem 8000 / 9000 mol/m3, 15 H2O par ion.
Le modele s'arrete au courant limite (pas de surlimite) et le solveur decroche vers 95 % de dessalement.
Energie : par m3 de diluat initial, ramenee au courant de l'alimentation (divisee par le rendement),
empilement seul (sans electrodes ni pompage).

Les calculs deja faits sont conserves : on peut relancer la meme commande jusqu'a ce que tout soit calcule.
--jobs lance plusieurs calculs en parallele (chacun dans son propre dossier).
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from courbe_iv import leveque          # noqa: E402

BASE = dict(frac=0.6, U=0.4, v=0.14, VR=10., wch=0.95e-3, c0=31.2, cmem=8000., wm=0.30e-3, cr0=3.76e-2)
UNITES = dict(frac='fraction du courant limite', U='tension par cellule (V)', v='vitesse (m/s)',
              VR='rapport de volumes V_d / V_c', wch='epaisseur des canaux (mm)', c0='sel initial (mol/m3)',
              cmem='charge de la CEM (mol/m3)', wm='epaisseur de la CEM (mm)', cr0='Cs initial (mol/m3)')
ECHELLE = dict(wch=1e3, wm=1e3)
OBJECTIFS = (0.5, 0.8, 0.9, 0.95)
DNA, DCL = 1.334e-9, 2.032e-9


def nom(mode, p):
    return mode + ''.join(f'_{k}_{v:g}' for k, v in p)


def ilim_cellules(p, a):
    """Courant limite initial vu par les cellules (A/m2), Leveque avec la vitesse effective (comme recirculation.py)."""
    vavg = p['v'] / 2 * 2.23 * a.rendement ** 3
    return leveque(p['c0'], DNA, DCL, L=0.9, h=p['wch'], V0=2 * vavg)[0]['CEM'][1]


def lancer(mode, p, dossier, a):
    vavg = p['v'] / 2 * 2.23 * a.rendement ** 3
    args = [sys.executable, str(ROOT / 'recirculation.py'), '--mode', mode, '--N', '10', '--A', '108.5e-4',
            '--Vc', '0.5e-3', '--VR', str(p['VR']), '--c0', str(p['c0']), '--cr0', str(p['cr0']), '--hydratation', '15',
            '--wch', str(p['wch']), '--wm', str(p['wm']), '--wm-aem', str(p['wm'] * a.ratio_wm), '--L', '0.9',
            '--vavg', str(vavg), '--cmem', str(p['cmem']), '--cmem-aem', str(p['cmem'] * a.ratio_aem),
            '--rendement', str(a.rendement), '--pas', str(a.pas), '--dtmax', str(a.dtmax), '--tmax', str(a.tmax),
            '--objectif', str(a.objectif), '--Kcem', str(a.Kcem), '--dossier', str(dossier) + '.tmp']
    if not a.fin:
        args.append('--rapide')
    if mode == 'courant':     # courant de l'alimentation : frac x i_lim initial des cellules / rendement
        args += ['--I', str(p['frac'] * ilim_cellules(p, a) * 108.5e-4 / a.rendement)]
    elif mode == 'frac':
        args += ['--frac', str(p['frac'])]
    else:
        args += ['--U', str(p['U'])]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env)
    tmp = Path(str(dossier) + '.tmp')
    if not (tmp / 'resume.json').exists():
        print(f'  echec {dossier.name}\n{r.stdout[-800:]}\n{r.stderr[-800:]}', flush=True)
        return
    tmp.rename(dossier)
    print(f'  fini : {dossier.name}', flush=True)


def metriques(run, a):
    rows = list(csv.DictReader((run / 'serie_temporelle.csv').open()))
    f = lambda k: np.array([float(r[k]) for r in rows])
    t, DF, E = f('t_h'), f('decontamination'), f('energie_kWh_m3') / a.rendement
    res = json.loads((run / 'resume.json').read_text())
    out = dict(arret=res['arret'], duree_h=t[-1], Cs_retire=DF[-1], dessalement=f('dessalement')[-1],
               energie_kWh_m3=E[-1], facteur_concentrat_Cs=f('R_c')[-1] / f('R_c')[0],
               tension_moy_V=float(np.mean(f('U_cellule_V'))), i_initial_A_m2=f('i_A_m2')[0],
               rapport_Cs_sel=float(np.log(1 - DF[-1]) / np.log(1 - f('dessalement')[-1])))
    for o in OBJECTIFS:
        ok = DF[-1] >= o
        out[f't{int(o*100)}_h'] = float(np.interp(o, DF, t)) if ok else np.nan
        out[f'E{int(o*100)}_kWh_m3'] = float(np.interp(o, DF, E)) if ok else np.nan
    return out, (t, DF)


def calculer(taches, a):
    t0 = time.time()
    a_faire = [(m, p, run) for m, p, run in taches if not (run / 'resume.json').exists()]
    print(f'{len(taches) - len(a_faire)} calculs deja faits, {len(a_faire)} a lancer ({a.jobs} en parallele)', flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda x: lancer(*x, a), a_faire))
    print(f'calculs termines en {time.time() - t0:.0f} s', flush=True)


def ecrire_table(dossier, table):
    with (dossier / 'synthese.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def fmt(x, f='6.2f'):
    return '   -  ' if (x is None or (isinstance(x, float) and np.isnan(x))) else format(x, f)


def figures(dossier, a, param, valeurs, modes):
    table, courbes = [], {}
    for m in modes:
        for v in valeurs:
            run = dossier / nom(m, [(param, v)])
            if (run / 'resume.json').exists():
                out, c = metriques(run, a)
                table.append(dict(mode=m, **{param: v}, **out))
                courbes[(m, v)] = c
    if not table:
        return
    ecrire_table(dossier, table)
    ech = ECHELLE.get(param, 1)
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    cmap = plt.get_cmap('viridis')
    styles = dict(frac='-', courant='--', tension='-')
    for (m, v), (t, DF) in courbes.items():
        j = valeurs.index(v)
        ax[0, 0].plot(t, DF * 100, styles[m], color=cmap(j / max(len(valeurs) - 1, 1)), lw=2,
                      label=f'{m}, {v * ech:g}')
    ax[0, 0].set(title='Cs retire au cours du temps', xlabel='Temps (h)', ylabel='Cs retire (%)', ylim=(0, 100))
    ax[0, 0].legend(title=UNITES[param], fontsize=8, ncol=2)
    for m, mk in zip(modes, 'os^'):
        rows = [r for r in table if r['mode'] == m]
        x = np.array([r[param] for r in rows]) * ech
        ax[0, 1].plot(x, [r['Cs_retire'] * 100 for r in rows], mk + '-', lw=2, label=f'{m} : Cs retire a l arret')
        ax[1, 0].plot(x, [r['t90_h'] for r in rows], mk + '-', lw=2, label=f'{m} : temps pour 90 %')
        ax[1, 0].plot(x, [r['t50_h'] for r in rows], mk + ':', lw=1.5, label=f'{m} : temps pour 50 %')
        ax[1, 1].plot(x, [r['E90_kWh_m3'] for r in rows], mk + '-', lw=2, label=f'{m} : energie pour 90 %')
        ax[1, 1].plot(x, [r['E50_kWh_m3'] for r in rows], mk + ':', lw=1.5, label=f'{m} : energie pour 50 %')
    ax[0, 1].set(xlabel=UNITES[param], ylabel='Cs retire a l arret (%)', ylim=(0, 100))
    ax[1, 0].set(xlabel=UNITES[param], ylabel='Temps (h)')
    ax[1, 1].set(xlabel=UNITES[param], ylabel='kWh / m3 de diluat (empilement seul)')
    for x in (ax[0, 1], ax[1, 0], ax[1, 1]):
        x.grid(alpha=.3)
        x.legend(fontsize=9)
    ax[0, 0].grid(alpha=.3)
    fig.suptitle(f'Balayage de {param} (cas de base : essai A2 de Xie, parametres figes, rendement {a.rendement:g})')
    fig.tight_layout()
    fig.savefig(dossier / 'synthese.png', dpi=140)
    plt.close(fig)
    lignes = [f'{"mode":8s} {param:>7s} {"Cs fin":>7s} {"sel fin":>7s} {"duree":>7s} {"t50":>6s} {"t90":>6s} {"t95":>6s} '
              f'{"E50":>6s} {"E90":>6s} {"E95":>6s} {"i0":>6s} {"U moy":>6s} {"xCs c":>6s} {"Cs/sel":>6s}  arret']
    for r in table:
        lignes.append(f'{r["mode"]:8s} {r[param] * ech:7.3g} {r["Cs_retire"]*100:6.1f}% {r["dessalement"]*100:6.1f}% '
                      f'{r["duree_h"]:6.2f}h {fmt(r["t50_h"])} {fmt(r["t90_h"])} {fmt(r["t95_h"])} {fmt(r["E50_kWh_m3"])} '
                      f'{fmt(r["E90_kWh_m3"])} {fmt(r["E95_kWh_m3"])} {r["i_initial_A_m2"]:6.1f} {r["tension_moy_V"]:6.3f} '
                      f'{r["facteur_concentrat_Cs"]:6.1f} {r["rapport_Cs_sel"]:6.2f}  {r["arret"][:40]}')
    lignes.append('temps en h ; energies en kWh par m3 de diluat initial (courant de l alimentation, empilement seul) ; '
                  'i0 : courant initial des cellules (A/m2) ; xCs c : facteur de concentration du Cs dans le concentrat ; '
                  'Cs/sel : ln(1 - Cs retire) / ln(1 - sel retire)')
    (dossier / 'synthese.txt').write_text('\n'.join(lignes) + '\n', encoding='utf-8')
    print('\n'.join(lignes))


def pareto(points):
    """Indices des points non domines (minimiser les deux colonnes)."""
    idx = []
    for i, (x, y) in enumerate(points):
        if not any((x2 <= x and y2 <= y) and (x2 < x or y2 < y) for x2, y2 in points):
            idx.append(i)
    return idx


def figures_grille(dossier, a, params, grilles, mode, cible):
    k = f'{int(cible * 100)}'
    table = []
    for combo in itertools.product(*grilles):
        p = list(zip(params, combo))
        run = dossier / nom(mode, p)
        if (run / 'resume.json').exists():
            out, _ = metriques(run, a)
            table.append(dict(mode=mode, **dict(p), **out))
    if not table:
        return
    ecrire_table(dossier, table)
    ok = [r for r in table if not np.isnan(r[f't{k}_h'])]
    front = [ok[i] for i in pareto([(r[f't{k}_h'], r[f'E{k}_kWh_m3']) for r in ok])]
    front.sort(key=lambda r: r[f't{k}_h'])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    p0, p1 = params
    for j, v1 in enumerate(grilles[1]):
        rows = [r for r in ok if r[p1] == v1]
        ax[0].plot([r[f't{k}_h'] for r in rows], [r[f'E{k}_kWh_m3'] for r in rows], 'o-', lw=1.5,
                   label=f'{p1} = {v1 * ECHELLE.get(p1, 1):g}')
        for r in rows:
            ax[0].annotate(f'{r[p0] * ECHELLE.get(p0, 1):g}', (r[f't{k}_h'], r[f'E{k}_kWh_m3']), fontsize=7,
                           xytext=(3, 3), textcoords='offset points')
    ax[0].plot([r[f't{k}_h'] for r in front], [r[f'E{k}_kWh_m3'] for r in front], 'k--', lw=1, label='front de Pareto')
    ax[0].set(xlabel=f'Temps pour retirer {k} % du Cs (h)', ylabel=f'Energie pour {k} % (kWh/m3)',
              title=f'Compromis temps / energie (etiquettes : {p0})')
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    Z = np.full((len(grilles[1]), len(grilles[0])), np.nan)
    for r in table:
        Z[grilles[1].index(r[p1]), grilles[0].index(r[p0])] = r['Cs_retire'] * 100
    im = ax[1].imshow(Z, origin='lower', aspect='auto', cmap='viridis')
    ax[1].set(xticks=range(len(grilles[0])), xticklabels=[f'{g * ECHELLE.get(p0, 1):g}' for g in grilles[0]],
              yticks=range(len(grilles[1])), yticklabels=[f'{g * ECHELLE.get(p1, 1):g}' for g in grilles[1]],
              xlabel=UNITES[p0], ylabel=UNITES[p1], title='Cs retire a l arret (%)')
    for (i, j), z in np.ndenumerate(Z):
        if not np.isnan(z):
            ax[1].text(j, i, f'{z:.1f}', ha='center', va='center', color='w', fontsize=8)
    fig.colorbar(im, ax=ax[1])
    fig.suptitle(f'Carte {p0} x {p1}, mode {mode} (rendement {a.rendement:g})')
    fig.tight_layout()
    fig.savefig(dossier / 'carte.png', dpi=140)
    plt.close(fig)
    lignes = [f'{p0:>7s} {p1:>7s} {"Cs fin":>7s} {"t" + k:>6s} {"E" + k:>6s} {"xCs c":>6s}  arret']
    for r in table:
        lignes.append(f'{r[p0] * ECHELLE.get(p0, 1):7.3g} {r[p1] * ECHELLE.get(p1, 1):7.3g} {r["Cs_retire"]*100:6.1f}% '
                      f'{fmt(r[f"t{k}_h"])} {fmt(r[f"E{k}_kWh_m3"])} {r["facteur_concentrat_Cs"]:6.1f}  {r["arret"][:40]}')
    lignes.append(f'Front de Pareto (temps / energie pour {k} % du Cs) :')
    for r in front:
        lignes.append(f'  {p0} = {r[p0] * ECHELLE.get(p0, 1):g}, {p1} = {r[p1] * ECHELLE.get(p1, 1):g} : '
                      f'{r[f"t{k}_h"]:.2f} h, {r[f"E{k}_kWh_m3"]:.3f} kWh/m3')
    (dossier / 'synthese.txt').write_text('\n'.join(lignes) + '\n', encoding='utf-8')
    print('\n'.join(lignes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--balayage', choices=list(BASE), default='frac')
    ap.add_argument('--valeurs', default='0.3,0.4,0.5,0.6,0.7,0.8')
    ap.add_argument('--grille', nargs=2, metavar='PARAM=V1,V2,...', help='carte a deux parametres (remplace --balayage)')
    ap.add_argument('--cible', type=float, default=0.9, help='taux d elimination du Cs vise pour la carte (--grille)')
    ap.add_argument('--modes', default='frac', help='frac, courant, tension (separes par des virgules)')
    ap.add_argument('--rendement', type=float, default=0.79)
    ap.add_argument('--ratio-aem', type=float, default=9000 / 8000, help='charge AEM / charge CEM')
    ap.add_argument('--ratio-wm', type=float, default=0.25 / 0.30, help='epaisseur AEM / epaisseur CEM')
    ap.add_argument('--Kcem', type=float, default=1.0)
    ap.add_argument('--base', default='', help='modifie le cas de base, ex. VR=20,v=0.19')
    ap.add_argument('--suffixe', default='', help='ajoute au nom du dossier de resultats')
    ap.add_argument('--objectif', type=float, default=0.99)
    ap.add_argument('--tmax', type=float, default=6.)
    ap.add_argument('--pas', type=float, default=0.08)
    ap.add_argument('--dtmax', type=float, default=10.)
    ap.add_argument('--fin', action='store_true', help='maillage 180 x 60 au lieu de 45 x 18')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--figures-seulement', action='store_true')
    a = ap.parse_args()
    for kv in filter(None, a.base.split(',')):
        k, v = kv.split('=')
        BASE[k] = float(v)
    modes = a.modes.split(',')
    if a.grille:
        params = [g.split('=')[0] for g in a.grille]
        grilles = [[float(x) for x in g.split('=')[1].split(',')] for g in a.grille]
        dossier = ROOT / 'resultats' / f'carte_{params[0]}_{params[1]}_{modes[0]}{a.suffixe}'
        dossier.mkdir(parents=True, exist_ok=True)
        taches = [(modes[0], dict(BASE, **dict(zip(params, c))), dossier / nom(modes[0], list(zip(params, c))))
                  for c in itertools.product(*grilles)]
        if not a.figures_seulement:
            calculer(taches, a)
        figures_grille(dossier, a, params, grilles, modes[0], a.cible)
    else:
        valeurs = [float(x) for x in a.valeurs.split(',')]
        dossier = ROOT / 'resultats' / f'optimisation_{a.balayage}{a.suffixe}'
        dossier.mkdir(parents=True, exist_ok=True)
        taches = [(m, dict(BASE, **{a.balayage: v}), dossier / nom(m, [(a.balayage, v)])) for m in modes for v in valeurs]
        if not a.figures_seulement:
            calculer(taches, a)
        figures(dossier, a, a.balayage, valeurs, modes)
    (dossier / 'parametres.json').write_text(json.dumps(dict(vars(a), base=BASE), indent=2) + '\n')
    print(f'Resultats : {dossier}')


if __name__ == '__main__':
    main()
