#!/usr/bin/env python3
"""Calage du rendement de courant sur une partie des essais de Xie, puis prediction des autres sans retouche.

    python calage_xie.py --prefixe fige_r            # lit resultats/validation_xie_fige_r0.76 ... _r0.82

Les series validation_xie_<prefixe><rendement> doivent avoir ete calculees avant (validation_xie.py, memes parametres
sauf --rendement). Pour chaque essai, l'ecart de flux de Cs est interpole lineairement en fonction du rendement.
Le rendement cale minimise la moyenne des carres des ecarts sur les essais de calage. On donne ensuite l'ecart
predit sur les essais de test. Plusieurs decoupages sont faits (validation croisee par serie A / B / C).
"""
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DECOUPAGES = {
    'cale sur A, teste sur B et C': ('A1,A2,A3', 'B1,B2,B3,C1,C2,C3'),
    'cale sur B, teste sur A et C': ('B1,B2,B3', 'A1,A2,A3,C1,C2,C3'),
    'cale sur C, teste sur A et B': ('C1,C2,C3', 'A1,A2,A3,B1,B2,B3'),
    'cale sur les 9 essais': ('A1,A2,A3,B1,B2,B3,C1,C2,C3', ''),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prefixe', default='fige_r')
    a = ap.parse_args()
    series = sorted(ROOT.glob(f'resultats/validation_xie_{a.prefixe}*/comparaison_xie.csv'))
    rend, ecarts = [], {}
    for f in series:
        r = float(f.parent.name.split(a.prefixe)[-1])
        rend.append(r)
        for row in csv.DictReader(f.open()):
            ecarts.setdefault(row['groupe'], {})[r] = float(row['ecart_flux'])
    rend = np.array(sorted(rend))
    grille = np.linspace(rend[0], rend[-1], 601)
    E = {g: np.interp(grille, rend, [v[r] for r in rend]) for g, v in ecarts.items()}
    lignes = [f'Rendements calcules : {", ".join(f"{r:.2f}" for r in rend)}', '']
    for nom, (cal, test) in DECOUPAGES.items():
        cal, test = cal.split(','), [g for g in test.split(',') if g]
        cout = np.mean([E[g] ** 2 for g in cal], axis=0)
        k = int(np.argmin(cout))
        rc = grille[k]
        bord = ' (en bord de plage : elargir le balayage)' if k in (0, len(grille) - 1) else ''
        lignes.append(f'{nom} : rendement {rc:.3f}{bord}')
        for lab, gs in (('calage', cal), ('test', test)):
            if not gs:
                continue
            e = np.array([E[g][k] for g in gs]) * 100
            detail = ', '.join(f'{g} {x:+.1f}' for g, x in zip(gs, e))
            lignes.append(f'  {lab:6s} : moyenne |ecart| {np.mean(np.abs(e)):.1f} %, biais {np.mean(e):+.1f} %, max {np.max(np.abs(e)):.1f} %  ({detail})')
        lignes.append('')
    txt = '\n'.join(lignes)
    (ROOT / 'resultats' / f'calage_xie_{a.prefixe}.txt').write_text(txt + '\n', encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
