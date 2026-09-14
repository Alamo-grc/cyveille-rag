"""
hybrid.py - recherche hybride : BM25 (bm25.py) + vecteurs bge-m3 (embed.py).

Les deux recherches ne se trompent pas au meme endroit. Le BM25 trouve
"SI-4" ou "WMI" mais ne sait pas que "pas de SIEM" concerne la
surveillance. Le vectoriel fait ce lien, y compris du francais vers
l'anglais, mais ne distingue pas bien SI-4 de SI-12.

Fusion par rangs (Reciprocal Rank Fusion) :
    score(doc) = somme sur les deux listes de 1 / (K_RRF + rang)
Un score BM25 va de 0 a 30, un cosinus de 0,3 a 0,6 : les additionner
reviendrait a choisir un poids arbitraire. Les rangs, eux, se comparent.

Une citation exacte detectee par le BM25 ("SI-4", "NIS2 art. 21") reste
en tete quoi qu'en dise le vectoriel.

Usage :
    python hybrid.py "un EDR sans SIEM n'a pas vu un mouvement lateral WMI"
    python hybrid.py "notification d'incident" -k 5 --source nis2,dora
    python hybrid.py "comptes admin sans double authentification" --par-type --reserve 2
"""
import json, sys, time
from collections import Counter
import numpy as np
from bm25 import BM25, charger
from embed import charger_vecteurs, encoder

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

K_RRF = 60
PROFONDEUR = 100     # candidats pris dans chaque liste avant fusion
# poids de la liste BM25 dans la fusion quand la question ne cite aucun identifiant du corpus.
# Diagnostic du 14/09 : sur 6 references ratees du jeu de reglage, 4 sont mieux classees par le
# vectoriel seul (RGPD art. 34 2e en vectoriel, 16e apres fusion en Q31, requete en anglais)
POIDS_BM25 = 1.0
FENETRE = 10         # places sur lesquelles portent les reservations par type


def reserver(candidats, reserve, fenetre=FENETRE):
    """Reordonne pour que chaque type ait au moins `reserve` places dans les
    `fenetre` premiers resultats, sans changer l'ordre a l'interieur d'un type.
    Tant que les places libres suffisent, on prend simplement le meilleur score."""
    if reserve <= 0:
        return candidats
    type_de = lambda e: e["record"]["type"]
    besoin = {t: min(reserve, n) for t, n in Counter(map(type_de, candidats)).items()}
    tete, reste = [], list(candidats)
    while len(tete) < fenetre and reste:
        if sum(besoin.values()) >= fenetre - len(tete):
            i = next(i for i, e in enumerate(reste) if besoin[type_de(e)] > 0)
        else:
            i = 0
        e = reste.pop(i)
        besoin[type_de(e)] = max(0, besoin[type_de(e)] - 1)
        tete.append(e)
    return tete + reste


class Hybride:
    def __init__(self, records=None):
        self.records = records if records is not None else charger()
        self.bm25 = BM25(self.records)
        self.vecteurs = charger_vecteurs(self.records)
        self.position = {r["id"]: i for i, r in enumerate(self.records)}
        if len(self.position) != len(self.records):
            raise SystemExit("identifiants en double dans records.jsonl")
        self.sources = np.array([r["source"] for r in self.records])
        self.types = np.array([r["type"] for r in self.records])

    def search(self, question, k=10, sources=None, types=None, par_type=False, reserve=0, poids_bm25=POIDS_BM25):
        """Renvoie [{"score", "exact", "rang_bm25", "rang_vect", "cosinus", "record"}].

        par_type : fusion separee pour chaque type (controle, technique, article),
        pour qu'un BM25 qui ne trouve que des techniques ne fasse pas reculer les
        controles trouves par le vectoriel. Les listes sont reunies par score.
        Attention : les scores RRF de listes fusionnees separement ne se comparent
        pas (le premier de chaque type a le score maximal, pertinent ou non).
        Mesure du 13/09 : par_type seul degrade le jeu de test.
        reserve : chaque type garde au moins ce nombre de places dans les
        FENETRE premiers resultats, avec ou sans par_type.
        poids_bm25 : poids de la liste BM25 si la question ne cite aucun identifiant du corpus
        (1 quand elle en cite un, pour que la citation exacte garde tout son effet)."""
        vecteur = encoder([question])[0]
        if not par_type:
            resultats = self._fusion(question, vecteur, max(k, 2 * PROFONDEUR), sources, types, poids_bm25)
            return reserver(resultats, reserve)[:k]
        voulus = sorted(types) if types else sorted(set(self.types.tolist()))
        candidats = [e for t in voulus
                     for e in self._fusion(question, vecteur, PROFONDEUR, sources, {t}, poids_bm25)]
        candidats.sort(key=lambda e: (e["exact"], e["score"]), reverse=True)
        return reserver(candidats, reserve)[:k]

    def _fusion(self, question, vecteur, k, sources, types, poids_bm25=POIDS_BM25):
        lexicale = self.bm25.search(question, PROFONDEUR, sources, types)
        poids = 1.0 if any(x["exact"] for x in lexicale) else poids_bm25

        cosinus = self.vecteurs @ vecteur
        garde = np.ones(len(self.records), dtype=bool)
        if sources:
            garde &= np.isin(self.sources, list(sources))
        if types:
            garde &= np.isin(self.types, list(types))
        candidats = np.where(garde)[0]
        vectorielle = candidats[np.argsort(-cosinus[candidats])[:PROFONDEUR]]

        fusion = {}

        def entree(i):
            return fusion.setdefault(i, {"score": 0.0, "exact": False, "rang_bm25": None,
                                         "rang_vect": None, "cosinus": float(cosinus[i]),
                                         "record": self.records[i]})

        for rang, x in enumerate(lexicale, 1):
            e = entree(self.position[x["record"]["id"]])
            e["score"] += poids / (K_RRF + rang)
            e["rang_bm25"], e["exact"] = rang, x["exact"]
        for rang, i in enumerate(vectorielle, 1):
            e = entree(int(i))
            e["score"] += 1 / (K_RRF + rang)
            e["rang_vect"] = rang

        resultats = sorted(fusion.values(), key=lambda e: (e["exact"], e["score"]), reverse=True)
        return resultats[:k]


def main():
    import argparse
    p = argparse.ArgumentParser(description="Recherche hybride sur le corpus Cyveille")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--source", help="cles separees par des virgules (nis2,rgpd...)")
    p.add_argument("--type", help="controle, technique, article")
    p.add_argument("--json", action="store_true", help="sortie JSON brute")
    p.add_argument("--par-type", action="store_true",
                   help="fusion separee par type de source puis reunion par score")
    p.add_argument("--reserve", type=int, default=0,
                   help="places minimales par type de source dans les 10 premiers")
    p.add_argument("--poids-bm25", type=float, default=POIDS_BM25,
                   help="poids du BM25 dans la fusion quand la question ne cite aucun identifiant")
    a = p.parse_args()

    t0 = time.perf_counter()
    index = Hybride()
    t1 = time.perf_counter()
    res = index.search(a.question, a.k,
                       sources=set(a.source.split(",")) if a.source else None,
                       types=set(a.type.split(",")) if a.type else None,
                       par_type=a.par_type, reserve=a.reserve, poids_bm25=a.poids_bm25)
    t2 = time.perf_counter()

    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print(f"chargement {t1 - t0:.2f} s, recherche {(t2 - t1) * 1000:.0f} ms\n")
    for rang, x in enumerate(res, 1):
        r = x["record"]
        bm = f'#{x["rang_bm25"]}' if x["rang_bm25"] else "-"
        ve = f'#{x["rang_vect"]}' if x["rang_vect"] else "-"
        print(f'{rang:>2} {"=" if x["exact"] else " "} {r["id"]:<16} '
              f'bm25 {bm:>4}  vect {ve:>4} ({x["cosinus"]:.2f})  '
              f'{r["titre"][:55]}  [{r["source"]}]')


if __name__ == "__main__":
    main()
