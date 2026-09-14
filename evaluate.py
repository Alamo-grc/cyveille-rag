"""
evaluate.py - mesure la recherche sur le jeu de test eval/questions.jsonl.

Sans ce jeu, impossible de savoir si un changement ameliore la recherche
ou la degrade ailleurs. Chaque question porte les references qu'un
auditeur attendrait, verifiees dans le corpus (id et intitule).

Une reference attendue peut accepter des alternatives :
    "attendues": ["T1047", ["AU-6", "AU-6.3", "AU-6.5"]]
compte AU-6 comme trouve si AU-6, AU-6.3 ou AU-6.5 sort.

Mesures, pour chaque methode :
    rappel@5, @10, @20   part des references attendues presentes dans les k premiers
    complet@10           part des questions dont TOUTES les references sont dans le top 10
    MRR                  moyenne de 1 / rang de la premiere reference trouvee

Methodes : bm25, vectoriel, hybride, et avec --decoupe :
    decoupee      question + sous-questions du modele charge, chacune dans son type de source
    decoupee_sf   idem sans filtre de type
Les sous-questions sont gardees en cache dans eval/decoupes/, par modele et par
version de la consigne : les variantes de recherche se remesurent sans rappeler le modele.

Usage :
    python evaluate.py                     # tableau + echecs de l'hybride
    python evaluate.py --detail bm25       # echecs d'une autre methode
    python evaluate.py --label base        # sauve aussi eval/resultats/<date>_base.json
    python evaluate.py --famille --reserve 3 --decoupe --detail decoupee
"""
import argparse, hashlib, json, os, re, sys, time
import numpy as np
import hybrid
from bm25 import charger
from embed import MODELE, encoder
from hybrid import Hybride

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = os.path.join(BASE, "eval", "questions.jsonl")
RESULTATS = os.path.join(BASE, "eval", "resultats")
DECOUPES = os.path.join(BASE, "eval", "decoupes")
PROFONDEUR = 20
METHODES = ("bm25", "vectoriel", "hybride")
METHODES_DECOUPE = ("decoupee", "decoupee_sf")


def charger_questions(chemin, ids_corpus):
    questions = [json.loads(l) for l in open(chemin, encoding="utf-8") if l.strip()]
    inconnus = []
    for q in questions:
        q["groupes"] = [g if isinstance(g, list) else [g] for g in q["attendues"]]
        inconnus += [(q["id"], i) for g in q["groupes"] for i in g if i not in ids_corpus]
    if inconnus:
        raise SystemExit("references absentes du corpus : "
                         + ", ".join(f"{qid} -> {i}" for qid, i in inconnus))
    return questions


def classements(h, texte, options, sous=None):
    """Les PROFONDEUR premiers ids de chaque methode."""
    ids = [r["id"] for r in h.records]
    cos = h.vecteurs @ encoder([texte])[0]
    cl = {
        "bm25": [x["record"]["id"] for x in h.bm25.search(texte, PROFONDEUR)],
        "vectoriel": [ids[i] for i in np.argsort(-cos)[:PROFONDEUR]],
        "hybride": [x["record"]["id"] for x in h.search(texte, PROFONDEUR, **options)],
    }
    if sous is not None:
        from rag import rechercher      # import tardif : rag importe evaluate
        for nom, filtre in (("decoupee", True), ("decoupee_sf", False)):
            cl[nom] = [x["record"]["id"] for x in
                       rechercher(h, texte, sous, PROFONDEUR, options["reserve"], filtre, options["poids_bm25"])]
    return cl


def correspond(trouve, attendu, famille):
    """En mode famille, un renforcement compte pour son controle : CM-8.2 pour CM-8,
    T1558.003 pour T1558. Les articles n'ont pas de point, ils restent stricts."""
    return trouve == attendu or (famille and trouve.startswith(attendu + "."))


def rangs_groupes(groupes, liste, famille=False):
    """Meilleur rang (1-base) de chaque groupe d'alternatives, None si absent."""
    return [min((r for r, i in enumerate(liste, 1)
                 if any(correspond(i, a, famille) for a in g)), default=None)
            for g in groupes]


def metriques(lignes):
    def rappel(k):
        return np.mean([sum(1 for r in l if r and r <= k) / len(l) for l in lignes])
    return {
        "rappel@5": rappel(5), "rappel@10": rappel(10), "rappel@20": rappel(20),
        "complet@10": np.mean([all(r and r <= 10 for r in l) for l in lignes]),
        "MRR": np.mean([1 / min((r for r in l if r), default=np.inf) for l in lignes]),
    }


def decoupes(questions, modele):
    """{id question: sous-questions}, en cache par modele et par version de la consigne."""
    from rag import CONSIGNE_DECOUPE, decouper_question
    version = hashlib.sha1(CONSIGNE_DECOUPE.encode("utf-8")).hexdigest()[:10]
    chemin = os.path.join(DECOUPES, f"{re.sub(r'[^A-Za-z0-9]+', '_', modele)}_{version}.json")
    cache = json.load(open(chemin, encoding="utf-8")) if os.path.exists(chemin) else {}
    os.makedirs(DECOUPES, exist_ok=True)
    for q in questions:
        if cache.get(q["id"], {}).get("question") != q["question"]:
            t0 = time.perf_counter()
            cache[q["id"]] = {"question": q["question"], "sous": decouper_question(q["question"], modele)}
            print(f"  decoupage {q['id']} en {time.perf_counter() - t0:.1f} s : "
                  f"{[s['type'] for s in cache[q['id']]['sous']]}", flush=True)
            json.dump(cache, open(chemin, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return {qid: v["sous"] for qid, v in cache.items()}, chemin


def main():
    p = argparse.ArgumentParser(description="Evaluation de la recherche Cyveille")
    p.add_argument("--detail", choices=METHODES + METHODES_DECOUPE, default="hybride",
                   help="methode dont on liste les echecs")
    p.add_argument("--label", help="sauve le resultat sous eval/resultats/<date>_<label>.json")
    p.add_argument("--famille", action="store_true",
                   help="compte aussi les renforcements d'un controle attendu (CM-8.2 pour CM-8)")
    p.add_argument("--par-type", action="store_true", help="hybride : fusion separee par type")
    p.add_argument("--reserve", type=int, default=0,
                   help="hybride : places minimales par type de source dans le top 10")
    p.add_argument("--poids-bm25", type=float, default=hybrid.POIDS_BM25,
                   help="poids du BM25 dans la fusion quand la question ne cite aucun identifiant")
    p.add_argument("--decoupe", action="store_true",
                   help="ajoute les methodes decoupee et decoupee_sf (modele charge dans LM Studio)")
    p.add_argument("--modele", help="avec --decoupe : identifiant LM Studio (defaut : le modele charge)")
    p.add_argument("--questions", default=QUESTIONS,
                   help="fichier de questions (defaut : eval/questions.jsonl ; "
                        "eval/questions_controle.jsonl ne sert jamais aux reglages)")
    a = p.parse_args()
    options = {"par_type": a.par_type, "reserve": a.reserve, "poids_bm25": a.poids_bm25}
    methodes = METHODES + (METHODES_DECOUPE if a.decoupe else ())
    if a.detail not in methodes:
        p.error(f"--detail {a.detail} demande --decoupe")

    h = Hybride(charger())
    questions = charger_questions(a.questions, set(h.position))
    sous_par_question, chemin_decoupes, modele = {}, None, None
    if a.decoupe:
        from rag import modele_charge
        modele = a.modele or modele_charge()
        sous_par_question, chemin_decoupes = decoupes(questions, modele)

    t0 = time.perf_counter()
    par_question = []
    for q in questions:
        sous = sous_par_question.get(q["id"]) if a.decoupe else None
        cl = classements(h, q["question"], options, sous)
        par_question.append({
            "id": q["id"], "categorie": q["categorie"], "langue": q["langue"],
            "groupes": q["groupes"], "sous_questions": sous,
            "rangs": {m: rangs_groupes(q["groupes"], cl[m], a.famille) for m in methodes},
            "top5": {m: cl[m][:5] for m in methodes},
        })
    duree = time.perf_counter() - t0

    globales = {m: metriques([x["rangs"][m] for x in par_question]) for m in methodes}
    print(f"{os.path.basename(a.questions)} : {len(questions)} questions, "
          f"{sum(len(q['groupes']) for q in questions)} references attendues, {duree:.1f} s, "
          f"correspondance {'famille' if a.famille else 'stricte'}, options {options}"
          + (f", decoupage {modele}" if a.decoupe else "") + "\n")
    noms = list(next(iter(globales.values())))
    print(f"{'methode':12s}" + "".join(f"{n:>12s}" for n in noms))
    for m in methodes:
        print(f"{m:12s}" + "".join(f"{globales[m][n]:12.2f}" for n in noms))

    categories = sorted({x["categorie"] for x in par_question})
    print(f"\nrappel@10 par categorie")
    print(f"{'categorie':16s}{'n':>4s}" + "".join(f"{m:>12s}" for m in methodes))
    for c in categories:
        sel = [x for x in par_question if x["categorie"] == c]
        print(f"{c:16s}{len(sel):4d}" + "".join(
            f"{metriques([x['rangs'][m] for x in sel])['rappel@10']:12.2f}" for m in methodes))

    print(f"\nreferences hors du top 10 ({a.detail})")
    for x in par_question:
        manques = [("/".join(g), r) for g, r in zip(x["groupes"], x["rangs"][a.detail])
                   if not r or r > 10]
        if manques:
            txt = ", ".join(f"{g} ({'#' + str(r) if r else 'absent'})" for g, r in manques)
            print(f"  {x['id']:4s} {txt}")
            print(f"       top 5 : {', '.join(x['top5'][a.detail])}")
            if a.detail in METHODES_DECOUPE:
                for s in x["sous_questions"] or []:
                    print(f"       sous-question {s['type']:10s} {s['requete']}")

    if a.label:
        os.makedirs(RESULTATS, exist_ok=True)
        chemin = os.path.join(RESULTATS, f"{time.strftime('%Y-%m-%d')}_{a.label}.json")
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump({
                "label": a.label, "date": time.strftime("%Y-%m-%d %H:%M"),
                "config": {"questions": os.path.basename(a.questions),
                           "modele": MODELE, "k_rrf": hybrid.K_RRF,
                           "profondeur_fusion": hybrid.PROFONDEUR, "famille": a.famille,
                           **options, "decoupage": modele, "decoupes": chemin_decoupes},
                "globales": globales, "questions": par_question,
            }, f, ensure_ascii=False, indent=1)
        print(f"\n-> {chemin}")


if __name__ == "__main__":
    main()
