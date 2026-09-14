"""
embed.py - calcule les vecteurs bge-m3 du corpus.

Les vecteurs viennent du serveur local de LM Studio (API compatible
OpenAI). Bionic n'expose pas d'API, voir le handover.

    lms server start
    lms load text-embedding-bge-m3 --yes
    python embed.py

Deux matrices, chacune avec ses empreintes :
    corpus/vecteurs.npy      un vecteur par enregistrement, pour la recherche (hybrid.py)
    corpus/paragraphes.npy   un vecteur par paragraphe des textes longs, pour que
                             rag.py montre au modele le passage utile d'un article
                             de 9 000 caracteres plutot que son debut

Au lancement suivant, un texte deja encode est repris tel quel : ajouter une
source ne fait calculer que ses nouveaux enregistrements et paragraphes.

Le texte encode est tronque a MAX_CAR caracteres. Pour les enregistrements,
cela ne touche qu'une quinzaine d'articles UE ; le BM25 indexe leur texte
integral et leurs paragraphes sont encodes un par un.
"""
import hashlib, json, os, re, sys, time, urllib.request
import numpy as np
from bm25 import charger

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
VECTEURS = os.path.join(BASE, "corpus", "vecteurs.npy")
EMPREINTES = os.path.join(BASE, "corpus", "vecteurs.json")
PARAGRAPHES = os.path.join(BASE, "corpus", "paragraphes.npy")
EMPREINTES_PARAGRAPHES = os.path.join(BASE, "corpus", "paragraphes.json")

# 127.0.0.1 et pas localhost : sous Windows, localhost se resout d'abord en ::1,
# le serveur LM Studio n'ecoute qu'en IPv4, et chaque requete perd 2 s a attendre
API = os.environ.get("CYVEILLE_EMBED_URL", "http://127.0.0.1:1234/v1/embeddings")
MODELE = "text-embedding-bge-m3"
MAX_CAR = 8000
LOT = 16
SAUVEGARDE_TOUS_LES = 10     # lots

SEUIL_PARAGRAPHES = 800      # un texte plus court tient entier dans le prompt de rag.py
PARAGRAPHE_MIN = 200         # les lignes courtes ("a)", "2.") sont regroupees avec la suite

RE_BRUIT = [
    (re.compile(r"\(Citation:[^)]*\)"), ""),
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"<[^>]+>"), ""),
    (re.compile(r"[ \t]+"), " "),
]


def nettoyer(texte):
    for motif, rempl in RE_BRUIT:
        texte = motif.sub(rempl, texte)
    return texte.strip()


def texte_a_encoder(r):
    entete = f'{r["id"]} {r.get("titre", "")}\n{r.get("parent", "")}\n'
    return (entete + nettoyer(r.get("texte", "")))[:MAX_CAR]


def decouper(texte):
    """Texte nettoye -> [(debut, fin)]. Les lignes sont regroupees jusqu'a
    PARAGRAPHE_MIN caracteres, pour qu'un point de liste reste avec son contenu."""
    morceaux, debut, pos = [], None, 0
    for ligne in texte.split("\n"):
        fin = pos + len(ligne)
        if ligne.strip():
            if debut is None:
                debut = pos
            if fin - debut >= PARAGRAPHE_MIN:
                morceaux.append((debut, fin))
                debut = None
        pos = fin + 1
    if debut is not None:
        if morceaux and len(texte) - debut < PARAGRAPHE_MIN // 2:
            morceaux[-1] = (morceaux[-1][0], len(texte))     # petite fin collee au precedent
        else:
            morceaux.append((debut, len(texte)))
    return morceaux


def paragraphes(r):
    """Paragraphes d'un enregistrement long, en positions dans nettoyer(texte)."""
    t = nettoyer(r.get("texte", ""))
    return decouper(t) if len(t) > SEUIL_PARAGRAPHES else []


def textes_paragraphes(records):
    out = []
    for r in records:
        t = nettoyer(r.get("texte", ""))
        for d, f in paragraphes(r):
            out.append(f'{r["id"]} {r.get("titre", "")}\n{t[d:f]}'[:MAX_CAR])
    return out


def empreinte(texte):
    return hashlib.sha1(f"{MODELE}\n{texte}".encode("utf-8")).hexdigest()


def encoder(textes):
    """Liste de textes -> matrice float32 normalisee (une ligne par texte)."""
    corps = json.dumps({"model": MODELE, "input": textes}).encode("utf-8")
    req = urllib.request.Request(API, data=corps, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        rep = json.load(urllib.request.urlopen(req, timeout=600))
    except OSError as e:
        raise SystemExit(f"serveur d'embeddings injoignable ({API}) : {e}\n"
                         "-> lms server start ; lms load text-embedding-bge-m3 --yes")
    data = sorted(rep["data"], key=lambda d: d["index"])
    v = np.array([d["embedding"] for d in data], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# --- matrices sur disque ---------------------------------------------------------
def _charger_matrice(textes, chemin_vec, chemin_meta):
    """Matrice alignee sur textes, ou arret net si elle n'est plus a jour."""
    if not (os.path.exists(chemin_vec) and os.path.exists(chemin_meta)):
        raise SystemExit(f"pas de vecteurs ({os.path.basename(chemin_vec)}) : lancer python embed.py")
    meta = json.load(open(chemin_meta, encoding="utf-8"))
    if meta["modele"] != MODELE or meta["empreintes"] != [empreinte(t) for t in textes]:
        raise SystemExit(f"{os.path.basename(chemin_vec)} perime (corpus ou modele modifie) : "
                         "relancer python embed.py")
    return np.load(chemin_vec)


def charger_vecteurs(records):
    return _charger_matrice([texte_a_encoder(r) for r in records], VECTEURS, EMPREINTES)


def charger_paragraphes(records):
    """{id: [(debut, fin, vecteur)]} pour les enregistrements longs."""
    m = _charger_matrice(textes_paragraphes(records), PARAGRAPHES, EMPREINTES_PARAGRAPHES)
    out, i = {}, 0
    for r in records:
        morceaux = paragraphes(r)
        if morceaux:
            out[r["id"]] = [(d, f, m[i + j]) for j, (d, f) in enumerate(morceaux)]
            i += len(morceaux)
    return out


def sauver(emps, cache, chemin_vec, chemin_meta):
    """Ecrit les vecteurs connus, dans l'ordre des textes. Ecriture atomique."""
    presentes = [e for e in emps if e in cache]
    if not presentes:
        return
    for chemin, ecrire in (
        (chemin_vec, lambda f: np.save(f, np.stack([cache[e] for e in presentes]))),
        (chemin_meta, lambda f: f.write(json.dumps(
            {"modele": MODELE, "max_car": MAX_CAR, "empreintes": presentes}).encode())),
    ):
        tmp = chemin + ".tmp"
        with open(tmp, "wb") as f:
            ecrire(f)
        os.replace(tmp, chemin)


def calculer(nom, textes, chemin_vec, chemin_meta):
    emps = [empreinte(t) for t in textes]
    cache = {}
    if os.path.exists(chemin_vec) and os.path.exists(chemin_meta):
        meta = json.load(open(chemin_meta, encoding="utf-8"))
        anciens = np.load(chemin_vec)
        if meta.get("modele") == MODELE and len(meta["empreintes"]) == len(anciens):
            cache = dict(zip(meta["empreintes"], anciens))

    # les plus longs d'abord : un depassement de contexte se voit tout de suite
    a_faire = sorted({i for i, e in enumerate(emps) if e not in cache},
                     key=lambda i: -len(textes[i]))
    a_faire = list(dict.fromkeys(emps[i] for i in a_faire))      # doublons de texte : une fois
    index = {e: i for i, e in enumerate(emps)}
    print(f"{nom} : {len(textes)} textes, {len(textes) - len(a_faire)} repris, "
          f"{len(a_faire)} a calculer", flush=True)

    t0 = time.perf_counter()
    for n, debut in enumerate(range(0, len(a_faire), LOT), 1):
        lot = a_faire[debut:debut + LOT]
        for e, v in zip(lot, encoder([textes[index[e]] for e in lot])):
            cache[e] = v
        fait = debut + len(lot)
        if n % SAUVEGARDE_TOUS_LES == 0 or fait == len(a_faire):
            ecoule = time.perf_counter() - t0
            print(f"  {fait:>5}/{len(a_faire)}  {ecoule:6.0f} s  "
                  f"reste ~{ecoule / fait * (len(a_faire) - fait):5.0f} s", flush=True)
            sauver(emps, cache, chemin_vec, chemin_meta)
    sauver(emps, cache, chemin_vec, chemin_meta)


def main():
    records = charger()
    calculer("enregistrements", [texte_a_encoder(r) for r in records], VECTEURS, EMPREINTES)
    calculer("paragraphes", textes_paragraphes(records), PARAGRAPHES, EMPREINTES_PARAGRAPHES)
    v = charger_vecteurs(records)
    p = charger_paragraphes(records)
    print(f"\n-> {VECTEURS}  {v.shape[0]} x {v.shape[1]}")
    print(f"-> {PARAGRAPHES}  {sum(len(x) for x in p.values())} paragraphes "
          f"pour {len(p)} enregistrements longs")


if __name__ == "__main__":
    main()
