"""
bm25.py - recherche lexicale sur corpus/records.jsonl.

Role dans le RAG : attraper les IDENTIFIANTS et le vocabulaire exact.
Un embedding ne sait pas que "SI-4" et "si-4" sont la meme chose, ni que
"AC-2(1)" dans un texte NIST designe l'enregistrement "AC-2.1". Ici si.
Les reformulations ("surveillance" pour "monitoring") seront le travail
du vectoriel ; la fusion des deux viendra ensuite.

Zero dependance : a 1 922 enregistrements, un index inverse en dict
se construit en moins d'une seconde.

Trois choix a connaitre :
  - les identifiants sont proteges avant la tokenisation ("SI-4" -> si_4,
    "T1003.001" -> t1003_001, "article 21" -> art_21, "NIS 2" -> nis2)
  - l'id et le titre pesent plus que le corps (repetes dans le document)
  - si la question contient l'identifiant complet d'un enregistrement,
    celui-ci remonte en tete, marque exact=True

Usage :
    python bm25.py "mouvement lateral WMI non detecte"
    python bm25.py "SI-4" -k 5
    python bm25.py "notification d'incident" --source nis2,dora
"""
import json, math, os, re, sys, time, unicodedata
from collections import Counter, defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(BASE, "corpus", "records.jsonl")

POIDS_ID = 3
POIDS_TITRE = 3

# ----------------------------------------------------------------------
# Normalisation et identifiants

FAMILLES_NIST = ("ac|at|au|ca|cm|cp|ia|ir|ma|mp|pe|pl|pm|ps|pt|ra|sa|sc|si|sr")

RE_NIST = re.compile(rf"\b({FAMILLES_NIST})-(\d{{1,2}})(?:(?:\.|\()(\d{{1,2}})\)?)?")
RE_ATTACK = re.compile(r"\bt(\d{4})(?:\.(\d{3}))?\b")
RE_ARTICLE = re.compile(r"\b(?:articles?|art)\.?\s*(\d{1,3})\b")
RE_NIS2 = re.compile(r"\bnis\s*-?\s*2\b")
RE_GDPR = re.compile(r"\bgdpr\b")

# bruit des sources : citations ATT&CK, liens markdown, balises, URL,
# marqueur de parametre OSCAL laisse par normalize.py
RE_BRUIT = [
    (re.compile(r"\(citation:[^)]*\)"), " "),
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r" \1 "),
    (re.compile(r"<[^>]+>"), " "),
    (re.compile(r"https?://\S+"), " "),
]

STOPWORDS = set("""
le la les un une des du de au aux et ou en ce ces cet cette qui que quoi dont
est sont etre ete par pour sur dans avec sans ne pas plus son sa ses leur leurs
il ils elle elles se on nous vous lui mon ma mes notre nos votre vos tout tous
toute toutes autre autres meme comme ainsi lorsque lors si entre vers chez sous
afin ci ca celui celle ceux celles lequel laquelle lesquels lesquelles auquel
duquel tel telle tels telles peut peuvent doit doivent ont avoir fait faire
mais donc car ni soit etant sera seront y a quels quelles quel quelle via
lorsqu puis aussi tres deja cela ceci selon
the an and or of to in on for by with as at from is are be been being this
that these those which who whom it its their they them may can could should
shall will would not no such other any all each into than then also more most
within without between through what how but when where has have had was were
do does did only
parametre
""".split())


def normaliser(texte):
    t = texte.lower().replace("œ", "oe").replace("æ", "ae")
    t = "".join(c for c in unicodedata.normalize("NFD", t)
                if unicodedata.category(c) != "Mn")
    for motif, rempl in RE_BRUIT:
        t = motif.sub(rempl, t)
    t = RE_NIST.sub(lambda m: f" {m.group(1)}_{m.group(2)}"
                    + (f"_{m.group(3)}" if m.group(3) else "") + " ", t)
    t = RE_ATTACK.sub(lambda m: f" t{m.group(1)}"
                      + (f"_{m.group(2)}" if m.group(2) else "") + " ", t)
    t = RE_ARTICLE.sub(lambda m: f" art_{m.group(1)} ", t)
    t = RE_NIS2.sub(" nis2 ", t)
    t = RE_GDPR.sub(" rgpd ", t)
    return t


SUFFIXES = (
    ("ements", ""), ("ement", ""), ("ations", ""), ("ation", ""),
    ("ions", ""), ("ion", ""), ("ings", ""), ("ing", ""), ("ies", "y"),
    ("eaux", "eau"), ("aux", "al"), ("ees", ""), ("ee", ""), ("ed", ""),
    ("es", ""), ("s", ""), ("e", ""),
)


def racine(tok):
    """Racinisation legere et commune aux deux langues.

    Volontairement grossiere : elle aligne les pluriels et les cognats
    (detection / detecte / detected -> detect, controle / control,
    configuration / configured -> configur), ce qui aide sur un corpus
    mi-francais mi-anglais. Ce n'est pas une vraie analyse morphologique."""
    if len(tok) <= 3 or "_" in tok or any(c.isdigit() for c in tok):
        return tok
    for suf, rep in SUFFIXES:
        if tok.endswith(suf):
            if suf == "s" and tok[-2] in "sui":      # access, status, analysis
                return tok
            base = tok[: -len(suf)] + rep
            if len(base) < 3:
                return tok
            if suf in ("ing", "ings", "ed") and len(base) > 3 \
                    and base[-1] == base[-2] and base[-1] not in "aeiou":
                base = base[:-1]                     # logging -> log
            return base
    return tok


def tokeniser(texte):
    out = []
    for tok in re.findall(r"[a-z0-9_]+", normaliser(texte)):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if tok.isdigit() and len(tok) < 3:           # numeros de paragraphe
            continue
        out.append(racine(tok))
    return out


def cle_id(identifiant):
    """Les tokens qui composent un identifiant : 'NIS2 art. 21' -> {nis2, art_21}."""
    return frozenset(tokeniser(identifiant))


# une enumeration separe les citations : "NIS2 art. 21 et DORA art. 5"
RE_SEPARATEUR = re.compile(r"[,;]|\b(?:et|ou|and|or)\b")


def segments(question):
    """Decoupe la question aux enumerations, un ensemble de tokens par morceau."""
    return [set(tokeniser(m)) for m in RE_SEPARATEUR.split(normaliser(question))]


def cite_exactement(cle, segs):
    """Vrai si un meme morceau de la question contient tous les tokens de
    l'identifiant. Sans ce decoupage, "NIS2 art. 21 et DORA art. 5"
    ferait remonter NIS2 art. 5 comme citation exacte."""
    return bool(cle) and any(cle <= s for s in segs)


# ----------------------------------------------------------------------
def charger(chemin=RECORDS):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class BM25:
    def __init__(self, records, k1=1.5, b=0.75):
        self.records = records
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)            # terme -> [(doc, tf)]
        self.longueurs = []
        self.cles = []
        for i, r in enumerate(records):
            toks = (tokeniser(r["id"]) * POIDS_ID
                    + tokeniser(r.get("titre", "")) * POIDS_TITRE
                    + tokeniser(r.get("parent", ""))
                    + tokeniser(r.get("texte", "")))
            self.longueurs.append(len(toks))
            for terme, tf in Counter(toks).items():
                self.postings[terme].append((i, tf))
            self.cles.append(cle_id(r["id"]))
        n = len(records)
        self.moyenne = sum(self.longueurs) / max(n, 1)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def search(self, question, k=10, sources=None, types=None):
        """Renvoie [{"score", "exact", "termes", "record"}], meilleurs d'abord."""
        termes = set(tokeniser(question))
        segs = segments(question)
        scores = defaultdict(float)
        trouves = defaultdict(list)
        for t in termes:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for doc, tf in self.postings[t]:
                norm = 1 - self.b + self.b * self.longueurs[doc] / self.moyenne
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
                trouves[doc].append(t)

        resultats = []
        for doc, score in scores.items():
            r = self.records[doc]
            if sources and r["source"] not in sources:
                continue
            if types and r["type"] not in types:
                continue
            exact = cite_exactement(self.cles[doc], segs)
            resultats.append({"score": score, "exact": exact,
                              "termes": sorted(trouves[doc]), "record": r})
        resultats.sort(key=lambda x: (x["exact"], x["score"]), reverse=True)
        return resultats[:k]


# ----------------------------------------------------------------------
def main():
    import argparse
    p = argparse.ArgumentParser(description="Recherche BM25 sur le corpus Cyveille")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--source", help="cles separees par des virgules (nis2,rgpd...)")
    p.add_argument("--type", help="controle, technique, article")
    p.add_argument("--json", action="store_true", help="sortie JSON brute")
    a = p.parse_args()

    t0 = time.perf_counter()
    index = BM25(charger())
    t1 = time.perf_counter()
    res = index.search(a.question, a.k,
                       sources=set(a.source.split(",")) if a.source else None,
                       types=set(a.type.split(",")) if a.type else None)
    t2 = time.perf_counter()

    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print(f"index {len(index.records)} enr. en {t1 - t0:.2f} s, "
          f"recherche en {(t2 - t1) * 1000:.0f} ms\n")
    for rang, x in enumerate(res, 1):
        r = x["record"]
        marque = "=" if x["exact"] else " "
        print(f"{rang:>2} {marque} {r['id']:<16} {x['score']:6.2f}  "
              f"{r['titre'][:60]}  [{r['source']}]")
        print(f"       termes : {', '.join(x['termes'])}")


if __name__ == "__main__":
    main()
