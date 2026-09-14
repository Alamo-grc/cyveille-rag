"""
normalize.py - transforme les sources brutes en enregistrements uniformes.

Le point cle de tout le RAG est ici : UN ENREGISTREMENT PAR UNITE CITABLE.
Un controle, une technique, un article. Jamais un decoupage aveugle en
tranches de 500 mots, qui separerait l'identifiant de son texte et
produirait exactement les references inventees qu'on cherche a eviter.

Schema commun :
    id        identifiant exact, tel qu'on le citera   ("AC-2", "T1047", "NIS2 art. 21")
    source    cle de la source
    type      controle | technique | article
    titre     intitule officiel
    texte     texte verbatim
    parent    regroupement (famille, tactique, chapitre)
    langue    fr | en
    licence   pour pouvoir repondre a un client qui demande d'ou ca sort
    url       retour a la source
"""
import json, os, re, html, sys
from sources import SOURCES

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "corpus", "raw")
OUT = os.path.join(BASE, "corpus", "records.jsonl")
SRC = {s["cle"]: s for s in SOURCES}


# ----------------------------------------------------------------------
def detag(h):
    """HTML -> texte lisible."""
    h = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?i)<br\s*/?>", "\n", h)
    h = re.sub(r"(?i)</(p|div|tr|li|h\d)>", "\n", h)
    h = re.sub(r"<[^>]+>", " ", h)
    h = html.unescape(h)
    h = re.sub(r"[ \t\xa0]+", " ", h)
    h = re.sub(r"\n\s*\n+", "\n", h)
    return h.strip()


# ----------------------------------------------------------------------
def oscal_prose(part):
    """Recupere le texte d'une 'part' OSCAL et de ses sous-parties."""
    out = []
    if part.get("prose"):
        out.append(part["prose"])
    for sub in part.get("parts", []):
        out.append(oscal_prose(sub))
    return "\n".join(x for x in out if x)


def parse_oscal(cle):
    s = SRC[cle]
    cat = json.load(open(os.path.join(RAW, s["fichier"]), encoding="utf-8"))["catalog"]
    recs = []

    def walk(ctrl, famille):
        wanted = ("statement", "guidance")
        texte = "\n\n".join(
            oscal_prose(p) for p in ctrl.get("parts", []) if p.get("name") in wanted
        ).strip()
        # OSCAL laisse des marqueurs de parametres {{ insert: param, ac-2_prm_1 }}
        texte = re.sub(r"\{\{\s*insert:[^}]*\}\}", "[paramètre]", texte)
        if texte:
            recs.append({
                "id": ctrl["id"].upper(),
                "source": cle, "source_nom": s["nom"], "type": "controle",
                "titre": ctrl.get("title", ""), "texte": texte,
                "parent": famille, "langue": s["langue"],
                "licence": s["licence"], "url": s["url"],
            })
        for sub in ctrl.get("controls", []):      # renforcements : ac-2.1, ac-2.2...
            walk(sub, famille)

    for g in cat.get("groups", []):
        fam = f'{g.get("id","").upper()} {g.get("title","")}'.strip()
        for c in g.get("controls", []):
            walk(c, fam)
    return recs


# ----------------------------------------------------------------------
def parse_stix(cle):
    s = SRC[cle]
    objs = json.load(open(os.path.join(RAW, s["fichier"]), encoding="utf-8"))["objects"]
    recs = []
    for o in objs:
        if o.get("type") != "attack-pattern":
            continue
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        ext = next((r for r in o.get("external_references", [])
                    if r.get("source_name") == "mitre-attack"), None)
        if not ext:
            continue
        tactiques = ", ".join(p.get("phase_name", "") for p in o.get("kill_chain_phases", []))
        recs.append({
            "id": ext["external_id"],
            "source": cle, "source_nom": s["nom"], "type": "technique",
            "titre": o.get("name", ""),
            "texte": (o.get("description") or "").strip(),
            "parent": tactiques, "langue": s["langue"],
            "licence": s["licence"], "url": ext.get("url", s["url"]),
        })
    return recs


# ----------------------------------------------------------------------
def parse_eurlex(cle, sigle):
    s = SRC[cle]
    h = open(os.path.join(RAW, s["fichier"]), encoding="utf-8", errors="replace").read()
    # les articles sont ancres par <... id="art_12" ...>
    # on recule jusqu'au '<' ouvrant, sinon la decoupe commence au milieu
    # de la balise et son residu ('id="art_21">') survit comme texte.
    bornes = []
    for m in re.finditer(r'id="art_(\d+)"', h):
        ouvre = h.rfind("<", 0, m.start())
        bornes.append((ouvre if ouvre != -1 else m.start(), m.group(1)))
    recs = []
    for i, (pos, num) in enumerate(bornes):
        fin = bornes[i + 1][0] if i + 1 < len(bornes) else len(h)
        texte = detag(h[pos:fin])
        lignes = [l.strip() for l in texte.split("\n") if l.strip()]
        if not lignes:
            continue
        # EUR-Lex repete "Article N" avant l'intitule reel : on saute
        # toutes les lignes qui ne sont QUE "Article N".
        j = 0
        while j < len(lignes) and re.fullmatch(r"Article\s+\d+", lignes[j]):
            j += 1
        titre = lignes[j] if j < len(lignes) else ""
        corps = "\n".join(lignes[j + 1:]).strip() or "\n".join(lignes)
        if len(corps) < 40:
            continue
        recs.append({
            "id": f"{sigle} art. {num}",
            "source": cle, "source_nom": s["nom"], "type": "article",
            "titre": titre, "texte": corps, "parent": sigle,
            "langue": s["langue"], "licence": s["licence"], "url": s["url"],
        })
    return recs


# ----------------------------------------------------------------------
def main():
    recs = []
    recs += parse_oscal("nist_800_53_r5")
    recs += parse_stix("mitre_attack")
    recs += parse_eurlex("nis2", "NIS2")
    recs += parse_eurlex("dora", "DORA")
    recs += parse_eurlex("rgpd", "RGPD")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"{'source':22s} {'type':11s} {'nb':>6s}  {'car. moyen':>10s}")
    print("-" * 54)
    for (src, typ), n in sorted(Counter((r["source"], r["type"]) for r in recs).items()):
        moy = sum(len(r["texte"]) for r in recs if r["source"] == src) // max(n, 1)
        print(f"{src:22s} {typ:11s} {n:>6,}  {moy:>10,}")
    print("-" * 54)
    print(f"{'TOTAL':22s} {'':11s} {len(recs):>6,}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
