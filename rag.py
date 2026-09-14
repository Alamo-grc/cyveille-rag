"""
rag.py - repond a une question GRC a partir des extraits retrouves, puis
verifie chaque reference citee dans la reponse.

Chaine : recherche hybride (hybrid.py) -> extraits dans le prompt, avec une
consigne stricte -> modele local via le serveur LM Studio -> controle.

Le controle est la raison d'etre du projet. Le 12/09, Qwen3 citait
"A.13 Gestion des incidents", intitule invente sur une norme retiree.
Chaque identifiant trouve dans la reponse est classe :
    fourni          en tete d'un extrait donne au modele (acceptable)
    renvoi          mentionne dans le texte d'un extrait fourni, par exemple "l'article 20"
                    dans DORA art. 19 (acceptable : le modele l'a lu)
    point           numero d'un point d'un article fourni cite comme un article : [RGPD art. 20]
                    pour le point 20 de RGPD art. 4 (C07). Faux pour le lecteur, mais lu dans l'extrait
    hors_extraits   existe dans le corpus mais n'etait pas fourni : le modele recite de memoire
    inconnu         a la forme d'un identifiant mais n'existe pas dans le corpus : invente
    hors_corpus     norme absente du corpus (ISO 27001, A.8.16, CIS...)

Garde-fou : une reponse avec une citation point, hors_extraits, inconnu ou hors_corpus est
reecrite par le modele, avec la liste des references fautives. Si la reecriture en laisse,
une seconde part avec les lignes fautives recopiees. La premiere version reste dans
"relance", chaque tentative dans "relance.reecritures". "alerte" signale une reponse encore
fautive, ou dont la reecriture a echoue : elle ne doit pas partir telle quelle.

Le modele est detecte tout seul s'il n'y en a qu'un de charge (bge-m3 ne compte pas).

Usage :
    python rag.py "Un EDR sans SIEM n'a pas detecte un mouvement lateral WMI"
    python rag.py "..." --modele qwen/qwen3-14b
    python rag.py --jeu --limite 5           # premieres questions du jeu de test
    python rag.py --jeu --label ministral    # tout le jeu, sauve dans eval/resultats/
"""
import argparse, difflib, json, os, re, sys, time, unicodedata, urllib.request
from embed import charger_paragraphes, encoder, nettoyer
from evaluate import QUESTIONS, RESULTATS, charger_questions, correspond
from hybrid import K_RRF, POIDS_BM25, Hybride, reserver

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 127.0.0.1 et pas localhost, voir embed.py
SERVEUR = os.environ.get("CYVEILLE_LLM_URL", "http://127.0.0.1:1234")
K_EXTRAITS = 10
RESERVE = 3              # places par type de source, essai du 13/09 dans le handover
MAX_CAR_TOTAL = 14000    # ~3 700 tokens, laisse ~4 000 tokens a la reponse dans 8 192 (mesure du 13/09)
POIDS_RANG = (3, 2, 2)   # parts de budget des premiers extraits, 1 part pour les suivants
TEMPERATURE = 0.2
CONTEXTE = 8192            # contexte du modele charge dans LM Studio (handover : au-dela, la VRAM sature)
MIN_TOKENS_RELANCE = 800   # garde-fou : en dessous, pas la place de reecrire, la reponse est seulement signalee
MAX_REECRITURES = 2        # la 2e ne part que si la 1re laisse des fautes (C07 le 14/09 : reecriture identique a 99,8 %)

# v1 : passages du 13/09. v2 : aucun identifiant hors extraits, meme pour dire qu'il manque
# (8 recitations de memoire en 58 questions, 4 fausses), et "extraits" plutot que "corpus".
# v3 : pas de detail de memoire non plus dans ce qui manque (Q31 en v2 : "CNIL", "72 heures")
CONSIGNE_VERSION = 3
# detection des citations. v2 (13/09) : articles sans sigle ("article 34") et listes
# ("articles 8, 11, 25 à 39"), dans les reponses comme dans les renvois des extraits.
# v3 (13/09) : parentheses dans les listes, intervalles avec tiret, suite d'une citation avec sigle
# v4 (14/09) : points d'article cites comme des articles, classes "point" (C05, C07)
# v5 (14/09) : un article sans sigle prend d'abord un sigle de sa ligne (fausse alerte en C09)
DETECTION_VERSION = 5
CONSIGNE = """Tu es l'assistant GRC de Cyveille, un cabinet de conseil en cybersécurité. Tu rédiges en français.

Tu reçois une question et des extraits de référentiels : NIST SP 800-53, MITRE ATT&CK, RGPD, NIS 2 et DORA. Chaque extrait commence par son identifiant entre crochets. Ces extraits ont été choisis par une recherche automatique : ils ne sont qu'une petite partie de la base documentaire, et la recherche a pu manquer le texte le plus pertinent.

Règles impératives :
1. Appuie-toi uniquement sur le texte des extraits. N'ajoute rien de ta mémoire des normes, même en précisant que cela vient de ta mémoire.
2. Ne cite que des identifiants qui figurent en tête d'un extrait, recopiés exactement et entre crochets, par exemple [SI-4], [T1047] ou [NIS2 art. 21]. Un article cité dans le texte même d'un extrait peut être repris tel qu'il y est écrit.
3. N'écris aucun autre identifiant de contrôle, de technique ou d'article, sous aucune forme : ni pour l'appliquer, ni pour dire qu'il manque, ni pour conseiller de le consulter, ni pour demander qu'on te le fournisse. Ne nomme pas non plus de norme absente des extraits (ISO 27001, ISO 27002, CIS...).
4. Ignore les extraits sans rapport avec la question : certains sont fournis par erreur.
5. Quand les extraits ne permettent pas de répondre à tout ou partie de la question, écris que « les extraits fournis ne couvrent pas ce point », en décrivant le sujet manquant en quelques mots généraux, sans identifiant et sans aucun détail que les extraits ne donnent pas : ni délai, ni montant, ni autorité, ni procédure. N'écris jamais que le corpus ou la base ne contient pas une information : tu ne vois que les extraits.
6. Place l'identifiant de l'extrait après chaque affirmation qui s'appuie sur un référentiel."""

# --- reperage des identifiants dans une reponse -----------------------------
FAMILLES = "AC|AT|AU|CA|CM|CP|IA|IR|MA|MP|PE|PL|PM|PS|PT|RA|SA|SC|SI|SR"
RE_NIST = re.compile(rf"\b({FAMILLES})-(\d{{1,2}})(?:\((\d{{1,2}})\)|\.(\d{{1,2}})\b)?")
RE_TECH = re.compile(r"\bT(\d{4})(?:\.(\d{3}))?\b")
SIGLE = r"(NIS\s?-?\s?2|DORA|RGPD|GDPR)"
RE_ART_AVANT = re.compile(SIGLE + r"\s*,?\s*art(?:icle)?\.?\s*(\d{1,3})", re.I)
RE_ART_APRES = re.compile(r"\bart(?:icle)?\.?\s*(\d{1,3})\s+(?:du\s+|de\s+la\s+|de\s+)?"
                          r"(?:règlement\s+|directive\s+)?" + SIGLE, re.I)
RE_HORS = re.compile(r"\bISO(?:/IEC)?\s*27\d{3}(?::\d{4})?|\bA\.\d{1,2}(?:\.\d{1,2}){1,2}\b"
                     r"|\bCIS\s+(?:Controls?|contrôles?)\b", re.I)
RE_REFLEXION = re.compile(r"(?s)<think>.*?</think>|\[THINK\].*?\[/THINK\]")
# articles sans sigle : "article 34", "art. 34", "articles 33 et 34", "articles 44 à 46"
RE_SIGLE = re.compile(r"\b" + SIGLE + r"\b", re.I)
# une parenthese peut suivre chaque numero : "articles 28 (sous-traitant), 31 (...) et 42 (...)" (Q31) ;
# le tiret marque un intervalle : "art. 44-49" (C07)
PARENTHESE = r"(?:\s*\([^()\n]{0,80}\))?"
SUITE_LISTE = (r"(?:\s*(?:,|et|ou|à|-|–)\s*\d{1,3}\b" + PARENTHESE
               + r"(?!\s*(?:heures?|jours?|mois|ans?|%|euros?|EUR|millions?)))*")
RE_ARTICLES_SANS_SIGLE = re.compile(
    r"\b(?:articles?\s+|art\.\s*)(\d{1,3})\b" + PARENTHESE + "(" + SUITE_LISTE + ")", re.I)
RE_SUITE_LISTE = re.compile(PARENTHESE + "(" + SUITE_LISTE + ")", re.I)
RE_SIGLE_APRES = re.compile(r"\s+(?:du\s+|de\s+la\s+|de\s+)?(?:règlement\s+|directive\s+)?" + SIGLE + r"\b", re.I)
RE_AUTRE_TEXTE = re.compile(r"\s+(?:du\s+|de\s+la\s+|de\s+l['’]|des\s+|de\s+)(?!règlement\b|directive\b)\w", re.I)


def sigle(s):
    s = re.sub(r"[\s-]", "", s.upper())
    return "RGPD" if s == "GDPR" else s


def identifiants_cites(texte, sans_sigle=False):
    """Identifiants normalises au format du corpus, dans l'ordre d'apparition.
    Avec sans_sigle, compte aussi les articles cites sans sigle (voir articles_sans_sigle) :
    en Q31, consigne v3, "article 34" seul echappait a la verification."""
    vus, ordre = set(), []
    for _, i in reperer(texte, sans_sigle):
        if i not in vus:
            vus.add(i)
            ordre.append(i)
    return ordre


def reperer(texte, sans_sigle=False):
    """[(position, identifiant)] de chaque citation, repetitions comprises, dans l'ordre du texte."""
    trouves, deja = [], []
    for m in RE_NIST.finditer(texte):
        renfo = m.group(3) or m.group(4)
        trouves.append((m.start(), f"{m.group(1)}-{m.group(2)}" + (f".{renfo}" if renfo else "")))
    for m in RE_TECH.finditer(texte):
        trouves.append((m.start(), f"T{m.group(1)}" + (f".{m.group(2)}" if m.group(2) else "")))
    for m in RE_ART_AVANT.finditer(texte):
        # "RGPD art. 44-49", "RGPD art. 33 et 34" : la suite de la liste garde le sigle
        s = RE_SUITE_LISTE.match(texte, m.end())
        for k, n in enumerate(numeros(m.group(2), s.group(1))):
            trouves.append((m.start() + k / 1000, f"{sigle(m.group(1))} art. {n}"))
        deja.append((m.start(), s.end()))
    for m in RE_ART_APRES.finditer(texte):
        trouves.append((m.start(), f"{sigle(m.group(2))} art. {m.group(1)}"))
        deja.append(m.span())
    if sans_sigle:
        trouves.extend(articles_sans_sigle(texte, deja))
    return sorted(trouves)


def numeros(premier, suite, ecart_max=30):
    """Numeros d'une liste d'articles : premier "8", suite ", 11, 25 à 39, 42 et 43" donne
    8, 11, 25 a 39, 42, 43. Les parentheses de la suite sont ignorees ("31 (registre, point 1)").
    Un intervalle "à" plus large que ecart_max ne garde que ses bornes ; un tiret qui ne forme
    pas un intervalle croissant ("12-3") est ignore."""
    prec = int(premier)
    nums = [prec]
    for sep, n in re.findall(r"(,|et|ou|à|-|–)\s*(\d{1,3})", re.sub(r"\([^()]*\)", " ", suite)):
        n = int(n)
        if sep in ("à", "-", "–") and 0 < n - prec <= ecart_max:
            nums.extend(range(prec + 1, n + 1))
        elif sep in ("-", "–"):
            continue
        else:
            nums.append(n)
        prec = n
    return nums


def articles_sans_sigle(texte, deja=()):
    """[(position, identifiant)] des articles cites sans sigle collé. Le sigle est
    celui qui suit ("articles 33 et 34 du RGPD"), sinon le dernier nomme avant sur la
    meme ligne, sinon le premier nomme apres sur la meme ligne, sinon le dernier nomme
    avant dans la reponse, sinon le premier nomme apres. La ligne passe d'abord parce que
    le modele place l'identifiant apres l'affirmation : en C09 (14/09), « conformément à
    l'article 6, paragraphe 4 [...] [DORA art. 5] » prenait le NIS2 de la ligne precedente.
    Ignores : les positions deja couvertes par un identifiant complet, un article d'un
    autre texte ("article L1121-1 du Code du travail", "article 5 de la loi"), et tout
    article si aucun sigle n'apparait."""
    sigles = [(m.start(), sigle(m.group(1))) for m in RE_SIGLE.finditer(texte)]
    trouves = []
    for m in RE_ARTICLES_SANS_SIGLE.finditer(texte):
        if any(d <= m.start() < f for d, f in deja):
            continue
        suite = texte[m.end():]
        s = RE_SIGLE_APRES.match(suite)
        if s:
            sg = sigle(s.group(1))
        elif RE_AUTRE_TEXTE.match(suite):
            continue
        else:
            debut = texte.rfind("\n", 0, m.start()) + 1
            fin = texte.find("\n", m.end())
            fin = len(texte) if fin < 0 else fin
            avant = [x for p, x in sigles if p < m.start()]
            apres = [x for p, x in sigles if p >= m.end()]
            ligne_avant = [x for p, x in sigles if debut <= p < m.start()]
            ligne_apres = [x for p, x in sigles if m.end() <= p < fin]
            if not (avant or apres):
                continue
            sg = (ligne_avant[-1] if ligne_avant else ligne_apres[0] if ligne_apres
                  else avant[-1] if avant else apres[0])
        # position decalee pour chaque numero : garde l'ordre de la liste au tri
        trouves.extend((m.start() + k / 1000, f"{sg} art. {n}") for k, n in enumerate(numeros(m.group(1), m.group(2))))
    return trouves


def renvois(bloc):
    """Identifiants mentionnes dans le texte des extraits : renvois d'un article a un
    autre, controles lies. Un article nu ("l'article 20") prend le sigle de l'extrait
    qui le contient ; approximation acceptee, un renvoi vers un autre texte est rare."""
    lus = set()
    for b in ("\n\n" + bloc).split("\n\n[")[1:]:
        entete, _, texte = b.partition("]")
        m = re.fullmatch(r"(NIS2|DORA|RGPD) art\. \d+", entete)
        if m:
            # listes comprises : RGPD art. 83 renvoie aux "articles 8, 11, 25 à 39, 42 et 43"
            lus.update(f"{m.group(1)} art. {n}" for a in RE_ARTICLES_SANS_SIGLE.finditer(texte)
                       for n in numeros(a.group(1), a.group(2)))
        lus.update(identifiants_cites(texte))
    return lus


# point d'un article de definitions : "20)" seul sur sa ligne, puis «terme defini»
RE_POINT = re.compile(r"(?m)^[ \t]*(\d{1,3})\)[ \t]*\n?[ \t]*«([^»\n]{2,80})»")
MOTS_VIDES = {"dans", "pour", "avec", "sans", "sous", "leur", "leurs", "celle", "celles", "tout", "toute"}
PORTEE_POINT = (300, 150)   # caracteres lus avant et apres la citation, sans sortir de sa ligne


def mots(texte):
    """Racines grossieres : mots d'au moins 4 lettres, sans accents, coupes a 5 lettres."""
    return {w[:5] for w in re.findall(r"[a-z]+", sans_accents(texte).lower())
            if len(w) >= 4 and w not in MOTS_VIDES}


def points_extraits(bloc):
    """{"RGPD art. 20": {"article": "RGPD art. 4", "point": 20, "terme": "..."}} pour les
    points numerotes tels qu'ils figurent dans les extraits transmis : un point saute par la
    selection de paragraphes n'y est pas. Seuls les points qui definissent un «terme» comptent
    (RGPD art. 4, DORA art. 3, NIS2 art. 6) ; en cas de doublon, le premier extrait gagne."""
    points = {}
    for b in ("\n\n" + bloc).split("\n\n[")[1:]:
        entete, _, texte = b.partition("]")
        m = re.fullmatch(r"(NIS2|DORA|RGPD) art\. \d+", entete)
        if m:
            for p in RE_POINT.finditer(texte):
                points.setdefault(f"{m.group(1)} art. {int(p.group(1))}",
                                  {"article": entete, "point": int(p.group(1)), "terme": p.group(2).strip()})
    return points


def cite_comme_point(reponse, positions, terme):
    """Vrai si les mots du terme defini par le point entourent l'une des citations, sur sa
    ligne : en C07, « règles d'entreprise contraignantes** (mentionnées à [RGPD art. 20]) ».
    Sans ce contexte, un numero qui tombe par hasard sur un point (le 9 de l'article 4)
    reste une recitation de memoire."""
    attendus = mots(terme)
    avant, apres = PORTEE_POINT
    for pos in positions:
        debut = max(reponse.rfind("\n", 0, pos) + 1, pos - avant)
        fin = reponse.find("\n", pos)
        fin = min(len(reponse) if fin < 0 else fin, pos + apres)
        if attendus and attendus <= mots(reponse[debut:fin]):
            return True
    return False


def verifier(reponse, fournis, ids_corpus, bloc=""):
    lus = renvois(bloc) - set(fournis)
    points = points_extraits(bloc)
    v = {"fourni": [], "renvoi": [], "point": [], "hors_extraits": [], "inconnu": [],
         "hors_corpus": sorted({m.group(0) for m in RE_HORS.finditer(reponse)}), "points": {}}
    positions = {}
    for p, i in reperer(reponse, sans_sigle=True):
        positions.setdefault(i, []).append(int(p))
    for i, pos in positions.items():
        if i in fournis:
            cle = "fourni"
        elif i in lus:
            cle = "renvoi"
        elif i in points and cite_comme_point(reponse, pos, points[i]["terme"]):
            cle = "point"
            v["points"][i] = points[i]
        else:
            cle = "hors_extraits" if i in ids_corpus else "inconnu"
        v[cle].append(i)
    return v


# --- prompt et appel au modele ----------------------------------------------
def plafonds(longueurs, budget, poids=POIDS_RANG):
    """Limite de chaque texte, None s'il reste entier. Le i-eme texte a droit a
    poids[i] parts (1 au-dela) : la bonne reponse est le plus souvent en tete, et
    un article long en 1re position doit pouvoir montrer plus d'un paragraphe.
    On cherche la part c telle que sum(min(l_i, c * w_i)) tienne dans le budget ;
    un texte plus court que sa part reste entier et libere le reste."""
    w = [poids[i] if i < len(poids) else 1 for i in range(len(longueurs))]
    if sum(longueurs) <= budget:
        return [None] * len(longueurs)
    bas, haut = 0.0, max(l / wi for l, wi in zip(longueurs, w))
    for _ in range(40):
        c = (bas + haut) / 2
        if sum(min(l, c * wi) for l, wi in zip(longueurs, w)) > budget:
            haut = c
        else:
            bas = c
    return [int(bas * wi) if l > bas * wi else None for l, wi in zip(longueurs, w)]


def passages(texte, morceaux, vecteur, limite):
    """Les paragraphes les plus proches de la question, dans la limite de caracteres,
    remis dans l'ordre du texte. "[...]" marque ce qui a ete saute."""
    choisis, total = [], 0
    for d, f, v in sorted(morceaux, key=lambda m: -float(m[2] @ vecteur)):
        if total + (f - d) <= limite:
            choisis.append((d, f))
            total += f - d
        elif not choisis:                     # meme le meilleur est trop long : on le coupe
            choisis.append((d, d + len(texte[d:d + limite].rsplit(" ", 1)[0])))
            total = limite
    morceaux_txt, prec = [], 0
    for d, f in sorted(choisis):
        if d > prec:
            morceaux_txt.append("[...]")
        morceaux_txt.append(texte[d:f].strip())
        prec = f
    if prec < len(texte.rstrip()):
        morceaux_txt.append("[...]")
    return "\n".join(morceaux_txt)


def extraits(resultats, vecteur=None, paragraphes=None, budget=MAX_CAR_TOTAL, poids=POIDS_RANG):
    """Tous les resultats vont au modele. Un texte trop long est reduit a ses
    paragraphes les plus proches de la question (vecteur), ou a son debut si
    on ne dispose pas des paragraphes."""
    ids = [x["record"]["id"] for x in resultats]
    entetes = [f'[{r["id"]}] {r["titre"]} ({r["source_nom"]}, {r["parent"]})'
               for r in (x["record"] for x in resultats)]
    textes = [nettoyer(x["record"]["texte"]) for x in resultats]
    limites = plafonds([len(t) for t in textes], budget - sum(len(e) + 3 for e in entetes), poids)
    for i, (rid, t, c) in enumerate(zip(ids, textes, limites)):
        if c is None:
            continue
        if vecteur is not None and paragraphes and rid in paragraphes:
            textes[i] = passages(t, paragraphes[rid], vecteur, c)
        else:
            textes[i] = t[:c].rsplit(" ", 1)[0] + " [...]"
    return "\n\n".join(f"{e}\n{t}" for e, t in zip(entetes, textes)), ids


def modele_charge():
    try:
        rep = json.load(urllib.request.urlopen(SERVEUR + "/api/v0/models", timeout=10))
    except OSError as e:
        raise SystemExit(f"serveur LM Studio injoignable ({SERVEUR}) : {e}\n-> lms server start")
    llms = [m["id"] for m in rep["data"]
            if m.get("state") == "loaded" and m.get("type") in ("llm", "vlm")]
    if len(llms) != 1:
        raise SystemExit(f"{len(llms)} modele(s) de langage charge(s) {llms} : preciser --modele")
    return llms[0]


def appeler(modele, messages, temperature=TEMPERATURE, max_tokens=None):
    options = {"model": modele, "messages": messages, "temperature": temperature, "stream": False}
    if max_tokens:
        options["max_tokens"] = max_tokens
    corps = json.dumps(options).encode("utf-8")
    req = urllib.request.Request(SERVEUR + "/v1/chat/completions", data=corps, method="POST",
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


# --- decoupage de la question ---------------------------------------------------
CONSIGNE_DECOUPE = """Tu prépares une recherche documentaire dans des référentiels de cybersécurité : NIST SP 800-53 (contrôles de sécurité, en anglais), MITRE ATT&CK (techniques d'attaque, en anglais), RGPD, NIS 2 et DORA (articles de loi, en français).

Décompose la question en requêtes de recherche courtes, une par aspect réellement présent dans la question :
- "technique" : ce que fait ou pourrait faire l'attaquant, rédigé en anglais avec le vocabulaire d'ATT&CK ;
- "controle" : la mesure de sécurité absente ou défaillante, rédigée en anglais avec le vocabulaire du NIST ;
- "obligation" : l'exigence réglementaire concernée, rédigée en français avec le vocabulaire des textes européens, même si la question est posée en anglais.

Règles :
1. Entre 1 et 3 requêtes, au plus une par type.
2. Quand la question décrit une faiblesse, un constat d'audit ou un constat de pentest, ajoute toujours une requête "controle" sur la mesure de sécurité qui a manqué.
3. N'ajoute une requête "obligation" que si la question parle d'une loi, d'une réglementation, d'une autorité, d'une sanction, de données personnelles ou d'un secteur réglementé (banque, assurance, entité essentielle), ou si elle demande explicitement les obligations. Sinon, omets ce type.
4. Garde les termes précis de la question : noms d'outils, de fichiers, de protocoles, de services.
5. N'écris aucun identifiant : pas de numéro de contrôle, de technique ou d'article.
6. 15 mots au maximum par requête.

Réponds uniquement par un tableau JSON, sans texte autour, de la forme :
[{"type": "controle", "requete": "..."}, {"type": "obligation", "requete": "..."}]"""

TYPES_DECOUPE = {"technique": "technique", "controle": "controle", "obligation": "article"}
PROFONDEUR_DECOUPE = 30
RE_ARTICLE_SEUL = re.compile(r"\barticles?\s+\d{1,3}\b|\bart\.\s*\d{1,3}\b", re.I)


def sans_accents(texte):
    return "".join(c for c in unicodedata.normalize("NFD", texte) if unicodedata.category(c) != "Mn")


def sans_identifiants(texte):
    """Retire tout identifiant d'une requete : un numero devine de memoire par le
    modele serait sinon 'confirme' par la correspondance exacte de la recherche."""
    for motif in (RE_NIST, RE_TECH, RE_ART_AVANT, RE_ART_APRES, RE_ARTICLE_SEUL, RE_HORS):
        texte = motif.sub(" ", texte)
    return re.sub(r"\s+", " ", texte).strip()


def decouper_question(question, modele):
    """[{"type", "requete"}] produits par le modele ; [] si sa reponse est inexploitable."""
    rep = appeler(modele, [{"role": "system", "content": CONSIGNE_DECOUPE},
                           {"role": "user", "content": question}], temperature=0, max_tokens=600)
    contenu = RE_REFLEXION.sub("", rep["choices"][0]["message"].get("content") or "")
    m = re.search(r"\[.*\]", contenu, re.S)
    try:
        elements = json.loads(m.group(0)) if m else []
    except ValueError:
        return []
    sous, vus = [], set()
    for e in elements if isinstance(elements, list) else []:
        if not isinstance(e, dict):
            continue
        # le modele ecrit parfois "requête" avec accent : cles et types sans accents
        e = {sans_accents(str(c)).lower(): v for c, v in e.items()}
        t = sans_accents(str(e.get("type", ""))).strip().lower()
        requete = sans_identifiants(str(e.get("requete", "")))
        if t in TYPES_DECOUPE and t not in vus and len(requete) >= 8:
            vus.add(t)
            sous.append({"type": t, "requete": requete})
    return sous


def rechercher(h, question, sous_questions=(), k=K_EXTRAITS, reserve=RESERVE, filtrer_types=True,
               poids_bm25=POIDS_BM25):
    """Question d'origine plus une recherche par sous-question, reunies par RRF.
    Avec filtrer_types, chaque sous-question ne cherche que dans son type de source.
    Seules les citations exactes de la question d'origine passent en tete.
    Sans sous-questions, c'est exactement h.search(question, k, reserve=reserve)."""
    if not sous_questions:
        return h.search(question, k, reserve=reserve, poids_bm25=poids_bm25)
    listes = [h.search(question, PROFONDEUR_DECOUPE, poids_bm25=poids_bm25)]
    for s in sous_questions:
        types = {TYPES_DECOUPE[s["type"]]} if filtrer_types else None
        listes.append(h.search(s["requete"], PROFONDEUR_DECOUPE, types=types, poids_bm25=poids_bm25))
    fusion = {}
    for n, liste in enumerate(listes):
        for rang, x in enumerate(liste, 1):
            e = fusion.setdefault(x["record"]["id"], {"score": 0.0, "exact": False, "record": x["record"]})
            e["score"] += 1 / (K_RRF + rang)
            e["exact"] |= n == 0 and x["exact"]
    candidats = sorted(fusion.values(), key=lambda e: (e["exact"], e["score"]), reverse=True)
    return reserver(candidats, reserve)[:k]


# --- garde-fou -------------------------------------------------------------------
FAUTES = ("point", "hors_extraits", "inconnu", "hors_corpus")
# sans point d'article, le rappel est mot pour mot celui des passages du 13/09
RAPPEL = """Ta réponse cite des références qui ne figurent pas en tête des extraits : {refs}. Les règles 1 et 3 l'interdisent.

{points}Réécris ta réponse complète. Supprime ces références sous toutes leurs formes (entre crochets, « article N », « art. N du RGPD », nom de norme), ainsi que les affirmations qui ne s'appuient que sur elles. Si un point de la question n'est alors plus couvert, écris seulement que les extraits fournis ne couvrent pas ce point. Garde tout ce qui s'appuie sur les extraits, avec leurs identifiants. N'évoque pas cette correction."""


# le conditionnel couvre une erreur de classement : un numero recite de memoire qui tomberait
# sur un point ne doit pas pousser le modele a citer une definition qu'il ne visait pas
RAPPEL_POINT = ("Ta réponse cite [{ref}], qui ne figure pas en tête des extraits. Ce numéro correspond au point {point} "
                "de l'extrait [{article}], qui définit « {terme} » : un point d'article n'est pas un article. "
                "Si ton affirmation s'appuie sur cette définition, remplace [{ref}] par [{article}], point {point}. "
                "Sinon, supprime cette référence.")
RAPPEL_POINTS_SEULS = ("Réécris ta réponse complète. Garde tout ce qui s'appuie sur les extraits, avec leurs "
                       "identifiants. N'évoque pas cette correction.")
# seconde reecriture : les lignes fautives sont recopiees, pour que le modele les retrouve dans une
# longue reponse (C07 le 14/09 : 6 875 caracteres, reecriture identique a 99,8 %)
RAPPEL_INSISTANT = """Ta réponse cite toujours des références qui ne figurent pas en tête des extraits : {refs}. Voici les lignes concernées, telles que tu les as écrites :

{lignes}

{points}Réécris ta réponse complète en corrigeant chacune de ces lignes{consigne_points} : supprime la référence sous toutes ses formes (entre crochets, « article N », « art. N du RGPD », nom de norme) et ce qui ne s'appuie que sur elle, ou supprime la ligne entière. Ne recopie pas ta réponse telle quelle. Garde tout ce qui s'appuie sur les extraits, avec leurs identifiants. N'évoque pas cette correction."""


def fautes(v):
    return [i for c in FAUTES for i in v.get(c, [])]


def rappel(v):
    points = v.get("points", {})
    blocs = [RAPPEL_POINT.format(ref=i, **p) for i, p in points.items()]
    autres = [i for i in fautes(v) if i not in points]
    if autres:
        return RAPPEL.format(refs=", ".join(autres), points="".join(b + "\n\n" for b in blocs))
    return "\n\n".join(blocs + [RAPPEL_POINTS_SEULS])


def lignes_fautives(reponse, v, max_lignes=8, largeur=300):
    """Lignes de la reponse qui contiennent une citation fautive, recopiees pour le rappel
    insistant. Une ligne trop longue est recentree sur la citation."""
    a_corriger = set(fautes(v))
    positions = [int(p) for p, i in reperer(reponse, sans_sigle=True) if i in a_corriger]
    positions += [m.start() for m in RE_HORS.finditer(reponse)]
    lignes, vues = [], set()
    for p in sorted(positions):
        debut = reponse.rfind("\n", 0, p) + 1
        if debut in vues:
            continue
        vues.add(debut)
        fin = reponse.find("\n", p)
        ligne = reponse[debut:len(reponse) if fin < 0 else fin].strip()
        if len(ligne) > largeur:
            d = max(debut, p - largeur // 2)
            ligne = ("..." if d > debut else "") + reponse[d:d + largeur].strip() + "..."
        lignes.append("> " + ligne)
    return lignes[:max_lignes]


def rappel_insistant(reponse, v):
    points = v.get("points", {})
    return RAPPEL_INSISTANT.format(
        refs=", ".join(fautes(v)), lignes="\n".join(lignes_fautives(reponse, v)),
        points="".join(RAPPEL_POINT.format(ref=i, **p) + "\n\n" for i, p in points.items()),
        consigne_points=" (pour un point d'article, suis l'indication ci-dessus)" if points else "")


def generer(modele, messages, max_tokens=None):
    """(reponse sans reflexion, reflexion, choix, usage)"""
    rep = appeler(modele, messages, max_tokens=max_tokens)
    choix = rep["choices"][0]
    contenu = choix["message"].get("content") or ""
    reflexion = (choix["message"].get("reasoning_content") or choix["message"].get("reasoning") or ""
                 ) + "".join(RE_REFLEXION.findall(contenu))
    return RE_REFLEXION.sub("", contenu).strip(), reflexion, choix, rep.get("usage", {})


def relancer(r, modele, messages, ids_corpus, max_reecritures=MAX_REECRITURES):
    """Reecrit une reponse fautive, en renvoyant au modele sa reponse et la liste des
    references hors extraits. Sur l'essai du 13/09, la consigne v3 seule laissait passer
    6 articles de memoire en C07. Si la reecriture laisse des fautes, la suivante part de
    cette reecriture avec le rappel insistant. Une tentative est abandonnee, et la derniere
    reponse gardee avec son alerte, si le contexte manque, si le serveur refuse ou si elle
    est coupee. relance["abandon"] ne concerne que la premiere tentative, comme avant le
    14/09 ; chacune note le sien dans relance["reecritures"]."""
    p0 = r["usage"].get("prompt_tokens") or 0     # question et extraits, sans reponse
    r["relance"] = {"reponse": r["reponse"], "verification": r["verification"], "usage": r["usage"],
                    "fin": r["fin"], "abandon": None, "rappel": rappel(r["verification"]), "reecritures": []}
    t = time.perf_counter()
    try:
        for n in range(max_reecritures):
            v = r["verification"]
            texte_rappel = r["relance"]["rappel"] if n == 0 else rappel_insistant(r["reponse"], v)
            etape = {"rappel": texte_rappel, "fautes_avant": fautes(v), "abandon": None, "duree": 0.0}
            r["relance"]["reecritures"].append(etape)
            # ~2 caracteres par token pour estimer le rappel : large, le francais en compte plutot 3
            place = CONTEXTE - p0 - (r["usage"].get("completion_tokens") or 0) - len(texte_rappel) // 2 - 100
            if place < MIN_TOKENS_RELANCE:
                etape["abandon"] = f"contexte insuffisant pour reecrire ({place} tokens libres)"
                break
            t_etape = time.perf_counter()
            try:
                reponse, reflexion, choix, usage = generer(modele, messages + [
                    {"role": "assistant", "content": r["reponse"]},
                    {"role": "user", "content": texte_rappel}], max_tokens=place)
            except OSError as e:
                etape["abandon"] = f"erreur du serveur : {e}"
                break
            finally:
                etape["duree"] = time.perf_counter() - t_etape
            if choix.get("finish_reason") == "length":
                etape["abandon"] = "reecriture coupee, reponse precedente gardee"
                break
            v = verifier(reponse, set(r["fournis"]), ids_corpus, r["extraits"])
            etape.update(reponse=reponse, verification=v, usage=usage,
                         similarite=round(difflib.SequenceMatcher(None, r["reponse"], reponse).ratio(), 3))
            r.update(reponse=reponse, verification=v, usage=usage, fin=choix.get("finish_reason"),
                     car_reflexion=r["car_reflexion"] + len(reflexion))
            if not fautes(v):
                break
    finally:
        r["duree_relance"] = time.perf_counter() - t
        r["relance"]["abandon"] = r["relance"]["reecritures"][0]["abandon"] if r["relance"]["reecritures"] else None
        r["alerte"] = bool(fautes(r["verification"]))


def repondre(h, question, modele, paragraphes, k=K_EXTRAITS, reserve=RESERVE, decoupe=True, garde_fou=True,
             poids_bm25=POIDS_BM25):
    t0 = time.perf_counter()
    sous = decouper_question(question, modele) if decoupe else []
    t_decoupe = time.perf_counter()
    bloc, fournis = extraits(rechercher(h, question, sous, k, reserve, poids_bm25=poids_bm25),
                             encoder([question])[0], paragraphes)
    t1 = time.perf_counter()
    messages = [
        {"role": "system", "content": CONSIGNE},
        {"role": "user", "content": f"Question : {question}\n\nExtraits :\n\n{bloc}"},
    ]
    reponse, reflexion, choix, usage = generer(modele, messages)
    t2 = time.perf_counter()
    ids_corpus = set(h.position)
    v = verifier(reponse, set(fournis), ids_corpus, bloc)
    r = {
        "question": question, "modele": modele, "sous_questions": sous, "fournis": fournis,
        "car_extraits": len(bloc), "reponse": reponse, "car_reflexion": len(reflexion),
        "fin": choix.get("finish_reason"), "usage": usage,
        "verification": v,
        "extraits": bloc,
        "duree_decoupe": t_decoupe - t0, "duree_recherche": t1 - t_decoupe, "duree_generation": t2 - t1,
        "relance": None, "alerte": bool(fautes(v)), "duree_relance": 0.0,
    }
    if garde_fou and fautes(v):
        relancer(r, modele, messages, ids_corpus)
    return r


# --- affichage -----------------------------------------------------------------
def resume_verification(v):
    return (f'{len(v["fourni"])} fournies, {len(v.get("renvoi", []))} renvois, '
            f'{len(v.get("point", []))} points, {len(v["hors_extraits"])} hors extraits, '
            f'{len(v["inconnu"])} inventees, {len(v["hors_corpus"])} hors corpus')


def afficher(r):
    print(f'modele {r["modele"]}')
    for s in r["sous_questions"]:
        print(f'  sous-question {s["type"]:10s} {s["requete"]}')
    print(f'extraits : {", ".join(r["fournis"])} ({r["car_extraits"]} car.)\n')
    print(r["reponse"] or "(reponse vide)")
    v, u = r["verification"], r["usage"]
    print("\n--- verification des citations :", resume_verification(v))
    for cle in ("fourni", "renvoi", "point", "hors_extraits", "inconnu", "hors_corpus"):
        if v.get(cle):
            print(f"  {cle:14s} {', '.join(v[cle])}")
    for i, p in v.get("points", {}).items():
        print(f'  {i} = [{p["article"]}], point {p["point"]} « {p["terme"]} »')
    rl = r.get("relance")
    if rl:
        print(f'--- garde-fou : la premiere reponse citait {", ".join(fautes(rl["verification"]))} ; '
              + (rl["abandon"] or f'reecrite en {r["duree_relance"]:.1f} s'))
        for n, e in enumerate(rl.get("reecritures", [])[1:], 2):
            print(f'    reecriture {n} : fautes avant {", ".join(e["fautes_avant"])} ; '
                  + (e["abandon"] or f'{e["duree"]:.1f} s, similarite {e["similarite"]}'))
    if r.get("alerte"):
        print("    ALERTE : la reponse cite encore hors des extraits, a relire avant tout usage")
    print(f'--- decoupage {r["duree_decoupe"]:.1f} s, recherche {r["duree_recherche"] * 1000:.0f} ms, '
          f'generation {r["duree_generation"]:.1f} s, '
          f'tokens prompt {u.get("prompt_tokens")}, reponse {u.get("completion_tokens")}, '
          f'reflexion {r["car_reflexion"]} car., fin : {r["fin"]}')
    if r["fin"] == "length":
        print("    ATTENTION : reponse coupee, le contexte est plein")


def chemin_jeu(label):
    return os.path.join(RESULTATS, f"{time.strftime('%Y-%m-%d')}_rag_{label}.json")


def sauver_jeu(label, modele, lignes, garde_fou=True, poids_bm25=POIDS_BM25):
    """Reecrit le fichier de resultats : appele apres chaque question, pour qu'un
    arret au milieu d'un passage de 30 minutes ne fasse pas tout perdre."""
    os.makedirs(RESULTATS, exist_ok=True)
    chemin = chemin_jeu(label)
    tmp = chemin + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"label": label, "modele": modele, "date": time.strftime("%Y-%m-%d %H:%M"),
                   "config": {"k": K_EXTRAITS, "reserve": RESERVE, "max_car_total": MAX_CAR_TOTAL,
                              "poids_rang": POIDS_RANG, "temperature": TEMPERATURE,
                              "consigne": CONSIGNE_VERSION, "detection": DETECTION_VERSION,
                              "garde_fou": garde_fou, "reecritures_max": MAX_REECRITURES,
                              "poids_bm25": poids_bm25},
                   "questions": lignes}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, chemin)
    return chemin


def bilan(lignes, modele):
    tot = lambda cle: sum(len(r["verification"].get(cle, [])) for r in lignes)
    n_cit = tot("fourni") + tot("renvoi") + tot("point") + tot("hors_extraits") + tot("inconnu")
    fautives = sum(1 for r in lignes if fautes(r["verification"]))
    print(f"\n{len(lignes)} questions, modele {modele}")
    print(f"  citations : {n_cit}, dont fournies {tot('fourni')}, renvois {tot('renvoi')}, "
          f"points cites comme articles {tot('point')}, hors extraits {tot('hors_extraits')}, "
          f"inventees {tot('inconnu')} ; mentions hors corpus {tot('hors_corpus')}")
    print(f"  questions avec au moins une citation fautive : {fautives}")
    print(f"  references attendues : {sum(r['n_attendues'] for r in lignes)}, "
          f"fournies par la recherche {sum(r['attendues_fournies'] for r in lignes)}, "
          f"citees par le modele {sum(r['attendues_citees'] for r in lignes)}")
    print(f"  generation moyenne {sum(r['duree_generation'] for r in lignes) / len(lignes):.1f} s, "
          f"reponses coupees {sum(1 for r in lignes if r['fin'] == 'length')}")
    relances = [r for r in lignes if r.get("relance")]
    if relances:
        print(f"  garde-fou : {len(relances)} reecriture(s), "
              f"{sum(len(fautes(r['relance']['verification'])) for r in relances)} citation(s) fautive(s) avant, "
              f"{sum(1 for r in relances if r['relance']['abandon'])} abandonnee(s), "
              f"{sum(1 for r in relances if len(r['relance'].get('reecritures', [])) > 1)} seconde(s) reecriture(s), "
              f"{sum(r.get('duree_relance', 0) for r in lignes):.0f} s de reecriture au total")
    if any("alerte" in r for r in lignes):   # absent des resultats anterieurs au garde-fou
        print(f"  reponses en alerte : {sum(1 for r in lignes if r.get('alerte'))}")


def reverifier(chemin):
    """Refait la verification d'un fichier de resultats avec la detection actuelle, sans
    rappeler le modele : reponses, extraits et identifiants fournis y sont enregistres.
    Ne pas l'appliquer a un fichier qu'un passage en cours reecrit apres chaque question."""
    with open(chemin, encoding="utf-8") as f:
        d = json.load(f)
    racine = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(racine, "corpus", "records.jsonl"), encoding="utf-8") as f:
        ids_corpus = {json.loads(l)["id"] for l in f}
    groupes = {q["id"]: q["groupes"]
               for c in (QUESTIONS, os.path.join(os.path.dirname(QUESTIONS), "questions_controle.jsonl"))
               for q in charger_questions(c, ids_corpus)}
    for r in d["questions"]:
        v = verifier(r["reponse"], set(r["fournis"]), ids_corpus, r.get("extraits", ""))
        cite = set(v["fourni"] + v["renvoi"] + v["hors_extraits"] + v["inconnu"])
        r["verification"] = v
        if r.get("relance"):
            r["relance"]["verification"] = verifier(r["relance"]["reponse"], set(r["fournis"]), ids_corpus,
                                                    r.get("extraits", ""))
            for e in r["relance"].get("reecritures", []):
                if "reponse" in e:
                    e["verification"] = verifier(e["reponse"], set(r["fournis"]), ids_corpus, r.get("extraits", ""))
        if "alerte" in r:
            r["alerte"] = bool(fautes(v))
        r["attendues_citees"] = sum(any(correspond(c, a, True) for c in cite for a in g) for g in groupes[r["id"]])
    d["config"]["detection"] = DETECTION_VERSION
    with open(chemin + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(chemin + ".tmp", chemin)
    print(chemin, end="")
    bilan(d["questions"], d["modele"])


def jeu(h, modele, paragraphes, limite, label, decoupe=True, chemin_questions=QUESTIONS, reprendre=False,
        ids=None, garde_fou=True, poids_bm25=POIDS_BM25):
    if os.name == "nt":
        # empeche la veille de Windows pendant le passage (le 13/09, la veille a coupe le jeu en Q31)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    questions = charger_questions(chemin_questions, set(h.position))
    if ids:
        inconnues = set(ids) - {q["id"] for q in questions}
        if inconnues:
            raise SystemExit(f"questions absentes de {chemin_questions} : {', '.join(sorted(inconnues))}")
        questions = [q for q in questions if q["id"] in ids]
    questions = questions[:limite or None]
    lignes = []
    if reprendre and os.path.exists(chemin_jeu(label)):
        with open(chemin_jeu(label), encoding="utf-8") as f:
            lignes = json.load(f)["questions"]
        faites = {r["id"] for r in lignes}
        print(f"reprise : {len(faites)} questions deja faites, gardees telles quelles", flush=True)
        questions = [q for q in questions if q["id"] not in faites]
    for q in questions:
        r = repondre(h, q["question"], modele, paragraphes, decoupe=decoupe, garde_fou=garde_fou,
                     poids_bm25=poids_bm25)
        v = r["verification"]
        cite = set(v["fourni"] + v["renvoi"] + v["hors_extraits"] + v["inconnu"])
        fourni = set(r["fournis"])
        r.update(id=q["id"], categorie=q["categorie"],
                 attendues_fournies=sum(any(correspond(f, a, True) for f in fourni for a in g) for g in q["groupes"]),
                 attendues_citees=sum(any(correspond(c, a, True) for c in cite for a in g) for g in q["groupes"]),
                 n_attendues=len(q["groupes"]))
        lignes.append(r)
        if label:
            sauver_jeu(label, modele, lignes, garde_fou, poids_bm25)
        rl = r["relance"]
        print(f'{q["id"]} {r["duree_generation"]:6.1f} s  {resume_verification(v)}  | attendues : '
              f'{r["attendues_fournies"]}/{r["n_attendues"]} fournies, {r["attendues_citees"]} citees'
              f'{"  COUPEE" if r["fin"] == "length" else ""}'
              + (f'  | RELANCE ({len(fautes(rl["verification"]))} fautes avant, '
                 f'{len(rl["reecritures"])} reecriture(s), '
                 f'{rl["abandon"] or "%.1f s" % r["duree_relance"]})' if rl else "")
              + ("  ALERTE" if r["alerte"] else ""), flush=True)

    bilan(lignes, modele)
    if label:
        print(f"\n-> {sauver_jeu(label, modele, lignes, garde_fou, poids_bm25)}")


def main():
    p = argparse.ArgumentParser(description="Reponse GRC appuyee sur le corpus Cyveille")
    p.add_argument("question", nargs="?")
    p.add_argument("--modele", help="identifiant LM Studio (defaut : le seul modele charge)")
    p.add_argument("--jeu", action="store_true", help="passe le jeu de test eval/questions.jsonl")
    p.add_argument("--questions", default=QUESTIONS,
                   help="avec --jeu : fichier de questions (defaut : eval/questions.jsonl)")
    p.add_argument("--limite", type=int, help="avec --jeu : nombre de questions")
    p.add_argument("--label", help="avec --jeu : sauve dans eval/resultats/<date>_rag_<label>.json")
    p.add_argument("--ids", help="avec --jeu : questions choisies, separees par des virgules (Q15,Q29)")
    p.add_argument("--reprendre", action="store_true",
                   help="avec --jeu et --label : garde les questions deja sauvees ce jour et passe les autres")
    p.add_argument("--json", action="store_true", help="sortie JSON brute")
    p.add_argument("--sans-decoupe", action="store_true",
                   help="cherche avec la seule question, sans sous-questions du modele")
    p.add_argument("--sans-garde-fou", action="store_true",
                   help="ne reecrit pas une reponse qui cite hors des extraits (mesure de comparaison)")
    p.add_argument("--poids-bm25", type=float, default=POIDS_BM25,
                   help="poids du BM25 dans la recherche quand la question ne cite aucun identifiant")
    p.add_argument("--reverifier", nargs="+", metavar="FICHIER",
                   help="refait la verification de fichiers de resultats avec la detection actuelle")
    a = p.parse_args()
    if a.reverifier:
        for chemin in a.reverifier:
            reverifier(chemin)
        return
    if not a.jeu and not a.question:
        p.error("une question, --jeu ou --reverifier")

    h = Hybride()
    paragraphes = charger_paragraphes(h.records)
    modele = a.modele or modele_charge()
    if a.jeu:
        jeu(h, modele, paragraphes, a.limite, a.label, decoupe=not a.sans_decoupe,
            chemin_questions=a.questions, reprendre=a.reprendre,
            ids=[i.strip() for i in a.ids.split(",")] if a.ids else None, garde_fou=not a.sans_garde_fou,
            poids_bm25=a.poids_bm25)
        return
    r = repondre(h, a.question, modele, paragraphes, decoupe=not a.sans_decoupe, garde_fou=not a.sans_garde_fou,
                 poids_bm25=a.poids_bm25)
    print(json.dumps(r, ensure_ascii=False, indent=2)) if a.json else afficher(r)


if __name__ == "__main__":
    main()
