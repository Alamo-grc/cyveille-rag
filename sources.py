"""
sources.py - la liste BLANCHE des sources du corpus.

Principe non negociable : rien n'entre dans le corpus qui ne soit
declare ici. On n'indexe jamais un dossier en aveugle - c'est comme ca
qu'on avale par accident un accord transactionnel ou un dossier RH.

Chaque entree porte sa licence, parce qu'un corpus GRC finit toujours
par etre montre a un client qui demandera d'ou vient le texte.
"""

SOURCES = [
    {
        "cle": "nist_800_53_r5",
        "nom": "NIST SP 800-53 rev5 - catalogue de controles",
        "url": "https://raw.githubusercontent.com/usnistgov/oscal-content/main"
               "/nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json",
        "fichier": "nist_800_53_r5.json",
        "format": "oscal",
        "langue": "en",
        "licence": "domaine public (oeuvre du gouvernement americain)",
        "role": "catalogue de controles complet et structure - sert de "
                "banc d'essai en attendant la licence ISO 27002",
    },
    {
        "cle": "mitre_attack",
        "nom": "MITRE ATT&CK Enterprise",
        "url": "https://raw.githubusercontent.com/mitre-attack/attack-stix-data"
               "/master/enterprise-attack/enterprise-attack.json",
        "fichier": "mitre_attack.json",
        "format": "stix",
        "langue": "en",
        "licence": "MITRE ATT&CK Terms of Use (attribution requise)",
        "role": "techniques d'attaque - indispensable pour relier un "
                "constat de pentest a un controle",
    },
    {
        "cle": "nis2",
        "nom": "Directive (UE) 2022/2555 (NIS 2)",
        "url": "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:32022L2555",
        "fichier": "nis2.html",
        "format": "eurlex",
        "langue": "fr",
        "licence": "reutilisation autorisee (decision 2011/833/UE)",
        "role": "obligations reglementaires - le coeur du besoin client",
    },
    {
        "cle": "dora",
        "nom": "Reglement (UE) 2022/2554 (DORA)",
        "url": "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:32022R2554",
        "fichier": "dora.html",
        "format": "eurlex",
        "langue": "fr",
        "licence": "reutilisation autorisee (decision 2011/833/UE)",
        "role": "resilience operationnelle du secteur financier",
    },
    {
        "cle": "rgpd",
        "nom": "Reglement (UE) 2016/679 (RGPD)",
        "url": "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:32016R0679",
        "fichier": "rgpd.html",
        "format": "eurlex",
        "langue": "fr",
        "licence": "reutilisation autorisee (decision 2011/833/UE)",
        "role": "protection des donnees",
    },
]

# Emplacements a NE JAMAIS indexer, meme si on nous le demande par erreur.
EXCLUSIONS = [
    "Projets Administrateur systemes reseaux et cybersecurite/CV",
    "Certificat de travail",
]
