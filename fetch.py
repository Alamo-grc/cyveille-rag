"""
fetch.py - telecharge les sources declarees dans sources.py vers corpus/raw/.

Ne retelecharge pas ce qui est deja la (sauf --force).
"""
import os, sys, time, urllib.request
from sources import SOURCES

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus", "raw")
UA = "Mozilla/5.0 (compatible; cyveille-rag/0.1; corpus reglementaire)"


def get(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        total = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    return total


def main():
    force = "--force" in sys.argv
    os.makedirs(RAW, exist_ok=True)
    for s in SOURCES:
        dest = os.path.join(RAW, s["fichier"])
        if os.path.exists(dest) and not force:
            print(f"  [deja la]  {s['fichier']:24s} {os.path.getsize(dest):>12,} o")
            continue
        print(f"  [telecharge] {s['nom']}")
        t0 = time.time()
        try:
            n = get(s["url"], dest)
            print(f"             -> {s['fichier']:24s} {n:>12,} o  "
                  f"({time.time()-t0:.1f}s)  licence: {s['licence']}")
        except Exception as e:
            print(f"             !! echec : {e}")


if __name__ == "__main__":
    main()
