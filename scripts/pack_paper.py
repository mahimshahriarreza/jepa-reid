"""
Put an updated paper PDF on the live website without rebuilding the whole site.

The paper shows MARS images, so it is encrypted like every other data file. This encrypts ONE file,
site_data/paper.pdf, with the key of the site that is already built (the salt in <site>/data/manifest.json and
your password), and writes it to <site>/data/paper.pdf.enc. The site's password check value is verified first,
so a wrong password stops here instead of producing a file nobody can open.

Run from the project root (jepa-reid):
    python scripts/pack_paper.py --password "the-site-password"                  # -> jepa-reid-site/data/paper.pdf.enc
    python scripts/pack_paper.py --password "..." --site site_dist               # into a fresh build instead
Then push jepa-reid-site. (A full build with pack_site.py also picks up site_data/paper.pdf on its own.)
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--password", required=True)
    p.add_argument("--pdf", default="site_data/paper.pdf")
    p.add_argument("--site", default="jepa-reid-site", help="the built, encrypted site (has data/manifest.json)")
    args = p.parse_args()
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise SystemExit("Needs the cryptography package:  python -m pip install cryptography")
    pdf, man = Path(args.pdf), Path(args.site) / "data" / "manifest.json"
    if not pdf.exists():
        raise SystemExit(f"{pdf} not found: put the paper there first")
    if not man.exists():
        raise SystemExit(f"{man} not found: build the site once with scripts/pack_site.py")
    m = json.loads(man.read_text())
    if not m.get("encrypted"):
        raise SystemExit(f"{args.site} is an unencrypted build: copy {pdf} to {Path(args.site) / 'data' / 'paper.pdf'} instead")
    key = hashlib.pbkdf2_hmac("sha256", args.password.encode(), base64.b64decode(m["salt"]), m["iterations"], dklen=32)
    aes = AESGCM(key)
    check = base64.b64decode(m["check"])
    try:
        aes.decrypt(check[:12], check[12:], None)
    except Exception:
        raise SystemExit("Wrong password for this site (it does not match data/manifest.json); nothing written")
    iv = os.urandom(12)
    out = Path(args.site) / "data" / "paper.pdf.enc"
    out.write_bytes(iv + aes.encrypt(iv, pdf.read_bytes(), None))       # iv | ciphertext | tag, as the page expects
    print(f"Encrypted {pdf} ({pdf.stat().st_size / 1e6:.1f} MB) -> {out}")


if __name__ == "__main__":
    main()
