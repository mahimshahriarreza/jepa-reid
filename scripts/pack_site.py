"""
Build the publishable website: the site code (site/) + the exported data (site_data/), with every data
file encrypted, into one folder you can upload to any static host (GitHub Pages, Cloudflare Pages, Netlify).

How the protection works: a key is made from your password (PBKDF2-SHA256, 250,000 rounds, random salt) and
every data file (thumbnails, query frames, rankings, fingerprints, models) is encrypted with AES-256-GCM.
The page asks for the password and decrypts in the visitor's browser. Without the password the files are
scrambled bytes. The password itself is never stored anywhere.

The paper (site_data/paper.pdf, put there by hand) is encrypted with the rest; to swap in a new version later
without rebuilding, use scripts/pack_paper.py.

Needs: python -m pip install cryptography

Run from the project root (jepa-reid):
    python scripts/pack_site.py --password "something-long"            # -> site_dist/ (encrypted)
    python scripts/pack_site.py --plain                                  # -> site_dist/ unencrypted (local testing only!)
Then test locally:
    python -m http.server 8000 --directory site_dist                     # open http://localhost:8000
"""

import argparse
import base64
import hashlib
import json
import os
import shutil
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--site", default="site", help="the site code (index.html, css/, js/)")
    p.add_argument("--data", default="site_data", help="what export_site_data.py wrote")
    p.add_argument("--out", default="site_dist")
    p.add_argument("--password", default=None)
    p.add_argument("--plain", action="store_true", help="no encryption (only for testing on your own PC)")
    p.add_argument("--iterations", type=int, default=250_000)
    args = p.parse_args()
    if not args.plain and not args.password:
        raise SystemExit("Give --password \"...\" (or --plain for a local, unencrypted test build).")
    if args.password and len(args.password) < 10:
        raise SystemExit("Use a password of at least 10 characters.")

    site, data, out = Path(args.site), Path(args.data), Path(args.out)
    if not (site / "index.html").exists():
        raise SystemExit(f"{site}/index.html not found")
    if not (data / "meta.json").exists():
        raise SystemExit(f"{data}/meta.json not found -- run scripts/export_site_data.py first")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(site, out, ignore=shutil.ignore_patterns("data", ".*"))
    (out / ".nojekyll").write_text("")                       # GitHub Pages: serve files as they are
    dst = out / "data"
    dst.mkdir()

    files = [f for f in data.rglob("*") if f.is_file() and "_work" not in f.relative_to(data).parts]
    t0 = time.time()
    if args.plain:
        for f in files:
            (dst / f.relative_to(data)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / f.relative_to(data))
        manifest = {"encrypted": False}
    else:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            raise SystemExit("Needs the cryptography package:  python -m pip install cryptography")
        salt = os.urandom(16)
        key = hashlib.pbkdf2_hmac("sha256", args.password.encode(), salt, args.iterations, dklen=32)
        aes = AESGCM(key)

        def enc(b):
            iv = os.urandom(12)
            return iv + aes.encrypt(iv, b, None)                 # iv | ciphertext | tag  (what the page expects)

        for i, f in enumerate(files):
            target = dst / (str(f.relative_to(data)) + ".enc")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(enc(f.read_bytes()))
            if i % 2000 == 0:
                print(f"  {i}/{len(files)} files encrypted", flush=True)
        manifest = {"encrypted": True, "salt": base64.b64encode(salt).decode(), "iterations": args.iterations,
                    "check": base64.b64encode(enc(b"jepa-reid-ok")).decode()}
    (dst / "manifest.json").write_text(json.dumps(manifest))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{'Plain' if args.plain else 'Encrypted'} site with {len(files)} data files: {size / 1e6:.0f} MB in {out}  "
          f"({time.time() - t0:.0f} s)")
    if args.plain:
        print("Unencrypted build: test it on your PC only, do not upload it.")


if __name__ == "__main__":
    main()
