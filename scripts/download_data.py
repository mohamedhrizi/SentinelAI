"""Download NSL-KDD and the MITRE ATT&CK Enterprise bundle into data/.

Run from the repo root:  python scripts/download_data.py
Files are skipped if they already exist.
"""
import ssl
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

FILES = {
    "nsl-kdd/KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "nsl-kdd/KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
    "attack/enterprise-attack.json": "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json",
}


def ssl_context() -> ssl.SSLContext:
    # Use the OS trust store when available (needed behind antivirus/corporate
    # TLS inspection). Verification stays ON either way.
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def main() -> int:
    ctx = ssl_context()
    for rel, url in FILES.items():
        dest = DATA / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"skip   {rel} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch  {rel} ...", flush=True)
        with urllib.request.urlopen(url, context=ctx, timeout=120) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print(f"done   {rel} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
