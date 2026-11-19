"""Code stamp: one SHA-256 over every file of the demekit package, compared with the released value.

    python -m demekit.integrity           print the current hash and whether it matches the release
    python -m demekit.integrity --stamp   record the current code as the release (maintainer only)

The hash covers all files under src/demekit (.py, force_models/*.cu, ...) except __pycache__ and the stamp file
itself. Line endings are normalized (CRLF -> LF) so a copy through Windows or git does not count as a change.
A run whose code does not match gets "modified demekit" as the first line of its run_log.txt.
"""

import argparse
import hashlib
import sys
from pathlib import Path

PACKAGE = Path(__file__).parent
STAMP = PACKAGE / "OFFICIAL_SHA256"


def code_hash():
    h = hashlib.sha256()
    for path in sorted(p for p in PACKAGE.rglob("*") if p.is_file()):
        rel = path.relative_to(PACKAGE).as_posix()
        if path == STAMP or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        h.update(rel.encode("utf-8") + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def official_hash():
    try:
        return STAMP.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None


def status():
    """{'sha256': current hash, 'official': True if it matches the stamped release}."""
    current = code_hash()
    return {"sha256": current, "official": current == official_hash()}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show or record the demekit code hash.")
    parser.add_argument("--stamp", action="store_true", help="Record the current code as the official release")
    args = parser.parse_args(argv)
    if args.stamp:
        STAMP.write_text(code_hash() + "\n", encoding="utf-8")
        print(f"stamped {STAMP.read_text(encoding='utf-8').strip()}")
        return 0
    s = status()
    print(s["sha256"])
    print("official demekit" if s["official"] else "modified demekit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
