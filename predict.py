"""Build the submitted V5 predictions from the four competition tables."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(section):
    expected = json.loads((ROOT / "checksums.json").read_text(encoding="utf-8"))[section]
    failed = []
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file():
            failed.append(f"Missing file: {name}")
            continue
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            failed.append(f"{name}: expected {digest}, got {actual}")
    if failed:
        raise SystemExit("\n".join(failed))
    print("SHA-256 OK", section, flush=True)


def run(script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-u", f"src/{script}.py", *map(str, args)],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Check the two existing output files only"
    )
    args = parser.parse_args()
    if args.verify:
        verify("outputs")
        return
    if not __debug__:
        raise SystemExit("Use Python without -O so validation checks remain enabled.")
    start = time.monotonic()
    verify("inputs")
    verify("models")
    if (ROOT / "work").exists() or (ROOT / "output").exists():
        raise SystemExit("Use a fresh checkout. Refusing to mix different runs.")
    for name in ("work/shared", "work/retrieval", "work/scored", "output"):
        (ROOT / name).mkdir(parents=True)
    run("snapshot")
    run("shared", 29)
    run("i2i")
    run("retrieval", "all", 29)
    run("partition")
    run("score")
    run("export")
    print("Elapsed seconds", round(time.monotonic() - start, 1), flush=True)
    verify("outputs")


if __name__ == "__main__":
    main()
