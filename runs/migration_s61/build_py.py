"""S61 canonical migration-zip builder (Python zipfile).

Why not tar.exe: two tars are on PATH — Git's GNU tar 1.35 (first) and
Windows bsdtar 3.8.9 (System32). GNU tar has NO zip support: `-a -cf out.zip`
silently writes an uncompressed TAR named .zip (zero-padded tail, no EOCD,
larger than the raw data); bsdtar auto-detects and reads it back as tar,
masking the mistake until Python zipfile / Explorer reject it. Python's
zipfile writes spec-compliant zip64 every reader accepts (verified: bsdtar
3.8.9 -tf lists all 14,096 entries; Python testzip CRCs them). If tar is ever
used, pin /c/Windows/System32/tar.exe (build.sh / verify.sh now do).

Input:  runs/migration_s61/list.txt (140 entries, paths relative to C:\\).
Output: C:\\Users\\Lucky\\superagent_migration_ed49bf2.zip (via .tmp + rename).
Excludes (same as build.sh): __pycache__, *.pyc, catboost_info, .pytest_cache,
.pytest_tmp, *.egg-info. Files only (no directory entries); sorted walk.
"""
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path("C:/")
LIST = Path(r"C:\superagent\runs\migration_s61\list.txt")
OUT = Path(r"C:\Users\Lucky\superagent_migration_ed49bf2.zip")
TMP = OUT.with_name(OUT.name + ".tmp")
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".pytest_tmp", "catboost_info"}


def excluded(rel: Path) -> bool:
    return (any(part in EXCLUDE_DIRS or part.endswith(".egg-info")
                for part in rel.parts) or rel.suffix == ".pyc")


def main() -> None:
    entries = [ln.strip() for ln in LIST.read_text(encoding="utf-8").splitlines()
               if ln.strip()]
    files: list[tuple[Path, str]] = []
    for e in entries:
        p = ROOT / e
        if p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames
                                     if d not in EXCLUDE_DIRS
                                     and not d.endswith(".egg-info"))
                for fn in sorted(filenames):
                    fp = Path(dirpath) / fn
                    if not excluded(fp.relative_to(ROOT)):
                        files.append((fp, e + "/" + fp.relative_to(p).as_posix()))
        elif p.is_file():
            files.append((p, e))
        else:
            print("MISSING entry:", e)
            sys.exit(1)
    print("files to archive:", len(files), flush=True)
    t0 = time.time()
    total = 0
    with zipfile.ZipFile(TMP, "w", compression=zipfile.ZIP_DEFLATED,
                         allowZip64=True) as zf:
        for i, (fp, arc) in enumerate(files):
            zf.write(fp, arc)
            total += fp.stat().st_size
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(files)} files, {total / 1e9:.2f} GB raw, "
                      f"{time.time() - t0:.0f}s", flush=True)
    TMP.replace(OUT)
    print(f"done: {len(files)} files, {total} raw bytes, "
          f"{OUT.stat().st_size} zip bytes, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()