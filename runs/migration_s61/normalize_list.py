"""S61: force list.txt to LF-only line endings. fix_list.py appended the 32
tracked-file entries in Windows text mode (CRLF); tar -T then read the trailing
\r as part of each name. Rewrite every line stripped, LF-only, idempotent."""
from pathlib import Path

LST = Path(r"C:\superagent\runs\migration_s61\list.txt")


def main() -> None:
    lines = [ln.strip() for ln in LST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with LST.open("w", encoding="utf-8", newline="\n") as f:
        for ln in lines:
            f.write(ln + "\n")
    raw = LST.read_bytes()
    print(f"lines={len(lines)} CR_bytes={raw.count(bytes([13]))}")


if __name__ == "__main__":
    main()