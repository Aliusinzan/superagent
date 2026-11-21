"""S61: quick structural check — Python zipfile must open the archive, see the
full entry count, and read a member. Run right after the build."""
import zipfile
from pathlib import Path

ZIP = Path(r"C:\Users\Lucky\superagent_migration_ed49bf2.zip")


def main() -> None:
    with zipfile.ZipFile(ZIP) as zf:
        names = zf.namelist()
        print("entries:", len(names))
        bad = zf.testzip()
        print("testzip (CRC scan of every entry):", bad)
        head = zf.read("superagent/config.yaml")[:40]
        print("config.yaml head:", head)
    print("size:", ZIP.stat().st_size)
    raise SystemExit(0 if bad is None else 1)


if __name__ == "__main__":
    main()