"""S61: add every git-tracked file not yet covered by list.txt (exact entry or
listed parent directory), so the rebuilt zip contains all 178 tracked files as
working files. Appends to list.txt; idempotent."""
import subprocess
from pathlib import Path

REPO = Path(r"C:\superagent")
LST = REPO / "runs" / "migration_s61" / "list.txt"


def main() -> None:
    entries = LST.read_text(encoding="utf-8").splitlines()
    out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO,
                         capture_output=True, check=True).stdout
    tracked = [t for t in out.decode("utf-8").split("\0") if t]

    def covered(t: str) -> bool:
        arc = f"superagent/{t}"
        return any(arc == e or arc.startswith(e + "/") for e in entries)

    missing = [f"superagent/{t}" for t in tracked if not covered(t)]
    with LST.open("a", encoding="utf-8", newline="\n") as f:
        for m in missing:
            f.write(m + "\n")
    print(f"added {len(missing)} entries; list now {len(entries) + len(missing)} lines")
    for m in missing:
        print(" ", m)


if __name__ == "__main__":
    main()