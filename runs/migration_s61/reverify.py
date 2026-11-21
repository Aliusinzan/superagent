"""S61 post-build re-verification: the appended/committed members extract,
git status shows at most the two docs files edited during the build, and every
other git-tracked file is byte-identical between the repo and the extracted
tree. (DEVELOPMENT.md / PLAN.md were edited while the zip was being written,
so their extracted copies may be an intermediate state; `git pull` on the new
machine resolves them. Everything else must match exactly.)"""
import filecmp
import subprocess
import zipfile
from pathlib import Path

ZIP = Path(r"C:\Users\Lucky\superagent_migration_ed49bf2.zip")
V = Path(r"C:\Users\Lucky\sa_migration_verify")
REPO = Path(r"C:\superagent")
DOCS_IN_FLUX = {"DEVELOPMENT.md", "PLAN.md"}


def main() -> None:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO,
                         capture_output=True, check=True).stdout
    tracked = [t for t in out.decode("utf-8").split("\0") if t]
    n = 0
    with zipfile.ZipFile(ZIP) as zf:
        names = set(zf.namelist())
        for t in tracked:
            arc = f"superagent/{t}"
            if arc in names and not (V / arc).exists():
                zf.extract(arc, V)
                n += 1
    print("members extracted:", n)

    r = subprocess.run(["git", "-C", str(V / "superagent"), "status", "--porcelain"],
                       capture_output=True, text=True, encoding="utf-8")
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    unexpected = [ln for ln in lines
                  if ln[3:].strip().strip('"') not in DOCS_IN_FLUX]
    print("git status lines:", lines or "(clean)")
    print("unexpected status entries:", unexpected)

    bad, flux = [], []
    for t in tracked:
        a, b = REPO / t, V / "superagent" / t
        if a.exists() and b.exists():
            if not filecmp.cmp(a, b, shallow=False):
                (flux if t in DOCS_IN_FLUX else bad).append(t)
    print(f"byte-compare {len(tracked)} tracked: bad={bad} docs-in-flux={flux}")
    ok = not unexpected and not bad
    print("VERDICT:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()