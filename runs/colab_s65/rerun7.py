import subprocess

out = []
for i in range(3):
    p = subprocess.run(["/content/sa/clone/.venv/bin/python", "-m", "pytest", "-q", "tests/test_faults.py::test_fault_case_quick[7]"],
                       cwd="/content/sa/clone", capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "SA_DATA_TASKS": "/content/sa/data/tasks", "HOME": "/root"})
    out.append(f"run {i + 1}: " + (p.stdout.strip().splitlines() or ["?"])[-1])
    print(out[-1], flush=True)
open("/content/sa/rerun7.txt", "w").write("\n".join(out))
