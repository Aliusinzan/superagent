"""SA_CONFIG points every config reader (cli, menu, planner, sandbox) at an alternate file; unset, the repo's
config.yaml is used. Checked in a fresh interpreter because the menu resolves the path at import."""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROBE = (
    "import json\n"
    "from superagent import cli, menu, planner, sandbox\n"
    "print(json.dumps({'menu': str(menu.CONFIG_YAML), 'cli': cli.load_config().get('planner', {}),\n"
    "                  'planner': planner._planner_config(), 'executor': sandbox._executor_config()}))\n"
)


def _probe(env_extra: dict) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **env_extra}
    env.pop("SA_CONFIG", None) if "SA_CONFIG" not in env_extra else None
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, env=env, capture_output=True, text=True,
                         encoding="utf-8", check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_sa_config_redirects_every_reader(tmp_path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["planner"]["max_rejections"] = 8
    cfg["planner"]["codegen_max"] = 6
    cfg.setdefault("executor", {})["probe_marker"] = 123
    alt = tmp_path / "alt.yaml"
    alt.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    got = _probe({"SA_CONFIG": str(alt)})
    assert Path(got["menu"]) == alt
    assert got["cli"]["max_rejections"] == 8 and got["planner"]["codegen_max"] == 6
    assert got["executor"]["probe_marker"] == 123


def test_without_sa_config_the_repo_config_is_used():
    got = _probe({})
    assert Path(got["menu"]) == ROOT / "config.yaml"
    assert got["cli"]["max_rejections"] == 4 and got["planner"]["codegen_max"] == 3
