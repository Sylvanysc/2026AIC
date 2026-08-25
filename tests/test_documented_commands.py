import re
import shlex
from pathlib import Path

from test_cli_e2e import TESTED_COMMANDS

from aic_uav.cli import build_parser

README = Path(__file__).parents[1] / "README.md"


def test_every_documented_aic_command_is_parsed_and_e2e_covered() -> None:
    readme = README.read_text(encoding="utf-8")
    commands = re.findall(r"^aic-uav .+$", readme, re.MULTILINE)

    documented = set()
    parser = build_parser()
    for command in commands:
        arguments = shlex.split(command)[1:]
        parsed = parser.parse_args(arguments)
        documented.add(parsed.command)

    assert documented == TESTED_COMMANDS
    assert sum(command.startswith("aic-uav train ") for command in commands) == 2


def test_readme_follows_shared_server_workspace_rules() -> None:
    readme = README.read_text(encoding="utf-8")

    assert "/root/autodl-tmp/aic_data/images" in readme
    assert "/root/autodl-tmp/aic_workspace/splits" in readme
    assert "source /root/autodl-tmp/aic_workspace/activate.sh" in readme
    assert "--smoke-iters 10" in readme
    assert "<编号>_<记号>" in readme
    assert "aic-uav make-split " not in readme
    assert "/root/autodl-tmp/aic_data/test/images" not in readme
    assert "/root/autodl-tmp/aic_work_dirs" not in readme
