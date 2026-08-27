import re
import shlex
from pathlib import Path

from test_cli_e2e import TESTED_COMMANDS

from uav_seg.cli import build_parser

README = Path(__file__).parents[1] / "README.md"


def test_every_documented_uavseg_command_is_parsed_and_e2e_covered() -> None:
    readme = README.read_text(encoding="utf-8")
    commands = re.findall(r"^uav-seg .+$", readme, re.MULTILINE)

    documented = set()
    parser = build_parser()
    for command in commands:
        arguments = shlex.split(command)[1:]
        parsed = parser.parse_args(arguments)
        documented.add(parsed.command)

    assert documented == TESTED_COMMANDS
    assert sum(command.startswith("uav-seg train ") for command in commands) == 3


def test_readme_uses_generic_environment_driven_paths() -> None:
    readme = README.read_text(encoding="utf-8")
    private_home = "/" + "ro" + "ot/"
    provider_workspace = "auto" + "dl"

    assert "UAV_SEG_DATA_ROOT" in readme
    assert "UAV_SEG_WORKSPACE_ROOT" in readme
    assert "UAV_SEG_SPLIT_ROOT" in readme
    assert "UAV_SEG_BETA_CHECKPOINT" in readme
    assert "UAV_SEG_CONTINUE_CHECKPOINT" in readme
    assert "--smoke-iters 10" in readme
    assert "uav-seg make-split " not in readme
    assert private_home not in readme
    assert provider_workspace not in readme.lower()
