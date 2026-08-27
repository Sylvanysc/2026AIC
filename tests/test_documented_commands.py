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
    train_commands = [
        command for command in commands if command.startswith("uav-seg train ")
    ]
    assert len(train_commands) >= 5
    assert any("mask2former_swin_b_uav.py" in command for command in train_commands)
    assert any("mask2former_swin_b_uav_closedset.py" in command for command in train_commands)


def test_readme_uses_generic_environment_driven_paths() -> None:
    readme = README.read_text(encoding="utf-8")
    private_home = "/" + "ro" + "ot/"
    provider_workspace = "auto" + "dl"

    assert "UAV_SEG_DATA_ROOT" in readme
    assert "UAV_SEG_WORKSPACE_ROOT" in readme
    assert "UAV_SEG_SPLIT_ROOT" in readme
    assert "UAV_SEG_BETA_CHECKPOINT" in readme
    assert "UAV_SEG_CONTINUE_CHECKPOINT" in readme
    assert "UAV_SEG_MASK2FORMER_CHECKPOINT" in readme
    assert "--smoke-iters 10" in readme
    assert "uav-seg make-split " not in readme
    assert private_home not in readme
    assert provider_workspace not in readme.lower()
