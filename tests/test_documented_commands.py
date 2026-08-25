import re
import shlex
from pathlib import Path

from test_cli_e2e import TESTED_COMMANDS

from aic_uav.cli import build_parser

README = Path(__file__).parents[1] / "README.md"


def test_every_documented_aic_command_is_parsed_and_e2e_covered() -> None:
    commands = re.findall(r"^aic-uav .+$", README.read_text(encoding="utf-8"), re.MULTILINE)

    documented = set()
    parser = build_parser()
    for command in commands:
        arguments = shlex.split(command)[1:]
        parsed = parser.parse_args(arguments)
        documented.add(parsed.command)

    assert documented == TESTED_COMMANDS
    assert len(commands) == len(TESTED_COMMANDS)
