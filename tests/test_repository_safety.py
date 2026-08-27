import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _tracked_files() -> tuple[Path, ...]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode == 0:
        return tuple(ROOT / name.decode() for name in result.stdout.split(b"\0") if name)

    excluded = {".deps", ".venv", "__pycache__"}
    return tuple(
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not excluded.intersection(path.relative_to(ROOT).parts)
    )


def test_tracked_text_has_no_server_endpoint_or_credential_assignment() -> None:
    private_home = "/" + "ro" + "ot/"
    provider_workspace = "auto" + "dl"
    forbidden = re.compile(
        r"ssh\s+-p\s+\d+|root@[\w.-]+|connect\.[\w.-]+|"
        r"(?:host|hostname|port|user|password|passwd|token|secret)\s*[:=]\s*\S+|"
        + re.escape(private_home)
        + "|"
        + re.escape(provider_workspace),
        re.IGNORECASE,
    )
    hits = []
    for path in _tracked_files():
        if path.suffix.lower() not in {".md", ".py", ".toml", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        if forbidden.search(text):
            hits.append(path.relative_to(ROOT).as_posix())

    assert hits == []


def test_sensitive_artifacts_are_ignored_and_untracked() -> None:
    ignore_rules = set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
    assert {"*.pem", "*.key", ".netrc"} <= ignore_rules

    forbidden_suffixes = {".docx", ".pdf", ".pth", ".pt", ".ckpt", ".zip", ".pem", ".key"}
    risky = [
        path.relative_to(ROOT).as_posix()
        for path in _tracked_files()
        if path.suffix.lower() in forbidden_suffixes
    ]
    assert risky == []
