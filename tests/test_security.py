"""Static security checks on the source tree (BRIEF 7).

The checks walk each module's syntax tree, so they look at real calls, keywords and imports,
not at words in comments or docstrings.
"""

import ast
import re

import pytest

from tests.conftest import ROOT

SOURCES = sorted((ROOT / "src").glob("*.py"))
BANNED_CALLS = {"eval", "exec", "os.system", "os.popen", "yaml.load", "yaml.unsafe_load"}
BANNED_IMPORTS = {"pickle", "marshal", "jinja2", "shelve"}


def _tree(path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _call_name(node: ast.Call) -> str:
    """Dotted name of the called function, e.g. "eval", "yaml.load", "self.model.generate"."""
    return ast.unparse(node.func)


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_dangerous_calls_or_imports(path) -> None:
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call):
            assert _call_name(node) not in BANNED_CALLS, f"{path.name}:{node.lineno} calls {_call_name(node)}"
            for kw in node.keywords:
                is_true = isinstance(kw.value, ast.Constant) and kw.value.value is True
                assert not (kw.arg in ("shell", "trust_remote_code") and is_true), f"{path.name}:{node.lineno}"
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = {a.name.split(".")[0] for a in node.names} | {(getattr(node, "module", "") or "").split(".")[0]}
            assert not names & BANNED_IMPORTS, f"{path.name}:{node.lineno} imports {names & BANNED_IMPORTS}"


def test_model_loading_is_locked_down() -> None:
    calls = [n for n in ast.walk(_tree(ROOT / "src" / "models.py")) if isinstance(n, ast.Call)]
    loads = [c for c in calls if _call_name(c).endswith(".from_pretrained")]
    assert len(loads) == 2  # tokenizer and model
    for call in loads:
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        assert isinstance(kwargs["trust_remote_code"], ast.Constant) and kwargs["trust_remote_code"].value is False
        assert "revision" in kwargs
    model_kwargs = {kw.arg: kw.value for kw in loads[1].keywords}
    assert isinstance(model_kwargs["use_safetensors"], ast.Constant) and model_kwargs["use_safetensors"].value is True


def test_token_is_never_read_in_code() -> None:
    """The HF token is left to huggingface_hub (HF_TOKEN env var); our code never touches it."""
    for path in SOURCES:
        tree = _tree(path)
        docstrings = {
            id(n.body[0].value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Module | ast.FunctionDef | ast.ClassDef)
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                assert "TOKEN" not in node.value.upper(), f"{path.name}:{node.lineno}"


def test_gitignore_covers_secrets() -> None:
    patterns = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    for required in (".env", "*.token", ".ipynb_checkpoints/"):
        assert required in patterns


def test_requirements_are_pinned() -> None:
    for name in ("requirements.txt", "requirements-gpu.txt", "requirements-dev.txt"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line and not line.startswith("-r"):
                assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[\w.]+", line), f"{name}: unpinned '{line}'"


def test_model_revisions_are_full_commit_hashes(cfg) -> None:
    for model in cfg.models:
        assert re.fullmatch(r"[0-9a-f]{40}", model.revision)
