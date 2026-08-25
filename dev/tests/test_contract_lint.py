"""Mechanical enforcement of the portability contract (spec section 4)."""

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_ROOT = REPO_ROOT / "src" / "vastaiagent-skill"
SCANNED_DIRS = ("scripts", "skills")


def _local_module_names():
    """Modules this bundle ships in scripts/ - importing a sibling is not a third-party import."""
    scripts_dir = BUNDLE_ROOT / "scripts"
    names = set()
    if scripts_dir.is_dir():
        for entry in sorted(scripts_dir.iterdir()):
            if entry.suffix == ".py" and entry.stem != "__init__":
                names.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                names.add(entry.name)
    return names


LOCAL_MODULES = _local_module_names()

STDLIB_ALLOWLIST = {
    "argparse", "ast", "base64", "collections", "contextlib", "copy", "csv", "dataclasses",
    "datetime", "difflib", "enum", "errno", "fcntl", "functools", "getpass", "gzip",
    "hashlib", "http",
    "io", "ipaddress", "itertools", "json", "locale", "math", "msvcrt", "os", "pathlib",
    "platform", "random", "re", "secrets", "shlex", "shutil", "socket", "ssl", "stat",
    "string", "subprocess", "sys", "tempfile", "textwrap", "threading", "time", "types",
    "typing", "unicodedata", "urllib", "uuid", "warnings", "vastlib",
}

HARNESS_IDENTIFIERS = (
    "CLAUDE_PLUGIN_ROOT",
    "Bash tool",
    "Read tool",
    "Write tool",
    "Edit tool",
)

ABSOLUTE_PATH_RE = re.compile(r"(?<![\w.])(/Users/|/home/|[A-Za-z]:\\\\)")
TMP_RE = re.compile(r"(?<![\w.])/tmp(?![\w])")

# urllib openers expose .open(request); it is not a file open and takes no encoding.
NON_FILE_OPEN_RECEIVERS = ("opener", "_opener")

# Constraint 3 governs filesystem paths. Joining a base URL to a route is not a
# path build - pathlib is the wrong tool for a URL - so URL-named operands are exempt.
URL_OPERAND_HINTS = ("url", "endpoint", "uri")


def repo_root():
    return BUNDLE_ROOT


def iter_python_files(root=None):
    root = root or BUNDLE_ROOT
    for name in SCANNED_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            yield path


def iter_text_files(root=None):
    root = root or BUNDLE_ROOT
    for name in SCANNED_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".md", ".json"):
                yield path


def _is_binary_mode(call):
    for index, arg in enumerate(call.args):
        if index == 1 and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return "b" in arg.value
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            return "b" in str(kw.value.value)
    return False


def _call_name(call):
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _root_identifier(node):
    """Return the innermost Name id of an expression, or "" if there is none."""
    while True:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Subscript):
            node = node.value
        else:
            return ""


def check_source(path, source):
    """Return a list of contract violations for one source file."""
    violations = []
    rel = path.name

    for identifier in HARNESS_IDENTIFIERS:
        if identifier in source:
            violations.append("{}: harness identifier {!r}".format(rel, identifier))

    for match in TMP_RE.finditer(source):
        violations.append("{}: hardcoded /tmp at offset {}".format(rel, match.start()))

    for match in ABSOLUTE_PATH_RE.finditer(source):
        violations.append("{}: absolute developer path {!r}".format(rel, match.group(0)))

    if path.suffix != ".py":
        return violations

    tree = ast.parse(source, filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name == "open" and not _is_binary_mode(node):
                exempt = False
                if isinstance(node.func, ast.Attribute):
                    receiver = node.func.value
                    if isinstance(receiver, ast.Name):
                        receiver_name = receiver.id
                    elif isinstance(receiver, ast.Attribute):
                        receiver_name = receiver.attr
                    else:
                        receiver_name = ""
                    exempt = receiver_name in NON_FILE_OPEN_RECEIVERS
                if not exempt and not any(kw.arg == "encoding" for kw in node.keywords):
                    violations.append(
                        "{}:{}: open() without explicit encoding".format(rel, node.lineno)
                    )
            if name == "join" and isinstance(node.func, ast.Attribute):
                value = node.func.value
                if isinstance(value, ast.Attribute) and value.attr == "path":
                    violations.append("{}:{}: os.path.join; use pathlib".format(rel, node.lineno))
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value:
                    violations.append("{}:{}: shell=True".format(rel, node.lineno))
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in STDLIB_ALLOWLIST and top not in LOCAL_MODULES:
                    violations.append("{}:{}: non-stdlib import {!r}".format(rel, node.lineno, top))
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in STDLIB_ALLOWLIST and top not in LOCAL_MODULES:
                    violations.append("{}:{}: non-stdlib import {!r}".format(rel, node.lineno, top))

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            for side, other in ((node.left, node.right), (node.right, node.left)):
                if isinstance(side, ast.Constant) and isinstance(side.value, str):
                    if side.value.startswith(("/", "\\")) or side.value.endswith(("/", "\\")):
                        root_identifier = _root_identifier(other).lower()
                        if (root_identifier in URL_OPERAND_HINTS or
                                any(root_identifier.endswith("_" + hint)
                                    for hint in URL_OPERAND_HINTS)):
                            continue
                        violations.append(
                            "{}:{}: path built by string concatenation".format(rel, node.lineno)
                        )
    return violations


def test_no_contract_violations_in_tree():
    violations = []
    for path in iter_text_files():
        source = path.read_text(encoding="utf-8")
        violations.extend(check_source(path, source))
    assert violations == [], "\n".join(violations)


def test_lint_catches_harness_identifier():
    bad = "value = 'CLAUDE_PLUGIN_ROOT'\n"
    found = check_source(Path("sample.py"), bad)
    assert any("harness identifier" in v for v in found)


def test_lint_catches_absolute_dev_path():
    bad = "path = '/Users/example/project'\n"
    found = check_source(Path("sample.py"), bad)
    assert any("absolute developer path" in v for v in found)


def test_lint_catches_os_path_join():
    bad = "import os\npath = os.path.join('a', 'b')\n"
    found = check_source(Path("sample.py"), bad)
    assert any("os.path.join" in v for v in found)


def test_lint_catches_open_without_encoding():
    bad = "def f(p):\n    return open(p).read()\n"
    found = check_source(Path("sample.py"), bad)
    assert any("without explicit encoding" in v for v in found)


def test_lint_allows_urllib_opener_open():
    good = "def f(self, request):\n    with self._opener.open(request, timeout=5) as r:\n        pass\n"
    found = check_source(Path("sample.py"), good)
    assert not any("without explicit encoding" in v for v in found)


def test_lint_still_catches_path_open_without_encoding():
    bad = "def f(p):\n    return p.open('r').read()\n"
    found = check_source(Path("sample.py"), bad)
    assert any("without explicit encoding" in v for v in found)


def test_lint_allows_binary_open():
    good = "def f(p):\n    return open(p, 'rb').read()\n"
    assert check_source(Path("sample.py"), good) == []


def test_lint_catches_shell_true():
    bad = "import subprocess\nsubprocess.run('ls', shell=True)\n"
    found = check_source(Path("sample.py"), bad)
    assert any("shell=True" in v for v in found)


def test_lint_catches_non_stdlib_import():
    bad = "import requests\n"
    found = check_source(Path("sample.py"), bad)
    assert any("non-stdlib import" in v for v in found)


def test_lint_allows_importing_a_sibling_script_module():
    good = "import verify_endpoint\n"
    found = check_source(Path("sample.py"), good)
    assert not any("non-stdlib import" in v for v in found)


def test_lint_catches_hardcoded_tmp():
    bad = "P = '/tmp/x'\n"
    found = check_source(Path("sample.py"), bad)
    assert any("/tmp" in v for v in found)


def test_lint_catches_path_concatenation():
    bad = "p = base + '/sub'\n"
    found = check_source(Path("sample.py"), bad)
    assert any("string concatenation" in v for v in found)


def test_lint_allows_url_path_concatenation():
    good = 'u = base_url.rstrip("/") + "/v1/models"\n'
    found = check_source(Path("sample.py"), good)
    assert not any("string concatenation" in v for v in found)


def test_lint_still_catches_filesystem_path_concatenation():
    bad = 'p = cache_dir + "/models"\n'
    found = check_source(Path("sample.py"), bad)
    assert any("string concatenation" in v for v in found)


def test_lint_catches_path_concatenation_under_url_like_name():
    bad = 'p = endpoint_path + "/models"\n'
    found = check_source(Path("sample.py"), bad)
    assert any("string concatenation" in v for v in found)
