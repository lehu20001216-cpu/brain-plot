#!/usr/bin/env python3
"""Static Skill-Library contract guard for brain-plot.

Verifies three architectural invariants without importing heavy scientific dependencies:
1. One-way dependency (Skill -> Library): ``brainplot/`` never imports (statically or
   dynamically) or references ``SKILL.md``, ``tests/`` fixtures, or ``brain-plot/evals``.
2. Dual-track sync: root ``SKILL.md`` and ``brain-plot/SKILL.md`` are byte-identical,
   and all referenced ``references/*.md`` guides exist under ``brain-plot/references/``.
3. CLI / Worker / SKILL consistency: documented ``brainplot <subcommand>`` and
   ``python -m brainplot.cli <subcommand>`` entries across ``SKILL.md``,
   ``brain-plot/SKILL.md``, and ``brain-plot/references/*.md`` (both inline backticks
   and fenced shell/unlabeled code blocks) match ``brainplot/cli.py`` and
   ``brainplot/_worker.py``.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

_FORBIDDEN_IMPORT_PREFIXES = (
    "brain-plot",
    "brain_plot",
    "tests",
    "test",
    "evals",
)

_FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SKILL.md reference", re.compile(r"\bSKILL\.md\b")),
    ("tests/ fixture reference", re.compile(r"(?<![A-Za-z0-9_])tests[/\\]+(?:data|baseline_legacy)(?:[/\\]|$|\b)")),
    ("legacy test fixture reference", re.compile(r"brain-plot[/\\]+test(?:[/\\]|$|\b)")),
    ("baseline_legacy fixture reference", re.compile(r"\bbaseline_legacy\b")),
    ("evals reference", re.compile(r"brain-plot[/\\]+evals(?:[/\\]|$|\b)")),
)

_FORBIDDEN_DYNAMIC_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])(?:tests?|brain-plot|evals)[/\\]")

_REF_DOC_RE = re.compile(r"`(?:brain-plot/)?(references/[a-zA-Z0-9_.-]+\.md)`")

_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_INLINE_BACKTICK_RE = re.compile(r"(?<!`)``(?!`)(.+?)(?<!`)``(?!`)|(?<!`)`([^`\n]+)`(?!`)")
_SHELL_SEP_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\S*\s+")
_PYTHON_CLI_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?\s+-m\s+brainplot\.cli(?:\s+|$)")
_BRAINPLOT_CMD_RE = re.compile(r"^brainplot(?:\s+|$)")
_SUBCMD_TOKEN_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]*$")

_SHELL_FENCE_LANGS: frozenset[str] = frozenset({"", "bash", "sh", "shell", "console"})
_DEFAULT_GLOBAL_VALUE_OPTIONS: frozenset[str] = frozenset(
    {
        "--style",
        "--tone",
        "--panel-label-case",
        "--polarity",
    }
)
_FLAG_ONLY_ARGPARSE_ACTIONS: frozenset[str] = frozenset(
    {
        "store_true",
        "store_false",
        "store_const",
        "append_const",
        "count",
        "help",
        "version",
    }
)


def _fold_const_str(node: ast.AST | None) -> str | None:
    """Lightweight static constant folding for string expressions.

    Supports string literals, ``+`` concatenation, constant f-strings, and
    ``sep.join([...])`` / ``sep.join((...))``.
    """
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_const_str(node.left)
        right = _fold_const_str(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            elif isinstance(value, ast.FormattedValue) and value.conversion == -1 and value.format_spec is None:
                folded = _fold_const_str(value.value)
                if folded is None:
                    return None
                parts.append(folded)
            else:
                return None
        return "".join(parts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and not node.keywords
    ):
        sep = _fold_const_str(node.func.value)
        seq = node.args[0]
        if sep is not None and isinstance(seq, (ast.List, ast.Tuple)):
            items: list[str] = []
            for elt in seq.elts:
                folded = _fold_const_str(elt)
                if folded is None:
                    return None
                items.append(folded)
            return sep.join(items)
    return None


def _collect_import_aliases(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(module_aliases, symbol_aliases)`` for resolving dynamic import calls."""
    mod_aliases: dict[str, str] = {
        "importlib": "importlib",
        "runpy": "runpy",
        "builtins": "builtins",
    }
    sym_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".")[0]
                if alias.asname:
                    mod_aliases[asname] = alias.name
                else:
                    mod_aliases[asname] = asname
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                asname = alias.asname or alias.name
                sym_aliases[asname] = f"{node.module}.{alias.name}"
    return mod_aliases, sym_aliases


def _resolve_dotted_callee(
    func: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
) -> str | None:
    """Resolve an ``ast.Call.func`` to its canonical dotted name when possible."""
    if isinstance(func, ast.Name):
        return sym_aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        parts: list[str] = [func.attr]
        cur = func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            root = cur.id
            resolved_root = sym_aliases.get(root) or mod_aliases.get(root, root)
            parts.append(resolved_root)
            return ".".join(reversed(parts))
    return None


def _get_call_arg(call: ast.Call, index: int, kw_name: str) -> ast.AST | None:
    """Return positional argument ``index`` or keyword argument ``kw_name`` if present."""
    if index < len(call.args):
        return call.args[index]
    for kw in call.keywords:
        if kw.arg == kw_name:
            return kw.value
    return None


def _is_forbidden_module_target(target: str) -> bool:
    stripped = target.strip()
    if not stripped:
        return False
    top = stripped.lstrip(".").split(".")[0]
    return top in _FORBIDDEN_IMPORT_PREFIXES


def _check_text_patterns(text: str) -> list[str]:
    """Return labels of all forbidden text patterns matched in ``text``."""
    matched: list[str] = []
    for label, pattern in _FORBIDDEN_TEXT_PATTERNS:
        if pattern.search(text):
            matched.append(label)
    return matched


def check_library_reverse_references(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Inspect all Python files under ``brainplot/`` for forbidden Skill/test references."""
    root = Path(repo_root).resolve()
    pkg_dir = root / "brainplot"
    if not pkg_dir.is_dir():
        return [f"Missing package directory: {pkg_dir}"]

    errors: list[str] = []
    for py_path in sorted(pkg_dir.rglob("*.py")):
        rel = py_path.relative_to(root).as_posix()
        try:
            source = py_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"{rel}: failed to read file ({exc})")
            continue

        # 1. AST static + dynamic import & folded-string inspection
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: syntax error during AST parse ({exc.msg})")
            continue

        mod_aliases, sym_aliases = _collect_import_aliases(tree)
        seen_text_violations: set[tuple[int, str]] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in _FORBIDDEN_IMPORT_PREFIXES:
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden import {alias.name!r} (library must not depend on Skill/tests)"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in _FORBIDDEN_IMPORT_PREFIXES:
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden import from {node.module!r} "
                            "(library must not depend on Skill/tests)"
                        )
            elif isinstance(node, ast.Call):
                callee = _resolve_dotted_callee(node.func, mod_aliases, sym_aliases)
                if callee in {"importlib.import_module", "__import__", "builtins.__import__", "runpy.run_module"}:
                    name_kw = "mod_name" if callee == "runpy.run_module" else "name"
                    name_val = _fold_const_str(_get_call_arg(node, 0, name_kw))
                    if name_val is not None and _is_forbidden_module_target(name_val):
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden dynamic import via {callee}({name_val!r}) "
                            "(library must not depend on Skill/tests)"
                        )
                    if callee == "importlib.import_module":
                        pkg_val = _fold_const_str(_get_call_arg(node, 1, "package"))
                        if pkg_val is not None and _is_forbidden_module_target(pkg_val):
                            errors.append(
                                f"{rel}:{node.lineno}: forbidden dynamic import package via {callee}(package={pkg_val!r}) "
                                "(library must not depend on Skill/tests)"
                            )
                elif callee == "importlib.util.spec_from_file_location":
                    name_val = _fold_const_str(_get_call_arg(node, 0, "name"))
                    if name_val is not None and _is_forbidden_module_target(name_val):
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden dynamic import via {callee}({name_val!r}) "
                            "(library must not depend on Skill/tests)"
                        )
                    loc_val = _fold_const_str(_get_call_arg(node, 1, "location"))
                    if loc_val is not None:
                        matched_labels = _check_text_patterns(loc_val)
                        if not matched_labels and _FORBIDDEN_DYNAMIC_PATH_RE.search(loc_val):
                            matched_labels = ["forbidden module path"]
                        for label in matched_labels:
                            key = (node.lineno, label)
                            if key not in seen_text_violations:
                                seen_text_violations.add(key)
                                errors.append(
                                    f"{rel}:{node.lineno}: forbidden dynamic import path ({label}) via {callee}: {loc_val!r}"
                                )

            # Check folded string expressions (catches adjacent/multiline/escaped literals,
            # `"SKILL" + ".md"`, f-strings, and `"".join([...])`)
            if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
                folded = _fold_const_str(node)
                if folded is not None:
                    for label in _check_text_patterns(folded):
                        key = (node.lineno, label)
                        if key not in seen_text_violations:
                            seen_text_violations.add(key)
                            errors.append(f"{rel}:{node.lineno}: forbidden {label} (folded string): {folded!r}")

        # 2. Line-level text/string/comment inspection
        for lineno, line in enumerate(source.splitlines(), start=1):
            for label in _check_text_patterns(line):
                key = (lineno, label)
                if key not in seen_text_violations:
                    seen_text_violations.add(key)
                    errors.append(f"{rel}:{lineno}: forbidden {label}: {line.strip()!r}")

    return errors


def check_skill_mirror_and_references(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Verify root ``SKILL.md`` <-> ``brain-plot/SKILL.md`` sync and referenced docs."""
    root = Path(repo_root).resolve()
    root_skill = root / "SKILL.md"
    mirror_skill = root / "brain-plot" / "SKILL.md"
    errors: list[str] = []

    if not root_skill.is_file():
        errors.append(f"Missing root skill file: {root_skill}")
    if not mirror_skill.is_file():
        errors.append(f"Missing mirror skill file: {mirror_skill}")
    if errors:
        return errors

    root_bytes = root_skill.read_bytes()
    mirror_bytes = mirror_skill.read_bytes()
    if root_bytes != mirror_bytes:
        errors.append("Root SKILL.md and brain-plot/SKILL.md are out of sync. Run 'python scripts/sync_skill_docs.py'.")

    text = root_bytes.decode("utf-8")
    for ref_rel in sorted(set(_REF_DOC_RE.findall(text))):
        ref_path = root / "brain-plot" / ref_rel
        if not ref_path.is_file():
            errors.append(f"SKILL.md references missing guide: brain-plot/{ref_rel}")

    return errors


def _iter_inline_code_spans(line: str) -> list[str]:
    """Return single- and double-backtick inline code spans from a Markdown line."""
    return [m.group(1) if m.group(1) is not None else m.group(2) for m in _INLINE_BACKTICK_RE.finditer(line)]


def _extract_subcommands_from_command_snippet(
    snippet: str,
    *,
    global_value_options: frozenset[str] = _DEFAULT_GLOBAL_VALUE_OPTIONS,
) -> set[str]:
    """Extract CLI subcommand names from a single inline code span or shell line."""
    found: set[str] = set()
    stripped = snippet.strip()
    if not stripped or stripped.startswith("#"):
        return found

    for segment in _SHELL_SEP_RE.split(stripped):
        seg = segment.strip()
        if not seg or seg.startswith("#"):
            continue
        # Strip shell prompt prefix (`$ `) if present
        if seg.startswith("$ "):
            seg = seg[2:].lstrip()
        # Strip leading environment variable assignments (`FOO=bar ...`)
        while True:
            m_env = _ENV_ASSIGN_RE.match(seg)
            if not m_env:
                break
            seg = seg[m_env.end() :].lstrip()

        rest: str | None = None
        m_py = _PYTHON_CLI_RE.match(seg)
        if m_py:
            rest = seg[m_py.end() :].lstrip()
        else:
            m_bp = _BRAINPLOT_CMD_RE.match(seg)
            if m_bp:
                rest = seg[m_bp.end() :].lstrip()

        if not rest:
            continue

        tokens = rest.split()
        idx = 0
        # Skip leading global CLI flags/options before the subcommand
        # (e.g. `--accessible`, `--style=brain-paper`, `--style brain-paper`)
        while idx < len(tokens) and tokens[idx].startswith("-"):
            opt = tokens[idx]
            idx += 1
            if "=" not in opt and opt in global_value_options:
                idx += 1
        if idx >= len(tokens):
            continue

        raw_token = tokens[idx]
        # Ignore comments and explicit placeholders such as `<subcommand>` or `<inspect|validate|plot>`
        if raw_token.startswith("#") or "<" in raw_token or ">" in raw_token:
            continue
        # Strip trailing punctuation that occasionally appears in docs
        token = raw_token.rstrip(",;:")
        if _SUBCMD_TOKEN_RE.match(token):
            found.add(token)

    return found


def extract_documented_cli_subcommands(
    markdown_text: str,
    *,
    global_value_options: frozenset[str] = _DEFAULT_GLOBAL_VALUE_OPTIONS,
) -> set[str]:
    """Extract ``brainplot <subcmd>`` and ``python -m brainplot.cli <subcmd>`` from Markdown.

    Uses a line-based state machine to scan both inline single/double-backtick code spans and
    fenced code blocks (``bash``, ``sh``, ``shell``, ``console``, and unlabeled fences).
    """
    commands: set[str] = set()
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_active = False

    for line in markdown_text.splitlines():
        if not in_fence:
            m_open = _FENCE_OPEN_RE.match(line)
            if m_open:
                marker = m_open.group(1)
                info = m_open.group(2).strip()
                # Inline triple backticks on a single line are not a fenced block
                if marker[0] == "`" and "`" in info:
                    for span in _iter_inline_code_spans(line):
                        commands.update(
                            _extract_subcommands_from_command_snippet(
                                span,
                                global_value_options=global_value_options,
                            )
                        )
                    continue
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                lang = info.split()[0].lower() if info else ""
                fence_active = lang in _SHELL_FENCE_LANGS
                continue

            for span in _iter_inline_code_spans(line):
                commands.update(
                    _extract_subcommands_from_command_snippet(
                        span,
                        global_value_options=global_value_options,
                    )
                )
        else:
            stripped = line.strip()
            if stripped and set(stripped) == {fence_char} and len(stripped) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_active = False
                continue
            if fence_active:
                commands.update(
                    _extract_subcommands_from_command_snippet(
                        line,
                        global_value_options=global_value_options,
                    )
                )

    return commands


def _extract_dict_string_items(tree: ast.AST, target_name: str) -> dict[str, str]:
    """Extract top-level string-keyed dict literal assigned to ``target_name``."""
    for node in getattr(tree, "body", []):
        value = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets):
                value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == target_name:
                value = node.value
        if isinstance(value, ast.Dict):
            out: dict[str, str] = {}
            for k, v in zip(value.keys, value.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        out[k.value] = v.value
                    else:
                        out[k.value] = ""
            return out
    return {}


def _extract_cli_global_value_options(tree: ast.AST) -> frozenset[str]:
    """Extract value-taking global options registered on the top-level parser in ``brainplot/cli.py``."""
    opts: set[str] = set()
    for node in getattr(tree, "body", []):
        if not isinstance(node, ast.FunctionDef) or node.name not in {"_add_style_arguments", "_build_parser"}:
            continue
        for subnode in ast.walk(node):
            if (
                isinstance(subnode, ast.Call)
                and isinstance(subnode.func, ast.Attribute)
                and subnode.func.attr == "add_argument"
                and isinstance(subnode.func.value, ast.Name)
                and subnode.func.value.id == "parser"
            ):
                action_val: str | None = None
                for kw in subnode.keywords:
                    if kw.arg == "action" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        action_val = kw.value.value
                if action_val in _FLAG_ONLY_ARGPARSE_ACTIONS:
                    continue
                for arg in subnode.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                        opts.add(arg.value)
    return frozenset(opts) if opts else _DEFAULT_GLOBAL_VALUE_OPTIONS


def _extract_cli_subcommands(cli_path: Path) -> tuple[set[str], dict[str, str], frozenset[str]]:
    """Read ``brainplot/cli.py`` via AST to return ``(all_subcommands, spec_operations, global_value_options)``."""
    tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    spec_ops = _extract_dict_string_items(tree, "_SPEC_OPERATIONS")
    subcommands = set(spec_ops.keys())

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_parser":
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                subcommands.add(node.args[0].value)

    global_value_options = _extract_cli_global_value_options(tree)
    return subcommands, spec_ops, global_value_options


def _extract_worker_plots(worker_path: Path) -> set[str]:
    """Read ``brainplot/_worker.py`` via AST to return keys of ``_PLOTS``."""
    tree = ast.parse(worker_path.read_text(encoding="utf-8"), filename=str(worker_path))
    return set(_extract_dict_string_items(tree, "_PLOTS").keys())


def check_cli_worker_skill_consistency(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Verify CLI subcommands, worker plot operations, SKILL.md, and references/*.md match."""
    root = Path(repo_root).resolve()
    cli_path = root / "brainplot" / "cli.py"
    worker_path = root / "brainplot" / "_worker.py"
    skill_path = root / "SKILL.md"
    mirror_skill_path = root / "brain-plot" / "SKILL.md"
    refs_dir = root / "brain-plot" / "references"
    errors: list[str] = []

    for required in (cli_path, worker_path, skill_path):
        if not required.is_file():
            errors.append(f"Missing required file for consistency check: {required}")
    if errors:
        return errors

    cli_subcommands, spec_ops, global_value_options = _extract_cli_subcommands(cli_path)
    worker_plots = _extract_worker_plots(worker_path)

    for cmd_name, op_name in sorted(spec_ops.items()):
        if op_name not in worker_plots:
            errors.append(
                f"CLI subcommand {cmd_name!r} maps to worker operation {op_name!r}, "
                "which is missing from brainplot/_worker.py::_PLOTS"
            )

    skill_text = skill_path.read_text(encoding="utf-8")
    documented_in_skill = extract_documented_cli_subcommands(
        skill_text,
        global_value_options=global_value_options,
    )

    unknown_in_skill = sorted(documented_in_skill - cli_subcommands)
    if unknown_in_skill:
        errors.append(
            f"SKILL.md documents unknown CLI subcommand(s) not in brainplot/cli.py: {', '.join(unknown_in_skill)}"
        )

    missing_in_skill = sorted(cli_subcommands - documented_in_skill)
    if missing_in_skill:
        errors.append(f"brainplot/cli.py defines subcommand(s) missing from SKILL.md: {', '.join(missing_in_skill)}")

    # Scan mirror SKILL.md (if distinct or present) and all reference guides for unknown subcommands
    extra_docs: list[Path] = []
    if mirror_skill_path.is_file():
        extra_docs.append(mirror_skill_path)
    if refs_dir.is_dir():
        extra_docs.extend(sorted(refs_dir.glob("*.md")))

    for doc_path in extra_docs:
        doc_rel = doc_path.relative_to(root).as_posix()
        doc_cmds = extract_documented_cli_subcommands(
            doc_path.read_text(encoding="utf-8"),
            global_value_options=global_value_options,
        )
        unknown_in_doc = sorted(doc_cmds - cli_subcommands)
        if unknown_in_doc:
            errors.append(
                f"{doc_rel} documents unknown CLI subcommand(s) not in brainplot/cli.py: {', '.join(unknown_in_doc)}"
            )

    return errors


def check_contract(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Run all Skill-Library static contract checks and return a list of violations."""
    errors: list[str] = []
    errors.extend(check_library_reverse_references(repo_root))
    errors.extend(check_skill_mirror_and_references(repo_root))
    errors.extend(check_cli_worker_skill_consistency(repo_root))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static Skill-Library contract guard for brain-plot.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    args = parser.parse_args(argv)

    errors = check_contract(args.repo_root)
    if errors:
        print(f"FAIL: {len(errors)} Skill-Library contract violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("OK: Skill-Library static contract passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
