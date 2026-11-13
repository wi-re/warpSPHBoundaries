"""Inventory public exports and static Python imports without loading the library.

Example: python scripts/validation/audit_interfaces.py --consumer ../warpSPH \
    --output /tmp/boundary-interfaces.json

Imports are evidence of dependencies, not executed calls or proof of dead code.
Conditional/function-local imports are included; strings, notebooks and generated
code outside the scanned trees are not interpreted.
"""
import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path


PACKAGE = "warpSPHBoundaries"
ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = {".git", ".tmp", ".venv", "__pycache__", "archives", "build", "dist"}


def public_exports(path):
    """Read literal export declarations, including the lazy package registries."""
    declarations = {}

    def literal(node):
        if isinstance(node, ast.Name) and node.id in declarations:
            return declarations[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left) + literal(node.right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("list", "sorted") and len(node.args) == 1 and not node.keywords):
            value = literal(node.args[0])
            return sorted(value) if node.func.id == "sorted" else list(value)
        return ast.literal_eval(node)

    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                value = literal(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    declarations[target.id] = value
    exports = declarations.get("__all__", declarations.get("_EXPORTS", []))
    return sorted(exports)


def imports(base, repository, group, *, internal=False):
    rows = []
    for path in sorted(base.rglob("*.py")):
        if EXCLUDED.intersection(path.relative_to(base).parts):
            continue
        # Parse failures are fatal: an incomplete census must not look complete.
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            candidates = []
            if isinstance(node, ast.Import):
                candidates = [(alias.name, []) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    if not internal:
                        continue
                    parts = [PACKAGE, *path.relative_to(base).parts[:-1]]
                    module = ".".join(parts[:len(parts) - node.level + 1]
                                      + ([module] if module else []))
                candidates = [(module, [alias.name for alias in node.names])]
            for module, names in candidates:
                if module == PACKAGE or module.startswith(PACKAGE + "."):
                    rows.append(dict(group=group, file=str(path.relative_to(repository)),
                                     line=node.lineno, module=module, names=names))
    return rows


def audit(consumers):
    package = ROOT / "src" / PACKAGE
    exports = {}
    for folder in ("", "fluxbridge", "reference", "edge", "scene", "native", "curvbound", "mesh3d"):
        exports[PACKAGE + ("." + folder if folder else "")] = public_exports(
            package / folder / "__init__.py")
    rows = imports(package, ROOT, "library", internal=True)
    for folder in ("tests", "scripts", "notebooks"):
        rows.extend(imports(ROOT / folder, ROOT, folder))
    for consumer in consumers:
        for folder in ("src", "python", "tests", "scripts", "examples"):
            rows.extend(imports(consumer / folder, consumer, consumer.name + "/" + folder))
    counts = defaultdict(lambda: defaultdict(set))
    for row in rows:
        family = row["module"].removeprefix(PACKAGE).lstrip(".").split(".")[0] or "(root)"
        counts[row["group"]][family].add(row["file"])
    return dict(
        scope=dict(library=str(ROOT), consumers=[str(p) for p in consumers],
                   measure="unique files with static imports per family; groups can overlap",
                   excluded_directories=sorted(EXCLUDED)),
        exports=exports,
        canonical_frontend=PACKAGE + ".fluxbridge",
        legacy_policy="legacy/README.md",
        importing_files={group: {family: len(files) for family, files in sorted(families.items())}
                         for group, families in sorted(counts.items())},
        imports=sorted(rows, key=lambda row: (row["group"], row["file"], row["line"], row["module"])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consumer", action="append", type=Path, default=[],
                        help="consumer repository root; repeat for multiple checkouts")
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    consumers = [path.resolve() for path in args.consumer]
    for path in consumers:
        if not any((path / folder).is_dir() for folder in ("src", "python")):
            parser.error(f"consumer must contain a src or python directory: {path}")
    result = audit(consumers)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
        print(json.dumps(result["importing_files"], indent=2))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
