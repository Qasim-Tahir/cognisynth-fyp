"""The runtime image must contain the local modules its v2 entry points import."""

import ast
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY = {"richy.py", "kg.py", "summarize.py", "qa_engine.py"}


def runtime_modules():
    pending = ["server.js", "richy_v2.py", "kg_v2.py", "summarize_v2.py", "qa_engine_v2.py"]
    required = set()
    while pending:
        name = pending.pop()
        if name in required:
            continue
        required.add(name)
        text = (ROOT / name).read_text(encoding="utf-8")
        if name.endswith(".js"):
            children = [m + ".js" for m in re.findall(r"require\(['\"]\./([\w_]+)['\"]\)", text)]
            children += re.findall(r"['\"]([\w_]+\.py)['\"]", text)
        else:
            children = []
            for node in ast.walk(ast.parse(text)):
                modules = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                )
                for module in modules:
                    child = module.replace(".", "/") + ".py"
                    if (ROOT / child).is_file():
                        children.append(child)
                        if "/" in child:
                            children.append(child.rsplit("/", 1)[0] + "/__init__.py")
        pending.extend(c for c in children if c not in LEGACY and (ROOT / c).is_file())
    return required


def test_v2_runtime_dependency_closure_is_copied_and_allowed():
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    copied = set()
    for line in dockerfile.splitlines():
        if not line.startswith("COPY ") or "--from=" in line:
            continue
        parts = [part for part in shlex.split(line)[1:] if not part.startswith("--")]
        destination = parts[-1].removeprefix("./").strip("/")
        copied.update((destination + "/" if destination else "") + Path(source).name for source in parts[:-1])
    allowed = {line[1:] for line in (ROOT / ".dockerignore").read_text().splitlines() if line.startswith("!")}
    required = runtime_modules()
    assert required <= copied, f"Docker runtime is missing modules: {sorted(required - copied)}"
    assert required <= allowed, f"Docker context excludes modules: {sorted(required - allowed)}"
    assert not {".env", "models/", "data/"} & allowed
