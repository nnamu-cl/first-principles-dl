"""Turn the reference implementation into learner stubs.

Every block
    # >>> SOLUTION: <hint>
    ...code...
    # <<< SOLUTION
becomes
    # TODO(learner): <hint>
    raise NotImplementedError("<file>:<func> - <hint>")
Usage: python tools/make_stubs.py <src_root> <dst_root>
"""
import re
import shutil
import sys
from pathlib import Path

START = re.compile(r"^(\s*)# >>> SOLUTION:?\s*(.*)$")
END = re.compile(r"^\s*# <<< SOLUTION\s*$")


def stub_text(text: str, fname: str) -> tuple[str, int]:
    out, n, in_block, stack = [], 0, False, []  # stack of (indent, def name)
    for line in text.splitlines(keepends=True):
        m_def = re.match(r"^(\s*)(?:def|class) (\w+)", line)
        if m_def and not in_block:
            ind = len(m_def.group(1))
            stack = [(i, nm) for i, nm in stack if i < ind] + [(ind, m_def.group(2))]
        func = ".".join(nm for _, nm in stack) or "?"
        m = START.match(line)
        if m:
            indent, hint = m.group(1), m.group(2).strip() or "implement me"
            out.append(f"{indent}# TODO(learner): {hint}\n")
            safe = hint.replace('"', "'")
            out.append(f'{indent}raise NotImplementedError("{fname}:{func} - {safe}")\n')
            in_block, n = True, n + 1
            continue
        if END.match(line):
            in_block = False
            continue
        if not in_block:
            out.append(line)
    assert not in_block, f"unterminated SOLUTION block in {fname}"
    return "".join(out), n


def main(src: str, dst: str):
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "runs", "data", ".pytest_cache"))
    total = 0
    for f in (dst / "src").rglob("*.py"):
        text, n = stub_text(f.read_text(), f.name)
        if n:
            f.write_text(text)
            total += n
            print(f"{f.relative_to(dst)}: {n} stub(s)")
    print(f"total stubs: {total}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
