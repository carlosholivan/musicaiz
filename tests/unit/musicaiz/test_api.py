"""The public API cannot lose anything in a minor version. See ``docs/source/stability.md``.

New names and new parameters are welcome, but they have to be in ``api.txt``. To write it again:

    python tests/unit/musicaiz/test_api.py --write
"""

import dataclasses
import inspect
import sys
import warnings
from importlib import import_module
from pathlib import Path

FILE = Path(__file__).parent / "api.txt"
MODULES = (
    "", ".algorithms", ".audio", ".converters", ".datasets", ".features", ".harmony", ".io", ".plotters", ".rhythm",
    ".performance", ".structure", ".tokenizers",
)
# modules without __all__
OTHERS = {
    ".batch": ("load_many",), ".evaluation": ("evaluate", "compare", "describe", "Report", "Result"),
    ".features": ("Segment", "Segmentation"), ".loaders": ("Musa", "load"),
}


def parameters(function):
    """Each parameter, with its default value if it is simple."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return []
    found = []
    for name, p in signature.parameters.items():
        if name in ("self", "cls") or name.startswith("_"):
            continue
        mark = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "")
        simple = p.default is None or isinstance(p.default, (bool, int, float, str))
        found.append(mark + name + ("" if p.default is p.empty else f"={p.default!r}" if simple else "=..."))
    return found


def public_api():
    """Lines such as ``musicaiz.loaders.Musa.key(method='temperley')``."""
    lines = set()
    names = {module: () for module in MODULES}
    for module, others in OTHERS.items():
        names[module] = others
    for module, others in names.items():
        loaded = import_module(f"musicaiz{module}")
        for name in {*getattr(loaded, "__all__", ()), *others}:
            thing, path = getattr(loaded, name), f"musicaiz{module}.{name}"
            if not callable(thing):
                lines.add(path)
                continue
            is_enum = isinstance(thing, type) and hasattr(thing, "__members__")
            lines.add(path if is_enum else f"{path}({', '.join(parameters(thing))})")
            if not isinstance(thing, type):
                continue
            for base in thing.__mro__:
                if not base.__module__.startswith("musicaiz"):
                    continue
                for member, value in vars(base).items():
                    if member.startswith("_"):
                        continue
                    function = getattr(value, "__func__", value)
                    lines.add(f"{path}.{member}" + (
                        f"({', '.join(parameters(function))})" if inspect.isfunction(function) else ""))
            if dataclasses.is_dataclass(thing):
                lines.update(f"{path}.{field.name}" for field in dataclasses.fields(thing) if field.name[0] != "_")
    return sorted(lines)


def split(line):
    name, _, rest = line.partition("(")
    return name, rest[:-1].split(", ") if rest[:-1] else []


def test_nothing_is_lost():
    current = dict(map(split, public_api()))
    for name, old in map(split, FILE.read_text().splitlines()):
        assert name in current, f"{name} is not there any more"
        # the parameters keep their order and their default values, and the new ones go after them
        fixed = [p for p in old if p[0] != "*"]
        assert current[name][:len(fixed)] == fixed and set(old) <= set(current[name]), f"{name} was {old}, now {current[name]}"
        new = [p for p in current[name] if p not in old]
        assert all("=" in p or p.startswith("*") for p in new), f"{name} asks for something new: {new}"


def test_what_is_new_is_written():
    assert public_api() == FILE.read_text().splitlines(), "run: python tests/unit/musicaiz/test_api.py --write"


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if "--write" in sys.argv:
        FILE.write_text("\n".join(public_api()) + "\n")
