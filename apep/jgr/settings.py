"""Read and write settings as TOML. Python reads TOML itself (3.11 and later) but has no writer, so a small one is here."""

import json
import tomllib
from pathlib import Path


def load(path) -> dict:
    return tomllib.loads(Path(path).read_text())


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        if v and isinstance(v[0], dict):
            return "[\n" + "".join(f"  {_value(x)},\n" for x in v) + "]"
        return "[" + ", ".join(map(_value, v)) + "]"
    raise TypeError(f"no TOML form for {type(v).__name__}")


def dumps(d: dict, name: str = "") -> str:
    """Plain values first, then one [table] for each dictionary."""
    own = "".join(f"{k} = {_value(v)}\n" for k, v in d.items() if not isinstance(v, dict))
    parts = [f"[{name}]\n{own}" if name else own] if own else []
    parts += [dumps(v, f"{name}.{k}" if name else k) for k, v in d.items() if isinstance(v, dict)]
    return "\n".join(parts)


def save(d: dict, path) -> None:
    text = dumps(d)
    assert tomllib.loads(text) == json.loads(json.dumps(d)), "the settings would not be read back the same"
    Path(path).write_text(text)
