"""Generate C++ column indices in the order expected by the trained models."""

import json
from pathlib import Path


def columns(namespace, enum, names, count, fields):
    if len(set(fields)) != len(fields) or not all(f.isidentifier() for f in fields):
        raise ValueError(f"Invalid columns in {namespace}")
    indices = ",\n    ".join(fields)
    labels = ",\n    ".join(map(json.dumps, fields))
    return f"""
namespace {namespace} {{
enum {enum} {{
    {indices},
    {count}
}};
inline constexpr const char *{names}[] = {{
    {labels}
}};
}}
"""


if __name__ == "__main__":
    config = json.loads(Path("models/config.json").read_text())
    base = columns("rec", "Feature", "names", "NF", config["features"])
    extra = columns("extended", "Field", "extra_names", "COUNT", config["extra"])
    Path("work/schema.hpp").write_text("#pragma once\n" + base + extra)
