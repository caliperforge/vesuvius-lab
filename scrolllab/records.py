import dataclasses
import json
import typing
from dataclasses import dataclass


@dataclass(frozen=True)
class Run:
    model: str
    checkpoint: str | list
    commit: str | list
    input_hash: str | list
    options: dict
    seconds: int | float
    cost: int | float | None
    note: str | None = None


BOARD = {"villa_commit": "commit", "wall_seconds": "seconds", "cost_usd": "cost"}


def check(path, record):
    fields, types = dataclasses.fields(Run), typing.get_type_hints(Run)
    for key in record.keys() - types.keys():
        raise ValueError(f"{path} holds {key}, not a Run field")
    for f in fields:
        if f.name not in record:
            if f.default is dataclasses.MISSING:
                raise ValueError(f"{path} lacks {f.name}")
        elif not isinstance(record[f.name], types[f.name]):
            raise ValueError(f"{path} holds {f.name} as {type(record[f.name]).__name__}, not {types[f.name]}")
    return record


def write_run(path, record):
    path.write_text(json.dumps(check(path, record), indent=2))


def read_run(path):
    return check(path, json.loads(path.read_text()))


def from_board(record):
    kept = {"model": "villa hybrid_3d2d", "checkpoint": record["checkpoint"], "input_hash": record["input_hash"]}
    options = {k: v for k, v in record.items() if k not in kept and k not in BOARD}
    return kept | {new: record[old] for old, new in BOARD.items()} | {"options": options}


def to_board(run):
    return run["options"] | {old: run[new] for old, new in BOARD.items()}
