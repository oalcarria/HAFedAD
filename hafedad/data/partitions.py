"""Client partitions: which variables each client observes and which part of the normal period it owns.

Structural partitions (process / functional) give every client a different variable subset
over the whole training period. The temporal partition gives every client all variables over
a different, consecutive time interval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClientSpec:
    name: str
    columns: tuple[int, ...]  # indices into DataBundle.columns
    train_range: tuple[int, int] | None = None  # [start, end) in the concatenated training series


def _groups_to_clients(columns: list[str], key_fn) -> list[ClientSpec]:
    groups: dict[str, list[int]] = {}
    for i, col in enumerate(columns):
        key = key_fn(col)
        if key is not None:
            groups.setdefault(key, []).append(i)
    return [ClientSpec(name=k, columns=tuple(v)) for k, v in sorted(groups.items())]


# --------------------------------------------------------------------------- SWaT
# Six physical processes P1-P6 (first digit of the tag number); sensors vs actuators by tag prefix.

def _swat_process(col: str) -> str | None:
    digits = "".join(c for c in col if c.isdigit())
    return f"P{digits[0]}" if len(digits) >= 3 else None


SWAT_SENSOR_PREFIXES = ("FIT", "LIT", "AIT", "PIT", "DPIT")
SWAT_ACTUATOR_PREFIXES = ("MV", "P", "UV")


def _swat_function(col: str) -> str | None:
    name = col.upper()
    if name.startswith(SWAT_SENSOR_PREFIXES):  # checked first: PIT/DPIT also start with "P"
        return "sensors"
    if name.startswith(SWAT_ACTUATOR_PREFIXES):
        return "actuators"
    return None


# --------------------------------------------------------------------------- HAI 21.03
# Four processes encoded in the tag prefix: P1 boiler, P2 turbine, P3 water treatment, P4 HIL simulation.

def _hai_process(col: str) -> str | None:
    prefix = col.split("_", 1)[0]
    return prefix if prefix in {"P1", "P2", "P3", "P4"} else None


# --------------------------------------------------------------------------- BATADAL (C-Town)
# One client per pumping station / actuated valve, derived from the C-Town EPANET model
# (CTOWN.INP): each station holds its pumps (flow + status), the suction/discharge pressure
# junctions of those pumps, and the tank(s) whose level drives their control rules.
# T6 has no control rule; it is assigned to station S3, whose pumps (PU6/PU7) feed the T4/T6
# area (the official attack list reports a T6 overflow caused by a forged T4 signal).
BATADAL_STATIONS = {
    "S1": ["L_T1", "F_PU1", "S_PU1", "F_PU2", "S_PU2", "F_PU3", "S_PU3", "P_J280", "P_J269"],
    "V2": ["L_T2", "F_V2", "S_V2", "P_J14", "P_J422"],
    "S2": ["L_T3", "F_PU4", "S_PU4", "F_PU5", "S_PU5", "P_J300", "P_J256"],
    "S3": ["L_T4", "L_T6", "F_PU6", "S_PU6", "F_PU7", "S_PU7", "P_J289", "P_J415"],
    "S4": ["L_T5", "F_PU8", "S_PU8", "F_PU9", "S_PU9", "P_J302", "P_J306"],
    "S5": ["L_T7", "F_PU10", "S_PU10", "F_PU11", "S_PU11", "P_J307", "P_J317"],
}
_BATADAL_STATION_OF = {var: st for st, variables in BATADAL_STATIONS.items() for var in variables}


def _batadal_station(col: str) -> str | None:
    return _BATADAL_STATION_OF.get(col)


def _batadal_function(col: str) -> str | None:
    if col.startswith("S_"):  # pump / valve status = control actions
        return "actuators"
    if col.startswith(("L_", "F_", "P_")):  # tank levels, flows, pressures = plant state
        return "sensors"
    return None


STRUCTURAL_PARTITIONS = {
    ("swat", "process"): _swat_process,
    ("swat", "functional"): _swat_function,
    ("hai", "process"): _hai_process,
    ("batadal", "process"): _batadal_station,
    ("batadal", "functional"): _batadal_function,
}


def structural_partition(dataset: str, partition: str, columns: list[str]) -> list[ClientSpec]:
    try:
        key_fn = STRUCTURAL_PARTITIONS[(dataset, partition)]
    except KeyError as exc:
        raise ValueError(f"no {partition!r} partition defined for dataset {dataset!r}") from exc
    clients = _groups_to_clients(columns, key_fn)
    assigned = sum(len(c.columns) for c in clients)
    if assigned != len(columns):
        missing = sorted(set(range(len(columns))) - {i for c in clients for i in c.columns})
        raise ValueError(f"{dataset}/{partition}: unassigned variables {[columns[i] for i in missing]}")
    return clients


def temporal_partition(n_columns: int, n_train_steps: int, n_clients: int) -> list[ClientSpec]:
    """K clients observing all variables over consecutive, non-overlapping time intervals."""
    bounds = np.linspace(0, n_train_steps, n_clients + 1).astype(int)
    cols = tuple(range(n_columns))
    return [
        ClientSpec(name=f"T{k + 1}", columns=cols, train_range=(int(bounds[k]), int(bounds[k + 1])))
        for k in range(n_clients)
    ]


def make_partition(dataset: str, partition: str, columns: list[str], n_train_steps: int, n_clients: int = 4):
    if partition == "temporal":
        return temporal_partition(len(columns), n_train_steps, n_clients)
    return structural_partition(dataset, partition, columns)


def describe(clients: list[ClientSpec], columns: list[str]) -> str:
    return "\n".join(f"{c.name} ({len(c.columns)}): {', '.join(columns[i] for i in c.columns)}" for c in clients)
