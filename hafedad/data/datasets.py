"""Dataset loaders.

Every loader returns a :class:`DataBundle` holding lists of contiguous segments
(recordings), so that windows never cross a gap between files:

* ``train``: normal operation used for training;
* ``val``: the last ``val_fraction`` of normal operation, held out for thresholds,
  unsupervised model selection and convergence curves;
* ``test`` / ``test_labels``: evaluation data. Attack labels are used only for evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DataBundle:
    name: str
    columns: list[str]
    train: list[np.ndarray]  # segments of shape [T_i, D]
    val: list[np.ndarray]
    test: list[np.ndarray]
    test_labels: list[np.ndarray]  # segments of shape [T_i], 1 = attack
    period_seconds: float  # sampling period, used to express detection delays in seconds
    default_win: int  # window length (in samples) used for this dataset

    @property
    def n_train_steps(self) -> int:
        return sum(len(s) for s in self.train)


class Standardizer:
    """z-score fitted on normal training data.

    Variables that are constant during normal training are centred but not scaled.
    Dividing them by a tiny epsilon (as in ``(x - mean) / (std + 1e-6)``) turns any
    change in the test period into values of order 1e6 that dominate every
    reconstruction-based score.
    """

    def __init__(self, min_std: float = 1e-6):
        self.min_std = min_std

    def fit(self, segments: list[np.ndarray]) -> "Standardizer":
        x = np.concatenate(segments, axis=0)
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.constant_ = std < self.min_std
        self.scale_ = np.where(self.constant_, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean_) / self.scale_).astype(np.float32)


def split_normal(segments: list[np.ndarray], val_fraction: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Hold out the last ``val_fraction`` of the normal period (in time order) as validation."""
    n_val = int(round(sum(len(s) for s in segments) * val_fraction))
    train, val = list(segments), []
    while n_val > 0:
        last = train.pop()
        if len(last) > n_val:
            train.append(last[: len(last) - n_val])
            val.insert(0, last[len(last) - n_val :])
            n_val = 0
        else:
            val.insert(0, last)
            n_val -= len(last)
    return train, val


def build_bundle(
    name: str,
    columns: list[str],
    normal: list[np.ndarray],
    test: list[np.ndarray],
    labels: list[np.ndarray],
    val_fraction: float,
    period_seconds: float,
    default_win: int,
) -> DataBundle:
    train, val = split_normal(normal, val_fraction)
    scaler = Standardizer().fit(train)
    return DataBundle(
        name=name,
        columns=list(columns),
        train=[scaler.transform(s) for s in train],
        val=[scaler.transform(s) for s in val],
        test=[scaler.transform(s) for s in test],
        test_labels=[np.asarray(y, dtype=np.int8) for y in labels],
        period_seconds=period_seconds,
        default_win=default_win,
    )


def _numeric(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return df[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(np.float64)


# --------------------------------------------------------------------------- SWaT

SWAT_LABEL = "Normal/Attack"


SWAT_STARTUP_SECONDS = 21_600  # the plant was still stabilising during the first hours of the normal run


def load_swat(data_dir: str | Path, val_fraction: float = 0.15) -> DataBundle:
    """SWaT (Dec 2015, v0), from the cleaned CSVs written by ``scripts/preprocess_swat.py``. 1 Hz.

    The first six hours of the normal run are a start-up transient (variable means several standard
    deviations away from the rest of the run) and are discarded, as is common practice.
    """
    data_dir = Path(data_dir)
    normal = pd.read_csv(data_dir / "data_normal_clean.csv").iloc[SWAT_STARTUP_SECONDS:].reset_index(drop=True)
    attack = pd.read_csv(data_dir / "data_attack_clean.csv")
    columns = [c for c in normal.columns if c not in ("Timestamp", SWAT_LABEL)]
    return build_bundle(
        "swat",
        columns,
        [_numeric(normal, columns)],
        [_numeric(attack, columns)],
        [attack[SWAT_LABEL].to_numpy()],
        val_fraction,
        period_seconds=1.0,
        default_win=60,
    )


# --------------------------------------------------------------------------- HAI 21.03

def load_hai(data_dir: str | Path, val_fraction: float = 0.15) -> DataBundle:
    """HAI 21.03 (https://github.com/icsdataset/hai): train1-3 are normal, test1-5 contain attacks. 1 Hz."""
    data_dir = Path(data_dir)
    train_files = sorted(data_dir.glob("train*.csv*"))
    test_files = sorted(data_dir.glob("test*.csv*"))
    if not train_files or not test_files:
        raise FileNotFoundError(f"HAI train*/test* CSV files not found in {data_dir}")
    train_dfs = [pd.read_csv(f) for f in train_files]
    test_dfs = [pd.read_csv(f) for f in test_files]
    columns = [c for c in train_dfs[0].columns if c != "time" and not c.startswith("attack")]
    return build_bundle(
        "hai",
        columns,
        [_numeric(d, columns) for d in train_dfs],
        [_numeric(d, columns) for d in test_dfs],
        [d["attack"].to_numpy() for d in test_dfs],
        val_fraction,
        period_seconds=1.0,
        default_win=60,
    )


# --------------------------------------------------------------------------- BATADAL

# Official attack lists published at https://www.batadal.net/data.html
# (start and end hours are inclusive, as the published durations confirm).
BATADAL_ATTACKS = {
    "BATADAL_dataset04.csv": [  # Training dataset 2, attacks 1-7
        ("13/09/2016 23", "16/09/2016 00"),
        ("26/09/2016 11", "27/09/2016 10"),
        ("09/10/2016 09", "11/10/2016 20"),
        ("29/10/2016 19", "02/11/2016 16"),
        ("26/11/2016 17", "29/11/2016 04"),
        ("06/12/2016 07", "10/12/2016 04"),
        ("14/12/2016 15", "19/12/2016 04"),
    ],
    "BATADAL_test_dataset.csv": [  # Test dataset, attacks 8-14
        ("16/01/2017 09", "19/01/2017 06"),
        ("30/01/2017 08", "02/02/2017 00"),
        ("09/02/2017 03", "10/02/2017 09"),
        ("12/02/2017 01", "13/02/2017 07"),
        ("24/02/2017 05", "28/02/2017 08"),
        ("10/03/2017 14", "13/03/2017 21"),
        ("25/03/2017 20", "27/03/2017 01"),
    ],
}


def _batadal_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], format="%d/%m/%y %H")
    return df


def batadal_labels(times: pd.Series, attacks: list[tuple[str, str]]) -> np.ndarray:
    labels = np.zeros(len(times), dtype=np.int8)
    for start, end in attacks:
        t0 = pd.to_datetime(start, format="%d/%m/%Y %H")
        t1 = pd.to_datetime(end, format="%d/%m/%Y %H")
        labels[((times >= t0) & (times <= t1)).to_numpy()] = 1
    return labels


def load_batadal(data_dir: str | Path, val_fraction: float = 0.15) -> DataBundle:
    """BATADAL (C-Town, hourly). Training dataset 1 is normal; training dataset 2 and the
    test dataset are both used for evaluation, labelled with the official attack lists."""
    data_dir = Path(data_dir)
    normal = _batadal_frame(data_dir / "BATADAL_dataset03.csv")
    columns = [c for c in normal.columns if c not in ("DATETIME", "ATT_FLAG")]
    test, labels = [], []
    for fname, attacks in BATADAL_ATTACKS.items():
        df = _batadal_frame(data_dir / fname)
        y = batadal_labels(df["DATETIME"], attacks)
        if "ATT_FLAG" in df:  # the partial official flags must lie inside the official attack windows
            assert not ((df["ATT_FLAG"].to_numpy() == 1) & (y == 0)).any(), "inconsistent BATADAL labels"
        test.append(_numeric(df, columns))
        labels.append(y)
    return build_bundle(
        "batadal",
        columns,
        [_numeric(normal, columns)],
        test,
        labels,
        val_fraction,
        period_seconds=3600.0,
        default_win=24,
    )


LOADERS = {"swat": load_swat, "hai": load_hai, "batadal": load_batadal}


def load_dataset(name: str, data_dir: str | Path, val_fraction: float = 0.15) -> DataBundle:
    try:
        loader = LOADERS[name]
    except KeyError as exc:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(LOADERS)}") from exc
    return loader(data_dir, val_fraction=val_fraction)
