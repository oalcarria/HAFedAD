import numpy as np
import pytest

from hafedad.data.datasets import Standardizer, split_normal
from hafedad.data.partitions import BATADAL_STATIONS, structural_partition, temporal_partition
from hafedad.data.windows import WindowSource, segment_window_starts, window_to_point_scores
from hafedad.metrics import attack_events, evaluate, point_adjust

SWAT_COLUMNS = (
    "FIT101 LIT101 MV101 P101 P102 AIT201 AIT202 AIT203 FIT201 MV201 P201 P202 P203 P204 P205 P206 "
    "DPIT301 FIT301 LIT301 MV301 MV302 MV303 MV304 P301 P302 AIT401 AIT402 FIT401 LIT401 P401 P402 P403 "
    "P404 UV401 AIT501 AIT502 AIT503 AIT504 FIT501 FIT502 FIT503 FIT504 P501 P502 PIT501 PIT502 PIT503 "
    "FIT601 P601 P602 P603"
).split()
BATADAL_COLUMNS = (
    "L_T1 L_T2 L_T3 L_T4 L_T5 L_T6 L_T7 F_PU1 S_PU1 F_PU2 S_PU2 F_PU3 S_PU3 F_PU4 S_PU4 F_PU5 S_PU5 "
    "F_PU6 S_PU6 F_PU7 S_PU7 F_PU8 S_PU8 F_PU9 S_PU9 F_PU10 S_PU10 F_PU11 S_PU11 F_V2 S_V2 P_J280 "
    "P_J269 P_J300 P_J256 P_J289 P_J415 P_J302 P_J306 P_J307 P_J317 P_J14 P_J422"
).split()


def test_swat_partitions_match_paper():
    proc = {c.name: [SWAT_COLUMNS[i] for i in c.columns] for c in structural_partition("swat", "process", SWAT_COLUMNS)}
    assert [len(proc[f"P{k}"]) for k in range(1, 7)] == [5, 11, 9, 9, 13, 4]
    func = {c.name: len(c.columns) for c in structural_partition("swat", "functional", SWAT_COLUMNS)}
    assert func == {"actuators": 26, "sensors": 25}
    assert "PIT501" in [SWAT_COLUMNS[i] for i in structural_partition("swat", "functional", SWAT_COLUMNS)[1].columns]


def test_batadal_partitions_cover_all_variables():
    assert sorted(v for vs in BATADAL_STATIONS.values() for v in vs) == sorted(BATADAL_COLUMNS)
    assert len(structural_partition("batadal", "process", BATADAL_COLUMNS)) == 6
    assert len(structural_partition("batadal", "functional", BATADAL_COLUMNS)) == 2


def test_standardizer_does_not_explode_constant_variables():
    train = [np.array([[1.0, 0.0], [1.0, 2.0]])]
    s = Standardizer().fit(train)
    assert np.allclose(s.transform(np.array([[2.0, 1.0]])), [[1.0, 0.0]])


def test_split_normal_takes_the_end_across_segments():
    segs = [np.zeros((10, 1)), np.ones((5, 1))]
    train, val = split_normal(segs, 0.4)  # 6 validation steps: 1 from the first segment + 5
    assert [len(s) for s in train] == [9] and [len(s) for s in val] == [1, 5]


def test_windows_do_not_cross_segments():
    starts = segment_window_starts([5, 4], win=3)
    assert starts.tolist() == [0, 1, 2, 5, 6]
    src = WindowSource([np.arange(5.0)[:, None], np.arange(10.0, 14.0)[:, None]], 3, 1, "cpu")
    assert src.gather(src.starts[3:4]).squeeze().tolist() == [10.0, 11.0, 12.0]
    assert segment_window_starts([10], 3, time_range=(4, 9)).tolist() == [4, 5, 6]


def test_temporal_partition_is_contiguous():
    clients = temporal_partition(3, 100, 4)
    assert [c.train_range for c in clients] == [(0, 25), (25, 50), (50, 75), (75, 100)]


def test_point_scores_and_events():
    point = window_to_point_scores(np.array([5.0, 7.0]), np.array([0, 1]), n_points=4, win=3)
    assert point.tolist() == [5.0, 5.0, 5.0, 7.0]
    labels = np.array([0, 1, 1, 0, 1, 1, 1, 0])
    assert attack_events(labels) == [(1, 3), (4, 7)]
    assert attack_events(labels, [5, 3]) == [(1, 3), (4, 5), (5, 7)]  # split at the segment border
    pred = np.array([0, 0, 1, 0, 0, 0, 0, 0])
    assert point_adjust(pred, attack_events(labels)).tolist() == [0, 1, 1, 0, 0, 0, 0, 0]


def test_evaluate():
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    scores = np.array([0, 0, 0, 0, 9, 0, 0, 0], dtype=float)
    m = evaluate(scores, labels, 1.0, attack_events(labels), period_seconds=2.0)
    assert m["pa_recall"] == 1.0 and m["pa_precision"] == 1.0
    assert m["pw_recall"] == pytest.approx(1 / 3)
    assert m["event_recall"] == 1.0 and m["delay_sec"] == 4.0
