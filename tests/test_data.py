import pandas as pd
import pytest

from pdm.data import COLUMNS, add_train_rul, load_split, load_test_rul


def _write_fake(tmp_path, rows):
    lines = [" ".join(str(v) for v in r) + "  " for r in rows]  # files end lines with spaces
    (tmp_path / "train_FD001.txt").write_text("\n".join(lines) + "\n")


def _row(unit, cycle):
    return [unit, cycle, 0.0, 0.0, 100.0] + [float(i) for i in range(21)]


def test_load_split_names_columns(tmp_path):
    _write_fake(tmp_path, [_row(1, 1), _row(1, 2)])
    df = load_split("FD001", "train", data_dir=tmp_path)
    assert list(df.columns) == COLUMNS
    assert df["unit"].dtype.kind == "i" and len(df) == 2


def test_load_split_rejects_wrong_width(tmp_path):
    (tmp_path / "train_FD001.txt").write_text("1 2 3\n")
    with pytest.raises(ValueError, match="expected 26 columns"):
        load_split("FD001", "train", data_dir=tmp_path)


def test_train_rul_counts_down_to_zero_per_engine():
    df = pd.DataFrame({"unit": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    out = add_train_rul(df, cap=None)
    assert out["RUL"].tolist() == [2, 1, 0, 1, 0]


def test_train_rul_cap():
    df = pd.DataFrame({"unit": [1] * 200, "cycle": range(1, 201)})
    out = add_train_rul(df, cap=125)
    assert out["RUL"].max() == 125
    assert out["RUL"].iloc[-1] == 0
    assert out["RUL"].iloc[-126] == 125


def test_load_test_rul_indexes_by_unit(tmp_path):
    (tmp_path / "RUL_FD001.txt").write_text("112 \n98 \n69 \n")
    rul = load_test_rul("FD001", data_dir=tmp_path)
    assert rul.loc[1] == 112 and rul.loc[3] == 69
