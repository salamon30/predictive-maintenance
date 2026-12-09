"""Loading C-MAPSS files into DataFrames with named columns.

Each row is one engine ("unit") at one operating cycle. Columns, in file
order: unit, cycle, three operational settings, then 21 sensors. The sensor
names and units come from Table 2 of Saxena et al. (2008), the paper that
ships with the data; the files themselves have no header.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Table 2 of the paper, in column order: (symbol, description, unit)
SENSORS = [
    ("T2", "Total temperature at fan inlet", "°R"),
    ("T24", "Total temperature at LPC outlet", "°R"),
    ("T30", "Total temperature at HPC outlet", "°R"),
    ("T50", "Total temperature at LPT outlet", "°R"),
    ("P2", "Pressure at fan inlet", "psia"),
    ("P15", "Total pressure in bypass-duct", "psia"),
    ("P30", "Total pressure at HPC outlet", "psia"),
    ("Nf", "Physical fan speed", "rpm"),
    ("Nc", "Physical core speed", "rpm"),
    ("epr", "Engine pressure ratio (P50/P2)", "-"),
    ("Ps30", "Static pressure at HPC outlet", "psia"),
    ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    ("NRf", "Corrected fan speed", "rpm"),
    ("NRc", "Corrected core speed", "rpm"),
    ("BPR", "Bypass ratio", "-"),
    ("farB", "Burner fuel-air ratio", "-"),
    ("htBleed", "Bleed enthalpy", "-"),
    ("Nf_dmd", "Demanded fan speed", "rpm"),
    ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    ("W31", "HPT coolant bleed", "lbm/s"),
    ("W32", "LPT coolant bleed", "lbm/s"),
]
SENSOR_COLS = [s[0] for s in SENSORS]
SETTING_COLS = ["setting1", "setting2", "setting3"]
COLUMNS = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]

# Literature standard: early in life the true RUL is large but the engine
# looks healthy, so no model can tell 300 from 200 cycles left. Capping the
# target at 125 (a "piecewise linear" RUL) is what most published results
# on C-MAPSS use, so our numbers are comparable to theirs.
RUL_CAP = 125


def load_split(subset: str = "FD001", split: str = "train", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Reads train_FD00x.txt or test_FD00x.txt."""
    path = Path(data_dir) / f"{split}_{subset}.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    return df.astype({"unit": int, "cycle": int})


def load_test_rul(subset: str = "FD001", data_dir: Path = DATA_DIR) -> pd.Series:
    """True RUL at the last cycle of each test engine, indexed by unit (1..N)."""
    rul = pd.read_csv(Path(data_dir) / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0]
    rul.index = range(1, len(rul) + 1)
    rul.index.name = "unit"
    return rul.rename("RUL")


def add_train_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Adds the RUL target to training data.

    Every training engine runs until failure, so at each cycle the remaining
    life is (that engine's last cycle) - (this cycle)."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["RUL"] = last - out["cycle"]
    if cap is not None:
        out["RUL"] = out["RUL"].clip(upper=cap)
    return out
