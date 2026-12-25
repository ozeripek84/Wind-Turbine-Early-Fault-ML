"""CARE to Compare v6 (Zenodo 15846963, CC BY-SA 4.0): one hourly table per event.

The archive has 5.5 GB. Zenodo serves parts of a file, so only the members that are asked for are
read, and zipfile checks each one against the checksum in the archive.
"""

import io
import os
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

RECORD = 15846963
URL = f"https://zenodo.org/api/records/{RECORD}/files/CARE_To_Compare.zip/content"
SIZE = 5503439673
FOLDER = Path(os.environ.get("TURBINE_DATA", "data"))
FARMS = ("A", "B", "C")
NORMAL = (0, 2)  # normal operation, idling; everything else is a restriction, service or a stop
CHUNK = 8 << 20


class _Remote(io.RawIOBase):
    """A file on a server that answers range requests."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.at, self.start, self.held = url, size, 0, 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        wanted = min(len(buffer), self.size - self.at)
        if wanted <= 0:
            return 0
        if not self.start <= self.at < self.start + len(self.held):
            last = min(self.size, self.at + max(wanted, CHUNK)) - 1
            self.held, self.start = self._get(self.at, last), self.at
        part = self.held[self.at - self.start :][:wanted]
        buffer[: len(part)] = part
        self.at += len(part)
        return len(part)

    def _get(self, first: int, last: int, tries: int = 6) -> bytes:
        import time

        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(request, timeout=120) as answer:
                    if answer.status != 206:
                        raise OSError(f"no range request: HTTP {answer.status}")
                    return answer.read()
            except OSError:
                if attempt == tries - 1:
                    raise
                time.sleep(2**attempt * 5)
        raise AssertionError


@cache
def archive() -> zipfile.ZipFile:
    local = FOLDER / "CARE_To_Compare.zip"
    return zipfile.ZipFile(local if local.exists() else io.BufferedReader(_Remote(URL, SIZE)))


def _small(farm: str, name: str) -> pd.DataFrame:
    """The lists of events and of sensors, kept on disk after the first time."""
    kept = FOLDER / f"{farm}_{name}.csv"
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(archive().read(f"CARE_To_Compare/Wind Farm {farm}/{name}.csv"))
    return pd.read_csv(kept, sep=";", encoding_errors="replace")


@cache
def events() -> pd.DataFrame:
    parts = [
        _small(farm, "event_info").rename(columns={"asset": "asset_id"}).assign(farm=farm)
        for farm in FARMS
    ]
    table = pd.concat(parts, ignore_index=True)
    table["fault"] = table.event_label == "anomaly"
    table["turbine"] = table.farm + table.asset_id.astype(str)
    for name in ("event_start", "event_end"):
        table[name] = pd.to_datetime(table[name])
    return table.set_index("event_id", drop=False)


@cache
def sensors(farm: str) -> pd.DataFrame:
    table = _small(farm, "feature_description")
    unit = table.unit.fillna("").str.replace(r"^(Celsius|\W+C)$", "°C", regex=True)
    return table.assign(unit=unit).set_index("sensor_name")


def raw(event: int) -> pd.DataFrame:
    """Ten-minute averages of one event. Minimum, maximum and deviation are not used: the
    publisher warns that many of them are implausible."""
    farm = events().loc[event, "farm"]
    with archive().open(f"CARE_To_Compare/Wind Farm {farm}/datasets/{event}.csv") as file:
        header = file.readline().decode("latin-1").strip().split(";")
        averages = [c for c in header if c.endswith("_avg")]
        wanted = ["time_stamp", "id", "train_test", "status_type_id", *averages]
        reader = pc.open_csv(
            file,
            read_options=pc.ReadOptions(column_names=header, block_size=4 << 20),
            parse_options=pc.ParseOptions(delimiter=";"),
            convert_options=pc.ConvertOptions(
                include_columns=wanted,
                column_types=dict.fromkeys(averages, pa.float32()) | {"time_stamp": pa.string()},
            ),
        )
        table = reader.read_all().to_pandas()
    table["time_stamp"] = pd.to_datetime(table.time_stamp)
    return table.rename(columns={c: c.removesuffix("_avg") for c in averages})


def hourly(event: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly means of the averages, and the ten-minute rows of the prediction window.

    Only rows in normal operation enter a mean, and an hour needs three of them. In farm A the
    status inside the prediction window was written from the fault logbook ("14 days before a
    fault"), so there it is the answer and must not be used: every row enters.
    """
    folder = FOLDER / "hourly"
    kept, kept_rows = folder / f"{event}.parquet", folder / f"{event}_rows.parquet"
    if not kept.exists():
        folder.mkdir(parents=True, exist_ok=True)
        table = raw(event).sort_values("time_stamp").drop_duplicates("time_stamp")
        train = table.train_test == "train"
        normal = table.status_type_id.isin(NORMAL)
        usable = normal | (~train & (events().loc[event, "farm"] == "A"))
        rows = table.loc[~train, ["time_stamp", "status_type_id"]].assign(normal=normal[~train])
        rows.to_parquet(kept_rows, index=False)
        hour = table.time_stamp.dt.floor("h")
        values = table.drop(columns=["time_stamp", "id", "train_test", "status_type_id"])
        grouped = values[usable].groupby(hour[usable])
        means = grouped.mean()[grouped.size() >= 3]
        every = pd.date_range(hour.min(), hour.max(), freq="h", name="hour")
        means = means.reindex(every).astype("float32")
        means["train"] = means.index < hour[~train].min()
        means["stopped"] = (~normal).groupby(hour).mean().reindex(every).astype("float32")
        means.to_parquet(kept, compression="zstd")
    return pd.read_parquet(kept), pd.read_parquet(kept_rows)
