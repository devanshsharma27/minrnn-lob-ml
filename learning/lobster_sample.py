"""Stage the pinned public LOBSTER AAPL sample as independent SSL4 development data."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

from minrnn.features import SHARES, valid_rows

SOURCE = "https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip"
DIGEST = "326839316d67d7819ca0541ffdf73cdb044d6ae4105cce0ef9c615e8848e9d43"
PREFIX = "AAPL_2012-06-21_34200000_57600000"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_sample(archive, destination):
    if sha(archive) != DIGEST:
        raise ValueError("Official LOBSTER archive digest changed")
    with ZipFile(archive) as source:
        with source.open(f"{PREFIX}_orderbook_10.csv") as stream:
            raw = np.loadtxt(stream, delimiter=",").reshape(-1, 10, 4)
        with source.open(f"{PREFIX}_message_10.csv") as stream:
            events = np.loadtxt(stream, delimiter=",", usecols=(0, 1))
    if len(raw) != len(events) or (np.diff(events[:, 0]) < 0).any():
        raise ValueError("LOBSTER order-book rows lack matching ordered event records")
    # The source includes dummy prices at empty levels. Convert them to the
    # empty-level convention used by the shared F3 featurizer.
    for price, size in ((0, 1), (2, 3)):
        raw[:, :, price] = np.where(raw[:, :, size] == 0, 0, raw[:, :, price] / 1e4)
        raw[:, :, size] /= SHARES
    keep = valid_rows(raw) & (events[:, 1] != 7) & (events[:, 0] >= 34200) & (events[:, 0] < 57600)
    cuts = np.flatnonzero(np.diff(np.r_[False, keep, False]))
    entries = []
    for first, last in cuts.reshape(-1, 2):
        if last - first < 100:
            continue
        path = destination / f"{PREFIX}_{first}_{last}.npy"
        np.save(path, raw[first:last])
        entries.append(dict(file=path.name, sha256=sha(path), rows=int(last - first),
                            time_start=events[first, 0], time_end=events[last - 1, 0]))
    if not entries:
        raise ValueError("No valid contiguous sequence of at least 100 LOBSTER rows")
    manifest = destination / "manifest.json"
    manifest.write_text(json.dumps(dict(
        provenance="Official public LOBSTER academic sample, NASDAQ TotalView-ITCH AAPL "
        "10-level book, 21 June 2012, regular session. This market, ticker, and date "
        "are separate from the FI-2010 Nordic development and evaluation data.",
        independent_development_data=True, source=SOURCE, archive_sha256=DIGEST, segments=entries,
        use="Independent pretraining development only. Raw sample is not redistributed."), indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local copy of the pinned official sample ZIP")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.archive or args.out / "official-aapl.zip"
    if not archive.exists() and args.archive is None:
        temporary = archive.with_suffix(".part")
        urlretrieve(SOURCE, temporary)
        if sha(temporary) != DIGEST:
            raise ValueError("Downloaded sample does not match its pinned digest")
        temporary.replace(archive)
    print(prepare_sample(archive, args.out))


if __name__ == "__main__":
    main()
