"""Pinned NASA C-MAPSS data and engine-disjoint preprocessing."""

import argparse
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from train import CAP, COLUMNS, ROOT, SENSORS, sha256

SOURCE_MANIFEST = ROOT / "data-sources-stage-b1.json"
ARCHIVE = ROOT / "data" / "CMAPSSData.zip"
SETTINGS = ["setting_1", "setting_2", "setting_3"]


def verify_archive(path, sources):
    if sha256(path) != sources["archive_sha256"]:
        raise ValueError(f"Archive SHA-256 mismatch: {path}")


def fetch_archive(path, sources):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as target:
            temporary = Path(target.name)
            try:
                with urlopen(sources["archive_url"], timeout=120) as response:
                    shutil.copyfileobj(response, target)
                target.close()
                verify_archive(temporary, sources)
                temporary.replace(path)
            finally:
                target.close()
                temporary.unlink(missing_ok=True)
    verify_archive(path, sources)


def verified_member(archive, name, hashes):
    payload = archive.read(name)
    if hashlib.sha256(payload).hexdigest() != hashes[name]:
        raise ValueError(f"Archive member SHA-256 mismatch: {name}")
    return io.BytesIO(payload)


def read_trajectories(archive, name, hashes, count):
    frame = pd.read_csv(verified_member(archive, name, hashes), sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS) or frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Invalid sensor matrix: {name}")
    frame.columns = COLUMNS
    frame = frame.sort_values(["engine", "cycle"], ignore_index=True)
    expected = frame.groupby("engine").cumcount() + 1
    if frame.engine.unique().tolist() != list(range(1, count + 1)) or not frame.cycle.eq(expected).all():
        raise ValueError(f"Invalid engine IDs or cycles: {name}")
    return frame


def read_labels(archive, name, hashes, count):
    labels = np.loadtxt(verified_member(archive, name, hashes), ndmin=1)
    if labels.shape != (count,) or not np.isfinite(labels).all() or (labels < 0).any():
        raise ValueError(f"Invalid reference RUL: {name}")
    return dict(enumerate(labels, start=1))


def split_engines(frame, config):
    ids = np.random.default_rng(config["seed"]).permutation(sorted(frame.engine.unique()))
    validation_end = int(len(ids) * config["validation_fraction"])
    calibration_end = validation_end + int(len(ids) * config["calibration_fraction"])
    roles = {"development": ids[calibration_end:], "validation": ids[:validation_end],
             "calibration": ids[validation_end:calibration_end]}
    return {name: frame.loc[frame.engine.isin(group)] for name, group in roles.items()}


def calibration_snapshots(frame, seed):
    rng = np.random.default_rng(seed)
    prefixes, labels = [], {}
    for engine, trace in frame.groupby("engine", sort=True):
        lifetime = int(trace.cycle.iloc[-1])
        remaining = int(rng.integers(1, min(CAP, lifetime - 1), endpoint=True))
        labels[int(engine)] = remaining
        prefixes.append(trace.iloc[:lifetime - remaining])
    return pd.concat(prefixes), labels


class SensorNormalization:
    def __init__(self, development, conditions, config):
        floor = config["sensor_sd_floor"]
        self.sensors = development[SENSORS].std().loc[lambda std: std > floor].index.to_list()
        if not self.sensors:
            raise ValueError("No varying development sensors")
        self.settings = StandardScaler().fit(development[SETTINGS]) if conditions > 1 else None
        self.clusters = None
        if self.settings is not None:
            self.clusters = KMeans(n_clusters=conditions, n_init=config["condition_n_init"],
                                   random_state=config["condition_seed"])
            self.clusters.fit(self.settings.transform(development[SETTINGS]))
        groups = self.assign(development)
        self.counts = np.bincount(groups, minlength=conditions)
        if (self.counts == 0).any():
            raise ValueError("Empty development operating-condition cluster")
        self.scalers = []
        for cluster in range(conditions):
            scaler = StandardScaler().fit(development.loc[groups == cluster, self.sensors])
            scaler.scale_[np.sqrt(scaler.var_) <= floor] = 1
            self.scalers.append(scaler)

    def assign(self, frame):
        if self.clusters is None:
            return np.zeros(len(frame), dtype=int)
        return self.clusters.predict(self.settings.transform(frame[SETTINGS]))

    def normalize(self, frame):
        normalized = frame.astype(dict.fromkeys(self.sensors, float))
        groups = self.assign(frame)
        for cluster, scaler in enumerate(self.scalers):
            rows = groups == cluster
            if rows.any():
                sensors = normalized.loc[rows, self.sensors]
                normalized.loc[rows, self.sensors] = scaler.transform(sensors)
        return normalized

    def audit(self):
        centers = self.settings.inverse_transform(self.clusters.cluster_centers_) if self.clusters else None
        return {"selected_sensors": self.sensors, "development_rows_by_condition": self.counts.tolist(),
                "centers_original_settings": centers.tolist() if centers is not None else None,
                "sensor_means": [s.mean_.tolist() for s in self.scalers],
                "sensor_denominators": [s.scale_.tolist() for s in self.scalers]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the local archive without downloading.")
    args = parser.parse_args()
    sources = json.loads(SOURCE_MANIFEST.read_bytes())
    if args.check:
        verify_archive(ARCHIVE, sources)
    else:
        fetch_archive(ARCHIVE, sources)
    print(f"Verified NASA archive SHA-256 {sources['archive_sha256']}")


if __name__ == "__main__":
    main()
