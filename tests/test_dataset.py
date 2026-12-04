from pathlib import Path

import pytest

from circuit_debugger.cli import EXIT_INPUT_ERROR, EXIT_OK, main
from circuit_debugger.dataset import (
    DatasetError,
    load_dataset,
    split_groups,
    stats,
    write_split,
)

CLASSES = ["resistor", "led", "wire"]


def make_raw(root: Path, circuits: int = 10, photos: int = 3) -> Path:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    for c in range(circuits):
        for p in range(photos):
            stem = f"c{c:02d}_{p:02d}"
            (root / "images" / f"{stem}.jpg").write_bytes(b"fake")
            (root / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.5 0.1 0.2\n1 0.3 0.3 0.05 0.05\n2 0.6 0.6 0.2 0.01\n"
            )
    return root


def test_load_and_stats(tmp_path):
    ds = load_dataset(make_raw(tmp_path / "raw", circuits=4, photos=2))
    st = stats(ds)
    assert (st.images, st.circuits, st.unlabelled) == (8, 4, 0)
    assert st.boxes_per_class == {"resistor": 8, "led": 8, "wire": 8}
    assert "total" in st.format()


def test_image_without_label_is_counted(tmp_path):
    raw = make_raw(tmp_path / "raw", circuits=1, photos=1)
    (raw / "images" / "c99_00.png").write_bytes(b"fake")
    st = stats(load_dataset(raw))
    assert st.unlabelled == 1 and st.images == 2


@pytest.mark.parametrize(
    "line, msg",
    [
        ("0 0.5 0.5 0.1", "expected"),
        ("x 0.5 0.5 0.1 0.1", "not numbers"),
        ("7 0.5 0.5 0.1 0.1", "class id 7"),
        ("0 1.5 0.5 0.1 0.1", "0..1"),
        ("0 0.5 0.5 0 0.1", "0..1"),
    ],
)
def test_bad_label_lines(tmp_path, line, msg):
    raw = make_raw(tmp_path / "raw", circuits=1, photos=1)
    (raw / "labels" / "c00_00.txt").write_text(line + "\n")
    with pytest.raises(DatasetError, match=msg) as exc:
        load_dataset(raw)
    assert "c00_00.txt:1" in str(exc.value)


def test_missing_classes_and_orphan_labels(tmp_path):
    raw = make_raw(tmp_path / "raw", circuits=1, photos=1)
    (raw / "labels" / "ghost.txt").write_text("")
    with pytest.raises(DatasetError, match="ghost.txt"):
        load_dataset(raw)
    (raw / "classes.txt").unlink()
    with pytest.raises(DatasetError, match="classes.txt"):
        load_dataset(raw)


def test_split_is_by_circuit_and_deterministic():
    groups = [f"c{i:02d}" for i in range(20) for _ in range(5)]
    a = split_groups(groups, seed=1)
    assert a == split_groups(groups, seed=1)
    assert a != split_groups(groups, seed=2)
    counts = {s: sum(v == s for v in a.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 14, "val": 3, "test": 3}


def test_small_dataset_still_gets_val_and_test():
    a = split_groups(["c1", "c2", "c3"])
    assert sorted(a.values()) == ["test", "train", "val"]


def test_bad_ratios():
    with pytest.raises(ValueError):
        split_groups(["a"], ratios=(0.5, 0.5, 0.5))


def test_write_split_no_leakage(tmp_path):
    ds = load_dataset(make_raw(tmp_path / "raw"))
    out = tmp_path / "out"
    assignment = write_split(ds, out, seed=3)
    seen: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for img in (out / split / "images").iterdir():
            circuit = img.stem.split("_")[0]
            assert seen.setdefault(circuit, split) == split  # a circuit never in two splits
            assert (out / split / "labels" / f"{img.stem}.txt").exists()
    assert seen == assignment
    yaml = (out / "data.yaml").read_text()
    assert "train: train/images" in yaml and "1: led" in yaml
    assert (out / "split.csv").read_text().startswith("circuit,split\n")
    with pytest.raises(DatasetError, match="already exists"):
        write_split(ds, out)


def test_cli_dataset(tmp_path, capsys):
    raw = make_raw(tmp_path / "raw")
    assert main(["dataset", "stats", str(raw)]) == EXIT_OK
    assert "resistor" in capsys.readouterr().out
    assert main(["dataset", "split", str(raw), str(tmp_path / "out"), "--seed", "1"]) == EXIT_OK
    assert "data.yaml" in capsys.readouterr().out
    assert main(["dataset", "stats", str(tmp_path / "nothing")]) == EXIT_INPUT_ERROR
    assert capsys.readouterr().err.startswith("error:")
