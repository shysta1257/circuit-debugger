"""Tools for the photo dataset: validate YOLO labels, split train/val/test, class stats.

Expected input (what Label Studio and Roboflow export as "YOLO"):

    raw/
      classes.txt          one class name per line; line number = class id
      images/c07_01.jpg    photo names start with the circuit id, then "_"
      labels/c07_01.txt    one box per line: "class cx cy w h", all in 0..1

The split is done **per circuit, not per photo**: every photo of circuit c07 lands in
the same split. Otherwise near-identical photos of one circuit would appear in both
train and test and the test score would be too optimistic (data leakage).
"""

from __future__ import annotations

import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


class DatasetError(ValueError):
    """The dataset folder is missing files or has malformed labels."""


@dataclass
class Sample:
    image: Path
    label: Path | None  # None = photo with no objects (allowed, but reported)
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)

    @property
    def group(self) -> str:
        """Circuit id taken from the file name: 'c07_01.jpg' -> 'c07'."""
        return self.image.stem.split("_", 1)[0]


@dataclass
class Dataset:
    root: Path
    classes: list[str]
    samples: list[Sample]


def read_classes(root: Path) -> list[str]:
    path = root / "classes.txt"
    if not path.exists():
        raise DatasetError(f"{path}: missing (one class name per line)")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    names = [n for n in names if n]
    if not names:
        raise DatasetError(f"{path}: no class names")
    return names


def parse_label_file(path: Path, num_classes: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        where = f"{path}:{lineno}"
        if len(parts) != 5:
            raise DatasetError(f"{where}: expected 'class cx cy w h', got {line!r}")
        try:
            cls = int(parts[0])
            cx, cy, w, h = (float(p) for p in parts[1:])
        except ValueError:
            raise DatasetError(f"{where}: not numbers: {line!r}") from None
        if not 0 <= cls < num_classes:
            raise DatasetError(f"{where}: class id {cls} not in 0..{num_classes - 1}")
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) or w == 0 or h == 0:
            raise DatasetError(f"{where}: coordinates must be in 0..1 with w, h > 0")
        boxes.append((cls, cx, cy, w, h))
    return boxes


def load_dataset(root: str | Path) -> Dataset:
    """Read and validate a raw YOLO export. Raises DatasetError on the first problem."""
    root = Path(root)
    classes = read_classes(root)
    image_dir, label_dir = root / "images", root / "labels"
    if not image_dir.is_dir():
        raise DatasetError(f"{image_dir}: missing")
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise DatasetError(f"{image_dir}: no images")

    samples = []
    for img in images:
        label = label_dir / f"{img.stem}.txt"
        if label.exists():
            samples.append(Sample(img, label, parse_label_file(label, len(classes))))
        else:
            samples.append(Sample(img, None))

    stems = {img.stem for img in images}
    if label_dir.is_dir():
        orphans = sorted(p.name for p in label_dir.glob("*.txt") if p.stem not in stems)
        if orphans:
            raise DatasetError(f"labels without an image: {', '.join(orphans)}")
    return Dataset(root, classes, samples)


def split_groups(
    groups: list[str], ratios: tuple[float, float, float] = (0.7, 0.15, 0.15), seed: int = 0
) -> dict[str, str]:
    """Assign each group (circuit) to a split. Deterministic for a given seed."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("ratios must be three non-negative numbers that sum to 1")
    unique = sorted(set(groups))
    random.Random(seed).shuffle(unique)
    n = len(unique)
    n_val = round(n * ratios[1])
    n_test = round(n * ratios[2])
    # With few circuits, make sure val and test are not empty if they were asked for.
    if n >= 3:
        n_val = max(n_val, 1 if ratios[1] > 0 else 0)
        n_test = max(n_test, 1 if ratios[2] > 0 else 0)
    n_train = n - n_val - n_test
    out = {}
    for i, g in enumerate(unique):
        out[g] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return out


def write_split(
    ds: Dataset,
    out: str | Path,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, str]:
    """Copy images/labels into out/{train,val,test}/{images,labels} and write data.yaml.

    Returns the circuit -> split assignment. ``out`` must not already exist.
    """
    out = Path(out)
    if out.exists():
        raise DatasetError(f"{out}: already exists (refusing to overwrite)")
    assignment = split_groups([s.group for s in ds.samples], ratios, seed)
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    for s in ds.samples:
        split = assignment[s.group]
        shutil.copy2(s.image, out / split / "images" / s.image.name)
        label_out = out / split / "labels" / f"{s.image.stem}.txt"
        if s.label:
            shutil.copy2(s.label, label_out)
        else:
            label_out.write_text("")
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(ds.classes))
    (out / "data.yaml").write_text(
        f"# Generated by circuit-debugger dataset split (seed={seed})\n"
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"names:\n{names}\n"
    )
    (out / "split.csv").write_text(
        "circuit,split\n" + "".join(f"{g},{s}\n" for g, s in sorted(assignment.items()))
    )
    return assignment


@dataclass
class Stats:
    images: int
    circuits: int
    unlabelled: int
    boxes_per_class: dict[str, int]
    images_per_class: dict[str, int]

    def format(self) -> str:
        lines = [
            f"images: {self.images}   circuits: {self.circuits}   "
            f"images without labels: {self.unlabelled}",
            f"{'class':<16}{'boxes':>8}{'images':>8}",
        ]
        for name, n in self.boxes_per_class.items():
            lines.append(f"{name:<16}{n:>8}{self.images_per_class[name]:>8}")
        lines.append(f"{'total':<16}{sum(self.boxes_per_class.values()):>8}")
        return "\n".join(lines)


def stats(ds: Dataset, samples: list[Sample] | None = None) -> Stats:
    samples = ds.samples if samples is None else samples
    boxes: Counter[int] = Counter()
    imgs: Counter[int] = Counter()
    for s in samples:
        ids = [b[0] for b in s.boxes]
        boxes.update(ids)
        imgs.update(set(ids))
    return Stats(
        images=len(samples),
        circuits=len({s.group for s in samples}),
        unlabelled=sum(not s.boxes for s in samples),
        boxes_per_class={n: boxes[i] for i, n in enumerate(ds.classes)},
        images_per_class={n: imgs[i] for i, n in enumerate(ds.classes)},
    )
