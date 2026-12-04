# Dataset

Photos of breadboard circuits with YOLO labels, collected for this project.

## Classes

The class list is in [`dataset/classes.txt`](dataset/classes.txt). The line number (from 0) is the class id. Use the same list in Label Studio or Roboflow.

| id | class | label it as |
|---|---|---|
| 0 | resistor | the whole body plus both legs |
| 1 | led | the body plus both legs |
| 2 | wire | the visible length of a jumper wire |
| 3 | capacitor | the body plus both legs |
| 4 | ic | the chip package |
| 5 | board_corner | a small box on each of the 4 corners of the breadboard |

## Collecting photos

- Give each circuit an id (`c01`, `c02`, ...) and name each photo `<circuit>_<n>.jpg`, e.g. `c07_03.jpg`.
- Take 5-10 photos per circuit and vary the angle, lighting, background and distance.
- Write the circuit as JSON (same format as `examples/`) for ground truth.

## Folder layout (YOLO export)

```
raw/
  classes.txt
  images/c07_03.jpg
  labels/c07_03.txt     # class cx cy w h, values 0..1
```

## Tools

```bash
circuit-debugger dataset stats raw/
circuit-debugger dataset split raw/ data/ --seed 0
```

`stats` checks every label and counts boxes per class. `split` makes `train/val/test` (70/15/15) with a `data.yaml` for YOLO and a `split.csv` listing which circuit went where.

The split is **by circuit, not by photo**. All photos of one circuit go into the same split, so the test set only contains circuits the model has never seen.

## Status

No photos yet: 0 circuits, 0 images.
