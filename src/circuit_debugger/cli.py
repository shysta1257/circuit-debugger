"""Command-line interface: ``circuit-debugger check circuit.json``.

Exit codes: 0 = no errors (warnings are allowed), 1 = the circuit has errors,
2 = the input could not be read (bad file, bad JSON, bad circuit, bad arguments).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from . import dataset as ds_tools
from .compare import compare
from .io import load_circuit, save_circuit
from .netlist import Netlist
from .rules import RULES, Issue, Severity, check

EXIT_OK = 0
EXIT_ISSUES = 1
EXIT_INPUT_ERROR = 2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_photo(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def _load_any(args: argparse.Namespace):
    """Circuit from JSON, or from a photo (then also the PhotoResult, else None)."""
    if not _is_photo(args.file):
        return load_circuit(args.file), None
    try:
        import cv2

        from .vision.detect import YoloDetector, load_detections, save_detections
        from .vision.pipeline import circuit_from_photo
    except ImportError:
        raise ValueError('photos need the vision extra: pip install -e ".[vision]"') from None
    image = cv2.imread(args.file)
    if image is None:
        raise ValueError(f"{args.file}: not a readable image")
    if args.detections:
        detections = load_detections(args.detections)
    elif args.model:
        detections = YoloDetector(args.model)(image)
    else:
        raise ValueError("a photo needs --model weights.pt or --detections file.json")
    supply = tuple(h.strip() for h in args.supply.split(","))
    if len(supply) != 2:
        raise ValueError("--supply needs two holes: PLUS,MINUS (e.g. T+1,T-1)")
    result = circuit_from_photo(image, detections, supply=supply)
    for det, why in result.skipped:
        print(f"note: skipped {det.cls} at {[round(v) for v in det.box]}: {why}", file=sys.stderr)
    for note in result.notes:
        print(f"note: {note}", file=sys.stderr)
    if args.save_json:
        save_circuit(result.circuit, args.save_json)
    if args.save_detections:
        save_detections(detections, args.save_detections)
    return result.circuit, result


def _photo_outputs(args: argparse.Namespace, photo, issues: list[Issue]) -> list[Issue]:
    if photo is None:
        return issues
    from .vision.pipeline import annotate, soften_polarity

    issues = soften_polarity(issues, photo.guessed_polarity)
    if args.annotate:
        import cv2

        cv2.imwrite(args.annotate, annotate(photo, issues))
    return sorted(issues, key=lambda i: (i.severity != Severity.ERROR, i.rule))


def _load_netlist(path: str) -> Netlist:
    # CircuitFormatError, CircuitError, ComponentError and InvalidHoleError are all
    # ValueErrors; OSError covers missing or unreadable files.
    return load_circuit(path).build_netlist()


def _issue_to_dict(issue: Issue) -> dict:
    return {
        "rule": issue.rule,
        "severity": issue.severity.value,
        "message": issue.message,
        "explanation": issue.explanation,
        "components": list(issue.components),
        "holes": list(issue.holes),
    }


def _format_issues(issues: list[Issue]) -> str:
    if not issues:
        return "No problems found."
    lines = []
    for issue in issues:
        lines.append(f"{issue.severity.value.upper()} [{issue.rule}] {issue.message}")
        lines.append(f"    {issue.explanation}")
        if issue.holes:
            lines.append(f"    holes: {', '.join(issue.holes)}")
    errors = sum(i.severity == Severity.ERROR for i in issues)
    warnings = len(issues) - errors
    lines.append(f"\n{errors} error(s), {warnings} warning(s)")
    return "\n".join(lines)


def _rule_list(value: str) -> list[str]:
    names = [n.strip() for n in value.split(",") if n.strip()]
    unknown = [n for n in names if n not in RULES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown rule(s): {', '.join(unknown)} (choose from: {', '.join(RULES)})"
        )
    return names


def cmd_check(args: argparse.Namespace) -> int:
    circuit, photo = _load_any(args)
    issues = check(circuit.build_netlist(), only=args.rules)
    issues = _photo_outputs(args, photo, issues)
    if args.json:
        print(
            json.dumps({"file": args.file, "issues": [_issue_to_dict(i) for i in issues]}, indent=2)
        )
    else:
        print(_format_issues(issues))
    return EXIT_ISSUES if any(i.severity == Severity.ERROR for i in issues) else EXIT_OK


def cmd_compare(args: argparse.Namespace) -> int:
    expected = load_circuit(args.expected)
    actual, photo = _load_any(args)
    issues = _photo_outputs(args, photo, compare(expected, actual))
    if args.json:
        out = {"file": args.file, "expected": args.expected}
        print(json.dumps(out | {"issues": [_issue_to_dict(i) for i in issues]}, indent=2))
    else:
        print("Matches the design." if not issues else _format_issues(issues))
    return EXIT_ISSUES if any(i.severity == Severity.ERROR for i in issues) else EXIT_OK


def cmd_netlist(args: argparse.Namespace) -> int:
    netlist = _load_netlist(args.file)
    if args.json:
        nets = {
            netlist.label(net): [f"{cid}.{pin}" for cid, pin in netlist.pins_on(net)]
            for net in netlist.nets
        }
        print(json.dumps({"file": args.file, "nets": nets}, indent=2))
    else:
        print(netlist.describe())
    return EXIT_OK


def cmd_rules(args: argparse.Namespace) -> int:
    print("\n".join(RULES))
    return EXIT_OK


def cmd_dataset_stats(args: argparse.Namespace) -> int:
    print(ds_tools.stats(ds_tools.load_dataset(args.dir)).format())
    return EXIT_OK


def cmd_dataset_split(args: argparse.Namespace) -> int:
    ds = ds_tools.load_dataset(args.dir)
    assignment = ds_tools.write_split(ds, args.out, tuple(args.ratios), args.seed)
    for split in ds_tools.SPLITS:
        part = [s for s in ds.samples if assignment[s.group] == split]
        st = ds_tools.stats(ds, part)
        print(f"{split:<6} {st.circuits:>3} circuits {st.images:>5} images")
    print(f"wrote {args.out}/data.yaml")
    return EXIT_OK


def cmd_eval_netlists(args: argparse.Namespace) -> int:
    from .evaluate import NetlistReport, netlist_metrics

    pred_dir, gt_dir = Path(args.predicted), Path(args.ground_truth)
    gt_files = sorted(gt_dir.glob("*.json"))
    if not gt_files:
        raise ValueError(f"{gt_dir}: no ground-truth .json files")
    scores, missing = {}, []
    for gt in gt_files:
        pred = pred_dir / gt.name
        if not pred.exists():
            missing.append(gt.name)
            continue
        scores[gt.stem] = netlist_metrics(load_circuit(gt), load_circuit(pred))
    report = NetlistReport(scores)
    if args.json:
        out = {"totals": report.totals(), "missing": missing}
        out["circuits"] = {
            k: {"precision": s.precision, "recall": s.recall, "f1": s.f1, "exact": s.exact}
            for k, s in scores.items()
        }
        print(json.dumps(out, indent=2))
    else:
        print(report.format())
        if missing:
            print(f"\nno prediction for: {', '.join(missing)}")
    return EXIT_OK


def cmd_eval_detections(args: argparse.Namespace) -> int:
    from .evaluate import detection_metrics, read_yolo_dir

    lines = Path(args.classes).read_text(encoding="utf-8").splitlines()
    classes = [n.strip() for n in lines if n.strip()]
    gts = read_yolo_dir(args.labels, with_conf=False)
    preds = read_yolo_dir(args.predicted, with_conf=True)
    report = detection_metrics(preds, gts, classes, args.conf)
    if args.json:
        print(
            json.dumps(
                {
                    "map50": report.map50,
                    "map50_95": report.map50_95,
                    "classes": [vars(c) for c in report.classes],
                },
                indent=2,
            )
        )
    else:
        print(report.format())
    return EXIT_OK


def cmd_benchmark(args: argparse.Namespace) -> int:
    from . import benchmark as bm

    designs = bm.load_designs(args.designs)
    results = bm.run_benchmark(designs, args.per_design, args.seed)
    summary = bm.summarise(results)
    alarms = bm.false_alarms(designs)
    print(bm.format_summary(summary, alarms, len(designs)))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "seed": args.seed,
            "designs": sorted(designs),
            "false_alarms": alarms,
            "summary": summary,
            "mutants": [vars(r) for r in results],
        }
        Path(args.out).write_text(json.dumps(data, indent=2) + "\n")
    return EXIT_OK


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        from .web.app import create_app
    except ImportError:
        raise ValueError('the web demo needs: pip install -e ".[web]"') from None
    create_app(model=args.model).run(host=args.host, port=args.port, debug=False)
    return EXIT_OK


def _photo_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("photo input")
    g.add_argument("--model", help="YOLO weights (.pt) to detect components")
    g.add_argument("--detections", help="detections JSON instead of a model")
    g.add_argument("--supply", default="T+1,T-1", help="holes of the supply: PLUS,MINUS")
    g.add_argument("--annotate", metavar="PNG", help="save a debug image of the board")
    g.add_argument("--save-json", metavar="JSON", help="save the recovered circuit")
    g.add_argument("--save-detections", metavar="JSON", help="save the raw detections")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="circuit-debugger",
        description="Find likely wiring mistakes in a breadboard circuit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="check a circuit for wiring mistakes")
    p_check.add_argument("file", help="circuit JSON file or photo")
    p_check.add_argument("--json", action="store_true", help="machine-readable output")
    p_check.add_argument(
        "--rules", type=_rule_list, metavar="R1,R2", help="only run these rules (comma-separated)"
    )
    _photo_options(p_check)
    p_check.set_defaults(func=cmd_check)

    p_cmp = sub.add_parser("compare", help="compare a circuit with its expected design")
    p_cmp.add_argument("file", help="the circuit as built (JSON or photo)")
    p_cmp.add_argument("expected", help="the expected design (JSON)")
    p_cmp.add_argument("--json", action="store_true", help="machine-readable output")
    _photo_options(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_net = sub.add_parser("netlist", help="print the nets (which pins are connected)")
    p_net.add_argument("file", help="circuit JSON file")
    p_net.add_argument("--json", action="store_true", help="machine-readable output")
    p_net.set_defaults(func=cmd_netlist)

    p_rules = sub.add_parser("rules", help="list available rules")
    p_rules.set_defaults(func=cmd_rules)

    p_ev = sub.add_parser("evaluate", help="score predictions against ground truth")
    ev_sub = p_ev.add_subparsers(dest="eval_command", required=True)
    p_en = ev_sub.add_parser("netlists", help="recovered circuits vs ground-truth circuits")
    p_en.add_argument("predicted", help="folder of predicted circuit JSON files")
    p_en.add_argument("ground_truth", help="folder of ground-truth JSON (same file names)")
    p_en.add_argument("--json", action="store_true")
    p_en.set_defaults(func=cmd_eval_netlists)
    p_ed = ev_sub.add_parser("detections", help="detector mAP, precision and recall")
    p_ed.add_argument("predicted", help="folder of YOLO .txt predictions with confidence")
    p_ed.add_argument("labels", help="folder of YOLO .txt ground-truth labels")
    p_ed.add_argument("--classes", required=True, help="classes.txt")
    p_ed.add_argument("--conf", type=float, default=0.25, help="threshold for P and R")
    p_ed.add_argument("--json", action="store_true")
    p_ed.set_defaults(func=cmd_eval_detections)

    p_bm = sub.add_parser("benchmark", help="break correct circuits on purpose, count catches")
    p_bm.add_argument("designs", help="folder of correct circuit JSON files")
    p_bm.add_argument("--per-design", type=int, default=10, help="mutants per mistake type")
    p_bm.add_argument("--seed", type=int, default=0)
    p_bm.add_argument("--out", help="write all results as JSON")
    p_bm.set_defaults(func=cmd_benchmark)

    p_srv = sub.add_parser("serve", help="run the web demo")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=5000)
    p_srv.add_argument("--model", help="YOLO weights (.pt) for photo detection")
    p_srv.set_defaults(func=cmd_serve)

    p_ds = sub.add_parser("dataset", help="photo dataset tools (YOLO format)")
    ds_sub = p_ds.add_subparsers(dest="dataset_command", required=True)
    p_stats = ds_sub.add_parser("stats", help="validate labels and count boxes per class")
    p_stats.add_argument("dir", help="raw export: classes.txt, images/, labels/")
    p_stats.set_defaults(func=cmd_dataset_stats)
    p_split = ds_sub.add_parser("split", help="split by circuit into train/val/test")
    p_split.add_argument("dir", help="raw export: classes.txt, images/, labels/")
    p_split.add_argument("out", help="output folder (must not exist)")
    p_split.add_argument(
        "--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST")
    )
    p_split.add_argument("--seed", type=int, default=0)
    p_split.set_defaults(func=cmd_dataset_split)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except OSError as e:
        print(f"error: cannot read {e.filename}: {e.strerror}", file=sys.stderr)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
    return EXIT_INPUT_ERROR


if __name__ == "__main__":
    sys.exit(main())
