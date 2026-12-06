"""Command-line interface: ``circuit-debugger check circuit.json``.

Exit codes: 0 = no errors (warnings are allowed), 1 = the circuit has errors,
2 = the input could not be read (bad file, bad JSON, bad circuit, bad arguments).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from . import dataset as ds_tools
from .compare import compare
from .io import load_circuit
from .netlist import Netlist
from .rules import RULES, Issue, Severity, check

EXIT_OK = 0
EXIT_ISSUES = 1
EXIT_INPUT_ERROR = 2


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
    netlist = _load_netlist(args.file)
    issues = check(netlist, only=args.rules)
    if args.json:
        print(
            json.dumps({"file": args.file, "issues": [_issue_to_dict(i) for i in issues]}, indent=2)
        )
    else:
        print(_format_issues(issues))
    return EXIT_ISSUES if any(i.severity == Severity.ERROR for i in issues) else EXIT_OK


def cmd_compare(args: argparse.Namespace) -> int:
    expected = load_circuit(args.expected)
    actual = load_circuit(args.file)
    issues = compare(expected, actual)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="circuit-debugger",
        description="Find likely wiring mistakes in a breadboard circuit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="check a circuit for wiring mistakes")
    p_check.add_argument("file", help="circuit JSON file")
    p_check.add_argument("--json", action="store_true", help="machine-readable output")
    p_check.add_argument(
        "--rules", type=_rule_list, metavar="R1,R2", help="only run these rules (comma-separated)"
    )
    p_check.set_defaults(func=cmd_check)

    p_cmp = sub.add_parser("compare", help="compare a circuit with its expected design")
    p_cmp.add_argument("file", help="the circuit as built (JSON)")
    p_cmp.add_argument("expected", help="the expected design (JSON)")
    p_cmp.add_argument("--json", action="store_true", help="machine-readable output")
    p_cmp.set_defaults(func=cmd_compare)

    p_net = sub.add_parser("netlist", help="print the nets (which pins are connected)")
    p_net.add_argument("file", help="circuit JSON file")
    p_net.add_argument("--json", action="store_true", help="machine-readable output")
    p_net.set_defaults(func=cmd_netlist)

    p_rules = sub.add_parser("rules", help="list available rules")
    p_rules.set_defaults(func=cmd_rules)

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
