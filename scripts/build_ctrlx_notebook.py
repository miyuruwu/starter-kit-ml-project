"""Build an offline CtrlX notebook from Kaggle script version 376764167."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_SOURCE = ROOT / "smart_buildings/team/rl/ctrlx_airflow.py"
CELL_SHA256 = {
    "overview": "c22253de83504305e6335823a80549baf2f8211a2518b08b1b8020814e74ac50",
    "license": "bc1e94010c808bde37fd5598d7e2978083d455b0cc862c82223c4f69680e2b76",
    "sadr-v14": "8b473c589cbb266d60080325bc009fd275a50af06c01c36b965dfe84ec2c0459",
    "competition-policy": "89e8a0040334319e7b24c4aaea08eb029deabe74fda0ddd688075bf9332823d7",
    "run-gateway": "6b50b5c8f7ec321b0eb98109efe6cf3049c7d73ae9739f66b0120bd1b20887be",
}


def build(baseline: Path, output: Path) -> None:
    if output.resolve() == baseline.resolve():
        raise ValueError("The output path must differ from the source notebook.")
    notebook = json.loads(baseline.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    if tuple(cells) != tuple(CELL_SHA256) or len(notebook["cells"]) != len(CELL_SHA256):
        raise ValueError("Expected the five cells from Kaggle script version 376764167.")
    for name, digest in CELL_SHA256.items():
        source = "".join(cells[name]["source"])
        if sha256(source.encode("utf-8")).hexdigest() != digest:
            raise ValueError(f"Cell {name!r} differs from Kaggle script version 376764167.")

    original = "".join(cells["sadr-v14"]["source"])
    extension = CONTROLLER_SOURCE.read_text(encoding="utf-8")
    controller = (
        original.rstrip()
        + "\n\n# Air-side search extension\n"
        + extension.strip()
        + "\n\nTransferPolicy = extend_ctrlx_airflow(TransferPolicy)\n"
    )
    cells["overview"]["source"] = (
        "# CtrlX with airflow-weighted return air\n\n"
        "The controller compares air-handler actions using an estimate of the return-air mix "
        "for each candidate airflow. It also compares additional economizer settings when "
        "outdoor air can meet part of the cooling load.\n\n"
        "Built from Kaggle notebook version `376764167`.\n\n"
        "The CPU notebook runs offline through the Smart Buildings competition gateway. "
        "Use it with the `neurips-2026-smart-buildings` competition input.\n"
    ).splitlines(keepends=True)
    cells["sadr-v14"]["source"] = controller.splitlines(keepends=True)
    notebook["nbformat_minor"] = max(5, notebook["nbformat_minor"])
    for cell in cells.values():
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
            cell["outputs"] = []
            cell["execution_count"] = None
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Notebook from Kaggle script version 376764167.")
    parser.add_argument("output", type=Path, help="Path for the generated notebook.")
    args = parser.parse_args()
    build(args.baseline, args.output)


if __name__ == "__main__":
    main()
