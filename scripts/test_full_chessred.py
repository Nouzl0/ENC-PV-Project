"""Whole-system test on the full ChessReD test split (2,129 photos, 20 games).

This is the test set on which Masouris and van Gemert (VISAPP 2024) report their
end-to-end ResNeXt and the Chesscog baseline, so it allows a direct comparison. The
ChessReD2K test split (306 photos) used elsewhere is a subset of it.

Builds the photo -> FEN table of the full test split from the COCO annotations into the
output folder (data/ is not modified) and runs the same `evaluate` as the `test`
command: detection, automatic orientation and classification from scratch.

    uv run python scripts/test_full_chessred.py [--checkpoint CKPT] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from enc_pv_project.dataset import DatasetConfig
from enc_pv_project.evaluate import evaluate
from enc_pv_project.prepare import pieces_to_fen

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "tmasouris")
    ap.add_argument(
        "--checkpoint", type=Path, default=ROOT / "runs" / "tmasouris_cnn_s1.2_seed0.pt"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "test_chessred_full")
    args = ap.parse_args()

    coco = json.loads((args.data / "annotations.json").read_text("utf-8"))
    names = {i["id"]: i["path"].removeprefix("images/") for i in coco["images"]}
    test_ids = set(coco["splits"]["test"]["image_ids"])
    pieces: dict[int, list[dict]] = defaultdict(list)
    for p in coco["annotations"]["pieces"]:
        if p["image_id"] in test_ids:
            pieces[p["image_id"]].append(p)
    fens = {names[i]: pieces_to_fen(pieces[i]) for i in sorted(test_ids)}

    args.out.mkdir(parents=True, exist_ok=True)
    fens_file, splits_file = args.out / "fens.json", args.out / "splits.json"
    fens_file.write_text(json.dumps(fens), encoding="utf-8")
    splits_file.write_text(json.dumps({"test": sorted(fens)}), encoding="utf-8")
    print(f"{len(fens)} test photos")

    config = DatasetConfig(
        args.data, fens_file, splits_file, rotations=0, prepared=True
    )
    res = evaluate(config, args.checkpoint, None, args.out, "test")
    for key, value in res.items():
        print(
            f"{key:<16} {value:.4f}"
            if isinstance(value, float)
            else f"{key:<16} {value}"
        )


if __name__ == "__main__":
    main()
