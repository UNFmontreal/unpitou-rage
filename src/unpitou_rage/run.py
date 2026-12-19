"""Convert MP2RAGE UNIT1 images into T1w images usable by sMRIPrep or FreeSurfer."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import ants
import bids


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    p = argparse.ArgumentParser(
        description="unpitou-rage -- a simple BIDS-app to transform MP2RAGE for T1w processing (sMRIPrep, freesurfer)"
    )
    p.add_argument("bids_path", help="path to the BIDS dataset")
    p.add_argument("derivatives_path", help="path to the output BIDS dataset")
    p.add_argument("process", help="for BIDS-app compliance, not used")
    p.add_argument(
        "--participant-label",
        action="store",
        nargs="+",
        type=lambda label: re.sub("^sub-", "", label),
        default=bids.layout.Query.ANY,
        help="a space delimited list of participant identifiers or a single "
        "identifier (the sub- prefix can be removed)",
    )
    p.add_argument(
        "--session-label",
        action="store",
        nargs="+",
        type=lambda label: re.sub("^ses-", "", label),
        default=[bids.layout.Query.NONE, bids.layout.Query.ANY],
        help="a space delimited list of sessions identifiers or a single "
        "identifier (the ses- prefix can be removed)",
    )
    return p.parse_args()


def mp2rage_to_t1w(
    unit1_path: Path,
    inv2_path: Path,
    out_path: Path,
) -> None:
    """Multiply the UNIT1 image by the bias-corrected, normalized INV2 image and save it."""
    unit1 = ants.image_read(str(unit1_path))
    inv2 = ants.image_read(str(inv2_path))

    # remove bias from inv2 image
    inv2_n4 = ants.abp_n4(inv2)
    inv2_n4_norm = ants.iMath(inv2_n4, "Normalize")

    unit1_inv2 = (unit1 - unit1.min()) * inv2_n4_norm
    out_path.parent.mkdir(parents=True, exist_ok=True)
    unit1_inv2.to_filename(out_path)


def main() -> None:
    """Run the BIDS-app on all UNIT1 images of the dataset."""
    args = parse_args()
    layout = bids.BIDSLayout(os.path.abspath(args.bids_path))

    unit1_paths = layout.get(
        suffix="UNIT1",
        extension=".nii.gz",
        subject=args.participant_label,
        session=args.session_label,
    )

    for unit1 in unit1_paths:
        inv2_entities = unit1.get_entities().copy()
        inv2_entities["suffix"] = "MP2RAGE"
        inv2_entities["inv"] = 2
        inv2 = layout.get(**inv2_entities)
        if len(inv2) == 0:
            raise ValueError(f"No second inversion image found for {unit1.relpath}")
        if len(inv2) > 1:
            raise ValueError(f"Multiple second inversion image found for {unit1.relpath}, not BIDS valid.")
        inv2 = inv2[0]

        out_entities = unit1.get_entities().copy()
        out_entities["suffix"] = "T1w"
        # append to existing labels, so that distinct inputs keep distinct outputs
        out_entities["acquisition"] = out_entities.get("acquisition", "") + "mp2rage"
        out_entities["reconstruction"] = out_entities.get("reconstruction", "") + "unit1xinv2"
        out_path = Path(args.derivatives_path) / layout.build_path(out_entities, absolute_paths=False)
        logging.info("processing %s %s", unit1.relpath, inv2.relpath)
        mp2rage_to_t1w(unit1.path, inv2.path, out_path)
        json_out_path = out_path.with_suffix("").with_suffix(".json")
        with open(json_out_path, "w", encoding="utf-8") as fd:
            json.dump(unit1.get_metadata(), fd, indent=2)


if __name__ == "__main__":
    main()
