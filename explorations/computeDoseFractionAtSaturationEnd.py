#!/usr/bin/env python3
"""Compute the fraction of each trial's final cumulative XUV dose already received when its own saturated phase ends.

Uses the Accumulation History step's trajectory loader, so each trial's
saturation end is 10^d from its own sampled Engle break d.

Usage: python computeDoseFractionAtSaturationEnd.py --sweep-directory <dir>
       --output <json>
"""

import argparse
import json
import pathlib
import sys

import numpy as np

S_REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S_REPOSITORY / "AccumulationHistory"))

import dataAccumulationHistory as accumulation  # noqa: E402


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-directory", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdaFractionAtSaturationEnd(listTrajectories, daSaturationAges):
    """Return each trial's dose fraction at its own saturation end."""
    return np.array([np.interp(dSaturationAge, daAge, daFlux) / daFlux[-1]
                     for (daAge, daFlux), dSaturationAge
                     in zip(listTrajectories, daSaturationAges)])


def main():
    """Summarize the dose fraction at saturation end and write the JSON report."""
    args = ftParseArguments()
    try:
        listTrajectories, daSaturationAges, _ = \
            accumulation.flistLoadTrajectories(args.sweep_directory)
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot load trajectories from {args.sweep_directory}: {error}")
    daFraction = fdaFractionAtSaturationEnd(listTrajectories, daSaturationAges)
    dictReport = {"iTrials": int(daFraction.size),
                  "dMean": float(np.mean(daFraction)),
                  "dMedian": float(np.median(daFraction)),
                  "daCi95": [float(np.percentile(daFraction, 2.5)),
                             float(np.percentile(daFraction, 97.5))]}
    print(json.dumps(dictReport, indent=1))
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
