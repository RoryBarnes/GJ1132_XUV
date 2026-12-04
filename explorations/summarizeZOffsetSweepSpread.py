#!/usr/bin/env python3
"""Summarize the Z-Offset sweep's cumulative-flux samples with the X-ray Measurement Value step's statistics.

Usage: python summarizeZOffsetSweepSpread.py --samples <label>=<txt> [...] --output <json>
"""

import argparse
import json
import pathlib
import sys

import numpy as np

S_REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S_REPOSITORY / "X-rayMeasurementValue"))

import dataXrayMeasurementValue as xrayValue  # noqa: E402


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", nargs="+", required=True,
                        help="label=path pairs of flux sample files (.txt).")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdaLoadPositiveFlux(sPath):
    """Return the positive flux samples in a text file, exiting if unreadable."""
    try:
        daFlux = np.atleast_1d(np.loadtxt(sPath))
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot read flux samples from {sPath}: {error}")
    return daFlux[daFlux > 0]


def main():
    """Summarize each labelled sample file and write the JSON report."""
    args = ftParseArguments()
    dictReport = {}
    for sPair in args.samples:
        sLabel, _, sPath = sPair.partition("=")
        dictReport[sLabel] = xrayValue.fdictSummarizeFlux(
            fdaLoadPositiveFlux(sPath), sLabel)
        dictState = dictReport[sLabel]
        print(f"{sLabel:26} n {len(fdaLoadPositiveFlux(sPath))}  median "
              f"{dictState['median']:.0f}  95% [{dictState['ci95'][0]:.0f}, "
              f"{dictState['ci95'][1]:.0f}]  sigma_log10 {dictState['sigma_log10']:.3f}")
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
