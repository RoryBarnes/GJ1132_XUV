#!/usr/bin/env python3
"""Summarize age-sample files (years): median, KDE mode, and 68% and 95% credible intervals in Gyr.

Usage: python summarizeAgeSamples.py --samples <label>=<txt> [...] --output <json>
"""

import argparse
import json
import sys

import numpy as np
from scipy.stats import gaussian_kde

D_YEARS_PER_GYR = 1e9
I_MODE_GRID_POINTS = 4000


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", nargs="+", required=True,
                        help="label=path pairs of age-sample files (years).")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdaLoadAgesGyr(sPath):
    """Return the finite ages in a sample file, in Gyr, exiting if unreadable."""
    try:
        daAge = np.atleast_1d(np.loadtxt(sPath)) / D_YEARS_PER_GYR
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot read age samples from {sPath}: {error}")
    return daAge[np.isfinite(daAge)]


def fdKernelDensityMode(daAge):
    """Return the peak of a Gaussian kernel density estimate (Scott's rule)."""
    daGrid = np.linspace(daAge.min(), daAge.max(), I_MODE_GRID_POINTS)
    return float(daGrid[np.argmax(gaussian_kde(daAge)(daGrid))])


def fdictSummarizeAges(daAge):
    """Return count, median, mode, mean, and the 68% and 95% intervals."""
    daPercentiles = np.percentile(daAge, [2.5, 16, 50, 84, 97.5])
    return {"iCount": int(daAge.size), "dMedianGyr": float(daPercentiles[2]),
            "dModeGyr": fdKernelDensityMode(daAge),
            "dMeanGyr": float(np.mean(daAge)),
            "daCi68Gyr": [float(daPercentiles[1]), float(daPercentiles[3])],
            "daCi95Gyr": [float(daPercentiles[0]), float(daPercentiles[4])]}


def main():
    """Summarize each labelled age-sample file and write the JSON report."""
    args = ftParseArguments()
    dictReport = {}
    for sPair in args.samples:
        sLabel, _, sPath = sPair.partition("=")
        dictReport[sLabel] = fdictSummarizeAges(fdaLoadAgesGyr(sPath))
        dictEntry = dictReport[sLabel]
        print(f"{sLabel:22} n {dictEntry['iCount']}  median "
              f"{dictEntry['dMedianGyr']:.2f}  mode {dictEntry['dModeGyr']:.2f}  "
              f"68% [{dictEntry['daCi68Gyr'][0]:.2f}, {dictEntry['daCi68Gyr'][1]:.2f}]  "
              f"95% [{dictEntry['daCi95Gyr'][0]:.2f}, {dictEntry['daCi95Gyr'][1]:.2f}] Gyr")
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
