#!/usr/bin/env python3
"""Count the cumulative-flux samples the former shared [20, 4000] flux window discarded, and its effect on the statistics.

The window was applied to every statistic by utils/cumulativeXuv.py until it was
removed on 2026-11-10; its bounds are recorded here so the comparison stays
reproducible.

Usage: python countFluxWindowExclusions.py --converged <label>=<json> [...]
       --output <json>
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

S_REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S_REPOSITORY))

from utils.cumulativeXuv import (D_CUMULATIVE_EARTH_FLUX,  # noqa: E402
                                 fdictLoadConvergedJson)

D_LOWER_BOUND = 20
D_UPPER_BOUND = 4e3


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--converged", nargs="+", required=True,
                        help="label=path pairs of Converged_Param_Dictionary.json.")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdaLoadUnfilteredFlux(sPath):
    """Return every finite normalized cumulative flux in a converged JSON."""
    try:
        dictData = fdictLoadConvergedJson(sPath)
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot read {sPath}: {error}")
    daFlux = np.array(pd.Series(dictData["b,CumulativeXUVFlux,final"]).dropna())
    return daFlux / D_CUMULATIVE_EARTH_FLUX


def fdictSummarize(daFlux):
    """Return median, mean and the 95% interval of a flux sample."""
    return {"iCount": int(daFlux.size), "dMedian": float(np.median(daFlux)),
            "dMean": float(np.mean(daFlux)),
            "daCi95": [float(np.percentile(daFlux, 2.5)),
                       float(np.percentile(daFlux, 97.5))]}


def fdictCompareWindow(daFlux):
    """Compare statistics with and without the shared flux window."""
    baInside = (daFlux >= D_LOWER_BOUND) & (daFlux <= D_UPPER_BOUND)
    return {"iBelowWindow": int(np.sum(daFlux < D_LOWER_BOUND)),
            "iAboveWindow": int(np.sum(daFlux > D_UPPER_BOUND)),
            "dFractionExcluded": float(1 - baInside.mean()),
            "dMaximum": float(daFlux.max()),
            "dictAll": fdictSummarize(daFlux),
            "dictWindowed": fdictSummarize(daFlux[baInside])}


def main():
    """Report the window's exclusions for every labelled converged JSON."""
    args = ftParseArguments()
    dictReport = {"daWindow": [D_LOWER_BOUND, D_UPPER_BOUND]}
    for sPair in args.converged:
        sLabel, _, sPath = sPair.partition("=")
        dictEntry = fdictCompareWindow(fdaLoadUnfilteredFlux(sPath))
        dictReport[sLabel] = dictEntry
        print(f"{sLabel:24} excluded {100 * dictEntry['dFractionExcluded']:5.2f}% "
              f"(below {dictEntry['iBelowWindow']}, above {dictEntry['iAboveWindow']}, "
              f"max {dictEntry['dMaximum']:.0f}) | all: median "
              f"{dictEntry['dictAll']['dMedian']:.0f} mean {dictEntry['dictAll']['dMean']:.0f} "
              f"95% [{dictEntry['dictAll']['daCi95'][0]:.0f}, {dictEntry['dictAll']['daCi95'][1]:.0f}]"
              f" | windowed: mean {dictEntry['dictWindowed']['dMean']:.0f} 95% "
              f"[{dictEntry['dictWindowed']['daCi95'][0]:.0f}, {dictEntry['dictWindowed']['daCi95'][1]:.0f}]")
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
