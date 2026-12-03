#!/usr/bin/env python3
"""Summarize the log-spread of cumulative XUV flux in vconverge converged JSONs, to compare error-source sweeps across revisions.

Usage: python summarizeConvergedFluxSpread.py --converged <label>=<json> [...]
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


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--converged", nargs="+", required=True,
                        help="label=path pairs of Converged_Param_Dictionary.json.")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdaLoadPositiveFlux(sPath):
    """Return every positive, finite normalized cumulative flux in a converged JSON."""
    try:
        dictData = fdictLoadConvergedJson(sPath)
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot read {sPath}: {error}")
    daFlux = np.array(pd.Series(dictData["b,CumulativeXUVFlux,final"]).dropna())
    daFlux = daFlux / D_CUMULATIVE_EARTH_FLUX
    return daFlux[daFlux > 0]


def fdictSummarizeSpread(daFlux):
    """Return count, median, 95% interval and the log10 standard deviation."""
    daLogFlux = np.log10(daFlux)
    return {"iCount": int(daFlux.size), "dMedian": float(np.median(daFlux)),
            "daCi95": [float(np.percentile(daFlux, 2.5)),
                       float(np.percentile(daFlux, 97.5))],
            "dSigmaLog10": float(np.std(daLogFlux, ddof=1)),
            "dWidth95Dex": float(np.percentile(daLogFlux, 97.5)
                                 - np.percentile(daLogFlux, 2.5))}


def main():
    """Summarize every labelled converged JSON and write the JSON report."""
    args = ftParseArguments()
    dictReport = {}
    for sPair in args.converged:
        sLabel, _, sPath = sPair.partition("=")
        dictEntry = fdictSummarizeSpread(fdaLoadPositiveFlux(sPath))
        dictReport[sLabel] = dictEntry
        print(f"{sLabel:30} n {dictEntry['iCount']:5d}  median {dictEntry['dMedian']:6.0f}  "
              f"95% [{dictEntry['daCi95'][0]:5.0f}, {dictEntry['daCi95'][1]:5.0f}]  "
              f"sigma {dictEntry['dSigmaLog10']:.3f} dex  width95 {dictEntry['dWidth95Dex']:.2f} dex")
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
