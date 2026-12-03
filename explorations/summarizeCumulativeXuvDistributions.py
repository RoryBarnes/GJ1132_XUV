"""Summarize each sweep's cumulative-XUV distribution in Earth units for comparison with the manuscript table."""

import argparse
import json
import pathlib

import numpy as np

CUMULATIVE_XUV_KEY = "b,CumulativeXUVFlux,final"
EARTH_CUMULATIVE_XUV_WATTS = 9.8e15


def fdictLoadPossiblyDoubleEncoded(pathFile):
    """Return the parsed JSON, unwrapping a payload stored as a JSON string."""
    dictParsed = json.loads(pathFile.read_text())
    if isinstance(dictParsed, str):
        dictParsed = json.loads(dictParsed)
    return dictParsed


def fdaReadCumulativeXuvEarthUnits(pathConvergedDictionary):
    """Return the sweep's cumulative XUV samples normalized to Earth's dose."""
    dictPayload = fdictLoadPossiblyDoubleEncoded(pathConvergedDictionary)
    daFlux = np.asarray(dictPayload[CUMULATIVE_XUV_KEY], dtype=float)
    return daFlux / EARTH_CUMULATIVE_XUV_WATTS


def fdictSummarizeDistribution(sSweepName, daEarthUnits):
    """Return mean, 95% interval, and the interval's width factor."""
    fLower, fUpper = np.percentile(daEarthUnits, [2.5, 97.5])
    return {
        "sSweep": sSweepName,
        "iSamples": int(daEarthUnits.size),
        "fMean": float(np.mean(daEarthUnits)),
        "fLower95": float(fLower),
        "fUpper95": float(fUpper),
        "fRangeFactor": float(fUpper / fLower) if fLower > 0 else None,
    }


def flistSummarizeSweeps(listConvergedPaths):
    """Return one distribution summary per readable converged dictionary."""
    listSummaries = []
    for pathConverged in listConvergedPaths:
        pathResolved = pathlib.Path(pathConverged)
        if not pathResolved.is_file():
            print(f"skipped (missing): {pathResolved}")
            continue
        sSweepName = str(pathResolved.parent.parent)
        listSummaries.append(
            fdictSummarizeDistribution(sSweepName,
                                       fdaReadCumulativeXuvEarthUnits(pathResolved)))
    return listSummaries


def fnWriteSummaries(listSummaries, pathOutput):
    """Write the summaries as JSON and echo a human-readable table."""
    pathOutput.parent.mkdir(parents=True, exist_ok=True)
    pathOutput.write_text(json.dumps(listSummaries, indent=2))
    print(f"{'SWEEP':52} {'N':>5} {'MEAN':>8} {'95% INTERVAL':>20} {'FACTOR':>8}")
    for dictSummary in listSummaries:
        sInterval = f"[{dictSummary['fLower95']:.0f}, {dictSummary['fUpper95']:.0f}]"
        sFactor = "n/a" if dictSummary["fRangeFactor"] is None \
            else f"{dictSummary['fRangeFactor']:.1f}"
        print(f"{dictSummary['sSweep'][:52]:52} {dictSummary['iSamples']:>5} "
              f"{dictSummary['fMean']:>8.0f} {sInterval:>20} {sFactor:>8}")
    print(f"\nEarth normalization: {EARTH_CUMULATIVE_XUV_WATTS:.1e} W")
    print(f"wrote {pathOutput}")


def fnMain():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saConvergedDictionaries", nargs="+",
                        help="paths to Converged_Param_Dictionary.json files")
    parser.add_argument("--output",
                        default="explorations/cumulativeXuvDistributions.json")
    dictArguments = parser.parse_args()
    fnWriteSummaries(flistSummarizeSweeps(dictArguments.saConvergedDictionaries),
                     pathlib.Path(dictArguments.output))


if __name__ == "__main__":
    fnMain()
