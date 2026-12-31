"""Build distributional quantitative standards (mean, std, percentiles) for one JSON array key in each given data file."""

import argparse
import json
import os
import sys

import numpy as np

DICT_METRICS = {
    "mean": ("index:mean", "mean", np.mean),
    "std": ("index:std", "std", np.std),
    "p5": ("index:p5", "percentile_5", lambda da: np.percentile(da, 5)),
    "p50": ("index:p50", "percentile_50", lambda da: np.percentile(da, 50)),
    "p95": ("index:p95", "percentile_95", lambda da: np.percentile(da, 95)),
}


def fdaLoadJsonArray(sFullPath, sKey):
    """Load one array from a JSON file, unwrapping vconverge's double encoding."""
    if not os.path.isfile(sFullPath):
        sys.exit(f"ERROR: data file not found: {sFullPath}")
    with open(sFullPath, encoding="utf-8") as fileHandle:
        dictData = json.load(fileHandle)
    if isinstance(dictData, str):
        dictData = json.loads(dictData)
    if not isinstance(dictData, dict) or sKey not in dictData:
        sys.exit(f"ERROR: key {sKey!r} not found in {sFullPath}")
    return np.asarray(dictData[sKey], dtype=float)


def ffBootstrapRelativeError(daValues, fnMetric, iResamples, iSeed):
    """Return the bootstrap standard error of a metric divided by its value."""
    generatorRandom = np.random.default_rng(iSeed)
    iCount = len(daValues)
    daReplicates = np.array([
        fnMetric(daValues[generatorRandom.integers(0, iCount, iCount)])
        for _ in range(iResamples)
    ])
    return float(np.std(daReplicates) / abs(fnMetric(daValues)))


def fdictBuildStandard(sDataFile, sKey, sMetric, daValues, dictOptions):
    """Assemble one standard entry with a bootstrap-justified tolerance."""
    sAccessPath, sMetricKind, fnMetric = DICT_METRICS[sMetric]
    fRelativeError = ffBootstrapRelativeError(
        daValues, fnMetric, dictOptions["iResamples"], dictOptions["iSeed"])
    sModel = sDataFile.split("/")[0]
    return {
        "sName": f"f{sModel}{sKey.split(',')[1]}{sMetric.capitalize()}",
        "sDataFile": sDataFile,
        "sAccessPath": f"key:{sKey},{sAccessPath}",
        "fValue": float(fnMetric(daValues)),
        "sUnit": dictOptions["sUnit"],
        "sMetricKind": sMetricKind,
        "iSampleSize": int(len(daValues)),
        "fObservedCv": float(np.std(daValues) / abs(np.mean(daValues))),
        "fRtol": max(dictOptions["fMinRtol"], 3.0 * fRelativeError),
    }


def main():
    parserArguments = argparse.ArgumentParser(description=__doc__)
    parserArguments.add_argument("sStepDirectory")
    parserArguments.add_argument("sKey")
    parserArguments.add_argument("sOutputPath")
    parserArguments.add_argument("listDataFiles", nargs="+")
    parserArguments.add_argument("--unit", default="")
    parserArguments.add_argument("--min-rtol", type=float, default=0.05)
    parserArguments.add_argument("--resamples", type=int, default=2000)
    parserArguments.add_argument("--seed", type=int, default=20261224)
    argsParsed = parserArguments.parse_args()
    dictOptions = {"sUnit": argsParsed.unit, "fMinRtol": argsParsed.min_rtol,
                   "iResamples": argsParsed.resamples, "iSeed": argsParsed.seed}
    listStandards = []
    for sDataFile in argsParsed.listDataFiles:
        daValues = fdaLoadJsonArray(
            os.path.join(argsParsed.sStepDirectory, sDataFile), argsParsed.sKey)
        for sMetric in DICT_METRICS:
            listStandards.append(fdictBuildStandard(
                sDataFile, argsParsed.sKey, sMetric, daValues, dictOptions))
    dictOutput = {"fDefaultRtol": argsParsed.min_rtol,
                  "sStochasticityClassification": "stochastic",
                  "listStandards": listStandards}
    with open(argsParsed.sOutputPath, "w", encoding="utf-8") as fileHandle:
        json.dump(dictOutput, fileHandle, indent=4)
        fileHandle.write("\n")
    print(f"Wrote {len(listStandards)} standards to {argsParsed.sOutputPath}")


if __name__ == "__main__":
    main()
