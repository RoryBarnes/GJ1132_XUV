#!/usr/bin/env python3
"""Compare vconverge trials whose cumulative flux exceeds a threshold with the rest: did they complete, and what inputs drove them?

Usage: python inspectExtremeFluxTrials.py --sweep-directory <dir>
       --threshold <flux, Earth units> --output <json>
"""

import argparse
import glob
import json
import os
import pathlib
import re
import sys

import numpy as np

S_REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S_REPOSITORY))

from utils.cumulativeXuv import D_CUMULATIVE_EARTH_FLUX  # noqa: E402

SA_STAR_OPTIONS = ("dXUVEngleMidLateA", "dXUVEngleMidLateB",
                   "dXUVEngleMidLateC", "dXUVEngleMidLateD")
S_FINAL_FLUX = r"\(CumulativeXUVFlux\) Cumulative XUV flux \[W/m\^2\]: (\S+)"


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-directory", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdReadOption(sPath, sKey):
    """Return a float option from a vplanet input file, or NaN."""
    with open(sPath) as fileHandle:
        for sLine in fileHandle:
            listWords = sLine.split()
            if len(listWords) >= 2 and listWords[0] == sKey:
                return float(listWords[1])
    return float("nan")


def fdictReadTrial(sTrial):
    """Return one trial's final flux, completion flag and sampled inputs."""
    with open(os.path.join(sTrial, "gj1132.log")) as fileHandle:
        listFlux = re.findall(S_FINAL_FLUX, fileHandle.read())
    with open(os.path.join(sTrial, "vplanet_log")) as fileHandle:
        bCompleted = "Simulation completed." in fileHandle.read()
    dictTrial = {sKey: fdReadOption(os.path.join(sTrial, "star.in"), sKey)
                 for sKey in SA_STAR_OPTIONS}
    dictTrial["dStopTimeGyr"] = fdReadOption(
        os.path.join(sTrial, "vpl.in"), "dStopTime") / 1e9
    dictTrial["dFlux"] = float(listFlux[-1]) / D_CUMULATIVE_EARTH_FLUX
    dictTrial["bCompleted"] = bCompleted
    return dictTrial


def flistReadSweep(sSweepDirectory):
    """Return every readable trial in a sweep directory."""
    listTrials = []
    for sTrial in sorted(glob.glob(os.path.join(sSweepDirectory, "*_xuv_rand_*"))):
        try:
            listTrials.append(fdictReadTrial(sTrial))
        except (OSError, ValueError, IndexError):
            continue
    return listTrials


def fdictDescribeGroup(listTrials, listAll):
    """Return a group's count, completion and its inputs' percentiles in the sweep."""
    dictGroup = {"iCount": len(listTrials),
                 "dFractionCompleted": float(np.mean([d["bCompleted"] for d in listTrials]))}
    for sKey in SA_STAR_OPTIONS + ("dStopTimeGyr",):
        daAll = np.array([d[sKey] for d in listAll])
        daGroup = np.array([d[sKey] for d in listTrials])
        dictGroup[sKey] = {"dMedian": float(np.median(daGroup)),
                           "dMedianPercentileInSweep": float(
                               np.mean(daAll < np.median(daGroup)) * 100)}
    return dictGroup


def main():
    """Describe the extreme and ordinary trials and write the JSON report."""
    args = ftParseArguments()
    listAll = flistReadSweep(args.sweep_directory)
    listExtreme = [d for d in listAll if d["dFlux"] > args.threshold]
    listOrdinary = [d for d in listAll if d["dFlux"] <= args.threshold]
    dictReport = {"dThreshold": args.threshold, "iTrials": len(listAll),
                  "dictExtreme": fdictDescribeGroup(listExtreme, listAll),
                  "dictOrdinary": fdictDescribeGroup(listOrdinary, listAll)}
    print(json.dumps(dictReport, indent=1))
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
