#!/usr/bin/env python3
"""Compare GJ 1132's X-ray-informed scatter offset z drawn paired with, or independently of, the refit coefficient draws.

The Activity Consistency Check conditions z on the measured log(L_X/L_bol)
separately for each refit posterior row, but saves only the z values, so the
downstream steps recombine them with unrelated rows. This script rebuilds
the X-ray Measurement Value step's uncertainty sources (reusing its
functions) and compares three states of knowledge at GJ 1132's age:

- population: z ~ N(0, 1), no measurement;
- informed, unpaired: z resampled from the saved posterior, as now;
- informed, paired: z drawn from its conditional posterior given each row,
  the Gaussian random-effects update (Gelman et al. 2013, BDA3, Section 5.4)
  z | row ~ N(sigma (y - mu) / (sigma^2 + s^2), s^2 / (sigma^2 + s^2)),
  where mu and sigma are the row's mean line and intrinsic scatter and y, s
  the measured log(L_X/L_bol) and its error.

For each it reports the implied present-day log(L_X/L_bol), which must
reproduce the measurement when the update is correct, and the cumulative-flux
distribution with the X-ray Measurement Value step's anchoring.

Usage: python comparePairedInformedOffset.py --joint-chain <npy>
       --fit-summary <json> --conversion-fit <json> --activity-consistency <json>
       --z-offsets <txt> --converged-flux <json> --output <json>
"""

import argparse
import json
import pathlib
import sys

import numpy as np

S_REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S_REPOSITORY))
sys.path.insert(0, str(S_REPOSITORY / "X-rayMeasurementValue"))

import dataXrayMeasurementValue as xrayValue  # noqa: E402
from utils.cumulativeXuv import daExtractFluxValues  # noqa: E402


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for sName in ("joint-chain", "fit-summary", "conversion-fit",
                  "activity-consistency", "z-offsets", "converged-flux", "output"):
        parser.add_argument(f"--{sName}", required=True)
    return parser.parse_args()


def fdictLoadJson(sPath):
    """Return a parsed JSON file, exiting with a message if it cannot be read."""
    try:
        with open(sPath) as fileHandle:
            return json.load(fileHandle)
    except (OSError, json.JSONDecodeError) as error:
        sys.exit(f"Cannot read {sPath}: {error}")


def fdaDrawPairedZ(dictSources, dObservedMean, dObservedVariance):
    """Draw z from its conditional posterior given each source row's mean line and scatter."""
    daSigma = dictSources["daSigmaInt"]
    daTotalVariance = daSigma ** 2 + dObservedVariance
    daMean = daSigma * (dObservedMean - dictSources["daNative"]) / daTotalVariance
    daStandardDeviation = np.sqrt(dObservedVariance / daTotalVariance)
    return daMean + daStandardDeviation * np.random.normal(0.0, 1.0, daSigma.size)


def fdictSummarizeState(dictSources, daReferenceOffset, dSweepMedian, sLabel):
    """Return the implied present-day activity and the anchored flux summary."""
    daPresentActivity = dictSources["daNative"] + dictSources["daZ"] * dictSources["daSigmaInt"]
    daFlux = xrayValue.fdaAnchorFlux(xrayValue.fdaComposeOffset(dictSources),
                                     daReferenceOffset, dSweepMedian)
    dictSummary = xrayValue.fdictSummarizeFlux(daFlux, sLabel)
    dictSummary["daPresentLogLxLbolMeanStd"] = [float(np.mean(daPresentActivity)),
                                                float(np.std(daPresentActivity))]
    dictSummary["dictVarianceBySource"] = xrayValue.fdictVarianceBySource(dictSources, ())
    return dictSummary


def fdictBuildStates(args):
    """Return population, unpaired-informed and paired-informed source draws."""
    daChain = np.load(args.joint_chain)
    dictSummary = fdictLoadJson(args.fit_summary)
    dictConversion = fdictLoadJson(args.conversion_fit)["adopted_fit"]
    daInformed = np.loadtxt(args.z_offsets)
    dictPopulation = xrayValue.fdictSampleSources(
        daChain, dictSummary, dictConversion, daInformed, "population")
    dictUnpaired = dict(dictPopulation, daZ=xrayValue.fdaDrawZ(
        "informed", daInformed, dictPopulation["daZ"].size))
    dObservedMean, dObservedStd = fdictLoadJson(args.activity_consistency)["observed_log_lx_lbol"]
    dictPaired = dict(dictPopulation, daZ=fdaDrawPairedZ(
        dictPopulation, dObservedMean, dObservedStd ** 2))
    return {"population": dictPopulation, "informedUnpaired": dictUnpaired,
            "informedPaired": dictPaired}


def main():
    """Compare the three states of knowledge and write the JSON report."""
    np.random.seed(xrayValue.I_SEED)
    args = ftParseArguments()
    dictStates = fdictBuildStates(args)
    dSweepMedian = float(np.median(daExtractFluxValues(
        xrayValue.fdictLoadConvergedJson(args.converged_flux))))
    daReferenceOffset = xrayValue.fdaComposeOffset(dictStates["population"])
    dictReport = {"dictMeasuredLogLxLbol": fdictLoadJson(args.activity_consistency)["observed_log_lx_lbol"]}
    for sKey, dictSources in dictStates.items():
        dictReport[sKey] = fdictSummarizeState(dictSources, daReferenceOffset, dSweepMedian, sKey)
        dictState = dictReport[sKey]
        print(f"{sKey:18} present log(Lx/Lbol) {dictState['daPresentLogLxLbolMeanStd'][0]:+.3f}"
              f" +/- {dictState['daPresentLogLxLbolMeanStd'][1]:.3f}  flux median {dictState['median']:.0f}"
              f" [{dictState['ci95'][0]:.0f}, {dictState['ci95'][1]:.0f}]  sigma_log10 {dictState['sigma_log10']:.3f}")
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)


if __name__ == "__main__":
    main()
