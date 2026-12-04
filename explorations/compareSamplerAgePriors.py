#!/usr/bin/env python3
"""
Compare each A14 sampler's age posterior to candidate age-prior files.

Reports age percentiles for every sampler's cached samples and for every
age-prior file supplied, plus the two-sample Kolmogorov-Smirnov distance
(Press et al. 2007, Numerical Recipes 3rd ed., Section 14.3.3) between
each sampler's ages and each prior. The likelihood (L_XUV) constrains age
only weakly, so a sampler's age posterior should track the prior it used.

Usage: python compareSamplerAgePriors.py --samples <label>=<npz> [...]
       --prior <label>=<txt> [...] --output <json>
"""

import argparse
import json
import sys

import numpy as np
from scipy import stats

I_AGE_COLUMN = 3
DA_PERCENTILES = [2.5, 16, 50, 84, 97.5]
T_AGE_BOUNDS_GYR = (1.0, 13.0)


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", required=True, action="append",
                        help="label=path to a sampler .npz with a 'samples' array")
    parser.add_argument("--prior", required=True, action="append",
                        help="label=path to an age-sample file in years")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def fdictLoadLabeled(listEntries, fnLoader):
    """Load every label=path entry with the given loader."""
    dictLoaded = {}
    for sEntry in listEntries:
        sLabel, sPath = sEntry.split("=", 1)
        try:
            dictLoaded[sLabel] = fnLoader(sPath)
        except (OSError, KeyError, ValueError) as error:
            sys.exit(f"ERROR: could not load {sPath}: {error}")
    return dictLoaded


def fdaLoadSamplerAges(sPath):
    """Return a sampler's age column in Gyr."""
    return np.load(sPath)["samples"][:, I_AGE_COLUMN]


def fdaLoadPriorAges(sPath):
    """Return prior ages in Gyr, restricted to the A14 age bounds."""
    daAgeGyr = np.loadtxt(sPath) / 1e9
    return daAgeGyr[(daAgeGyr >= T_AGE_BOUNDS_GYR[0]) & (daAgeGyr <= T_AGE_BOUNDS_GYR[1])]


def fdictSummarize(dictSamplers, dictPriors):
    """Percentiles for every distribution and KS distances sampler-vs-prior."""
    dictReport = {"daPercentiles": DA_PERCENTILES, "dictAgeGyr": {}, "dictKsDistance": {}}
    for sLabel, daAge in {**dictSamplers, **dictPriors}.items():
        dictReport["dictAgeGyr"][sLabel] = np.percentile(daAge, DA_PERCENTILES).round(2).tolist()
    for sSampler, daAge in dictSamplers.items():
        dictReport["dictKsDistance"][sSampler] = {
            sPrior: round(float(stats.ks_2samp(daAge, daPrior).statistic), 3)
            for sPrior, daPrior in dictPriors.items()}
    return dictReport


def main():
    """Summarize and save the sampler-versus-prior comparison."""
    args = ftParseArguments()
    dictReport = fdictSummarize(fdictLoadLabeled(args.samples, fdaLoadSamplerAges),
                                fdictLoadLabeled(args.prior, fdaLoadPriorAges))
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)
    print(json.dumps(dictReport, indent=2))


if __name__ == "__main__":
    main()
