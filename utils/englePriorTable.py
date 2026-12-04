"""
Generate vspace file-prior tables for the Engle XUV coefficients.

Each row is one joint draw of the four dXUVEngleMidLate coefficients in the
X-UV(5-1700 A) band, assembled from: (1) a row of the Stage-1 joint-refit
chain (native X-ray-band hinge coefficients with full covariance plus the
log-linear intrinsic-scatter law), (2) a slope/intercept draw from the
re-derived MUSCLES band conversion (2x2 covariance), (3) a persistent
per-realization deviate of the conversion's intrinsic scatter, and (4) an
optional per-realization offset z within the activity relation's population
scatter, evaluated at a reference age and folded into the intercept. In the
informed mode z is conditioned on GJ 1132's measured log(L_X/L_bol) separately
for each chain row (utils/activityOffset.py), so every row reproduces the
measurement at the reference age. The exact mode is the relation floor: the
measurement error is set to zero and the band conversion held at its adopted
coefficients without scatter, so every row has GJ 1132's present-day L_XUV
exactly and only the shape of the activity history remains uncertain. The
panchromatic mode keeps the informed z but holds the band conversion fixed in
the same way, the state reached once an X-UV SED replaces the conversion:

    a' = s a,   c' = s c,   d' = d,
    b' = s (b + z sigma_int(tau_ref)) + i + n_conv

vspace's predefined-prior mode draws all four columns from a common row, so
the correlations survive into the sweep. The constant-offset z treatment is
the bracket approximation to the age-dependent scatter law; the exact
treatment arrives with the vplanet scatter-law option.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.activityOffset import (fdaDrawConditionalOffset,  # noqa: E402
                                  fdaEvaluateActivityMeanLine,
                                  fdaEvaluateActivityScatter,
                                  ftLoadMeasuredActivity)


def fdictLoadConversion(sConversionFitPath):
    """Load the adopted MUSCLES conversion block."""
    with open(sConversionFitPath) as fileHandle:
        dictFit = json.load(fileHandle)
    return dictFit["adopted_fit"]


def fdaDrawZ(sZMode, daRows, daSigmaInt, dTauReference,
             sActivityConsistencyPath):
    """Draw the per-realization scatter offset for the requested mode."""
    if sZMode == "none":
        return np.zeros(len(daRows))
    if sZMode == "population":
        return np.random.normal(0.0, 1.0, len(daRows))
    if sActivityConsistencyPath is None:
        sys.exit(f"The {sZMode} z-mode requires --activity-consistency")
    dObservedMean, dObservedVariance = ftLoadMeasuredActivity(
        sActivityConsistencyPath)
    if sZMode == "exact":
        dObservedVariance = 0.0
    return fdaDrawConditionalOffset(
        fdaEvaluateActivityMeanLine(daRows, dTauReference), daSigmaInt,
        dObservedMean, dObservedVariance)


def ftFreezeConversion(dictConversion, iRows):
    """Return the band conversion held at its adopted coefficients, without scatter."""
    daConversionDraws = np.tile(
        [dictConversion["slope"], dictConversion["intercept"]], (iRows, 1))
    return daConversionDraws, np.zeros(iRows)


def fnWriteEnglePriorTable(sJointChainPath, sFitSummaryPath, sConversionFitPath,
                           sOutputPath, sZMode="none",
                           sActivityConsistencyPath=None,
                           dTauReference=None, iRows=100000, iSeed=42):
    """Write a 4-column X-UV-band coefficient prior table for vspace."""
    np.random.seed(iSeed)
    daChain = np.load(sJointChainPath)
    with open(sFitSummaryPath) as fileHandle:
        dictSummary = json.load(fileHandle)
    dictConversion = fdictLoadConversion(sConversionFitPath)
    if dTauReference is None:
        dTauReference = dictSummary["dPivotTau"]
    daRows = daChain[np.random.randint(0, len(daChain), iRows)]
    daConversionDraws = np.random.multivariate_normal(
        [dictConversion["slope"], dictConversion["intercept"]],
        np.array(dictConversion["covariance_slope_intercept"]), iRows)
    daConversionScatter = np.random.normal(
        0.0, dictConversion["intrinsic_scatter_dex"]
        ["fScatterPosteriorMedian"], iRows)
    if sZMode in ("exact", "panchromatic"):
        daConversionDraws, daConversionScatter = ftFreezeConversion(
            dictConversion, iRows)
    daSigmaInt = fdaEvaluateActivityScatter(daRows, dTauReference, dictSummary)
    daZ = fdaDrawZ(sZMode, daRows, daSigmaInt, dTauReference,
                   sActivityConsistencyPath)
    daSlope, daIntercept = daConversionDraws[:, 0], daConversionDraws[:, 1]
    daTable = np.column_stack([
        daSlope * daRows[:, 6],
        daSlope * (daRows[:, 7] + daZ * daSigmaInt)
        + daIntercept + daConversionScatter,
        daSlope * daRows[:, 8],
        daRows[:, 9]])
    np.savetxt(sOutputPath, daTable)
    print(f"[vaib] wrote {iRows}-row Engle X-UV prior table "
          f"(z-mode={sZMode}, tau_ref={dTauReference:.2f}) to {sOutputPath}")


def ftParseArguments():
    """Parse and return command-line arguments."""
    import argparse
    parser = argparse.ArgumentParser(
        description="Write Engle X-UV coefficient prior tables for vspace.")
    parser.add_argument("--joint-chain", required=True)
    parser.add_argument("--fit-summary", required=True)
    parser.add_argument("--conversion-fit", required=True)
    parser.add_argument("--output", required=True, nargs="+",
                        help="One or more destination table paths.")
    parser.add_argument("--z-mode", default="none",
                        choices=["none", "population", "informed",
                                 "panchromatic", "exact"])
    parser.add_argument("--activity-consistency", default=None,
                        help="Activity Consistency Check summary holding the "
                             "measured log(L_X/L_bol) (required for informed, "
                             "panchromatic and exact).")
    parser.add_argument("--tau-reference", type=float, default=None,
                        help="log10(age/Gyr) at which sigma_int is evaluated.")
    return parser.parse_args()


def main():
    """Write one prior table per requested output path."""
    args = ftParseArguments()
    for sOutputPath in args.output:
        fnWriteEnglePriorTable(
            args.joint_chain, args.fit_summary, args.conversion_fit,
            sOutputPath, sZMode=args.z_mode,
            sActivityConsistencyPath=args.activity_consistency,
            dTauReference=args.tau_reference)


if __name__ == "__main__":
    main()
