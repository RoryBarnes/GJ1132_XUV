#!/usr/bin/env python3
"""Reproduce the Engle (2024) frequentist activity-age fit and test whether its uncertainties cover the data.

Engle (2024, ApJ 960, 62) fits log(L_X/L_bol) against log(age/Gyr) with the
continuous two-segment hinge y = a x + b + c max(x - d, 0) using scipy
least_squares and no intrinsic-scatter term. This script refits the verbatim
paper table both weighted by the tabulated log(L_X/L_bol) errors and
unweighted, compares each with the published coefficients, and then asks
whether the published model explains the scatter of the data:

1. chi-square goodness of fit of the weighted fit (Press et al. 2007,
   Numerical Recipes, 3rd ed., Section 15.1), with and without the age errors
   propagated by the effective-variance method (Orear 1982, Am. J. Phys. 50,
   912);
2. the fraction of stars whose normalized residual exceeds 1, 2 and 3 sigma,
   compared with the Gaussian expectation by an exact binomial test;
3. the coverage of the predictive band the pipeline used through June 2026:
   published coefficients drawn as independent Gaussians, plus each star's
   measurement error;
4. the intrinsic scatter needed for chi^2/dof = 1 (Tremaine et al. 2002, ApJ
   574, 740), and its maximum-likelihood value with a likelihood-ratio test
   against zero scatter, whose null distribution on the boundary is the
   50:50 mixture of chi^2_0 and chi^2_1 (Self & Liang 1987, JASA 82, 605).

Usage: python reproduceEngleActivityFit.py
       --xray-table ../JointSamplePreparation/paperTables/midlateMXray.csv
       --output engleActivityFitReproduction.json
"""

import argparse
import csv
import json
import sys

import numpy as np
from scipy import optimize, stats

# Engle (2024) mid-late (M2.5-6.5) log(L_X/L_bol) hinge coefficients (a, b, c, d).
DA_PUBLISHED_COEFFICIENTS = np.array([-0.2542, -3.2064, -3.1416, 0.3516])
# X-UV-band coefficients and 1-sigma errors the pipeline drew as independent
# Gaussians through June 2026; they are the L_X/L_bol fit mapped through
# Engle's MUSCLES conversion log(L_XUV/L_bol) = 0.5728 log(L_X/L_bol) - 1.0509.
DA_PUBLISHED_XUV_COEFFICIENTS = np.array([-0.1456, -2.8876, -1.8187, 0.3545])
DA_PUBLISHED_XUV_ERRORS = np.array([0.0911, 0.0439, 0.2412, 0.0604])
D_CONVERSION_SLOPE = 0.5728
T_BREAK_BOUNDS = (-1.2, 1.2)
I_BREAK_STARTS = 25
I_PREDICTIVE_DRAWS = 50000
I_SEED = 42
LIST_SIGMA_THRESHOLDS = [1.0, 2.0, 3.0]


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xray-table", required=True,
                        help="verbatim Engle (2024) X-ray table (CSV)")
    parser.add_argument("--output", required=True, help="output JSON path")
    return parser.parse_args()


def fdictLoadXrayTable(sPath):
    """Return log age, its error, log(L_X/L_bol) and its error as arrays."""
    listColumns = ["log_age_gyr", "log_age_err", "log_lx_lbol", "log_lx_lbol_err"]
    try:
        with open(sPath, newline="") as fileHandle:
            listRows = list(csv.DictReader(fileHandle))
        return {sColumn: np.array([float(dictRow[sColumn]) for dictRow in listRows])
                for sColumn in listColumns}
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Cannot read the X-ray table {sPath}: {error}")


def fdaHinge(daCoefficients, daX):
    """Evaluate the continuous two-segment hinge y = a x + b + c max(x-d, 0)."""
    dA, dB, dC, dD = daCoefficients
    return dA * daX + dB + dC * np.maximum(daX - dD, 0.0)


def fdaLocalSlope(daCoefficients, daX):
    """Return the hinge's local slope at each abscissa."""
    dA, _, dC, dD = daCoefficients
    return dA + dC * (daX >= dD)


def fresultFitHinge(daX, daY, daSigma):
    """Least-squares hinge fit, restarted across the break range; return the best."""
    daLower = [-np.inf, -np.inf, -np.inf, T_BREAK_BOUNDS[0]]
    daUpper = [np.inf, np.inf, np.inf, T_BREAK_BOUNDS[1]]
    resultBest = None
    for dBreakStart in np.linspace(*T_BREAK_BOUNDS, I_BREAK_STARTS):
        daStart = np.array([*DA_PUBLISHED_COEFFICIENTS[:3], dBreakStart])
        result = optimize.least_squares(
            lambda daP: (daY - fdaHinge(daP, daX)) / daSigma, daStart,
            bounds=(daLower, daUpper))
        if resultBest is None or result.cost < resultBest.cost:
            resultBest = result
    return resultBest


def fdaCovariance(result, bScaleByResidualVariance):
    """Return the coefficient covariance (J^T J)^-1, optionally scaled by chi^2/dof."""
    daJacobian = result.jac
    daCovariance = np.linalg.pinv(daJacobian.T @ daJacobian)
    if bScaleByResidualVariance:
        iDegreesOfFreedom = result.fun.size - daJacobian.shape[1]
        daCovariance *= 2.0 * result.cost / iDegreesOfFreedom
    return daCovariance


def fdictSummarizeFit(result, bScaleByResidualVariance):
    """Return coefficients, errors and their offsets from the published values."""
    daCovariance = fdaCovariance(result, bScaleByResidualVariance)
    daErrors = np.sqrt(np.diag(daCovariance))
    return {"daCoefficients": result.x.tolist(), "daErrors": daErrors.tolist(),
            "daPublishedCoefficients": DA_PUBLISHED_COEFFICIENTS.tolist(),
            "daOffsetFromPublished": (result.x - DA_PUBLISHED_COEFFICIENTS).tolist(),
            "daCovariance": daCovariance.tolist()}


def fdictChiSquare(daResiduals, iParameters):
    """Return chi^2, degrees of freedom, reduced chi^2 and the p-value."""
    dChiSquare = float(np.sum(daResiduals ** 2))
    iDegreesOfFreedom = daResiduals.size - iParameters
    return {"dChiSquare": dChiSquare, "iDegreesOfFreedom": iDegreesOfFreedom,
            "dReducedChiSquare": dChiSquare / iDegreesOfFreedom,
            "dPValue": float(stats.chi2.sf(dChiSquare, iDegreesOfFreedom))}


def fdaEffectiveSigma(daCoefficients, dictData):
    """Return measurement errors with age errors propagated (effective variance)."""
    daSlope = fdaLocalSlope(daCoefficients, dictData["log_age_gyr"])
    return np.sqrt(dictData["log_lx_lbol_err"] ** 2 +
                   (daSlope * dictData["log_age_err"]) ** 2)


def fdictExceedanceTest(daNormalizedResiduals):
    """Compare |residual| > k sigma counts with the Gaussian expectation."""
    dictTests = {}
    iStars = daNormalizedResiduals.size
    for dThreshold in LIST_SIGMA_THRESHOLDS:
        iOutside = int(np.sum(np.abs(daNormalizedResiduals) > dThreshold))
        dExpected = float(2.0 * stats.norm.sf(dThreshold))
        resultTest = stats.binomtest(iOutside, iStars, dExpected, alternative="greater")
        dictTests[f"{dThreshold:g}sigma"] = {
            "iOutside": iOutside, "iStars": iStars,
            "dObservedFraction": iOutside / iStars, "dExpectedFraction": dExpected,
            "dBinomialPValue": float(resultTest.pvalue)}
    return dictTests


def fdaDrawPublishedPredictions(daX):
    """Return log(L_X/L_bol) predictions from published coefficients drawn as independent Gaussians."""
    generator = np.random.default_rng(I_SEED)
    daXuvDraws = generator.normal(DA_PUBLISHED_XUV_COEFFICIENTS, DA_PUBLISHED_XUV_ERRORS,
                                  size=(I_PREDICTIVE_DRAWS, 4))
    daRatioDraws = daXuvDraws.copy()
    daRatioDraws[:, :3] /= D_CONVERSION_SLOPE
    daRatioDraws[:, 1] = (daXuvDraws[:, 1] + 1.0509) / D_CONVERSION_SLOPE
    return fdaHinge(daRatioDraws.T[:, :, None], daX[None, :])


def fdictPredictiveCoverage(dictData):
    """Return the fraction of stars inside the published model's 68% and 95% predictive bands."""
    daPredictions = fdaDrawPublishedPredictions(dictData["log_age_gyr"])
    daCenter = np.median(daPredictions, axis=0)
    daCoefficientSigma = 0.5 * np.subtract(*np.percentile(daPredictions, [84.135, 15.865], axis=0))
    daTotalSigma = np.hypot(daCoefficientSigma, dictData["log_lx_lbol_err"])
    daOffset = np.abs(dictData["log_lx_lbol"] - daCenter)
    dictCoverage = {"dMedianCoefficientSigmaDex": float(np.median(daCoefficientSigma))}
    for sBand, dZ in (("68", 1.0), ("95", 1.959964)):
        dictCoverage[f"dFractionInside{sBand}CoefficientOnly"] = float(np.mean(daOffset <= dZ * daCoefficientSigma))
        dictCoverage[f"dFractionInside{sBand}WithMeasurementError"] = float(np.mean(daOffset <= dZ * daTotalSigma))
    return dictCoverage


def fdNegativeLogLikelihood(daParameters, daX, daY, daSigma):
    """Gaussian negative log-likelihood of the hinge with a constant intrinsic scatter."""
    daVariance = daSigma ** 2 + daParameters[4] ** 2
    daResiduals = daY - fdaHinge(daParameters[:4], daX)
    return 0.5 * np.sum(daResiduals ** 2 / daVariance + np.log(2.0 * np.pi * daVariance))


def fdMinimizeLikelihood(daX, daY, daSigma, daStart, bFixScatterAtZero):
    """Return the minimum negative log-likelihood, with or without free scatter."""
    listBounds = [(None, None)] * 3 + [T_BREAK_BOUNDS] + [(0.0, 0.0) if bFixScatterAtZero else (0.0, 3.0)]
    listResults = [optimize.minimize(fdNegativeLogLikelihood, [*daStart[:3], dBreak, daStart[4]],
                                     args=(daX, daY, daSigma), method="L-BFGS-B", bounds=listBounds)
                   for dBreak in np.linspace(*T_BREAK_BOUNDS, I_BREAK_STARTS)]
    return min(listResults, key=lambda result: result.fun)


def fdictMaximumLikelihoodScatter(dictData, daStart):
    """Return the ML intrinsic scatter and the likelihood-ratio test against zero."""
    tArguments = (dictData["log_age_gyr"], dictData["log_lx_lbol"], dictData["log_lx_lbol_err"])
    resultFree = fdMinimizeLikelihood(*tArguments, [*daStart, 0.3], False)
    resultNull = fdMinimizeLikelihood(*tArguments, [*daStart, 0.0], True)
    dLikelihoodRatio = max(2.0 * (resultNull.fun - resultFree.fun), 0.0)
    return {"daCoefficients": resultFree.x[:4].tolist(),
            "dIntrinsicScatterDex": float(resultFree.x[4]),
            "dLikelihoodRatioStatistic": float(dLikelihoodRatio),
            "dPValueBoundaryCorrected": float(0.5 * stats.chi2.sf(dLikelihoodRatio, 1))}


def fdReducedChiSquareMinusOne(dScatter, dictData):
    """Return chi^2/dof - 1 of the refit hinge with scatter added in quadrature."""
    daSigma = np.hypot(dictData["log_lx_lbol_err"], dScatter)
    result = fresultFitHinge(dictData["log_age_gyr"], dictData["log_lx_lbol"], daSigma)
    return fdictChiSquare(result.fun, 4)["dReducedChiSquare"] - 1.0


def fdScatterForUnitReducedChiSquare(dictData):
    """Return the intrinsic scatter that brings chi^2/dof to one."""
    if fdReducedChiSquareMinusOne(0.0, dictData) <= 0.0:
        return 0.0
    return float(optimize.brentq(fdReducedChiSquareMinusOne, 0.0, 3.0, args=(dictData,), xtol=1e-4))


def fdictResidualsBySegment(daResiduals, daCoefficients, dictData):
    """Return residual RMS and median measurement error before and after the hinge break."""
    daAfterBreak = dictData["log_age_gyr"] >= daCoefficients[3]
    dictSegments = {}
    for sSegment, daMask in (("beforeBreak", ~daAfterBreak), ("afterBreak", daAfterBreak)):
        dictSegments[sSegment] = {
            "iStars": int(np.sum(daMask)),
            "dRmsResidualDex": float(np.sqrt(np.mean(daResiduals[daMask] ** 2))),
            "dMedianMeasurementErrorDex": float(np.median(dictData["log_lx_lbol_err"][daMask]))}
    return dictSegments


def fdictTestPublishedResiduals(dictData, daCoefficients):
    """Return goodness-of-fit and exceedance tests of a coefficient set."""
    daResiduals = dictData["log_lx_lbol"] - fdaHinge(daCoefficients, dictData["log_age_gyr"])
    daMeasurementOnly = daResiduals / dictData["log_lx_lbol_err"]
    daWithAgeErrors = daResiduals / fdaEffectiveSigma(daCoefficients, dictData)
    return {"dictChiSquareMeasurementErrors": fdictChiSquare(daMeasurementOnly, 4),
            "dictChiSquareWithAgeErrors": fdictChiSquare(daWithAgeErrors, 4),
            "dictExceedanceMeasurementErrors": fdictExceedanceTest(daMeasurementOnly),
            "dictExceedanceWithAgeErrors": fdictExceedanceTest(daWithAgeErrors),
            "dRmsResidualDex": float(np.sqrt(np.mean(daResiduals ** 2))),
            "dictResidualsBySegment": fdictResidualsBySegment(daResiduals, daCoefficients, dictData),
            "dMedianMeasurementErrorDex": float(np.median(dictData["log_lx_lbol_err"]))}


def fdictReproduceFit(dictData):
    """Refit the published relation weighted and unweighted; return both summaries."""
    daX, daY = dictData["log_age_gyr"], dictData["log_lx_lbol"]
    resultWeighted = fresultFitHinge(daX, daY, dictData["log_lx_lbol_err"])
    resultUnweighted = fresultFitHinge(daX, daY, np.ones_like(daY))
    return {"dictWeighted": fdictSummarizeFit(resultWeighted, False),
            "dictUnweighted": fdictSummarizeFit(resultUnweighted, True),
            "daWeightedCoefficients": resultWeighted.x}


def fnPrintReport(dictReport):
    """Echo the key numbers."""
    for sKey in ("dictWeighted", "dictUnweighted"):
        dictFit = dictReport["dictReproduction"][sKey]
        print(sKey, "coefficients", np.round(dictFit["daCoefficients"], 4),
              "+/-", np.round(dictFit["daErrors"], 4))
    print("published   ", DA_PUBLISHED_COEFFICIENTS)
    for sKey in ("dictPublishedCoefficients", "dictReproducedCoefficients"):
        dictTest = dictReport[sKey]
        print(sKey, json.dumps({k: dictTest[k] for k in ("dictChiSquareMeasurementErrors",
                                                       "dictChiSquareWithAgeErrors")}))
        print("   exceedance", json.dumps(dictTest["dictExceedanceWithAgeErrors"]))
    print("coverage", json.dumps(dictReport["dictPublishedPredictiveCoverage"]))
    print("scatter", json.dumps(dictReport["dictIntrinsicScatter"]))


def main():
    """Run the reproduction and the coverage tests; write the JSON report."""
    args = ftParseArguments()
    dictData = fdictLoadXrayTable(args.xray_table)
    dictReproduction = fdictReproduceFit(dictData)
    daWeighted = dictReproduction.pop("daWeightedCoefficients")
    dictReport = {
        "sTable": args.xray_table, "iStars": int(dictData["log_lx_lbol"].size),
        "dictReproduction": dictReproduction,
        "dictPublishedCoefficients": fdictTestPublishedResiduals(dictData, DA_PUBLISHED_COEFFICIENTS),
        "dictReproducedCoefficients": fdictTestPublishedResiduals(dictData, daWeighted),
        "dictPublishedPredictiveCoverage": fdictPredictiveCoverage(dictData),
        "dictIntrinsicScatter": {
            "dScatterForUnitReducedChiSquareDex": fdScatterForUnitReducedChiSquare(dictData),
            "dictMaximumLikelihood": fdictMaximumLikelihoodScatter(dictData, daWeighted)}}
    with open(args.output, "w") as fileHandle:
        json.dump(dictReport, fileHandle, indent=2)
    fnPrintReport(dictReport)


if __name__ == "__main__":
    main()
