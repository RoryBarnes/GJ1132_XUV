#!/usr/bin/env python3
"""
Variance budget for GJ 1132 b's cumulative XUV flux, and the value of an X-ray.

The budget is computed at two nested levels, both variance-based.

LEVEL 1 -- forward model, all sampled inputs. Every vconverge trial directory
records the inputs it was run with (star.in, b.in, vpl.in) and the cumulative
flux it produced, so the sweep IS a design matrix. Regressing log10(F) on the
standardized inputs gives the variance share of each input block. The blocks
are mutually independent by construction (vspace samples them independently),
so their contributions partition the variance additively; the linear model's
R^2 is reported as the validity check on that partition.

LEVEL 2 -- inside the block that dominates. The four X-UV coefficients carry
four independent sources of uncertainty, which the prior table folds together:
the refit posterior covariance, the band-conversion coefficient covariance, the
band-conversion intrinsic scatter, and the star's offset z within the
population's intrinsic scatter. Shares are FIRST-ORDER VARIANCE INDICES
computed by ablation -- freeze one source at its mean, remeasure the variance,
and attribute the drop -- rather than a quadrature sum, because the conversion
slope multiplies several terms and they are therefore not independent.

This analytic machinery anchors the whole history to the present-day level,
so it omits the uncertainty in the SHAPE of the activity history. It is
therefore used for the Level-2 indices and, as a check, to reproduce the
population sweep's spread -- not for the states of knowledge.

The four states of knowledge all come from the forward model: no measurement
(population z), the X-ray measurement (informed z), a projected panchromatic
X-UV SED (informed z, band conversion held fixed) and the projected relation
floor (present-day L_XUV known exactly), read from the Z-Offset Cumulative XUV
Comparison's branches. The age prior is identical in all four. Each state's
variance is split by nesting: the floor is all history shape; the SED adds the
L_X/L_bol measurement error; the X-ray state adds the band conversion. With no
measurement there is no measurement error: the star's activity is uncertain by
the population's intrinsic scatter, so that state's increment and the
inherited measurement-error slice together are the population scatter.

Because the flux scales as 10^offset, the propagated distribution is lognormal:
its MEDIAN tracks the central relation while its MEAN is inflated by
exp(sigma_ln^2/2). Reporting the mean alone conflates a wider error bar with a
larger flux.

References: Saltelli et al. (2008), Global Sensitivity Analysis: The Primer
(variance-based decomposition and standardized regression); Kelly (2007) ApJ
665, 1489 (measurement-error framework).
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.cumulativeXuv import (fdictLoadConvergedJson, daExtractFluxValues,
                                 D_SHORELINE_FLUX)
from utils.activityOffset import (fdaEvaluateActivityMeanLine,  # noqa: E402
                                  fdaEvaluateActivityScatter,
                                  ftConditionalOffsetMoments,
                                  ftLoadMeasuredActivity)

I_SEED = 42
I_NUM_SAMPLES = 200000
D_TAU_GJ1132 = 0.8533

SA_STAR_KEYS = ["dMass", "dAge", "dXUVEngleMidLateA", "dXUVEngleMidLateB",
                "dXUVEngleMidLateC", "dXUVEngleMidLateD"]
SA_PLANET_KEYS = ["dMass", "dRadius", "dEcc", "dOrbPeriod"]
SA_INPUT_NAMES = (["star_dMass", "star_dAge", "engle_a", "engle_b", "engle_c",
                   "engle_d"] + [f"planet_{s}" for s in SA_PLANET_KEYS]
                  + ["dStopTime"])
DICT_BLOCKS = {
    "X-UV relation coefficients": [2, 3, 4, 5],
    "planet parameters": [6, 7, 8, 9],
    "stellar mass": [0],
    "stellar age at present": [10],
    "stellar age at start": [1],
}


def fdReadOption(sPath, sKey):
    """Return one option value from a vplanet input file."""
    matchOption = re.search(rf"^{sKey}\s+(\S+)", open(sPath).read(), re.M)
    return float(matchOption.group(1)) if matchOption else np.nan


def fdFinalFlux(sTrialDirectory):
    """Return the trial's final cumulative XUV flux, or NaN if unreadable."""
    saLogs = glob.glob(os.path.join(sTrialDirectory, "*.log"))
    if not saLogs:
        return np.nan
    sFinal = open(saLogs[0]).read().split("FINAL SYSTEM PROPERTIES")[-1]
    matchFlux = re.search(r"\(CumulativeXUVFlux\)[^:]*: (\S+)", sFinal)
    return float(matchFlux.group(1)) if matchFlux else np.nan


def fdaTrialInputs(sTrialDirectory):
    """Return the sampled input vector recorded in one trial directory."""
    daStar = [fdReadOption(os.path.join(sTrialDirectory, "star.in"), sKey)
              for sKey in SA_STAR_KEYS]
    daPlanet = [fdReadOption(os.path.join(sTrialDirectory, "b.in"), sKey)
                for sKey in SA_PLANET_KEYS]
    dStopTime = fdReadOption(os.path.join(sTrialDirectory, "vpl.in"),
                             "dStopTime")
    return np.array(daStar + daPlanet + [dStopTime])


def ftBuildDesignMatrix(sSweepDirectory):
    """Assemble (inputs, log10 flux) over every trial the sweep recorded."""
    listInputs, listFlux = [], []
    for sTrial in sorted(glob.glob(os.path.join(sSweepDirectory,
                                                "*_xuv_rand_*"))):
        dFlux = fdFinalFlux(sTrial)
        daInputs = fdaTrialInputs(sTrial)
        if dFlux > 0 and np.all(np.isfinite(daInputs)):
            listInputs.append(daInputs)
            listFlux.append(dFlux)
    if len(listInputs) < 50:
        raise ValueError(f"only {len(listInputs)} usable trials in "
                         f"{sSweepDirectory}; cannot decompose variance")
    return np.array(listInputs), np.log10(np.array(listFlux))


def fdExplainedVariance(daPredictors, daResponse):
    """Return the R^2 of an ordinary least-squares fit."""
    daDesign = np.column_stack([np.ones(len(daPredictors)), daPredictors])
    daCoefficients, _, _, _ = np.linalg.lstsq(daDesign, daResponse, rcond=None)
    daResidual = daResponse - daDesign @ daCoefficients
    return float(1.0 - np.var(daResidual) / np.var(daResponse))


def fdictDecomposeForwardModel(sSweepDirectory):
    """Level 1: variance share of each independent input block in the sweep."""
    daInputs, daLogFlux = ftBuildDesignMatrix(sSweepDirectory)
    daStandard = (daInputs - daInputs.mean(0)) / daInputs.std(0)
    dictShares = {sBlock: fdExplainedVariance(daStandard[:, listIndices],
                                              daLogFlux)
                  for sBlock, listIndices in DICT_BLOCKS.items()}
    return {
        "iTrials": int(len(daLogFlux)),
        "dTotalRSquared": fdExplainedVariance(daStandard, daLogFlux),
        "dictBlockShares": {k: float(v) for k, v in dictShares.items()},
        "dSigmaLog10Flux": float(np.std(daLogFlux)),
        "sMethod": "standardized-regression variance decomposition over "
                   "mutually independent input blocks (Saltelli et al. 2008); "
                   "R^2 validates the linear partition",
    }


def fdictSampleSources(daChain, dictSummary, dictConversion,
                       tMeasuredActivity):
    """Draw every uncertainty source once, so any subset can be frozen.

    daZ holds standard-normal deviates. With no measurement (tMeasuredActivity
    None) they are z itself; with one, fdaResolveOffset conditions z on the
    measured activity row by row from these same deviates.
    """
    daRows = daChain[np.random.randint(0, len(daChain), I_NUM_SAMPLES)]
    daDraws = np.random.multivariate_normal(
        [dictConversion["slope"], dictConversion["intercept"]],
        np.array(dictConversion["covariance_slope_intercept"]), I_NUM_SAMPLES)
    dScatter = dictConversion["intrinsic_scatter_dex"][
        "fScatterPosteriorMedian"]
    return {
        "daNative": fdaEvaluateActivityMeanLine(daRows, D_TAU_GJ1132),
        "daSigmaInt": fdaEvaluateActivityScatter(daRows, D_TAU_GJ1132,
                                                 dictSummary),
        "daZ": np.random.normal(0.0, 1.0, I_NUM_SAMPLES),
        "daSlope": daDraws[:, 0],
        "daIntercept": daDraws[:, 1],
        "daConversionScatter": np.random.normal(0, dScatter, I_NUM_SAMPLES),
        "tMeasuredActivity": tMeasuredActivity,
    }


def fdaComposeOffset(dictSources, saFrozen=()):
    """Compose the X-UV log-offset, freezing the named sources at their means."""
    dictUse = {sKey: (np.full_like(daValue, float(np.mean(daValue)))
                      if sKey in saFrozen else daValue)
               for sKey, daValue in dictSources.items()}
    daZ = fdaResolveOffset(dictUse, "daZ" in saFrozen)
    return (dictUse["daSlope"]
            * (dictUse["daNative"] + daZ * dictUse["daSigmaInt"])
            + dictUse["daIntercept"] + dictUse["daConversionScatter"])


def fdaResolveOffset(dictUse, bStarKnownExactly):
    """Return z: the population deviates, or z conditioned on the measurement.

    The conditioning uses the mean line and scatter actually in use, so a
    frozen source is reconditioned rather than left inconsistent with the
    measurement. Knowing the star exactly removes the measurement error.
    """
    if dictUse["tMeasuredActivity"] is None:
        return dictUse["daZ"]
    dObservedMean, dObservedVariance = dictUse["tMeasuredActivity"]
    daMean, daStandardDeviation = ftConditionalOffsetMoments(
        dictUse["daNative"], dictUse["daSigmaInt"], dObservedMean,
        0.0 if bStarKnownExactly else dObservedVariance)
    return daMean + daStandardDeviation * dictUse["daZ"]


DICT_SOURCE_ABLATIONS = {
    "X-UV relation coefficients (posterior covariance)": ("daNative",),
    "band conversion (coefficient covariance)": ("daSlope", "daIntercept"),
    "band conversion (intrinsic scatter)": ("daConversionScatter",),
    "stellar population (intrinsic scatter)": ("daZ", "daSigmaInt"),
}

# States of knowledge, each read from a forward-model branch and nested in the
# next-better-informed state. The two projected states assume the measured
# offsets PERSIST over the star's history -- the flux is set by the saturated
# phase, which ended ~5 Gyr ago and cannot be observed.
S_POPULATION_SOURCE = "stellar population (intrinsic scatter)"
S_MEASUREMENT_SOURCE = "L_X/L_bol measurement error"
S_CONVERSION_SOURCE = "band conversion (scatter and coefficients)"
S_HISTORY_SOURCE = "activity-history shape (forward model)"
DICT_SCENARIOS = {
    "noMeasurement": {
        "sLabel": "no measurement", "bProjected": False,
        "sOwnSource": S_POPULATION_SOURCE, "sNestedState": "xrayMeasurement",
        "sAbsorbedSource": S_MEASUREMENT_SOURCE},
    "xrayMeasurement": {
        "sLabel": "X-ray measurement", "bProjected": False,
        "sOwnSource": S_CONVERSION_SOURCE, "sNestedState": "panchromaticSed"},
    "panchromaticSed": {
        "sLabel": "panchromatic X-UV SED", "bProjected": True,
        "sOwnSource": S_MEASUREMENT_SOURCE, "sNestedState": "relationFloor"},
    "relationFloor": {
        "sLabel": "relation floor (present-day XUV known exactly)",
        "bProjected": True,
        "sOwnSource": S_HISTORY_SOURCE, "sNestedState": None},
}
DICT_ANALYTIC_CHECK = {"sLabel": "no measurement (analytic propagation)",
                       "saFrozen": (), "bProjected": False}


def fdictSummarizeForwardScenario(daFlux, dictScenario):
    """Summarize a state of knowledge read directly from a forward-model sweep."""
    dictSummary = fdictSummarizeFlux(daFlux, dictScenario["sLabel"])
    dictSummary["bProjected"] = dictScenario["bProjected"]
    dictSummary["bForwardModel"] = True
    return dictSummary


def fdictNestForwardVariance(dictScenarios, sKey):
    """Split a state's variance into its nested state's and its own increment.

    A state may absorb an inherited source into its own: with no measurement,
    the measurement-error slice of the better-informed states is part of the
    population scatter rather than a separate source.
    """
    dictScenario = DICT_SCENARIOS[sKey]
    dTotal = dictScenarios[sKey]["sigma_log10"] ** 2
    sNested = dictScenario["sNestedState"]
    if sNested is None:
        return {dictScenario["sOwnSource"]: dTotal}
    dictInner = fdictNestForwardVariance(dictScenarios, sNested)
    sOwn = dictScenario["sOwnSource"]
    dictInner[sOwn] = max(dTotal - sum(dictInner.values()), 0.0)
    sAbsorbed = dictScenario.get("sAbsorbedSource")
    if sAbsorbed is not None:
        dictInner[sOwn] += dictInner.pop(sAbsorbed, 0.0)
    return dictInner


def fdictEvaluateScenarios(dictForwardFlux):
    """Summarize every forward-model state of knowledge and save its flux samples."""
    dictScenarios = {}
    for sKey, dictScenario in DICT_SCENARIOS.items():
        daFlux = dictForwardFlux[sKey]
        np.savetxt(f"fluxSamples_{sKey}.txt", daFlux)
        dictScenarios[sKey] = fdictSummarizeForwardScenario(daFlux,
                                                            dictScenario)
    for sKey in dictScenarios:
        dictScenarios[sKey]["dictVarianceBySource"] = (
            fdictNestForwardVariance(dictScenarios, sKey))
    return dictScenarios


def fdaLoadFluxSamples(sPath):
    """Return flux samples from a text file, exiting if they cannot be read."""
    try:
        return np.atleast_1d(np.loadtxt(sPath))
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot read flux samples from {sPath}: {error}")


def fdictDecomposeSources(dictSources):
    """Level 2: first-order variance indices by ablation of each source."""
    dTotal = float(np.var(fdaComposeOffset(dictSources)))
    dictShares = {}
    for sName, saFrozen in DICT_SOURCE_ABLATIONS.items():
        dFrozen = float(np.var(fdaComposeOffset(dictSources, saFrozen)))
        dictShares[sName] = {
            "dVarianceShare": (dTotal - dFrozen) / dTotal,
            "dSpreadDex": float(np.sqrt(max(dTotal - dFrozen, 0.0))),
        }
    return {
        "dTotalVariance": dTotal,
        "dTotalSpreadDex": float(np.sqrt(dTotal)),
        "dictSourceShares": dictShares,
        "sMethod": "first-order variance indices by ablation (freeze one "
                   "source at its mean, remeasure the variance); not a "
                   "quadrature sum, because the conversion slope multiplies "
                   "several sources",
    }


def fdictEvaluateScenario(dictSources, dictScenario, daReferenceOffset,
                          dSweepMedian):
    """Compose one state of knowledge: its offsets, flux, spread, and budget."""
    daOffset = fdaComposeOffset(dictSources, dictScenario["saFrozen"])
    daFlux = fdaAnchorFlux(daOffset, daReferenceOffset, dSweepMedian)
    dictSummary = fdictSummarizeFlux(daFlux, dictScenario["sLabel"])
    dictSummary["bProjected"] = dictScenario["bProjected"]
    dictSummary["saFrozenSources"] = list(dictScenario["saFrozen"])
    dictSummary["dictVarianceBySource"] = fdictVarianceBySource(
        dictSources, dictScenario["saFrozen"])
    return daFlux, dictSummary


def fdictVarianceBySource(dictSources, saFrozen):
    """Variance (dex^2) each source still contributes under one scenario."""
    dTotal = float(np.var(fdaComposeOffset(dictSources, saFrozen)))
    dictVariance = {}
    for sName, saSources in DICT_SOURCE_ABLATIONS.items():
        saBoth = tuple(saFrozen) + tuple(saSources)
        dRemaining = float(np.var(fdaComposeOffset(dictSources, saBoth)))
        dictVariance[sName] = max(dTotal - dRemaining, 0.0)
    dictVariance["interaction residual"] = max(
        dTotal - sum(dictVariance.values()), 0.0)
    return dictVariance


def fdictSummarizeFlux(daFlux, sLabel):
    """Lognormal-aware summary statistics for a flux distribution."""
    return {
        "label": sLabel,
        "median": float(np.median(daFlux)),
        "mean": float(np.mean(daFlux)),
        "ci95": [float(np.percentile(daFlux, 2.5)),
                 float(np.percentile(daFlux, 97.5))],
        "sigma_log10": float(np.std(np.log10(daFlux))),
        "mean_over_median": float(np.mean(daFlux) / np.median(daFlux)),
        "fraction_above_shoreline": float(np.mean(daFlux > D_SHORELINE_FLUX)),
    }


def fdaAnchorFlux(daOffset, daReferenceOffset, dSweepMedian):
    """Convert log-offsets to flux, anchored on the sweep's population median."""
    return dSweepMedian * 10.0 ** (daOffset - np.median(daReferenceOffset))


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Variance budget and the value of one host-star X-ray "
                    "measurement for GJ 1132 b's cumulative XUV flux.")
    parser.add_argument("--joint-chain", required=True)
    parser.add_argument("--fit-summary", required=True)
    parser.add_argument("--conversion-fit", required=True)
    parser.add_argument("--activity-consistency", required=True,
                        help="Activity Consistency Check summary holding the "
                             "measured log(L_X/L_bol) (.json).")
    parser.add_argument("--population-flux", required=True,
                        help="Cumulative-flux samples with the population "
                             "offset (no measurement), from the Z-Offset "
                             "Cumulative XUV Comparison (.txt).")
    parser.add_argument("--informed-flux", required=True,
                        help="Cumulative-flux samples with the X-ray-informed "
                             "offset, from the Z-Offset Cumulative XUV "
                             "Comparison (.txt).")
    parser.add_argument("--panchromatic-flux", required=True,
                        help="Cumulative-flux samples with the X-ray-informed "
                             "offset and the band conversion held fixed, from "
                             "the Z-Offset Cumulative XUV Comparison (.txt).")
    parser.add_argument("--floor-flux", required=True,
                        help="Cumulative-flux samples with present-day XUV "
                             "known exactly, from the Z-Offset Cumulative XUV "
                             "Comparison (.txt).")
    parser.add_argument("--converged-flux", required=True,
                        help="Population-z vconverge output; its directory "
                             "also holds the per-trial design matrix.")
    return parser.parse_args()


def main():
    """Compute both levels of the budget and both flux distributions."""
    np.random.seed(I_SEED)
    args = ftParseArguments()
    daChain = np.load(args.joint_chain)
    with open(args.fit_summary) as fileHandle:
        dictSummary = json.load(fileHandle)
    with open(args.conversion_fit) as fileHandle:
        dictConversion = json.load(
            fileHandle)["adopted_fit"]
    tMeasuredActivity = ftLoadMeasuredActivity(args.activity_consistency)
    daSweepFlux = daExtractFluxValues(fdictLoadConvergedJson(
        args.converged_flux))

    dictSourcesByMode = {
        sMode: fdictSampleSources(daChain, dictSummary, dictConversion,
                                  tMeasured)
        for sMode, tMeasured in (("population", None),
                                 ("informed", tMeasuredActivity))}
    dSweepMedian = float(np.median(daSweepFlux))
    daReferenceOffset = fdaComposeOffset(dictSourcesByMode["population"])

    dictScenarios = fdictEvaluateScenarios(
        {"noMeasurement": fdaLoadFluxSamples(args.population_flux),
         "xrayMeasurement": fdaLoadFluxSamples(args.informed_flux),
         "panchromaticSed": fdaLoadFluxSamples(args.panchromatic_flux),
         "relationFloor": fdaLoadFluxSamples(args.floor_flux)})
    np.savetxt("fluxSamplesForwardModelSweep.txt", daSweepFlux)

    dictBudget = {
        "dictLevel1ForwardModel": fdictDecomposeForwardModel(
            os.path.dirname(args.converged_flux)),
        "dictLevel2SourceIndices": fdictDecomposeSources(
            dictSourcesByMode["population"]),
        "dictScenarios": dictScenarios,
        "dictAnalyticNoMeasurement": fdictEvaluateScenario(
            dictSourcesByMode["population"], DICT_ANALYTIC_CHECK,
            daReferenceOffset, dSweepMedian)[1],
        "dictForwardModelSweep": fdictSummarizeFlux(
            daSweepFlux, "vconverge sweep (population z)"),
    }
    dictBudget["dictValidation"] = fdictValidate(dictBudget)
    dictBudget["dictMeasurementReproduction"] = (
        fdictCheckMeasurementReproduction(dictSourcesByMode["informed"]))
    dictBudget["dictGains"] = fdictComputeGains(dictScenarios)
    dictBudget["dictPreposterior"] = fdictPreposterior(
        dictScenarios, "xrayMeasurement", "panchromaticSed")
    with open("uncertaintyBudget.json", "w") as fileHandle:
        json.dump(dictBudget, fileHandle, indent=2)
    fnPrintSummary(dictBudget)


def fdictPreposterior(dictScenarios, sCurrent, sFuture, iCenters=4000):
    """Distribution of where a FUTURE measurement would centre the posterior.

    The projected scenarios hold the removed sources at their adopted values,
    so they stay centred near today's estimate: they state how NARROW a
    future posterior would be, not WHERE it would sit. A real measurement
    returns a random value, so the future posterior's centre is itself random.
    For a Gaussian update, Var[future centre] = Var[now] - E[Var[future]], so
    the centre's spread follows from the two spreads already computed. Both
    are taken from the forward model, so both carry the history-shape term. The
    mixture of all possible future posteriors must reproduce today's posterior
    (the tower property), which the step's tests check.
    """
    dSigmaNow = dictScenarios[sCurrent]["sigma_log10"]
    dSigmaFuture = dictScenarios[sFuture]["sigma_log10"]
    dSigmaCenter = float(np.sqrt(max(dSigmaNow ** 2 - dSigmaFuture ** 2, 0.0)))
    dCenterNow = float(np.log10(dictScenarios[sCurrent]["median"]))
    daCenters = np.random.normal(dCenterNow, dSigmaCenter, iCenters)
    dGap = dCenterNow - np.log10(D_SHORELINE_FLUX)
    dHalfWidth = 1.96 * dSigmaFuture
    return {
        "sCurrentState": sCurrent,
        "sFutureState": sFuture,
        "dSigmaCenterDex": dSigmaCenter,
        "dCenterNowDex": dCenterNow,
        "daPossibleCenters": daCenters.tolist(),
        "dShorelineGapDex": dGap,
        "dProbabilityStillStraddlesShoreline": float(np.mean(
            np.abs(daCenters - np.log10(D_SHORELINE_FLUX)) < dHalfWidth)),
        "dProbabilityMedianBelowShoreline": float(np.mean(
            daCenters < np.log10(D_SHORELINE_FLUX))),
    }


def fdictCheckMeasurementReproduction(dictSources):
    """Compare the informed draws' present-day activity with the measurement."""
    daImplied = (dictSources["daNative"] + fdaResolveOffset(dictSources, False)
                 * dictSources["daSigmaInt"])
    dObservedMean, dObservedVariance = dictSources["tMeasuredActivity"]
    return {"daMeasuredLogLxLbolMeanStd": [dObservedMean,
                                           float(np.sqrt(dObservedVariance))],
            "daImpliedLogLxLbolMeanStd": [float(np.mean(daImplied)),
                                          float(np.std(daImplied))]}


def fdictComputeGains(dictScenarios):
    """Express each state of knowledge as a factor gained over no measurement."""
    dBaseline = dictScenarios["noMeasurement"]["sigma_log10"]
    return {sKey: {"dSpreadDex": dictScenario["sigma_log10"],
                   "dFactorVersusNoMeasurement":
                       dBaseline / dictScenario["sigma_log10"]}
            for sKey, dictScenario in dictScenarios.items()}


def fdictValidate(dictBudget):
    """Check the analytic propagation against the forward-model sweep."""
    dAnalytic = dictBudget["dictAnalyticNoMeasurement"]["sigma_log10"]
    dSweep = dictBudget["dictForwardModelSweep"]["sigma_log10"]
    return {
        "sigma_log10_analytic": dAnalytic,
        "sigma_log10_forward_model_sweep": dSweep,
        "agreement_ratio": dAnalytic / dSweep,
        "note": "the analytic propagation must reproduce the forward-model "
                "sweep in the population case before its informed-case "
                "prediction can be trusted",
    }


def fnPrintSummary(dictBudget):
    """Print both levels of the budget and the value of the measurement."""
    dictL1 = dictBudget["dictLevel1ForwardModel"]
    print(f"LEVEL 1 - forward model ({dictL1['iTrials']} trials, "
          f"R^2 = {dictL1['dTotalRSquared']:.4f}):")
    for sBlock, dShare in sorted(dictL1["dictBlockShares"].items(),
                                 key=lambda t: -t[1]):
        print(f"  {sBlock:38s} {100 * dShare:6.2f}%")
    print("\nLEVEL 2 - within the X-UV coefficients "
          "(first-order indices, no measurement):")
    for sName, dictShare in sorted(
            dictBudget["dictLevel2SourceIndices"]["dictSourceShares"].items(),
            key=lambda t: -t[1]["dVarianceShare"]):
        print(f"  {sName:46s} {100 * dictShare['dVarianceShare']:6.2f}%  "
              f"({dictShare['dSpreadDex']:.3f} dex)")
    dictV = dictBudget["dictValidation"]
    print(f"\nValidation: analytic {dictV['sigma_log10_analytic']:.3f} dex vs "
          f"sweep {dictV['sigma_log10_forward_model_sweep']:.3f} dex "
          f"(ratio {dictV['agreement_ratio']:.2f})")
    print("\nSTATES OF KNOWLEDGE (projected cases assume the measured offsets "
          "persist):")
    for sKey, dictScenario in dictBudget["dictScenarios"].items():
        sMark = "*" if dictScenario["bProjected"] else " "
        dFactor = dictBudget["dictGains"][sKey]["dFactorVersusNoMeasurement"]
        print(f" {sMark}{dictScenario['label']:36s} sigma "
              f"{dictScenario['sigma_log10']:.3f} dex, median "
              f"{dictScenario['median']:.0f}, 95% CI "
              f"[{dictScenario['ci95'][0]:.0f}, "
              f"{dictScenario['ci95'][1]:.0f}]  ({dFactor:.2f}x)")
    dictPre = dictBudget["dictPreposterior"]
    print("\nPREPOSTERIOR - where a future panchromatic SED would centre the "
          "answer:")
    print(f"  the projected medians above are NOT predictions: they stay "
          f"near today's centre because the removed sources are held fixed.")
    print(f"  a real measurement would centre the posterior anywhere with "
          f"sigma {dictPre['dSigmaCenterDex']:.3f} dex")
    print(f"  P(the 95% interval still straddles the shoreline) = "
          f"{100 * dictPre['dProbabilityStillStraddlesShoreline']:.1f}%")
    print(f"  P(the posterior median falls below the shoreline)  = "
          f"{100 * dictPre['dProbabilityMedianBelowShoreline']:.2f}%")


if __name__ == "__main__":
    main()
