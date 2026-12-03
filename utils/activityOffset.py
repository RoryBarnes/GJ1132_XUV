"""
GJ 1132's offset z within the activity relation's intrinsic scatter.

The refit activity relation predicts, for each joint-refit posterior row, a
mean line mu(tau) and an intrinsic scatter sigma_int(tau) in log(L_X/L_bol).
A star sits at mu + z sigma_int. With no measurement, z ~ N(0, 1). Given the
measured log(L_X/L_bol) = y +/- s, the Gaussian random-effects update (Gelman
et al. 2013, BDA3, Section 5.4) gives, row by row,

    z | row ~ N(sigma (y - mu) / (sigma^2 + s^2), s^2 / (sigma^2 + s^2)),

so that mu + z sigma reproduces the measurement in every row. The draw is only
meaningful paired with the row it was conditioned on: recombining z with a
different row's mu and sigma discards the measurement's information.

Posterior-row columns (Stage-1 joint refit): 6-9 are the activity hinge
(a, b, c, d) and 10-11 the log-linear scatter law (e, f).
"""

import json
import sys

import numpy as np


def fdaEvaluateActivityMeanLine(daRows, dTau):
    """Return each row's activity hinge a tau + b + c max(tau - d, 0)."""
    return (daRows[:, 6] * dTau + daRows[:, 7]
            + daRows[:, 8] * np.clip(dTau - daRows[:, 9], 0.0, None))


def fdaEvaluateActivityScatter(daRows, dTau, dictSummary):
    """Return each row's intrinsic scatter sigma_int(tau)."""
    return np.exp(daRows[:, 10] + daRows[:, 11]
                  * (dTau - dictSummary["dPivotTau"])
                  / dictSummary["dScaleTau"])


def ftLoadMeasuredActivity(sActivityConsistencyPath):
    """Return the measured log(L_X/L_bol) mean and variance from the consistency check."""
    try:
        with open(sActivityConsistencyPath) as fileHandle:
            dMean, dStd = json.load(fileHandle)["observed_log_lx_lbol"]
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Cannot read the measured activity from "
                 f"{sActivityConsistencyPath}: {error}")
    return float(dMean), float(dStd) ** 2


def ftConditionalOffsetMoments(daMeanLine, daSigmaInt, dObservedMean,
                               dObservedVariance):
    """Return each row's posterior mean and standard deviation of z."""
    daTotalVariance = daSigmaInt ** 2 + dObservedVariance
    daMean = (dObservedMean - daMeanLine) * (daSigmaInt / daTotalVariance)
    return daMean, np.sqrt(dObservedVariance / daTotalVariance)


def fdaDrawConditionalOffset(daMeanLine, daSigmaInt, dObservedMean,
                             dObservedVariance):
    """Draw z for each row from its posterior given the measured activity."""
    daMean, daStandardDeviation = ftConditionalOffsetMoments(
        daMeanLine, daSigmaInt, dObservedMean, dObservedVariance)
    return daMean + np.random.normal(0, 1, len(daMeanLine)) * daStandardDeviation
