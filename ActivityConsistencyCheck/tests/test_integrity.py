"""Integrity checks for the GJ 1132 activity-consistency check outputs."""

import json
import os
import sys

import numpy as np

S_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(S_DIRECTORY))
from utils.activityOffset import fdaDrawConditionalOffset  # noqa: E402


def fdictLoadSummary():
    """Load the consistency summary."""
    with open(os.path.join(S_DIRECTORY,
                           "activityConsistency.json")) as fileHandle:
        return json.load(fileHandle)


def test_z_offset_samples_finite_and_plausible():
    """The z posterior is finite, ample, and lives inside the prior's reach."""
    daZ = np.loadtxt(os.path.join(S_DIRECTORY, "zOffsetSamples.txt"))
    assert daZ.size > 10000
    assert np.all(np.isfinite(daZ))
    assert abs(np.mean(daZ)) < 4.0
    assert 0.0 < np.std(daZ) < 1.5


def test_summary_is_internally_consistent():
    """Summary offsets match the sample file and report a real shrinkage."""
    dictSummary = fdictLoadSummary()
    daZ = np.loadtxt(os.path.join(S_DIRECTORY, "zOffsetSamples.txt"))
    assert abs(dictSummary["z_offset"]["mean"] - np.mean(daZ)) < 1e-6
    assert dictSummary["z_offset"]["std"] < 1.0
    assert dictSummary["consistency_sigma"] >= 0.0
    assert dictSummary["sigma_int_at_rotation_age"] > 0.0


def test_conditional_offset_reproduces_the_measurement():
    """Row-paired z must place every row's star at the measured activity.

    The mean lines span 0.6 dex, wider than the measurement error, so z drawn
    independently of its row would spread the implied activity far beyond s.
    Paired with its row, mu + z sigma has the Gaussian-update posterior
    sd sigma s / sqrt(sigma^2 + s^2) around (nearly) the measurement.
    """
    np.random.seed(1)
    dObservedMean, dObservedStd, dSigmaInt = -5.29, 0.15, 0.48
    daMeanLine = np.random.uniform(-5.3, -4.7, 200000)
    daSigma = np.full_like(daMeanLine, dSigmaInt)
    daZ = fdaDrawConditionalOffset(daMeanLine, daSigma, dObservedMean,
                                   dObservedStd ** 2)
    daImplied = daMeanLine + daZ * daSigma
    dShrinkage = dSigmaInt ** 2 / (dSigmaInt ** 2 + dObservedStd ** 2)
    daExpectedCenter = daMeanLine + dShrinkage * (dObservedMean - daMeanLine)
    assert np.allclose(np.mean(daImplied - daExpectedCenter), 0.0, atol=2e-3)
    dExpectedStd = dSigmaInt * dObservedStd / np.hypot(dSigmaInt, dObservedStd)
    assert abs(np.std(daImplied - daExpectedCenter) / dExpectedStd - 1) < 0.01
    assert np.std(daImplied) < 1.1 * dObservedStd
