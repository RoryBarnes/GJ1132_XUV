"""Integrity checks for the z-offset cumulative-flux comparison outputs."""

import json
import os

import numpy as np

S_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SA_SAMPLE_FILES = [
    "cumulativeXuvFluxSamplesZPopulation.txt",
    "cumulativeXuvFluxSamplesZInformed.txt",
    "cumulativeXuvFluxSamplesFlaresZPopulation.txt",
    "cumulativeXuvFluxSamplesFlaresZInformed.txt",
    "cumulativeXuvFluxSamplesZExact.txt",
    "cumulativeXuvFluxSamplesFlaresZExact.txt",
    "cumulativeXuvFluxSamplesZPanchromatic.txt",
]

SA_VARIANTS = ("EngleRotationOnly", "EngleLxuvInformed",
               "EngleLxuvPanchromatic", "EngleLxuvExact",
               "EngleBarnesRotationOnly", "EngleBarnesLxuvInformed",
               "EngleBarnesLxuvExact")
D_TAU_REFERENCE = 0.85


def test_flux_samples_positive_and_finite():
    """Every flux distribution is non-empty, finite, and positive."""
    for sName in SA_SAMPLE_FILES:
        daFlux = np.loadtxt(os.path.join(S_DIRECTORY, sName))
        assert daFlux.size > 100
        assert np.all(np.isfinite(daFlux))
        assert np.all(daFlux > 0)


def test_stats_cover_all_variants():
    """The summary reports coherent intervals for every variant."""
    with open(os.path.join(S_DIRECTORY,
                           "cumulativeXuvStats.json")) as fileHandle:
        dictStats = json.load(fileHandle)
    for sKey in SA_VARIANTS:
        dictEntry = dictStats[sKey]
        assert dictEntry["ci95"][0] < dictEntry["mean"] < dictEntry["ci95"][1]


def fdaLoadFlux(sName):
    """Return one variant's flux samples."""
    return np.loadtxt(os.path.join(S_DIRECTORY, sName))


def test_exact_prior_fixes_present_day_xuv():
    """Every exact-branch row has the same X-UV level at the reference age."""
    daTable = np.loadtxt(os.path.join(S_DIRECTORY, "EngleLxuvExact",
                                      "engle_xuv_priors.txt"))
    daPresent = (daTable[:, 0] * D_TAU_REFERENCE + daTable[:, 1]
                 + daTable[:, 2] * np.clip(D_TAU_REFERENCE - daTable[:, 3],
                                           0.0, None))
    assert np.ptp(daPresent) < 1e-9


def test_knowledge_tightens_the_flux():
    """Each state of knowledge narrows the log-flux spread of the last."""
    for sPrefix in ("cumulativeXuvFluxSamplesZ",
                    "cumulativeXuvFluxSamplesFlaresZ"):
        daSpreads = [np.std(np.log10(fdaLoadFlux(sPrefix + sState + ".txt")))
                     for sState in ("Population", "Informed", "Exact")]
        assert daSpreads[0] > daSpreads[1] > daSpreads[2] > 0


def test_panchromatic_lies_between_informed_and_exact():
    """Removing the conversion narrows the informed flux, but not below the floor."""
    daSpreads = [np.std(np.log10(fdaLoadFlux(
        f"cumulativeXuvFluxSamplesZ{sState}.txt")))
        for sState in ("Informed", "Panchromatic", "Exact")]
    assert daSpreads[0] > daSpreads[1] > daSpreads[2]
