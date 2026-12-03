#!/usr/bin/env python3
"""
What each observation of the host star buys for GJ 1132 b's XUV history.

(a) WHAT WE BELIEVE. The cumulative XUV flux with and without the host-star
X-ray measurement. The age prior is identical, so the gap between them is the
value of that measurement.

(b) WHAT A FUTURE SED WOULD DO. A panchromatic X-UV spectrum would sharpen the
answer -- but WHERE it lands is not known today. Each thin curve is one
possible future posterior: narrow, but centred wherever the measurement
happens to fall. Their mixture reproduces panel (a)'s X-ray posterior, as it
must. Most outcomes leave the planet well above the cosmic shoreline; a small
minority would leave the verdict genuinely ambiguous.

(c) WHERE THE UNCERTAINTY LIVES. Each forward-model state of knowledge as a
stacked variance budget, nested so each row adds what the next observation
would remove. The stellar-population term collapses once the star is
measured, and the band conversion becomes the bottleneck.

Panels (a) and (b) form one figure, panel (c) a second. The projected states
assume the measured offsets PERSIST: the saturated phase that sets the
cumulative flux ended ~5 Gyr ago and cannot be observed.

Usage: python plotXrayMeasurementValue.py <posteriorFigurePath> <budgetFigurePath>
"""

import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import vplot

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.cumulativeXuv import D_SHORELINE_FLUX

S_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
I_NUM_BINS = 55
I_NUM_FUTURE_CURVES = 25

S_COLOR_NONE = vplot.colors.orange
S_COLOR_XRAY = vplot.colors.dark_blue
S_COLOR_SED = vplot.colors.purple
S_COLOR_SHORELINE = vplot.colors.pale_blue

D_BUDGET_LABEL_FONT_SIZE = 18
D_BUDGET_TICK_FONT_SIZE = 15
D_BUDGET_ROW_FONT_SIZE = 12
D_BUDGET_NOTE_FONT_SIZE = 10.5

DICT_SOURCE_STYLE = {
    "activity-history shape (forward model)":
        (vplot.colors.red, "activity-history shape"),
    "L_X/L_bol measurement error":
        (vplot.colors.purple, r"$L_{\rm X}/L_{\rm bol}$ measurement error"),
    "stellar population (intrinsic scatter)":
        (vplot.colors.orange, "stellar population scatter"),
    "band conversion (scatter and coefficients)":
        (vplot.colors.pale_blue, "X-ray-to-XUV band conversion"),
}
DICT_BUDGET_ORDER = {
    "noMeasurement": "no measurement",
    "xrayMeasurement": "X-ray measurement",
    "panchromaticSed": "panchromatic SED",
    "relationFloor": "relation floor",
}


def fdictLoadBudget():
    """Load the variance-budget product."""
    with open(os.path.join(S_DIRECTORY, "uncertaintyBudget.json")) as fileHandle:
        return json.load(fileHandle)


def fdaBins():
    """Return the common logarithmic flux bins."""
    return np.logspace(np.log10(40), np.log10(6000), I_NUM_BINS)


def fdaPeakNormalized(daFlux, daBins):
    """Return bin centres and a peak-normalized histogram.

    The states differ by up to 5.6x in width; peak-normalizing puts the WIDTHS
    -- what this figure is about -- on an equal footing. Absolute intervals are
    in the legend and in uncertaintyBudget.json.
    """
    daCounts, daEdges = np.histogram(daFlux, bins=daBins)
    return np.sqrt(daEdges[:-1] * daEdges[1:]), daCounts / max(daCounts.max(), 1)


def fnDrawShoreline(axis):
    """Mark the cosmic shoreline."""
    axis.axvline(D_SHORELINE_FLUX, color=S_COLOR_SHORELINE, linestyle=":",
                 linewidth=1.5, label="cosmic shoreline")


def fnPlotBelief(axis, dictBudget):
    """Panel (a): the two states of knowledge we can actually occupy."""
    daBins = fdaBins()
    for sKey, sColor in (("noMeasurement", S_COLOR_NONE),
                         ("xrayMeasurement", S_COLOR_XRAY)):
        dictScenario = dictBudget["dictScenarios"][sKey]
        daFlux = np.loadtxt(os.path.join(S_DIRECTORY,
                                         f"fluxSamples_{sKey}.txt"))
        daCentres, daHeight = fdaPeakNormalized(daFlux, daBins)
        axis.fill_between(daCentres, daHeight, step="mid", color=sColor,
                          alpha=0.22, linewidth=0)
        axis.step(daCentres, daHeight, where="mid", color=sColor, linewidth=2,
                  label=f"{dictScenario['label']} "
                        f"($\\sigma$={dictScenario['sigma_log10']:.2f} dex)")
    fnDrawShoreline(axis)
    axis.set_xscale("log")
    axis.set_ylim(0, 1.35)
    axis.set_xlabel(r"Cumulative XUV Flux [$F_{\rm XUV,\oplus}$]")
    axis.set_ylabel("Probability Density (Peak-Normalized)")
    axis.legend(loc="upper left", fontsize=7.5)


def fdaFutureCurve(dCentre, dSigma, daBins):
    """Return one possible future posterior, peak-normalized on the flux axis."""
    daLogCentres = np.log10(np.sqrt(daBins[:-1] * daBins[1:]))
    daHeight = np.exp(-0.5 * ((daLogCentres - dCentre) / dSigma) ** 2)
    return 10 ** daLogCentres, daHeight


def fnPlotPreposterior(axis, dictBudget):
    """Panel (b): where a future panchromatic SED could actually land."""
    dictPre = dictBudget["dictPreposterior"]
    dSigmaFuture = dictBudget["dictScenarios"]["panchromaticSed"]["sigma_log10"]
    daBins = fdaBins()
    daCentres = np.array(dictPre["daPossibleCenters"])[:I_NUM_FUTURE_CURVES]
    for iIndex, dCentre in enumerate(daCentres):
        daX, daY = fdaFutureCurve(dCentre, dSigmaFuture, daBins)
        axis.plot(daX, daY, color=S_COLOR_SED, linewidth=1.0, alpha=0.55,
                  label="possible future posteriors" if iIndex == 0 else None)
    daFlux = np.loadtxt(os.path.join(S_DIRECTORY,
                                     "fluxSamples_xrayMeasurement.txt"))
    daX, daY = fdaPeakNormalized(daFlux, daBins)
    axis.step(daX, daY, where="mid", color=S_COLOR_XRAY, linewidth=2,
              linestyle="--", label="their mixture = today's posterior")
    fnDrawShoreline(axis)
    axis.set_xscale("log")
    axis.set_ylim(0, 1.35)
    axis.set_xlabel(r"Cumulative XUV Flux [$F_{\rm XUV,\oplus}$]")
    axis.legend(loc="upper left", fontsize=7.5)


def fsFormatRange(daCi95):
    """Return a 95% flux range in Earth units, e.g. '96-1,300', to two significant figures."""
    saEdges = [f"{float(f'{dEdge:.2g}'):,.0f}" for dEdge in daCi95]
    return f"{saEdges[0]}\u2013{saEdges[1]}"


def fnPlotBudget(axis, dictBudget):
    """Panel (c): each state of knowledge as a stacked variance budget."""
    setLabelled = set()
    for iIndex, (sKey, sLabel) in enumerate(DICT_BUDGET_ORDER.items()):
        dictScenario = dictBudget["dictScenarios"][sKey]
        dLeft = 0.0
        for sSource, (sColor, sName) in DICT_SOURCE_STYLE.items():
            dVariance = dictScenario["dictVarianceBySource"].get(sSource, 0.0)
            bFirstAppearance = dVariance > 0 and sSource not in setLabelled
            axis.barh(iIndex, dVariance, left=dLeft, height=0.62, color=sColor,
                      label=sName if bFirstAppearance else None,
                      edgecolor="white", linewidth=0.5)
            setLabelled.update([sSource] if bFirstAppearance else [])
            dLeft += dVariance
        axis.text(dLeft + 0.004, iIndex, fsFormatRange(dictScenario["ci95"]),
                  va="center", fontsize=D_BUDGET_NOTE_FONT_SIZE, color="0.3")
    axis.set_yticks(range(len(DICT_BUDGET_ORDER)))
    axis.set_yticklabels(DICT_BUDGET_ORDER.values(),
                         fontsize=D_BUDGET_ROW_FONT_SIZE)
    axis.tick_params(axis="x", labelsize=D_BUDGET_TICK_FONT_SIZE)
    axis.invert_yaxis()
    axis.set_xlim(0, 0.25)
    axis.text(0.98, 0.98, r"95% range [$F_{\rm XUV,\oplus}$]", ha="right",
              va="top", transform=axis.transAxes,
              fontsize=D_BUDGET_NOTE_FONT_SIZE, color="0.3")
    axis.set_xlabel(r"Variance of $\log_{10} F_{\rm XUV}$ [dex$^2$]",
                    fontsize=D_BUDGET_LABEL_FONT_SIZE)
    axis.legend(loc="lower right", fontsize=D_BUDGET_NOTE_FONT_SIZE)


def fnSaveFigure(figure, sOutputPath):
    """Write a figure, creating its directory, and report the path."""
    os.makedirs(os.path.dirname(os.path.abspath(sOutputPath)), exist_ok=True)
    figure.tight_layout()
    figure.savefig(sOutputPath, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {sOutputPath}")


def main():
    """Render the posterior figure (panels a, b) and the budget figure (panel c)."""
    if len(sys.argv) != 3:
        sys.exit("Usage: python plotXrayMeasurementValue.py "
                 "<posteriorFigurePath> <budgetFigurePath>")
    dictBudget = fdictLoadBudget()
    figure, aaxis = plt.subplots(1, 2, figsize=(10, 4.4))
    fnPlotBelief(aaxis[0], dictBudget)
    fnPlotPreposterior(aaxis[1], dictBudget)
    fnSaveFigure(figure, sys.argv[1])
    figure, axis = plt.subplots(figsize=(6, 6))
    fnPlotBudget(axis, dictBudget)
    fnSaveFigure(figure, sys.argv[2])


if __name__ == "__main__":
    main()
