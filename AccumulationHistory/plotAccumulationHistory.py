#!/usr/bin/env python3
"""
Plot when GJ 1132 b climbed its cumulative-XUV hill.

Cumulative XUV flux versus stellar age. Thin lines are 25 real vconverge
trajectories, chosen at evenly spaced final-flux quantiles so they span the
distribution; each ends at its trial's own sampled present age, so the endpoint
dots are draws from the joint (present age, total dose) posterior. The heavier
line is the median accumulation history over the well-covered age range. The
95% intervals of the end of saturation and of the present age are shaded and
named along the bottom: by the time the star reaches even the lower edge of
the age interval, every trajectory has long since flattened, so the planet
received essentially its whole lifetime XUV dose billions of years earlier.
The cosmic shoreline is drawn horizontally to show the planet crossed the
atmosphere-stripping threshold early too.

Usage: python plotAccumulationHistory.py <outputPath>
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

S_COLOR_HISTORY = vplot.colors.dark_blue
S_COLOR_AGE = vplot.colors.orange
S_COLOR_SATURATION = vplot.colors.purple
S_COLOR_SHORELINE = vplot.colors.pale_blue
D_SHORELINE_LABEL_INSET_GYR = 0.2

D_LABEL_FONT_SIZE = 18
D_TICK_FONT_SIZE = 15
D_ANNOTATION_FONT_SIZE = 16.5


def fdictLoadHistory():
    """Load the accumulation-history product."""
    with open(os.path.join(S_DIRECTORY,
                           "accumulationHistory.json")) as fileHandle:
        return json.load(fileHandle)


def fnPlotShownTrajectories(axis, listShown):
    """Draw the 25 real trajectories with an endpoint dot at each present age."""
    for dictTrajectory in listShown:
        axis.plot(dictTrajectory["daAgeGrid"], dictTrajectory["daFlux"],
                  color=S_COLOR_HISTORY, linewidth=0.8, alpha=0.45)
    daEndAge = [d["dPresentAge"] for d in listShown]
    daEndFlux = [d["dFinalFlux"] for d in listShown]
    axis.scatter(daEndAge, daEndFlux, s=14, color=S_COLOR_HISTORY, zorder=5)


def fnPlotHistory(axis, dictHistory):
    """Draw the median accumulation curve over the well-covered age range."""
    axis.plot(dictHistory["daAgeGrid"], dictHistory["daMedianFlux"],
              color=S_COLOR_HISTORY, linewidth=2.4)


def fnPlotVerticalInterval(axis, dCi95, sColor, sStyle, sName):
    """Mark a 95% interval with two vertical lines, a light band and its name along the bottom."""
    for dEdge in dCi95:
        axis.axvline(dEdge, color=sColor, linestyle=sStyle, linewidth=1.8)
    axis.axvspan(dCi95[0], dCi95[1], color=sColor, alpha=0.08, linewidth=0)
    axis.text(0.5 * (dCi95[0] + dCi95[1]), 0.04, sName, color=sColor,
              ha="center", va="bottom", fontsize=D_ANNOTATION_FONT_SIZE,
              transform=axis.get_xaxis_transform())


def fnPlotShoreline(axis, dUpperAgeGyr):
    """Draw the cosmic shoreline as a thick solid line, labelled below it, ending short of the upper age bound."""
    axis.axhline(D_SHORELINE_FLUX, color=S_COLOR_SHORELINE, linewidth=4)
    axis.text(dUpperAgeGyr - D_SHORELINE_LABEL_INSET_GYR,
              D_SHORELINE_FLUX * 0.85, "Cosmic Shoreline",
              color=S_COLOR_SHORELINE, ha="right", va="top",
              fontsize=D_ANNOTATION_FONT_SIZE)


def main():
    """Render the accumulation-history figure."""
    sOutputPath = sys.argv[1]
    dictSummary = fdictLoadHistory()
    os.makedirs(os.path.dirname(sOutputPath), exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.3, 6.3))
    fnPlotShownTrajectories(axis, dictSummary["listShownTrajectories"])
    fnPlotHistory(axis, dictSummary["dictHistory"])
    fnPlotVerticalInterval(axis, dictSummary["dictSaturationAge"]["ci95"],
                           S_COLOR_SATURATION, "-.", "End of\nSaturation")
    fnPlotVerticalInterval(axis, dictSummary["dictAgePosterior"]["ci95"],
                           S_COLOR_AGE, ":", "Age")
    fnPlotShoreline(axis, dictSummary["dictAgePosterior"]["ci95"][1])
    daShownFlux = [dFlux for d in dictSummary["listShownTrajectories"]
                   for dFlux in d["daFlux"]]
    dMaxFlux = max(d["dFinalFlux"]
                   for d in dictSummary["listShownTrajectories"])
    axis.set_yscale("log")
    axis.set_ylim(max(min(daShownFlux), 1.0), dMaxFlux * 1.3)
    axis.set_xlim(0, max(d["dPresentAge"]
                         for d in dictSummary["listShownTrajectories"]) * 1.02)
    axis.set_xlabel("Stellar Age [Gyr]", fontsize=D_LABEL_FONT_SIZE)
    axis.set_ylabel(r"Cumulative XUV Flux [$F_{\rm XUV,\oplus}$]",
                    fontsize=D_LABEL_FONT_SIZE)
    axis.tick_params(axis="both", labelsize=D_TICK_FONT_SIZE)
    figure.tight_layout()
    figure.savefig(sOutputPath, bbox_inches="tight")
    print(f"Saved {sOutputPath}")


if __name__ == "__main__":
    main()
