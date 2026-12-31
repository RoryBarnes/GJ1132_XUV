#!/usr/bin/env python3
"""Plot the fractional bias in cumulative XUV flux against the flare energy bin count for each tested system.

Reads ``flareBinConvergence.json`` (written by
dataFlareEnergyBinConvergence.py in this step) and draws, for each system,
the largest bias over its planets for the median-slope flare posterior row.
The reference bin count has zero bias by construction and is not drawn.

Usage:
    python plotFlareEnergyBinConvergence.py Plot/FlareEnergyBinConvergence.pdf
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

S_RESULTS_FILE = "flareBinConvergence.json"
S_ROW_LABEL = "median"
D_TOLERANCE = 1e-3
D_FONT_SIZE = 16


def flistLoadCases(sPath):
    """Return the list of simulation cases and the reference bin count."""
    try:
        with open(sPath) as fileHandle:
            dictResult = json.load(fileHandle)
        return dictResult["listCases"], dictResult["iReferenceBins"]
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Cannot read convergence results from {sPath}: {error}")


def fdictGroupBySystem(listCases, iReferenceBins):
    """Return {system: (mass, bins array, bias array)} for the plotted row."""
    dictGroups = {}
    for dictCase in listCases:
        if dictCase["sRowLabel"] != S_ROW_LABEL or dictCase["iBins"] == iReferenceBins:
            continue
        dBias = max(abs(dV) for dV in
                    dictCase["dictCumulativeFluxFractionalBias"].values())
        dictGroup = dictGroups.setdefault(
            dictCase["sSystemName"],
            {"dMass": dictCase["dStellarMassSolar"], "listBins": [], "listBias": []})
        dictGroup["listBins"].append(dictCase["iBins"])
        dictGroup["listBias"].append(dBias)
    return dictGroups


def fnPlotSystems(axes, dictGroups):
    """Draw one bias curve per system, colored by stellar mass rank."""
    listNames = sorted(dictGroups, key=lambda sName: dictGroups[sName]["dMass"])
    daColors = plt.cm.viridis(np.linspace(0.0, 0.9, len(listNames)))
    for sName, color in zip(listNames, daColors):
        dictGroup = dictGroups[sName]
        iaOrder = np.argsort(dictGroup["listBins"])
        axes.plot(np.array(dictGroup["listBins"])[iaOrder],
                  np.array(dictGroup["listBias"])[iaOrder],
                  marker="o", color=color, linewidth=2,
                  label=f"{sName} ({dictGroup['dMass']:.2f} M$_\\odot$)")


def fnDecorateAxes(axes):
    """Add the tolerance line, scales, labels and legend."""
    axes.axhline(D_TOLERANCE, color="0.4", linestyle="--", linewidth=1)
    axes.annotate("0.1%", xy=(0.99, D_TOLERANCE), xycoords=("axes fraction", "data"),
                  ha="right", va="bottom", color="0.4", fontsize=D_FONT_SIZE - 4)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("Flare energy bins", fontsize=D_FONT_SIZE)
    axes.set_ylabel("Fractional bias in cumulative XUV flux", fontsize=D_FONT_SIZE)
    axes.tick_params(labelsize=D_FONT_SIZE - 4)
    axes.legend(fontsize=D_FONT_SIZE - 6, frameon=False, loc="lower left")


def main():
    """Read the convergence results and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sOutputPath", help="Figure file to write.")
    args = parser.parse_args()
    listCases, iReferenceBins = flistLoadCases(S_RESULTS_FILE)
    dictGroups = fdictGroupBySystem(listCases, iReferenceBins)
    if not dictGroups:
        sys.exit(f"No '{S_ROW_LABEL}' cases found in {S_RESULTS_FILE}")
    figure, axes = plt.subplots(figsize=(8, 6))
    fnPlotSystems(axes, dictGroups)
    fnDecorateAxes(axes)
    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.sOutputPath)), exist_ok=True)
    figure.savefig(args.sOutputPath)
    print(f"Wrote {args.sOutputPath}")


if __name__ == "__main__":
    main()
