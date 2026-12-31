"""Measure how the cumulative XUV flux and flare luminosity of M dwarf planetary systems depend on vplanet's flare energy bin count (dEnergyBin).

For each system in the systems file, one deterministic vplanet simulation is
run per (flare-posterior row, bin count). Stellar and planetary parameters and
the stop time are held at the values given in the systems file, and the six
Davenport FFD coefficients at one row of the Kepler FFD posterior.
Three rows are used per system: those giving the steepest, median and
shallowest FFD slope at the system's (age, mass). Every result is reported
relative to the largest bin count requested.

Usage:
    python dataFlareEnergyBinConvergence.py \
        --systems-file flareBinTestSystems.json \
        --bins 10 20 50 100 200 500 1000 2000 \
        --flare-posterior ../KeplerFFDCorner/flare_mcmc_samples.npy \
        --output flareBinConvergence.json
"""

import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
import sys

import numpy as np

SA_FLARE_OPTIONS = ["dFlareSlopeA1", "dFlareSlopeA2", "dFlareSlopeA3",
                    "dFlareYIntB1", "dFlareYIntB2", "dFlareYIntB3"]
SA_ROW_LABELS = ["steepest", "median", "shallowest"]


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--systems-file", required=True,
                        help="JSON with listSystems of sSystemName, dStopAgeGyr, "
                             "dStellarMass, listPlanets.")
    parser.add_argument("--bins", nargs="+", type=int, required=True)
    parser.add_argument("--flare-posterior", required=True)
    parser.add_argument("--vplanet", default="vplanet",
                        help="vplanet executable: a path, or a name on PATH.")
    parser.add_argument("--work-directory", default="flareBinScratch",
                        help="Scratch directory, removed when the run ends.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--processes", type=int,
                        default=max(1, multiprocessing.cpu_count() - 1))
    return parser.parse_args()


def flistLoadSystems(sSystemsFile):
    """Return the list of system dicts from the systems file, or exit."""
    try:
        with open(sSystemsFile) as fileHandle:
            listSystems = json.load(fileHandle)["listSystems"]
        for dictSystem in listSystems:
            for sKey in ("sSystemName", "dStopAgeGyr", "dStellarMass", "listPlanets"):
                dictSystem[sKey]
        return listSystems
    except (OSError, KeyError, TypeError, ValueError) as error:
        sys.exit(f"Cannot read systems from {sSystemsFile}: {error}")


def fsFormatVplContent(sSystemName, listPlanetNames, dAgeYears):
    """Return the primary vplanet input file for one system."""
    sBodyFiles = "star.in\t" + "\t".join(f"{sName}.in" for sName in listPlanetNames)
    return (f"sSystemName\t{sSystemName}\niVerbose\t0\nbOverwrite\t1\n\n"
            f"saBodyFiles\t{sBodyFiles}\n\n"
            "sUnitMass\tsolar\nsUnitLength\taU\n"
            "sUnitTime\tYEAR\nsUnitAngle\td\nsUnitTemp\tK\n\n"
            "bDoLog\t\t1\niDigits\t\t6\ndMinValue\t1e-10\n\n"
            "bDoForward\t1\nbVarDt\t\t1\n"
            f"dEta\t\t1.0e-2\ndStopTime\t{dAgeYears:.6e}\ndOutputTime\t1.0e6\n")


def fsFormatStarContent(dMass, iBins, daRow):
    """Return the star file: Engle (2024) quiescent XUV plus Davenport flares.

    The Engle coefficients are vplanet's defaults (the published Engle 2024
    means); Engle24Auto selects the early or mid-late set from the mass.
    """
    sFlareRow = "".join(f"{sOption}\t{float(dValue)!r}\n"
                        for sOption, dValue in zip(SA_FLARE_OPTIONS, daRow))
    return ("sName\t\tstar\nsaModules\tstellar\tflare\n\n"
            f"dMass\t\t{dMass}\ndRotPeriod\t-1.0\ndAge\t\t5.0e6\n\n"
            "sStellarModel\tbaraffe\nsXUVModel\tEngle24Auto\n"
            "bHaltEndBaraffeGrid\t0\n\n"
            "sFlareFFD\t\tDAVENPORT\n"
            "dFlareMinEnergy\t\t-1.0e33\ndFlareMaxEnergy\t\t-1.0e36\n"
            f"dEnergyBin\t\t{iBins}\nsFlareBandPass\t\tSXR\n{sFlareRow}\n"
            "saOutputOrder\tTime -Luminosity -LXUVStellar -LXUVFlare -LXUVTot\n")


def fsFormatPlanetContent(dictPlanet):
    """Return a planet file; a planet with no published mass gets 1 Earth mass."""
    dMass = 1.0 if dictPlanet.get("dMass") is None else dictPlanet["dMass"]
    return (f"sName\t\t{dictPlanet['sName']}\nsaModules\tatmesc\n"
            f"dMass\t\t{-abs(dMass)}\ndOrbPeriod\t{-abs(dictPlanet['dOrbPeriod'])}\n"
            "saOutputOrder\tTime -CumulativeXUVFlux\n")


def fiaSelectSlopeRows(daPosterior, dAgeYears, dMassSolar):
    """Return posterior row indices with the steepest, median, shallowest slope."""
    daSlope = (daPosterior[:, 0] * np.log10(dAgeYears / 1e6)
               + daPosterior[:, 1] * dMassSolar + daPosterior[:, 2])
    iaOrder = np.argsort(daSlope)
    return [int(iaOrder[0]), int(iaOrder[len(iaOrder) // 2]), int(iaOrder[-1])]


def fnWriteDeck(dictSystem, sDirectory, dAgeYears, iBins, daRow):
    """Write one deterministic vplanet deck for a system, bin count and row."""
    os.makedirs(sDirectory, exist_ok=True)
    listPlanetNames = [d["sName"] for d in dictSystem["listPlanets"]]
    dictFiles = {"vpl.in": fsFormatVplContent(dictSystem["sSystemName"],
                                              listPlanetNames, dAgeYears),
                 "star.in": fsFormatStarContent(dictSystem["dStellarMass"], iBins, daRow)}
    for dictPlanet in dictSystem["listPlanets"]:
        dictFiles[f"{dictPlanet['sName']}.in"] = fsFormatPlanetContent(dictPlanet)
    for sFileName, sContent in dictFiles.items():
        with open(os.path.join(sDirectory, sFileName), "w") as fileHandle:
            fileHandle.write(sContent)


def fdaReadFinalRow(sPath):
    """Return the last row of a vplanet forward file as floats."""
    with open(sPath) as fileHandle:
        listLines = [sLine for sLine in fileHandle if sLine.strip()]
    return [float(sValue) for sValue in listLines[-1].split()]


def fdictRunCase(dictCase):
    """Run vplanet for one case and return its final fluxes."""
    result = subprocess.run([dictCase["sVplanet"], "vpl.in"],
                            cwd=dictCase["sDirectory"], capture_output=True, text=True)
    if result.returncode != 0:
        dictCase["sError"] = (result.stderr or result.stdout)[-500:]
        return dictCase
    sPrefix = os.path.join(dictCase["sDirectory"], dictCase["sSystemName"])
    daStar = fdaReadFinalRow(f"{sPrefix}.star.forward")
    dictCase["dFinalLxuvFlareLsun"] = daStar[3]
    dictCase["dFinalLxuvTotalLsun"] = daStar[4]
    dictCase["dictCumulativeXuvFlux"] = {
        sPlanet: fdaReadFinalRow(f"{sPrefix}.{sPlanet}.forward")[1]
        for sPlanet in dictCase["listPlanetNames"]}
    shutil.rmtree(dictCase["sDirectory"])
    return dictCase


def flistBuildCases(args, daPosterior):
    """Write every deck and return the list of case descriptions."""
    listCases = []
    for dictSystem in flistLoadSystems(args.systems_file):
        sSystemName, dAgeYears = dictSystem["sSystemName"], dictSystem["dStopAgeGyr"] * 1e9
        iaRows = fiaSelectSlopeRows(daPosterior, dAgeYears, dictSystem["dStellarMass"])
        for sRowLabel, iRow in zip(SA_ROW_LABELS, iaRows):
            for iBins in args.bins:
                sDirectory = os.path.join(args.work_directory, sSystemName,
                                          sRowLabel, str(iBins))
                fnWriteDeck(dictSystem, sDirectory, dAgeYears, iBins, daPosterior[iRow])
                listCases.append({
                    "sSystemName": sSystemName, "sRowLabel": sRowLabel,
                    "iPosteriorRow": iRow, "iBins": iBins,
                    "dStellarMassSolar": dictSystem["dStellarMass"],
                    "dStopAgeYears": dAgeYears, "sDirectory": sDirectory,
                    "sVplanet": args.vplanet,
                    "listPlanetNames": [d["sName"] for d in dictSystem["listPlanets"]]})
    return listCases


def fnAddRelativeDifferences(listCases, iReferenceBins):
    """Attach each case's fractional difference from the reference bin count."""
    dictReference = {(d["sSystemName"], d["sRowLabel"]): d
                     for d in listCases if d["iBins"] == iReferenceBins}
    for dictCase in listCases:
        dictRef = dictReference[(dictCase["sSystemName"], dictCase["sRowLabel"])]
        dictCase["dFlareLuminosityFractionalBias"] = (
            dictCase["dFinalLxuvFlareLsun"] / dictRef["dFinalLxuvFlareLsun"] - 1.0)
        dictCase["dictCumulativeFluxFractionalBias"] = {
            sPlanet: dFlux / dictRef["dictCumulativeXuvFlux"][sPlanet] - 1.0
            for sPlanet, dFlux in dictCase["dictCumulativeXuvFlux"].items()}
        dictCase["dFinalFlareFractionOfLxuv"] = (
            dictCase["dFinalLxuvFlareLsun"] / dictCase["dFinalLxuvTotalLsun"])


def fdictSummarizeByBins(listCases, listBins):
    """Return, per bin count, the worst-case fractional biases."""
    dictSummary = {}
    for iBins in listBins:
        listSubset = [d for d in listCases if d["iBins"] == iBins]
        dictWorst = max(listSubset, key=lambda d: max(
            abs(dV) for dV in d["dictCumulativeFluxFractionalBias"].values()))
        dictSummary[str(iBins)] = {
            "dMaxAbsCumulativeFluxFractionalBias": max(
                abs(dV) for dV in dictWorst["dictCumulativeFluxFractionalBias"].values()),
            "sWorstCase": f"{dictWorst['sSystemName']} ({dictWorst['sRowLabel']})",
            "dMaxAbsFlareLuminosityFractionalBias": max(
                abs(d["dFlareLuminosityFractionalBias"]) for d in listSubset)}
    return dictSummary


def main():
    """Run every case in parallel and write the convergence table."""
    args = ftParseArguments()
    args.work_directory = os.path.abspath(args.work_directory)
    sVplanet = shutil.which(args.vplanet)
    if sVplanet is None:
        sys.exit(f"vplanet executable not found or not executable: {args.vplanet}")
    args.vplanet = os.path.abspath(sVplanet)
    try:
        daPosterior = np.load(args.flare_posterior)
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot load flare posterior {args.flare_posterior}: {error}")
    listCases = flistBuildCases(args, daPosterior)
    print(f"Running {len(listCases)} simulations on {args.processes} processes")
    with multiprocessing.Pool(args.processes) as pool:
        listCases = pool.map(fdictRunCase, listCases, chunksize=1)
    listFailed = [d for d in listCases if "sError" in d]
    if listFailed:
        sys.exit(f"{len(listFailed)} simulations failed; first: "
                 f"{listFailed[0]['sDirectory']}: {listFailed[0]['sError']}")
    fnAddRelativeDifferences(listCases, max(args.bins))
    for dictCase in listCases:
        del dictCase["sDirectory"], dictCase["sVplanet"]
    dictResult = {"iReferenceBins": max(args.bins),
                  "dictSummaryByBins": fdictSummarizeByBins(listCases, sorted(args.bins)),
                  "listCases": listCases}
    with open(args.output, "w") as fileHandle:
        json.dump(dictResult, fileHandle, indent=2)
    shutil.rmtree(args.work_directory, ignore_errors=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
