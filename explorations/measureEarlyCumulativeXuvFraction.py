"""Rerun sampled trials from 1 Myr and 5 Myr and report planet b's cumulative XUV received between those ages.

Each selected trial deck is copied twice into a new scratch directory; only
star.in's dAge differs. Two estimates of the early share come out:
  paired:  1 - final flux (5 Myr start) / final flux (1 Myr start)
  direct:  flux accumulated in the first 4 Myr of the 1 Myr run / its final flux
"""
import argparse
import concurrent.futures
import json
import pathlib
import random
import re
import shutil
import subprocess
import sys

import numpy as np

F_EARLY_AGE = 1.0e6
F_LATE_AGE = 5.0e6
I_SEED = 42


def fnWriteDeck(pathTrial, pathRun, fStartAge):
    """Copy a deck's .in files and set the star's start age."""
    pathRun.mkdir(parents=True)
    for pathInput in pathTrial.glob("*.in"):
        shutil.copy2(pathInput, pathRun / pathInput.name)
    pathStar = pathRun / "star.in"
    sDeck, iCount = re.subn(r"^dAge\s+\S+", f"dAge {fStartAge:.1e}",
                            pathStar.read_text(), flags=re.M)
    if iCount != 1:
        sys.exit(f"Expected one dAge line in {pathStar}, found {iCount}")
    pathStar.write_text(sDeck)


def fdaRunTrial(sVplanet, pathRun):
    """Run vplanet and return planet b's (Time, CumulativeXUVFlux) rows."""
    result = subprocess.run([sVplanet, "vpl.in"], cwd=pathRun,
                            capture_output=True, text=True)
    listForward = list(pathRun.glob("*.b.forward"))
    if result.returncode != 0 or len(listForward) != 1:
        sys.exit(f"vplanet failed in {pathRun}: {result.stderr[-1000:]}")
    daRows = np.loadtxt(listForward[0])[:, :2]
    return daRows


def fdictMeasureTrial(tTask):
    """Return the paired and direct early fractions for one trial."""
    sVplanet, pathTrial, pathScratch = tTask
    dictRows = {}
    for sLabel, fAge in (("early", F_EARLY_AGE), ("late", F_LATE_AGE)):
        pathRun = pathScratch / sLabel
        fnWriteDeck(pathTrial, pathRun, fAge)
        dictRows[sLabel] = fdaRunTrial(sVplanet, pathRun)
    daEarly, daLate = dictRows["early"], dictRows["late"]
    fAtFiveMyr = np.interp(F_LATE_AGE - F_EARLY_AGE, daEarly[:, 0], daEarly[:, 1])
    return {
        "sTrial": str(pathTrial),
        "fFinalFluxEarlyStart": float(daEarly[-1, 1]),
        "fFinalFluxLateStart": float(daLate[-1, 1]),
        "fPairedFraction": float(1.0 - daLate[-1, 1] / daEarly[-1, 1]),
        "fDirectFraction": float(fAtFiveMyr / daEarly[-1, 1]),
    }


def fdictSummarizeModel(listTrials):
    """Return the early-share percentiles and the change in the mean flux."""
    daPaired = np.array([d["fPairedFraction"] for d in listTrials])
    daDirect = np.array([d["fDirectFraction"] for d in listTrials])
    daEarly = np.array([d["fFinalFluxEarlyStart"] for d in listTrials])
    daLate = np.array([d["fFinalFluxLateStart"] for d in listTrials])
    return {
        "iTrials": len(listTrials),
        "daPairedP5P50P95": np.percentile(daPaired, [5, 50, 95]).tolist(),
        "fDirectMedian": float(np.median(daDirect)),
        "fMeanFluxChange": float(daLate.mean() / daEarly.mean() - 1.0),
        "fMedianFluxChange": float(np.median(daLate) / np.median(daEarly) - 1.0),
    }


def main():
    """Measure every model and write per-trial and summary results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-directory", action="append", required=True)
    parser.add_argument("--vplanet", required=True)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--scratch-directory", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pathScratch = pathlib.Path(args.scratch_directory)
    if pathScratch.exists():
        sys.exit(f"Scratch directory already exists: {pathScratch}")
    dictReport = {"iSeed": I_SEED, "sVplanet": args.vplanet, "dictModels": {}}
    with concurrent.futures.ThreadPoolExecutor(args.workers) as executor:
        for iModel, sModel in enumerate(args.model_directory):
            listAll = sorted(pathlib.Path(sModel, "output").glob("*xuv_rand_*"))
            if len(listAll) < args.trials:
                sys.exit(f"Only {len(listAll)} trials in {sModel}")
            listPicked = random.Random(I_SEED).sample(listAll, args.trials)
            listTasks = [(args.vplanet, p, pathScratch / f"m{iModel}_t{i:03d}")
                         for i, p in enumerate(listPicked)]
            listTrials = list(executor.map(fdictMeasureTrial, listTasks))
            dictSummary = fdictSummarizeModel(listTrials)
            dictReport["dictModels"][sModel] = {
                "dictSummary": dictSummary, "listTrials": listTrials}
            fLow, fMid, fHigh = dictSummary["daPairedP5P50P95"]
            print(f"{sModel}: 1-5 Myr share {100*fMid:.2f}% "
                  f"[{100*fLow:.2f}, {100*fHigh:.2f}], direct "
                  f"{100*dictSummary['fDirectMedian']:.2f}%, mean flux change "
                  f"{100*dictSummary['fMeanFluxChange']:+.2f}%", flush=True)
    pathlib.Path(args.output).write_text(json.dumps(dictReport, indent=1) + "\n")


if __name__ == "__main__":
    main()
