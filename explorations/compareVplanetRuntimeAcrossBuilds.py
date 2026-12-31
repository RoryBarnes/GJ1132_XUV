"""Time one vplanet trial deck under two vplanet builds and compare their runtimes and final outputs.

Usage:
    python explorations/compareVplanetRuntimeAcrossBuilds.py \
        --trial-directory ErrorSourceComparison/EngleModelErrorsOnly/output/Step10_xuv_rand_00 \
        --vplanet-a /tmp/vplanetDec10/bin/vplanet --label-a v2.5.37 \
        --vplanet-b /workspace/vplanet/bin/vplanet --label-b v2.6.3 \
        --scratch-directory /tmp/vplanetRuntimeComparison \
        --output explorations/vplanetRuntimeAcrossBuilds.json

The runs alternate between the builds so that drifting machine load biases
neither one, and every run starts from a fresh copy of the deck's .in files.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np


def fnCopyDeck(pathTrial, pathScratch):
    """Copy a trial's .in files into a new, empty scratch directory."""
    listInputs = sorted(pathTrial.glob("*.in"))
    if not listInputs:
        sys.exit(f"No .in files in {pathTrial}")
    if pathScratch.exists():
        sys.exit(f"Scratch directory already exists, refusing to reuse it: {pathScratch}")
    pathScratch.mkdir(parents=True)
    for pathInput in listInputs:
        shutil.copy2(pathInput, pathScratch / pathInput.name)


def ffRunOnce(sVplanet, pathScratch):
    """Run vplanet on vpl.in in the scratch directory; return the wall time in seconds."""
    fStart = time.perf_counter()
    result = subprocess.run([sVplanet, "vpl.in"], cwd=pathScratch,
                            capture_output=True, text=True)
    fElapsed = time.perf_counter() - fStart
    if result.returncode != 0:
        sys.exit(f"{sVplanet} failed in {pathScratch}:\n{result.stderr[-2000:]}")
    return fElapsed


def fdictReadFinalRows(pathScratch):
    """Return the last row of every .forward file the run wrote, keyed by file name."""
    dictRows = {}
    for pathForward in sorted(pathScratch.glob("*.forward")):
        daData = np.loadtxt(pathForward, ndmin=2)
        if daData.size == 0:
            sys.exit(f"Empty vplanet output: {pathForward}")
        dictRows[pathForward.name] = daData[-1].tolist()
    return dictRows


def fdictTimeBuilds(args):
    """Run each build on fresh copies of the deck, alternating, and collect the results."""
    pathTrial = pathlib.Path(args.trial_directory)
    pathScratchRoot = pathlib.Path(args.scratch_directory)
    dictBuilds = {args.label_a: args.vplanet_a, args.label_b: args.vplanet_b}
    dictResults = {sLabel: {"sExecutable": sPath, "listSeconds": []}
                   for sLabel, sPath in dictBuilds.items()}
    for iRepeat in range(args.repeats):
        for sLabel, sVplanet in dictBuilds.items():
            pathScratch = pathScratchRoot / f"{sLabel}_run{iRepeat}"
            fnCopyDeck(pathTrial, pathScratch)
            dictResults[sLabel]["listSeconds"].append(ffRunOnce(sVplanet, pathScratch))
            dictResults[sLabel]["dictFinalRows"] = fdictReadFinalRows(pathScratch)
    for dictBuild in dictResults.values():
        dictBuild["fMedianSeconds"] = float(np.median(dictBuild["listSeconds"]))
    return dictResults


def fnMain():
    """Time both builds on the trial deck and write the comparison as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial-directory", required=True)
    parser.add_argument("--vplanet-a", required=True)
    parser.add_argument("--label-a", required=True)
    parser.add_argument("--vplanet-b", required=True)
    parser.add_argument("--label-b", required=True)
    parser.add_argument("--scratch-directory", required=True,
                        help="new directory for the runs; must not exist yet")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dictResults = fdictTimeBuilds(args)
    dictReport = {"sTrialDirectory": args.trial_directory, "iRepeats": args.repeats,
                  "dictBuilds": dictResults,
                  "fRatioMedianAOverB": dictResults[args.label_a]["fMedianSeconds"]
                  / dictResults[args.label_b]["fMedianSeconds"]}
    pathlib.Path(args.output).write_text(json.dumps(dictReport, indent=2))
    for sLabel, dictBuild in dictResults.items():
        print(f"{sLabel:10} median {dictBuild['fMedianSeconds']:.3f} s  "
              f"runs {[round(f, 3) for f in dictBuild['listSeconds']]}")
        for sFile, listRow in dictBuild["dictFinalRows"].items():
            print(f"{'':10} {sFile}: {listRow}")
    print(f"ratio {args.label_a}/{args.label_b} = {dictReport['fRatioMedianAOverB']:.2f}")


if __name__ == "__main__":
    fnMain()
