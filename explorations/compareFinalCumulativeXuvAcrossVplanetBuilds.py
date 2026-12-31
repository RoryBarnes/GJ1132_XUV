"""Run vplanet trial decks under several vplanet builds and compare each body's final CumulativeXUVFlux from the log.

The pipeline's cumulative XUV values come from the log file's FINAL SYSTEM
PROPERTIES section (vconverge's "final CumulativeXUVFlux"), so that is what
this script compares. Every run starts from a fresh copy of the deck's .in
files in a new scratch directory.

Usage:
    python explorations/compareFinalCumulativeXuvAcrossVplanetBuilds.py \
        --trial-directory CumulativeXUVAndCosmicShoreline/Engle/output/Step10_xuv_rand_00 \
        --trial-directory XUVEvolution/EngleBarnes/output/Step10_xuv_rand_00 \
        --build v2.6.4=/workspace/vplanet-tempfix/bin/vplanet \
        --build pr358=/tmp/vplanetBuild358/bin/vplanet \
        --scratch-directory /tmp/cumulativeXuvBuildComparison \
        --output explorations/finalCumulativeXuvAcrossVplanetBuilds.json

The first --build is the reference that the others are compared against.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys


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


def fdictReadFinalCumulativeXuv(pathLog):
    """Return {body: final CumulativeXUVFlux} from a vplanet log file."""
    dictValues = {}
    sBody = None
    bFinal = False
    for sLine in pathLog.read_text().splitlines():
        if "FINAL SYSTEM PROPERTIES" in sLine:
            bFinal = True
        elif bFinal and sLine.startswith("----- BODY:"):
            sBody = sLine.split(":", 1)[1].strip(" -")
        elif bFinal and sBody and sLine.startswith("(CumulativeXUVFlux)"):
            dictValues[sBody] = float(sLine.split()[-1])
    if not dictValues:
        sys.exit(f"No final CumulativeXUVFlux in {pathLog}")
    return dictValues


def fdictRunBuild(sVplanet, pathTrial, pathScratch):
    """Run one build on a fresh copy of a deck and return its final cumulative XUV per body."""
    fnCopyDeck(pathTrial, pathScratch)
    result = subprocess.run([sVplanet, "vpl.in"], cwd=pathScratch,
                            capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"{sVplanet} failed in {pathScratch}:\n{result.stderr[-2000:]}")
    listLogs = sorted(pathScratch.glob("*.log"))
    if len(listLogs) != 1:
        sys.exit(f"Expected one log file in {pathScratch}, found {len(listLogs)}")
    return fdictReadFinalCumulativeXuv(listLogs[0])


def fdictCompareTrial(pathTrial, listBuilds, pathScratchRoot, iTrial):
    """Return each build's values and fractional differences from the first build."""
    dictValues = {}
    for sLabel, sVplanet in listBuilds:
        pathScratch = pathScratchRoot / f"trial{iTrial:02d}_{sLabel}"
        dictValues[sLabel] = fdictRunBuild(sVplanet, pathTrial, pathScratch)
    sReference = listBuilds[0][0]
    dictFractional = {
        sLabel: {sBody: dictValues[sLabel][sBody] / dictValues[sReference][sBody] - 1.0
                 for sBody in dictValues[sReference]}
        for sLabel, _ in listBuilds[1:]
    }
    return {"sTrialDirectory": str(pathTrial), "dictFinalCumulativeXuv": dictValues,
            "dictFractionalDifferenceFromReference": dictFractional}


def flistParseBuilds(listBuildArgs):
    """Turn label=path arguments into (label, path) pairs, checking each binary exists."""
    listBuilds = []
    for sArg in listBuildArgs:
        if "=" not in sArg:
            sys.exit(f"--build must be label=path, got {sArg}")
        sLabel, sPath = sArg.split("=", 1)
        if not pathlib.Path(sPath).is_file():
            sys.exit(f"vplanet binary not found: {sPath}")
        listBuilds.append((sLabel, sPath))
    if len(listBuilds) < 2:
        sys.exit("Give at least two --build arguments")
    return listBuilds


def fnMain():
    """Parse arguments, run every trial under every build, and write the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial-directory", action="append", required=True)
    parser.add_argument("--build", action="append", required=True)
    parser.add_argument("--scratch-directory", required=True,
                        help="New directory for the runs; must not exist yet")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    listBuilds = flistParseBuilds(args.build)
    pathScratchRoot = pathlib.Path(args.scratch_directory)
    if pathScratchRoot.exists():
        sys.exit(f"Scratch directory already exists, refusing to reuse it: {pathScratchRoot}")
    listTrials = [fdictCompareTrial(pathlib.Path(sTrial), listBuilds, pathScratchRoot, iTrial)
                  for iTrial, sTrial in enumerate(args.trial_directory)]
    dictReport = {"listBuilds": [{"sLabel": s, "sVplanet": p} for s, p in listBuilds],
                  "sReference": listBuilds[0][0], "listTrials": listTrials}
    pathlib.Path(args.output).write_text(json.dumps(dictReport, indent=1) + "\n")
    for dictTrial in listTrials:
        for sLabel, dictBodies in dictTrial["dictFractionalDifferenceFromReference"].items():
            sCells = "  ".join(f"{sBody} {fDiff:+.3e}" for sBody, fDiff in dictBodies.items())
            print(f"{dictTrial['sTrialDirectory']}  {sLabel}: {sCells}")


if __name__ == "__main__":
    fnMain()
