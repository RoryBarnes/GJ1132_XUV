"""Compare GJ 1132 b cumulative-XUV distributions between git revisions of the converged sweeps."""

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from utils.cumulativeXuv import daExtractFluxValues, ftComputeStatistics

S_WORKING_TREE = "WORKTREE"


def fbaReadRevisionBytes(sRevision, sPath):
    """Return a file's bytes at a git revision, or from disk for WORKTREE."""
    if sRevision == S_WORKING_TREE:
        return pathlib.Path(sPath).read_bytes()
    try:
        return subprocess.run(["git", "show", f"{sRevision}:{sPath}"],
                              check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        sys.exit(f"Cannot read {sPath} at {sRevision}: "
                 f"{error.stderr.decode().strip()}")


def fsReadRevisionFile(sRevision, sPath):
    """Return a file's text at a git revision, or from disk for WORKTREE."""
    return fbaReadRevisionBytes(sRevision, sPath).decode()


def fdictParseConverged(sContent):
    """Parse a converged dictionary, unwrapping a JSON-string payload."""
    dictParsed = json.loads(sContent)
    if isinstance(dictParsed, str):
        dictParsed = json.loads(dictParsed)
    return dictParsed


def ftParseSpecification(sSpecification):
    """Split 'label=revision:path' into (label, revision, path)."""
    try:
        sLabel, sLocation = sSpecification.split("=", 1)
        sRevision, sPath = sLocation.split(":", 1)
    except ValueError:
        sys.exit(f"Expected label=revision:path, got '{sSpecification}'")
    return sLabel, sRevision, sPath


def fdaLoadFiguredFlux(sSpecification):
    """Return the Earth-normalized fluxes the cosmic shoreline figure uses."""
    _, sRevision, sPath = ftParseSpecification(sSpecification)
    return daExtractFluxValues(
        fdictParseConverged(fsReadRevisionFile(sRevision, sPath)))


def fdictSummarizeSpecification(sSpecification, daFlux, daReferenceFlux):
    """Return summary statistics and a KS comparison with the reference."""
    dMean, dLower, dUpper = ftComputeStatistics(daFlux)
    resultKs = stats.ks_2samp(daFlux, daReferenceFlux)
    return {"sSpecification": sSpecification, "iSamples": int(daFlux.size),
            "dMedian": float(np.median(daFlux)), "dMean": float(dMean),
            "dLower95": float(dLower), "dUpper95": float(dUpper),
            "dKsStatisticVsReference": float(resultKs.statistic),
            "dKsPValueVsReference": float(resultKs.pvalue)}


def fnPrintSummary(dictSummary):
    """Echo one summary row."""
    print(f"{dictSummary['sSpecification'].split('=')[0]:28} "
          f"{dictSummary['iSamples']:>5} {dictSummary['dMedian']:>8.0f} "
          f"{dictSummary['dMean']:>8.0f} "
          f"[{dictSummary['dLower95']:>5.0f}, {dictSummary['dUpper95']:>5.0f}] "
          f"KS D={dictSummary['dKsStatisticVsReference']:.3f} "
          f"p={dictSummary['dKsPValueVsReference']:.2g}")


def fnMain():
    """Summarize each specification against the first one in its group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", nargs="+", required=True,
                        metavar="LABEL=REVISION:PATH",
                        help="specifications to compare; the first is the "
                             "reference (use WORKTREE for the current files)")
    parser.add_argument("--output", required=True, help="output JSON path")
    listGroups = parser.parse_args().group
    listResults = []
    for listSpecifications in listGroups:
        daReferenceFlux = fdaLoadFiguredFlux(listSpecifications[0])
        for sSpecification in listSpecifications:
            listResults.append(fdictSummarizeSpecification(
                sSpecification, fdaLoadFiguredFlux(sSpecification),
                daReferenceFlux))
            fnPrintSummary(listResults[-1])
        print()
    pathlib.Path(parser.parse_args().output).write_text(
        json.dumps(listResults, indent=2))


if __name__ == "__main__":
    fnMain()
