"""Compare two flare-posterior chains parameter by parameter (median shift in posterior sigma, width ratio)."""
import argparse
import json
import sys

import numpy as np


def fdaLoadChain(sPath):
    """Load a two-dimensional, finite chain or stop with a clear message."""
    try:
        daChain = np.load(sPath)
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot load chain {sPath}: {error}")
    if daChain.ndim != 2 or not np.all(np.isfinite(daChain)):
        sys.exit(f"Chain {sPath} is not a finite two-dimensional array")
    return daChain


def fdictCompareParameter(daReference, daCandidate):
    """Return medians, sigmas, median shift and width ratio for one parameter."""
    fSigma = float(np.std(daReference))
    fShift = float(np.median(daCandidate) - np.median(daReference))
    return {
        "fReferenceMedian": float(np.median(daReference)),
        "fCandidateMedian": float(np.median(daCandidate)),
        "fReferenceSigma": fSigma,
        "fCandidateSigma": float(np.std(daCandidate)),
        "fMedianShiftInSigma": fShift / fSigma,
        "fSigmaRatio": float(np.std(daCandidate)) / fSigma,
    }


def main():
    """Compare the chains, print a table and write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    daReference = fdaLoadChain(args.reference)
    daCandidate = fdaLoadChain(args.candidate)
    if daReference.shape[1] != daCandidate.shape[1]:
        sys.exit(f"Parameter counts differ: {daReference.shape} "
                 f"and {daCandidate.shape}")
    listResults = [
        fdictCompareParameter(daReference[:, i], daCandidate[:, i])
        for i in range(daReference.shape[1])]
    dictOutput = {
        "listReferenceShape": list(daReference.shape),
        "listCandidateShape": list(daCandidate.shape),
        "bIdentical": bool(np.array_equal(daReference, daCandidate)),
        "listParameters": listResults,
    }
    with open(args.output, "w") as fileHandle:
        json.dump(dictOutput, fileHandle, indent=2)
    print(f"shapes {daReference.shape} {daCandidate.shape} "
          f"identical={dictOutput['bIdentical']}")
    for i, d in enumerate(listResults):
        print(f"parameter {i}: {d['fReferenceMedian']:.5f} -> "
              f"{d['fCandidateMedian']:.5f}  shift "
              f"{d['fMedianShiftInSigma']:+.3f} sigma  width ratio "
              f"{d['fSigmaRatio']:.3f}")


if __name__ == "__main__":
    main()
