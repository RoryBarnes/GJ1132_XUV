"""Compare GJ 1132 age distributions (age-sample files or dynesty-transform age column) between git revisions."""

import argparse
import io
import json
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from compareCumulativeXuvAcrossRevisions import (fbaReadRevisionBytes,
                                                 ftParseSpecification)

I_TRANSFORM_AGE_COLUMN = 3
D_YEARS_PER_GYR = 1e9
LIST_PERCENTILES = [2.5, 16, 50, 84, 97.5]


def fdaLoadAgesGyr(sSpecification):
    """Return ages in Gyr from a .txt sample file or a dynesty .npy transform."""
    _, sRevision, sPath = ftParseSpecification(sSpecification)
    baContent = fbaReadRevisionBytes(sRevision, sPath)
    if sPath.endswith(".npy"):
        daAges = np.load(io.BytesIO(baContent))[:, I_TRANSFORM_AGE_COLUMN]
    else:
        daAges = np.loadtxt(io.BytesIO(baContent))
    return np.asarray(daAges, dtype=float).ravel() / D_YEARS_PER_GYR


def fdictSummarizeAges(sSpecification, daAges, daReferenceAges):
    """Return age percentiles and a KS comparison with the reference."""
    resultKs = stats.ks_2samp(daAges, daReferenceAges)
    return {"sSpecification": sSpecification, "iSamples": int(daAges.size),
            "daPercentilesGyr": np.percentile(daAges, LIST_PERCENTILES).tolist(),
            "dKsStatisticVsReference": float(resultKs.statistic)}


def fnPrintSummary(dictSummary):
    """Echo one summary row."""
    sPercentiles = " ".join(f"{d:6.2f}" for d in dictSummary["daPercentilesGyr"])
    print(f"{dictSummary['sSpecification'].split('=')[0]:24} "
          f"{dictSummary['iSamples']:>6} {sPercentiles}  "
          f"KS D={dictSummary['dKsStatisticVsReference']:.3f}")


def fnMain():
    """Summarize each specification against the first one in its group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", nargs="+", required=True,
                        metavar="LABEL=REVISION:PATH")
    parser.add_argument("--output", required=True, help="output JSON path")
    args = parser.parse_args()
    print(f"{'':24} {'N':>6} " + " ".join(f"{d:>6}" for d in LIST_PERCENTILES))
    listResults = []
    for listSpecifications in args.group:
        daReferenceAges = fdaLoadAgesGyr(listSpecifications[0])
        for sSpecification in listSpecifications:
            listResults.append(fdictSummarizeAges(
                sSpecification, fdaLoadAgesGyr(sSpecification), daReferenceAges))
            fnPrintSummary(listResults[-1])
        print()
    pathlib.Path(args.output).write_text(json.dumps(listResults, indent=2))


if __name__ == "__main__":
    fnMain()
