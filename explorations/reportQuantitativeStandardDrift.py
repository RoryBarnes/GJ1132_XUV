"""Report how far each step's current outputs have drifted from its committed quantitative standards."""

import argparse
import json
import pathlib

import numpy as np


def fdictLoadPossiblyDoubleEncoded(pathFile):
    """Return the parsed JSON, unwrapping a payload stored as a JSON string."""
    dictParsed = json.loads(pathFile.read_text())
    if isinstance(dictParsed, str):
        dictParsed = json.loads(dictParsed)
    return dictParsed


def fdictParseAccessPath(sAccessPath):
    """Return {'key': ..., 'index': ...} parsed from a vaibify access path."""
    dictFields = {}
    sKey, _, sIndex = sAccessPath.rpartition(",index:")
    dictFields["key"] = sKey.removeprefix("key:")
    dictFields["index"] = sIndex
    return dictFields


def ffReduceSeries(daSeries, sIndex):
    """Return the scalar the standard's index selector names."""
    dictReducers = {
        "mean": np.mean,
        "min": np.min,
        "max": np.max,
    }
    if sIndex in dictReducers:
        return float(dictReducers[sIndex](daSeries))
    return float(daSeries[int(sIndex)])


def ffResolveCurrentValue(pathStepDirectory, dictStandard):
    """Return the step's present value for one standard, or None if unresolvable.

    Only the JSON converged-parameter dictionaries are resolved here; a
    standard pointing at any other format is reported as unresolved rather
    than guessed at.
    """
    pathData = pathStepDirectory / dictStandard["sDataFile"]
    if not pathData.is_file() or pathData.suffix != ".json":
        return None
    dictPayload = fdictLoadPossiblyDoubleEncoded(pathData)
    dictAccess = fdictParseAccessPath(dictStandard["sAccessPath"])
    if dictAccess["key"] not in dictPayload:
        return None
    return ffReduceSeries(np.asarray(dictPayload[dictAccess["key"]], dtype=float),
                          dictAccess["index"])


def flistCompareStepStandards(pathStepDirectory):
    """Return one comparison record per quantitative standard declared by the step."""
    pathStandards = pathStepDirectory / "tests" / "quantitative_standards.json"
    if not pathStandards.is_file():
        return []
    dictStandards = json.loads(pathStandards.read_text())
    fRtol = dictStandards.get("fDefaultRtol", 1e-6)
    listRecords = []
    for dictStandard in dictStandards["listStandards"]:
        fCurrent = ffResolveCurrentValue(pathStepDirectory, dictStandard)
        listRecords.append(fdictBuildRecord(pathStepDirectory, dictStandard, fCurrent, fRtol))
    return listRecords


def fdictBuildRecord(pathStepDirectory, dictStandard, fCurrent, fRtol):
    """Return the drift record for one standard against its current value."""
    fExpected = float(dictStandard["fValue"])
    fRelative = None if fCurrent is None or fExpected == 0.0 \
        else abs(fCurrent - fExpected) / abs(fExpected)
    return {
        "sStep": pathStepDirectory.name,
        "sName": dictStandard["sName"],
        "sDataFile": dictStandard["sDataFile"],
        "fExpected": fExpected,
        "fCurrent": fCurrent,
        "fRelativeDeviation": fRelative,
        "fRtol": fRtol,
        "bPasses": fRelative is not None and fRelative <= fRtol,
    }


def fnWriteReport(listRecords, pathOutput):
    """Write the drift records as JSON and echo a human-readable summary."""
    pathOutput.parent.mkdir(parents=True, exist_ok=True)
    pathOutput.write_text(json.dumps(listRecords, indent=2))
    print(f"{'STEP':34} {'STANDARD':38} {'REL.DEV':>12}  OK")
    for dictRecord in listRecords:
        sDeviation = "unresolved" if dictRecord["fRelativeDeviation"] is None \
            else f"{dictRecord['fRelativeDeviation']:.3e}"
        print(f"{dictRecord['sStep'][:34]:34} {dictRecord['sName'][:38]:38} "
              f"{sDeviation:>12}  {'y' if dictRecord['bPasses'] else 'n'}")
    print(f"\nwrote {pathOutput}")


def fnMain():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saStepDirectories", nargs="+",
                        help="step directories holding tests/quantitative_standards.json")
    parser.add_argument("--output", default="explorations/quantitativeStandardDrift.json")
    dictArguments = parser.parse_args()
    listRecords = []
    for sStepDirectory in dictArguments.saStepDirectories:
        listRecords.extend(flistCompareStepStandards(pathlib.Path(sStepDirectory)))
    fnWriteReport(listRecords, pathlib.Path(dictArguments.output))


if __name__ == "__main__":
    fnMain()
