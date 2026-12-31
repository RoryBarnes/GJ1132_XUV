"""Report how far each step's current outputs have drifted from its committed quantitative standards."""

import argparse
import importlib.util
import json
import pathlib

import numpy as np


def fmoduleLoadStepTestModule(pathTestModule):
    """Import a step's generated quantitative test module, or return None if absent."""
    if not pathTestModule.is_file():
        return None
    sModuleName = "driftTest_" + pathTestModule.stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(sModuleName, pathTestModule)
    moduleTest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(moduleTest)
    return moduleTest


def flistFindStandardsFiles(pathStepDirectory):
    """Return the step's quantitative standards files, both named and legacy."""
    return sorted((pathStepDirectory / "tests").glob("quantitative_standards*.json"))


def fpathMatchingTestModule(pathStandards):
    """Return the generated test module that reads this standards file."""
    sSuffix = pathStandards.stem.removeprefix("quantitative_standards")
    return pathStandards.parent / f"test_quantitative{sSuffix}.py"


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


def tResolveCurrentValue(pathStepDirectory, dictStandard, moduleTest):
    """Return (value, error) for one standard; value is None if unresolvable.

    With the step's generated test module, the value is read by that
    module's own loader, so every format the test reads is resolved
    exactly as the test resolves it.
    """
    if moduleTest is None:
        return ffResolveLegacyJsonValue(pathStepDirectory, dictStandard), ""
    try:
        fValue = moduleTest._ffLoadValue(
            dictStandard["sDataFile"], dictStandard["sAccessPath"],
            str(pathStepDirectory), sFormat=dictStandard.get("sFormat", ""))
        return float(np.asarray(fValue).squeeze()), ""
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def ffResolveLegacyJsonValue(pathStepDirectory, dictStandard):
    """Return the present value from a JSON converged dictionary, or None.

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
    listRecords = []
    for pathStandards in flistFindStandardsFiles(pathStepDirectory):
        moduleTest = fmoduleLoadStepTestModule(fpathMatchingTestModule(pathStandards))
        dictStandards = json.loads(pathStandards.read_text())
        fDefaultRtol = dictStandards.get("fDefaultRtol", 1e-6)
        for dictStandard in dictStandards["listStandards"]:
            fCurrent, sError = tResolveCurrentValue(
                pathStepDirectory, dictStandard, moduleTest)
            dictRecord = fdictBuildRecord(pathStepDirectory, dictStandard,
                                          fCurrent, fDefaultRtol)
            dictRecord.update(sStandardsFile=pathStandards.name, sError=sError)
            listRecords.append(dictRecord)
    return listRecords


def fdictBuildRecord(pathStepDirectory, dictStandard, fCurrent, fDefaultRtol):
    """Return the drift record for one standard, judged as np.allclose judges it."""
    fExpected = float(dictStandard["fValue"])
    fRtol = dictStandard.get("fRtol", fDefaultRtol)
    fAtol = dictStandard.get("fAtol", 1e-08)
    fRelative = None if fCurrent is None or fExpected == 0.0 \
        else (fCurrent - fExpected) / abs(fExpected)
    bPasses = fCurrent is not None and \
        abs(fCurrent - fExpected) <= fAtol + fRtol * abs(fExpected)
    return {
        "sStep": pathStepDirectory.name,
        "sName": dictStandard["sName"],
        "sDataFile": dictStandard["sDataFile"],
        "fExpected": fExpected,
        "fCurrent": fCurrent,
        "fRelativeDeviation": fRelative,
        "fRtol": fRtol,
        "fAtol": fAtol,
        "bPasses": bPasses,
    }


def fnPrintStepSummary(sStep, listStepRecords, iMaxListed):
    """Echo one step's pass count and its largest signed relative deviations."""
    iFailing = sum(not dictRecord["bPasses"] for dictRecord in listStepRecords)
    print(f"\n{sStep}: {len(listStepRecords)} standards, {iFailing} outside tolerance")
    listOrdered = sorted(listStepRecords, key=lambda dictRecord: -1.0 if
                         dictRecord["fRelativeDeviation"] is None
                         else abs(dictRecord["fRelativeDeviation"]), reverse=True)
    for dictRecord in listOrdered[:iMaxListed]:
        sDeviation = "unresolved" if dictRecord["fRelativeDeviation"] is None \
            else f"{dictRecord['fRelativeDeviation']:+.3e}"
        print(f"  {dictRecord['sDataFile'][:40]:40} {dictRecord['sName'][:44]:44} "
              f"{sDeviation:>11} rtol={dictRecord['fRtol']:.1e} "
              f"{'ok' if dictRecord['bPasses'] else 'FAIL'} {dictRecord['sError']}")


def fnWriteReport(listRecords, pathOutput, iMaxListed):
    """Write the drift records as JSON and echo a per-step summary."""
    pathOutput.parent.mkdir(parents=True, exist_ok=True)
    pathOutput.write_text(json.dumps(listRecords, indent=2))
    for sStep in dict.fromkeys(dictRecord["sStep"] for dictRecord in listRecords):
        fnPrintStepSummary(sStep, [dictRecord for dictRecord in listRecords
                                   if dictRecord["sStep"] == sStep], iMaxListed)
    print(f"\nwrote {pathOutput}")


def fnMain():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saStepDirectories", nargs="+",
                        help="step directories holding tests/quantitative_standards*.json")
    parser.add_argument("--output", default="explorations/quantitativeStandardDrift.json")
    parser.add_argument("--max-listed", type=int, default=12,
                        help="largest deviations to print per step")
    dictArguments = parser.parse_args()
    listRecords = []
    for sStepDirectory in dictArguments.saStepDirectories:
        pathStepDirectory = pathlib.Path(sStepDirectory)
        if not (pathStepDirectory / "tests").is_dir():
            raise SystemExit(f"No tests directory in {pathStepDirectory}")
        listRecords.extend(flistCompareStepStandards(pathStepDirectory))
    fnWriteReport(listRecords, pathlib.Path(dictArguments.output),
                  dictArguments.max_listed)


if __name__ == "__main__":
    fnMain()
