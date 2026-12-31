"""Quantitative tests: every tabulated number in the Engle joint samples matches its standard.

The joint samples are lists of star records, a layout vaibify's test
generator cannot introspect, so this file is hand-written. It compares
each record count and every non-boolean number nested in each record
(ages, rotation periods, X-ray activity and their uncertainties) against
quantitative_standards_jointSamplePreparation.json with np.allclose.

The step is deterministic (it only parses tabulated catalog values), so
the tolerance is tight. Rebuild the standards from the current outputs
with:

    python tests/test_quantitative_jointSamplePreparation.py --write-standards
"""

import json
import os
import sys

import numpy as np
import pytest

S_TESTS_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
S_STEP_DIRECTORY = os.path.dirname(S_TESTS_DIRECTORY)
S_STANDARDS_PATH = os.path.join(
    S_TESTS_DIRECTORY, "quantitative_standards_jointSamplePreparation.json")
LIST_SAMPLE_FILES = ["jointSampleMidLate.json", "jointSampleEarly.json"]
F_RTOL = 1e-6
F_ATOL = 0.0
I_MAX_REPORTED_MISMATCHES = 20


def flistLoadSample(sFileName):
    """Return the list of star records in one joint-sample file."""
    sPath = os.path.join(S_STEP_DIRECTORY, sFileName)
    if not os.path.isfile(sPath):
        raise FileNotFoundError(f"Joint sample not found: {sPath}")
    with open(sPath) as fileHandle:
        return json.load(fileHandle)


def fdictLoadStandards():
    """Return the recorded standards for both joint-sample files."""
    if not os.path.isfile(S_STANDARDS_PATH):
        raise FileNotFoundError(f"Standards file not found: {S_STANDARDS_PATH}")
    with open(S_STANDARDS_PATH) as fileHandle:
        return json.load(fileHandle)


def fbIsNumber(value):
    """Return True for an int or float that is not a boolean flag."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def flistNumericLeaves(dictRecord, sPrefix=""):
    """Return (sPath, fValue) for every non-boolean number nested in a record."""
    listLeaves = []
    for sKey, value in dictRecord.items():
        sPath = f"{sPrefix}.{sKey}" if sPrefix else sKey
        if isinstance(value, dict):
            listLeaves.extend(flistNumericLeaves(value, sPath))
        elif fbIsNumber(value):
            listLeaves.append((sPath, float(value)))
    return listLeaves


def fValueAtPath(dictRecord, sPath):
    """Return the number at a dotted path in a record, or None if absent."""
    value = dictRecord
    for sKey in sPath.split("."):
        if not isinstance(value, dict) or sKey not in value:
            return None
        value = value[sKey]
    return float(value) if fbIsNumber(value) else None


def fsDescribeMismatch(listRecords, dictStandard):
    """Return a message if a record disagrees with its standard, else an empty string."""
    iIndex = dictStandard["iIndex"]
    sLabel = f"record {iIndex} ({dictStandard['sName']}) {dictStandard['sPath']}"
    if iIndex >= len(listRecords):
        return f"{sLabel}: record missing"
    dictRecord = listRecords[iIndex]
    if dictRecord.get("sName") != dictStandard["sName"]:
        return f"{sLabel}: record is now {dictRecord.get('sName')!r}"
    fValue = fValueAtPath(dictRecord, dictStandard["sPath"])
    if fValue is None:
        return f"{sLabel}: value missing or not a number"
    if not np.allclose(fValue, dictStandard["fValue"], rtol=F_RTOL, atol=F_ATOL):
        return f"{sLabel}: {fValue} != standard {dictStandard['fValue']}"
    return ""


@pytest.mark.parametrize("sFileName", LIST_SAMPLE_FILES)
def test_record_count_matches_standard(sFileName):
    """Each joint sample holds the recorded number of star records."""
    dictStandards = fdictLoadStandards()["dictSamples"][sFileName]
    assert len(flistLoadSample(sFileName)) == dictStandards["iRecordCount"]


@pytest.mark.parametrize("sFileName", LIST_SAMPLE_FILES)
def test_tabulated_values_match_standards(sFileName):
    """Every recorded number in each joint sample matches its standard."""
    listRecords = flistLoadSample(sFileName)
    listStandards = fdictLoadStandards()["dictSamples"][sFileName]["listStandards"]
    assert listStandards, f"No standards recorded for {sFileName}"
    listMismatches = [sMessage for sMessage in
                      (fsDescribeMismatch(listRecords, d) for d in listStandards)
                      if sMessage]
    assert not listMismatches, (
        f"{len(listMismatches)} of {len(listStandards)} values in {sFileName} "
        f"differ from their standards:\n"
        + "\n".join(listMismatches[:I_MAX_REPORTED_MISMATCHES]))


def fdictBuildStandards():
    """Return standards built from the current joint-sample outputs."""
    dictSamples = {}
    for sFileName in LIST_SAMPLE_FILES:
        listRecords = flistLoadSample(sFileName)
        listStandards = [
            {"iIndex": iIndex, "sName": dictRecord["sName"],
             "sPath": sPath, "fValue": fValue}
            for iIndex, dictRecord in enumerate(listRecords)
            for sPath, fValue in flistNumericLeaves(dictRecord)]
        dictSamples[sFileName] = {
            "iRecordCount": len(listRecords), "listStandards": listStandards}
    return {
        "sDescription": "Tabulated numbers in the Engle joint samples, "
                        "keyed by record position, star name and field path.",
        "sGeneratedBy": "python tests/test_quantitative_jointSamplePreparation.py "
                        "--write-standards",
        "fRtol": F_RTOL, "fAtol": F_ATOL, "dictSamples": dictSamples}


def fnWriteStandards():
    """Write standards built from the current outputs to the standards file."""
    dictStandards = fdictBuildStandards()
    with open(S_STANDARDS_PATH, "w") as fileHandle:
        json.dump(dictStandards, fileHandle, indent=1)
        fileHandle.write("\n")
    iCount = sum(len(d["listStandards"]) for d in dictStandards["dictSamples"].values())
    print(f"Wrote {iCount} standards to {S_STANDARDS_PATH}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write-standards"]:
        sys.exit("Usage: python tests/test_quantitative_jointSamplePreparation.py "
                 "--write-standards")
    fnWriteStandards()
