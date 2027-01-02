"""Recompute every fValue in a quantitative standards file using its test module's own loader."""

import argparse
import importlib.util
import json
import pathlib
import sys


def fmoduleImportTestModule(sTestPath):
    """Import the quantitative test module so its loader reads the data."""
    pathTest = pathlib.Path(sTestPath).resolve()
    if not pathTest.is_file():
        sys.exit(f"ERROR: test module not found: {sTestPath}")
    specModule = importlib.util.spec_from_file_location(pathTest.stem, pathTest)
    moduleTest = importlib.util.module_from_spec(specModule)
    specModule.loader.exec_module(moduleTest)
    return moduleTest


def fnRefreshStandard(moduleTest, dictStandard):
    """Overwrite one standard's fValue with the value now in the data."""
    try:
        dictFormat = {"sFormat": dictStandard["sFormat"]} \
            if "sFormat" in dictStandard else {}
        dictStandard["fValue"] = moduleTest._fLoadValue(
            dictStandard["sDataFile"],
            dictStandard["sAccessPath"],
            moduleTest._STEP_DIRECTORY,
            **dictFormat,
        )
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"ERROR: cannot read {dictStandard['sName']}: {error}")


def fnRefreshStandardsFile(sTestPath, sStandardsPath):
    """Recompute and save every standard listed in the standards file."""
    moduleTest = fmoduleImportTestModule(sTestPath)
    with open(sStandardsPath, encoding="utf-8") as fileStandards:
        dictStandards = json.load(fileStandards)
    for dictStandard in dictStandards["listStandards"]:
        fnRefreshStandard(moduleTest, dictStandard)
    with open(sStandardsPath, "w", encoding="utf-8") as fileStandards:
        json.dump(dictStandards, fileStandards, indent=4)
        fileStandards.write("\n")
    print(f"Refreshed {len(dictStandards['listStandards'])} standards in {sStandardsPath}")


def main():
    parserArguments = argparse.ArgumentParser(description=__doc__)
    parserArguments.add_argument("sTestPath", help="Quantitative test module")
    parserArguments.add_argument("sStandardsPath", help="Standards JSON to rewrite")
    argsParsed = parserArguments.parse_args()
    fnRefreshStandardsFile(argsParsed.sTestPath, argsParsed.sStandardsPath)


if __name__ == "__main__":
    main()
