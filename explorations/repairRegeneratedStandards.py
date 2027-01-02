"""Give each regenerated standard its own previous tolerance back and drop entries whose dotted JSON keys cannot be read.

vaibify's generator carries tolerances over by sName, so statistics that share
a name across data files all receive the last file's tolerance. This matches
on (data file, access path) instead. Values are never changed.
"""
import argparse
import json
import pathlib
import re
import sys


def fdictTolerances(pathStandards):
    """Return {(data file, access path): fRtol} from a standards file."""
    if not pathStandards.is_file():
        sys.exit(f"Standards file not found: {pathStandards}")
    return {(d["sDataFile"], d["sAccessPath"]): d["fRtol"]
            for d in json.loads(pathStandards.read_text())["listStandards"]
            if "fRtol" in d}


def main():
    """Repair every listed standards file in place."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--previous-root", required=True)
    parser.add_argument("saStandards", nargs="+")
    args = parser.parse_args()
    for sStandards in args.saStandards:
        pathStandards = pathlib.Path(sStandards)
        dictPrevious = fdictTolerances(pathlib.Path(args.previous_root, sStandards))
        dictStandards = json.loads(pathStandards.read_text())
        listKept, iRestored, iDropped = [], 0, 0
        for dictStandard in dictStandards["listStandards"]:
            tKey = (dictStandard["sDataFile"], dictStandard["sAccessPath"])
            if re.search(r"\.\d+\.\d+$", dictStandard["sAccessPath"]):
                iDropped += 1
                continue
            if tKey not in dictPrevious:
                sys.exit(f"No previous tolerance for {tKey} in {sStandards}")
            if dictStandard["fRtol"] != dictPrevious[tKey]:
                dictStandard["fRtol"] = dictPrevious[tKey]
                iRestored += 1
            listKept.append(dictStandard)
        dictStandards["listStandards"] = listKept
        pathStandards.write_text(json.dumps(dictStandards, indent=4) + "\n")
        print(f"{sStandards}: {len(listKept)} kept, {iRestored} tolerances "
              f"restored, {iDropped} unreadable entries dropped")


if __name__ == "__main__":
    main()
