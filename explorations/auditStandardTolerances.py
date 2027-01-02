"""Compare each regenerated quantitative standard's tolerance with its previous one and with its own sampling error."""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np


def fdictLoadByPath(pathStandards):
    """Return {(data file, access path): standard}."""
    if not pathStandards.is_file():
        sys.exit(f"Standards file not found: {pathStandards}")
    listStandards = json.loads(pathStandards.read_text())["listStandards"]
    return {(d["sDataFile"], d["sAccessPath"]): d for d in listStandards}


def main():
    """Print every standard whose tolerance moved, flagging repeated names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-root", required=True)
    parser.add_argument("saStandards", nargs="+")
    args = parser.parse_args()
    for sStandards in args.saStandards:
        dictNew = fdictLoadByPath(pathlib.Path(sStandards))
        dictOld = fdictLoadByPath(pathlib.Path(args.previous_root, sStandards))
        dictNames = collections.Counter(d["sName"] for d in dictNew.values())
        print(f"\n{sStandards}: {len(dictNew)} standards, "
              f"{sum(i > 1 for i in dictNames.values())} repeated names")
        for tKey, dictStandard in dictNew.items():
            fNew = dictStandard.get("fRtol", 0.0)
            fOld = dictOld.get(tKey, {}).get("fRtol", 0.0)
            if np.isclose(fNew, fOld, rtol=1e-3):
                continue
            fError = dictStandard.get("fObservedCv", np.nan) / np.sqrt(
                dictStandard.get("iSampleSize", np.nan))
            print(f"  {tKey[0].split('/')[0][:34]:34} {tKey[1][-14:]:14} "
                  f"{fOld:.3e} -> {fNew:.3e}  3xSE(mean)={3*fError:.3e}  "
                  f"name used {dictNames[dictStandard['sName']]}x")


if __name__ == "__main__":
    main()
