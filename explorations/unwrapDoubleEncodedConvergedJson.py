"""Rewrite double-encoded vconverge Converged_Param_Dictionary.json files as plain JSON objects, backing up and verifying each."""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.cumulativeXuv import fdictLoadConvergedJson  # noqa: E402


def fdictReadDoubleEncoded(sPath):
    """Return the decoded dictionary, or None if the file is already plain JSON."""
    if not os.path.isfile(sPath):
        sys.exit(f"ERROR: file not found: {sPath}")
    with open(sPath, encoding="utf-8") as fileHandle:
        valueOuter = json.load(fileHandle)
    if isinstance(valueOuter, dict):
        return None
    if not isinstance(valueOuter, str):
        sys.exit(f"ERROR: {sPath} holds neither a dict nor an encoded dict")
    dictData = json.loads(valueOuter)
    if not isinstance(dictData, dict):
        sys.exit(f"ERROR: {sPath} decodes twice to {type(dictData).__name__}, not dict")
    return dictData


def fnBackupFile(sPath, sRepoRoot, sBackupRoot):
    """Copy the file into the backup tree, preserving its repo-relative path."""
    sDestination = os.path.join(sBackupRoot, os.path.relpath(sPath, sRepoRoot))
    if os.path.exists(sDestination):
        sys.exit(f"ERROR: backup already exists, refusing to overwrite: {sDestination}")
    os.makedirs(os.path.dirname(sDestination), exist_ok=True)
    shutil.copy2(sPath, sDestination)


def fnVerifyRewrite(sPath, dictOriginal):
    """Stop unless both plain json.load and the project reader return the original data."""
    sExpected = json.dumps(dictOriginal, sort_keys=True)
    with open(sPath, encoding="utf-8") as fileHandle:
        dictPlain = json.load(fileHandle)
    dictProject = fdictLoadConvergedJson(sPath)
    for sReader, dictRead in (("json.load", dictPlain), ("fdictLoadConvergedJson", dictProject)):
        if json.dumps(dictRead, sort_keys=True) != sExpected:
            sys.exit(f"ERROR: {sReader} of rewritten {sPath} differs from the original data")


def fsConvertFile(sPath, sRepoRoot, sBackupRoot):
    """Back up, rewrite, and verify one file; return a one-line status."""
    dictData = fdictReadDoubleEncoded(sPath)
    if dictData is None:
        return f"already plain, skipped: {sPath}"
    fnBackupFile(sPath, sRepoRoot, sBackupRoot)
    with open(sPath, "w", encoding="utf-8") as fileHandle:
        json.dump(dictData, fileHandle)
    fnVerifyRewrite(sPath, dictData)
    return f"converted and verified: {sPath}"


def main():
    parserArguments = argparse.ArgumentParser(description=__doc__)
    parserArguments.add_argument("sRepoRoot", help="Repository root, for backup-relative paths")
    parserArguments.add_argument("sBackupRoot", help="Directory to receive the original files")
    parserArguments.add_argument("listPaths", nargs="+", help="Converged_Param_Dictionary.json files")
    argsParsed = parserArguments.parse_args()
    sRepoRoot = os.path.abspath(argsParsed.sRepoRoot)
    for sPath in argsParsed.listPaths:
        print(fsConvertFile(os.path.abspath(sPath), sRepoRoot, argsParsed.sBackupRoot))


if __name__ == "__main__":
    main()
