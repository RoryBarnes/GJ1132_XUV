"""Run MaxLEV on GJ 1132 with the age-prior samples supplied on the command line.

MaxLEV reads its empirical age prior from a path inside its JSON config. This
wrapper keeps that path out of the committed template: it copies
gj1132_ribas.json, sets the age prior's samples_file to --age-samples, writes
the result beside the template, and runs maxlev on it. The age samples thereby
enter the step as a declared cross-step dependency.
"""

import argparse
import json
import os
import subprocess
import sys

S_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
S_TEMPLATE_CONFIG = "gj1132_ribas.json"
S_RUN_CONFIG = "gj1132_ribas.run.json"
S_AGE_PARAMETER = "vpl.dStopTime"


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--age-samples", required=True,
                        help="Rotation-only age samples (Engle Age Distribution).")
    return parser.parse_args()


def fdictLoadTemplate():
    """Return the committed MaxLEV configuration template."""
    sPath = os.path.join(S_DIRECTORY, S_TEMPLATE_CONFIG)
    try:
        with open(sPath) as fileHandle:
            return json.load(fileHandle)
    except (OSError, json.JSONDecodeError) as error:
        sys.exit(f"Cannot read MaxLEV template {sPath}: {error}")


def fnSetAgeSamplesPath(dictConfig, sAgeSamplesPath):
    """Point the age parameter's empirical prior at sAgeSamplesPath."""
    for dictParameter in dictConfig["parameters"]:
        if dictParameter["name"] == S_AGE_PARAMETER:
            dictParameter["prior"]["samples_file"] = os.path.abspath(
                sAgeSamplesPath)
            return
    sys.exit(f"{S_TEMPLATE_CONFIG} has no parameter named {S_AGE_PARAMETER}")


def fsWriteRunConfig(dictConfig):
    """Write the run configuration beside the template; return its path."""
    sPath = os.path.join(S_DIRECTORY, S_RUN_CONFIG)
    with open(sPath, "w") as fileHandle:
        json.dump(dictConfig, fileHandle, indent=2)
    return sPath


def main():
    """Build the run configuration and execute maxlev on it."""
    args = ftParseArguments()
    if not os.path.isfile(args.age_samples):
        sys.exit(f"Age samples not found: {args.age_samples}")
    dictConfig = fdictLoadTemplate()
    fnSetAgeSamplesPath(dictConfig, args.age_samples)
    sRunConfig = fsWriteRunConfig(dictConfig)
    iExitCode = subprocess.run(["maxlev", sRunConfig], cwd=S_DIRECTORY).returncode
    if iExitCode != 0:
        sys.exit(f"maxlev failed with exit code {iExitCode}")


if __name__ == "__main__":
    main()
