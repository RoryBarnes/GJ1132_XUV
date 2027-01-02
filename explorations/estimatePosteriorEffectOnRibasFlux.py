"""Estimate how swapping the old A15 posterior for the new one moves the mean Ribas cumulative XUV flux.

A cubic polynomial emulator of log10(final flux) is fit to half of a sweep's
trials, checked on the other half, and averaged over every posterior row.
"""
import argparse
import json
import pathlib
import re
import sys

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

LIST_COLUMNS = [("star.in", "dMass"), ("star.in", "dSatXUVFrac"),
                ("star.in", "dSatXUVTime"), ("vpl.in", "dStopTime"),
                ("star.in", "dXUVBeta")]


def fdaReadTrial(pathTrial):
    """Return the five sampled inputs and the final flux of one trial."""
    listRow = []
    for sFile, sKey in LIST_COLUMNS:
        match = re.search(rf"^{sKey}\s+(\S+)", (pathTrial / sFile).read_text(), re.M)
        listRow.append(float(match.group(1)))
    sFinal = next(pathTrial.glob("*.log")).read_text().split("FINAL SYSTEM PROPERTIES")[-1]
    listRow.append(float(re.search(r"\(CumulativeXUVFlux\)[^:]*: (\S+)", sFinal).group(1)))
    return listRow


def fdaFeatures(daInputs, listActive):
    """Take logs of the scale-like inputs and keep the ones the sweep varies."""
    daFeatures = np.array(daInputs, dtype=float)
    daFeatures[:, 1:4] = np.log10(daFeatures[:, 1:4])
    return daFeatures[:, listActive]


def fdaPredict(model, daInputs, listActive, fScatter):
    """Return the emulated flux, with the mean correction for log-normal scatter."""
    daLog = model.predict(fdaFeatures(daInputs, listActive))
    return 10.0 ** daLog * np.exp(0.5 * (fScatter * np.log(10)) ** 2)


def main():
    """Fit, validate and apply the emulator for each sweep."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-directory", action="append", required=True)
    parser.add_argument("--old-posterior", required=True)
    parser.add_argument("--new-posterior", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    daOld, daNew = np.load(args.old_posterior), np.load(args.new_posterior)
    dictReport = {}
    for sModel in args.model_directory:
        listTrials = sorted(pathlib.Path(sModel, "output").glob("*xuv_rand_*"))
        if len(listTrials) < 200:
            sys.exit(f"Too few trials in {sModel}: {len(listTrials)}")
        daRows = np.array([fdaReadTrial(p) for p in listTrials])
        daInputs, daFlux = daRows[:, :5], daRows[:, 5]
        listActive = [i for i in range(5) if np.ptp(daInputs[:, i]) > 0]
        daX, daY = fdaFeatures(daInputs, listActive), np.log10(daFlux)
        model = make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression())
        iaOrder = np.random.default_rng(42).permutation(len(daY))
        iaFit, iaTest = np.array_split(iaOrder, 2)
        model.fit(daX[iaFit], daY[iaFit])
        fScatter = float(np.std(daY[iaTest] - model.predict(daX[iaTest])))
        fMeanOld = float(fdaPredict(model, daOld, listActive, fScatter).mean())
        fMeanNew = float(fdaPredict(model, daNew, listActive, fScatter).mean())
        dictReport[sModel] = {
            "iTrials": len(daY), "listActiveColumns": listActive,
            "fHeldOutScatterDex": fScatter,
            "fHeldOutMeanRatio": float(fdaPredict(
                model, daInputs[iaTest], listActive, fScatter).mean()
                / daFlux[iaTest].mean()),
            "fMeanNewPosterior": fMeanNew, "fMeanOldPosterior": fMeanOld,
            "fPosteriorEffect": fMeanNew / fMeanOld - 1.0,
            "fSweepMean": float(daFlux.mean()),
            "fSweepMeanVersusNewPosterior": float(daFlux.mean() / fMeanNew - 1.0),
            "fSweepStandardErrorFraction": float(
                daFlux.std() / daFlux.mean() / np.sqrt(len(daFlux))),
        }
        print(sModel, json.dumps(dictReport[sModel], indent=1))
    pathlib.Path(args.output).write_text(json.dumps(dictReport, indent=1) + "\n")


if __name__ == "__main__":
    main()
