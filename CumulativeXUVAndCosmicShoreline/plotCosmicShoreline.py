"""Plot the GJ 1132 b cosmic shoreline figure."""

import argparse
import os
import pathlib
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import vplot as vpl

import vplanet

from utils.cumulativeXuv import ftGatherFluxes

PATH = pathlib.Path(__file__).parents[0].absolute()

D_ESCAPE_VELOCITY = 13.858

I_MARKER_SIZE = 6
I_FONT_SIZE = 24
I_TICK_FONT_SIZE = 20
I_ANNOTATION_FONT_SIZE = 16
I_SHORELINE_FONT_SIZE = 20
I_LABEL_OFFSET_POINTS = 5

TA_ESCAPE_VELOCITY_LIMITS = (2, 20)
TA_FLUX_LIMITS = (0.1, 1e3)
LIST_ESCAPE_VELOCITY_TICKS = [2, 5, 10, 20]

TA_SHORELINE_ENDPOINTS = ((0.2, 60), (1e-6, 1e4))
D_SHORELINE_LABEL_ESCAPE_VELOCITY = 4

SA_PLANET_NAMES = [
    'Mercury', 'Venus', 'Earth', 'Mars',
    'Jupiter', 'Saturn', 'George', 'Neptune',
]

DICT_PLANET_LABEL_PLACEMENT = {
    'Mercury': ('Mercury', 'left'), 'Venus': ('Venus', 'right'),
    'Earth': ('Earth', 'right'), 'Mars': ('Mars', 'right'),
    'Jupiter': ('Jupiter', 'left'), 'Saturn': ('Saturn', 'left'),
    'George': ('Uranus', 'right'), 'Neptune': ('Neptune', 'right'),
}

S_OWN_ENGLE_CONVERGED = "Engle/output/Converged_Param_Dictionary.json"
S_OWN_RIBAS_CONVERGED = "Ribas/output/Converged_Param_Dictionary.json"


def ftLoadModelStatistics(sConvergedJsonPath):
    """Load mean and 95% CI from a vconverge converged-parameter JSON."""
    _, _, dMean, dLower, dUpper = ftGatherFluxes(sConvergedJsonPath)
    return dMean, dLower, dUpper


def fnPlotErrorBar(dX, dY, dLower, dUpper, color, dAlpha=1):
    """Plot a data point with asymmetric error bars."""
    daYerr = np.array([[dY - dLower], [dUpper - dY]])
    plt.plot(dX, dY, 'o', color=color, markersize=I_MARKER_SIZE, alpha=dAlpha)
    plt.errorbar([dX], [dY], yerr=daYerr, capsize=5, capthick=3,
                 elinewidth=2, fmt='none', ecolor=color, alpha=dAlpha)


def ftExtractPlanetData(output):
    """Extract normalized XUV flux and escape velocity for all planets."""
    dXuvEarth = output.log.final.Earth.CumulativeXUVFlux
    daXuv = [getattr(output.log.final, s).CumulativeXUVFlux / dXuvEarth
             for s in SA_PLANET_NAMES]
    daEscVel = [getattr(output.log.final, s).EscapeVelocity / 1e3
                for s in SA_PLANET_NAMES]
    return daXuv, daEscVel


def fnPlotSolarSystem(daEscVel, daXuv):
    """Plot solar system planets and the cosmic shoreline."""
    plt.xlabel('Escape Velocity [km/s]', fontsize=I_FONT_SIZE)
    plt.ylabel('Normalized Cumulative XUV Flux', fontsize=I_FONT_SIZE)
    plt.plot(*TA_SHORELINE_ENDPOINTS, color=vpl.colors.pale_blue,
             linewidth=I_MARKER_SIZE, zorder=-1)
    plt.plot(daEscVel, daXuv, 'o', color='k', markersize=I_MARKER_SIZE)
    fnFormatAxes(plt.gca())


def fnFormatAxes(ax):
    """Set log axes, limits, and plain-number escape-velocity ticks."""
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*TA_ESCAPE_VELOCITY_LIMITS)
    ax.set_ylim(*TA_FLUX_LIMITS)
    ax.set_xticks(LIST_ESCAPE_VELOCITY_TICKS,
                  [str(i) for i in LIST_ESCAPE_VELOCITY_TICKS])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(labelsize=I_TICK_FONT_SIZE)


def fnLabelPlanets(daEscVel, daXuv):
    """Write each planet's name beside its dot."""
    for sName, dX, dY in zip(SA_PLANET_NAMES, daEscVel, daXuv):
        sLabel, sSide = DICT_PLANET_LABEL_PLACEMENT[sName]
        iSign = 1 if sSide == 'right' else -1
        plt.annotate(sLabel, (dX, dY), textcoords='offset points',
                     xytext=(iSign * I_LABEL_OFFSET_POINTS, 0),
                     ha='left' if sSide == 'right' else 'right',
                     va='center', fontsize=I_ANNOTATION_FONT_SIZE)


def fdShorelineFluxAtEscapeVelocity(dEscapeVelocity):
    """Return the shoreline flux at an escape velocity (log-log line)."""
    (dX0, dX1), (dY0, dY1) = TA_SHORELINE_ENDPOINTS
    dSlope = np.log10(dY1 / dY0) / np.log10(dX1 / dX0)
    return dY0 * (dEscapeVelocity / dX0) ** dSlope


def fdShorelineScreenAngle(ax, dX, dY):
    """Return the on-screen angle in degrees of the shoreline at (dX, dY)."""
    dXNext = dX * 1.1
    daPoints = ax.transData.transform(
        [(dX, dY), (dXNext, fdShorelineFluxAtEscapeVelocity(dXNext))])
    daDelta = daPoints[1] - daPoints[0]
    return np.degrees(np.arctan2(daDelta[1], daDelta[0]))


def fnLabelShoreline(ax):
    """Write 'Cosmic Shoreline' parallel to and just above the line."""
    dX = D_SHORELINE_LABEL_ESCAPE_VELOCITY
    dY = fdShorelineFluxAtEscapeVelocity(dX)
    dAngle = fdShorelineScreenAngle(ax, dX, dY)
    daOffset = 2 * I_ANNOTATION_FONT_SIZE * np.array(
        [-np.sin(np.radians(dAngle)), np.cos(np.radians(dAngle))])
    plt.annotate('Cosmic Shoreline', (dX, dY), textcoords='offset points',
                 xytext=tuple(daOffset), rotation=dAngle,
                 rotation_mode='anchor', ha='left', va='center',
                 fontsize=I_SHORELINE_FONT_SIZE,
                 color=vpl.colors.pale_blue)


def fnLabelRegions():
    """Mark the atmosphere regions near the top and bottom axes."""
    plt.annotate('Atmospheres Disfavored', (0.03, 0.97),
                 xycoords='axes fraction', ha='left', va='top',
                 fontsize=I_ANNOTATION_FONT_SIZE, color=vpl.colors.red)
    plt.annotate('Atmospheres More Likely', (0.97, 0.03),
                 xycoords='axes fraction', ha='right', va='bottom',
                 fontsize=I_ANNOTATION_FONT_SIZE,
                 color=vpl.colors.dark_blue)


def fdVisibleGeometricMidpoint(dLower, dUpper):
    """Return the log-space midpoint of a range clipped to the flux axis."""
    dLowerVisible = max(dLower, TA_FLUX_LIMITS[0])
    dUpperVisible = min(dUpper, TA_FLUX_LIMITS[1])
    return np.sqrt(dLowerVisible * dUpperVisible)


def fnLabelGJ1132(tReferenceInterval):
    """Write 'GJ 1132 b' left of the visible part of its error bar."""
    dY = fdVisibleGeometricMidpoint(*tReferenceInterval)
    plt.annotate('GJ 1132 b', (D_ESCAPE_VELOCITY * 0.9, dY),
                 textcoords='offset points',
                 xytext=(-I_LABEL_OFFSET_POINTS, 0), ha='right',
                 va='center', fontsize=I_ANNOTATION_FONT_SIZE)


def ftPlotGJ1132ErrorBars(args, sScriptDirectory):
    """Plot GJ 1132 b error bars; return the reference model's interval."""
    dEngleMean, dEngleLower, dEngleUpper = ftLoadModelStatistics(
        os.path.join(sScriptDirectory, S_OWN_ENGLE_CONVERGED))
    dEngleDavMean, dEngleDavLower, dEngleDavUpper = ftLoadModelStatistics(
        args.engle_barnes_converged)
    dRibasMean, dRibasLower, dRibasUpper = ftLoadModelStatistics(
        os.path.join(sScriptDirectory, S_OWN_RIBAS_CONVERGED))
    dRibasDavMean, dRibasDavLower, dRibasDavUpper = ftLoadModelStatistics(
        args.ribas_barnes_converged)

    dEsc = D_ESCAPE_VELOCITY
    fnPlotErrorBar(dEsc * 1.02, dRibasDavMean,
                   dRibasDavLower, dRibasDavUpper, vpl.colors.orange)
    fnPlotErrorBar(dEsc * 1.06, dRibasMean,
                   dRibasLower, dRibasUpper, vpl.colors.orange, 0.5)
    fnPlotErrorBar(dEsc * 0.94, dEngleMean,
                   dEngleLower, dEngleUpper, 'grey')
    fnPlotErrorBar(dEsc * 0.98, dEngleDavMean,
                   dEngleDavLower, dEngleDavUpper, 'k')
    return dEngleDavLower, dEngleDavUpper


def ftParseArguments():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot the cosmic shoreline figure for GJ 1132 b."
    )
    parser.add_argument("output_path",
                        help="Destination path for the figure.")
    parser.add_argument("--engle-barnes-converged", required=True,
                        help="Path to A09 EngleBarnes converged JSON.")
    parser.add_argument("--ribas-barnes-converged", required=True,
                        help="Path to A09 RibasBarnes converged JSON.")
    return parser.parse_args()


def main():
    """Generate the cosmic shoreline figure."""
    args = ftParseArguments()
    sScriptDirectory = os.path.dirname(os.path.abspath(__file__))
    output = vplanet.run(infile=str(PATH / "vpl.in"), units=False)
    daXuv, daEscVel = ftExtractPlanetData(output)

    fig = plt.figure(figsize=(6.5, 6))
    fnPlotSolarSystem(daEscVel, daXuv)
    fnLabelPlanets(daEscVel, daXuv)
    fnLabelShoreline(plt.gca())
    fnLabelRegions()
    fnLabelGJ1132(ftPlotGJ1132ErrorBars(args, sScriptDirectory))
    fig.savefig(args.output_path, bbox_inches="tight", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
