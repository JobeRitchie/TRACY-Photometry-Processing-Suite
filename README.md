# TRACY: Fiber Photometry Analysis Suite

A desktop application for processing and analyzing fiber photometry recordings,
with optional behavior synchronization and a broad set of built-in analyses.
Built with Python/Tkinter; everything runs locally in a single GUI.

*Created by Jobe Ritchie, Kash Lab, University of North Carolina at Chapel Hill.*
Version 1.39.0.

## Getting Started
- Install [Git](https://git-scm.com/install/windows)
- Install [Python 3.9 or newer version](https://www.python.org/ftp/python/3.14.5/python-3.14.5-amd64.exe)
- Open command prompt in a new folder and type `git clone https://github.com/JobeRitchie/TRACY-Photometry-Processing-Suite.git`
- Double click Start_FP_GUI.bat
- Click project tab and create a new project
- Click processing tab and select either single files or a folder to process
- Click visualization tab, select a subject, select an option from the plot type drop down, and click visualize
- See Info tab for detailed information on all features

## Requirements
- Python 3.9+
- Git
- Dependencies listed in [requirements.txt](requirements.txt): pandas, numpy,
  scipy, matplotlib, openpyxl, statsmodels (`tkinter` ships with standard Python).
- Optional, for the Data > Video tab only: OpenCV (plays videos) and ffmpeg
  (saves clips). The tab installs both for you with one button.

## Features

- **Project management**: organized projects with automatic save/load of
  parameters, processed data, groups, exclusions, and zone definitions.
- **Signal processing pipeline**: LED-state deinterleaving, photobleaching
  correction (biexponential), dF/F, isosbestic motion correction, and z-scoring.
  Single-subject or whole-folder batch processing with configurable file naming.
- **Behavior synchronization**: aligns photometry to tracking/timestamp data;
  derives velocity, distance traveled, zone occupancy, and zone entries.
- **Bout extraction & analysis**: onset-aligned traces per behavior, with
  summary statistics and histograms by subject or group.
- **FLMM time-course statistics**: Functional Linear Mixed Model (FUI) analysis
  of the whole peri-event window: a per-timepoint mixed model (random intercept
  per subject) yields an effect trace β(t) with pointwise and
  multiple-comparison-corrected *simultaneous* confidence bands, so you can see
  *when* an effect is significant. Reference points: signal ≠ 0, across bouts,
  between groups, and bout-order × group. (Bout Analysis tab → **Plot ▾ →
  Time-Course Statistics (FLMM-style) → New analysis…**.) Tick several
  behaviors to fit every behavior × channel in one run, then flip between them
  or view a summary of all. Finished runs are cached for the session: the same
  menu lists recent results, which reopen without refitting after another plot
  has replaced them. Bout-order models plot the observed
  traces by bout number and report each group's own slope beside the tested
  term; **Export ▾ → FLMM data export (Excel)…** saves every term, the
  per-bout input matrix, and observed vs model-predicted traces per bout number.
- **FLMM scan**: one run tests every behavior and channel against baseline,
  across bouts, between behaviors and between channels, in parallel. For every
  factor you tick (treatment, sex...) it also tests the response and the change
  across bouts within each level, and whether the levels differ. Untick a level
  (a control virus, say) to leave those animals out; the project's channel
  exclusions are applied by default. The result is an overview grid, a ranked list
  of findings in plain words with their time windows, and a map of when each
  effect occurs; double-click a finding for its traces and bands. Results are
  FDR-corrected within each question and factor, and comparisons with too few animals are
  listed as not testable. (Same menu → **Scan all comparisons…**)
- **Coherence / connectivity**: spectral coherence between channels (Morlet
  wavelet or Welch): static, sliding, bout-epoch, and group comparisons.
- **Spike analysis**: MAD-based detection of calcium transients with rate,
  amplitude, and width metrics.
- **Decision probability**: explore-vs-retreat probability binned by z-score.
- **Signal integrity**: per-subject quality metrics (SNR, CV, isosbestic
  correlation, artifacts, photobleaching) with an overall quality score.
- **Visualization**: raw / dF/F / motion-corrected / z-scored traces, bout
  overlays, position heatmaps, and more, with content-aware figure sizing.


## Input Files

- **`{SubjectID}FPData0.csv`**: photometry data (frame, timestamps, LED state,
  1–4 channels). *Required.*
- **`{SubjectID}ComputerTS0.csv`** or **`{SubjectID}AnimalPosition0.csv`**:
  timestamps and optional X/Y position. *Optional* (enables behavior sync).
- **`boutframes.xlsx`**: one worksheet per subject; columns are behaviors,
  values are onset frame numbers. *Optional* (enables bout-aligned analysis).

File-name patterns and suffixes are configurable on the Processing tab, so
existing naming schemes do not need to be renamed.

### Repeated sessions

When the same animal is recorded on several days, encode the session in the
subject ID: `CAB01_AlcoholFPData.csv`, `CAB01_FentanylFPData.csv`. TRACY then
splits each ID into animal + session (pattern chosen on the Factors tab), offers
**Session** and **Animal** as factors on every tab, and keys mixed-model random
intercepts on the *animal* so repeated days are not treated as independent
subjects.

The boutframes workbook can keep one worksheet per **animal** and tag each row
with the session it was scored in:

| Session  | Alcohol\_\_start | Alcohol\_\_end | Water\_\_start | Water\_\_end |
| -------- | ---------------- | -------------- | -------------- | ------------ |
| Alcohol  | 156              | 327            |                |              |
| Water    |                  |                | 1097           | 1168         |

Recording `CAB01_Alcohol` reads sheet `CAB01`, rows where `Session` is
`Alcohol`. A worksheet named for the recording itself (`CAB01_Alcohol`) still
takes precedence, and single-session workbooks are unaffected. `Day` is accepted
as an alias for `Session`.

`tools/combine_sessions.py` converts one folder per session into a combined
folder plus a merged boutframes workbook:

```
python tools/combine_sessions.py PARENT --sessions Alcohol Fentanyl WaterSucrose
```

## Choosing what a plot shows

Every graphing tab has a **Plot by: Subject / Group** switch. Both modes list
subjects; what differs is what becomes a plotted series.

- **Subject**: one series per selected subject.
- **Group**: the list is the *pool* of subjects, and the **Split series by**
  column underneath decides how that pool divides. Left alone it splits on the
  Group factor and combines the rest, which is one series per group. Set
  `Session` to *split* instead and you get one series per session; set both and
  you get the cross-product. Setting a factor to a specific level filters the
  pool down to it.

Deselecting a subject in Group mode drops it from whichever series it belongs
to. Nothing on the Factors tab changes, so it is a plot-level exclusion, not an
edit to the design; reselect it and it comes back.

## Optional: exact FLMM via R / fastFMM

The FLMM time-course feature ships with two engines:

- **Python FUI (default, no setup):** always available. β(t) is the REML
  estimate at each timepoint; the confidence bands come from the spread between
  animals and allow for how few there are, so they can differ from `fastFMM`'s.
- **R `fastFMM` (exact):** if R and the `fastFMM` package are installed, TRACY
  detects them automatically and offers an *"R fastFMM (exact)"* engine in the
  Time-Course Statistics dialog, producing bit-exact `fui()` results.

To enable the exact engine:

1. Install [R](https://cloud.r-project.org/) (4.x).
2. In R, install the package: `install.packages("fastFMM", dependencies = TRUE)`.
3. Restart TRACY. (TRACY finds `Rscript` on the PATH, under `R_HOME`, or in the
   standard `C:\Program Files\R\R-*\bin` location.)

A standalone demonstration that runs the Python engine on the bundled
`Sample Data/` and a reproducible comparison against R `fastFMM` live in
[Validation Tests/](Validation%20Tests/) and `flmm_validation/`.

## License

This project is distributed under the terms in [LICENSE.txt](LICENSE.txt) ([PDF copy](LICENCE.pdf)).
Please review that file before use or redistribution.
