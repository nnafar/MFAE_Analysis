# MFAE Analysis

Image-analysis pipeline for **microfluidic aspiration (MFA)** and **electroporation (EP)**
experiments. For every trap in a time-lapse recording it tracks the length and shape of the
aspirated cell protrusion, detects membrane rupture, and (optionally) quantifies dye uptake, actin
distribution and viscoelastic parameters. A second stage pools many experiments into
condition-level statistics and figures.

```
.czi file / .tif folder ──► run_experiment.py ──► Output/<setup>/<experiment>/          (one per experiment)
                                                    │
                                          run_bulk_analysis.py                      (pools the experiments)
                                                    │
                                                    ▼
                                     Output/Bulk_Analysis_results/<setup>/
```

You only ever run these two scripts. Everything else is the `mfae/` package they start.

**New here?** Read sections 1–4 in order: install, run your first analysis, go through the setup
windows, check the results. The rest you can look up when you need it. Every command is given for a
terminal and for Spyder (see [How to run a command](#how-to-run-a-command)).

## Contents

1. [Installation](#1-installation)
2. [Your first analysis](#2-your-first-analysis)
3. [The setup windows](#3-the-setup-windows)
4. [Checking the results](#4-checking-the-results)
5. [Redoing an analysis](#5-redoing-an-analysis)
6. [Pooling experiments (bulk analysis)](#6-pooling-experiments-bulk-analysis)
7. [Naming experiments](#7-naming-experiments)
8. [Troubleshooting](#8-troubleshooting)
9. [Reference](#9-reference): all commands, options, configs and settings, `.czi` files, how the
   masks and the length are measured
10. [For developers](#10-for-developers)

```
run_experiment.py        analyse experiments
run_bulk_analysis.py     pool many experiments
config/                  your configs: config_asymmetric.yaml, config_symmetric.yaml
  pipeline/              files you don't edit: defaults.yaml (pipeline settings),
                         template_tiff.yaml / template_czi.yaml (copied for a new setup)
mfae/                    the analysis code
tools/                   small helpers (czi_info.py, plot_cell_status_overview.py)
docs/                    experiment naming rule
tests/                   automated tests (synthetic data)
```

---

## 1. Installation

Requires **Python 3.10 or newer** (3.11–3.12 are tested).

```bash
git clone https://github.com/nnafar/MFAE_Analysis.git
cd MFAE_Analysis
python -m venv .venv
```

Activate the environment (Windows: `.venv\Scripts\activate`, macOS/Linux: `source .venv/bin/activate`), then:

```bash
pip install -r requirements.txt
```

The setup windows use OpenCV and Tkinter. Tkinter ships with Python on Windows and macOS; on Linux
install it with your package manager (e.g. `sudo apt install python3-tk`).

---

## 2. Your first analysis

### How to run a command

Every command in this README is given in two forms. Use whichever fits how you work:

Terminal (Windows, macOS, Linux; built-in terminal of VS Code, PyCharm, ...):

```bash
python run_experiment.py config/config_asymmetric.yaml --batch --check
```

Spyder (IPython console):

```
%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --check" --wdir
```

Both do the same: run the script `run_experiment.py` with the config file and options after it.

**Terminal** (Command Prompt, PowerShell, Anaconda Prompt, the Terminal app on macOS/Linux, or the
built-in terminal of VS Code, PyCharm and other editors). Go to the repository folder and activate
the environment once per terminal window:

```bash
cd C:/GitHub/MFAE_Analysis
```

```bash
.venv\Scripts\activate
```

(macOS/Linux: `source .venv/bin/activate`; with Anaconda, `conda activate <your environment>`.)
Then paste the terminal line.

**Spyder.** Paste the Spyder line into the IPython console. Everything inside `--args "..."` is
passed to the script; options always go **inside** the quotes, since anything after `--wdir` is
read by Spyder, not by the script. `--wdir` runs it from the repository folder, so `config/...` is
found. Change `C:/GitHub/MFAE_Analysis` if your copy is elsewhere.

A terminal line typed into a Python console (Spyder's console, a Jupyter notebook, or after typing
`python`) gives `SyntaxError: invalid syntax`; use the Spyder line there.

<details>
<summary>Other ways to run from Spyder (F5, <code>runfile(...)</code>)</summary>

Pressing Run (F5) on `run_experiment.py` without a config only prints the help text. To use F5,
add the arguments to the file's run configuration once:

1. Open `run_experiment.py` in Spyder.
2. **Run → Configuration per file…** (Ctrl+F6).
3. Tick **Command line options** and enter everything after `python run_experiment.py`, e.g.
   `config/config_asymmetric.yaml --batch`.
4. Under **Working directory**, choose **The directory of the file being executed**.
5. Click **OK**, then press **F5**. Spyder remembers this per file.

The function form works too; `args` is everything after `python run_experiment.py`:

```python
runfile('C:/GitHub/MFAE_Analysis/run_experiment.py', args='config/config_asymmetric.yaml --batch', wdir='C:/GitHub/MFAE_Analysis')
```
</details>

### Step 1: pick the config for your microscope

There is **one config per microscope**, in the `config/` folder:

| Config | For | Data folders in it | Results |
|---|---|---|---|
| `config/config_asymmetric.yaml` | Asymmetric microscope: exported `.tif` folders (asymmetric E-field and aspiration controls) | `MFAE\Asymmetric_Efield` (all conditions), `MFAE\Aspiration` | `Output/Asymmetric_Efield/`, `Output/Aspiration/` |
| `config/config_symmetric.yaml` | Symmetric microscope: Zeiss `.czi` files (symmetric E-field) | `MFAE\Symmetric_Efield` | `Output/Symmetric_Efield/` |

The same config serves every condition: pulsed or aspiration-only, and the pulse voltage, duration
and frame, are read from each experiment's name (see [Naming experiments](#7-naming-experiments)).
The examples below use the asymmetric config; swap the name for symmetric data. You only need a new
config for data recorded with different settings (another objective, pressure or channel order),
see [Configs and settings](#93-configs-and-settings).

### Step 2: organise your data folders and list them

**Put each setup in its own folder.** A *setup* is one kind of experiment whose results are
compared with each other: one microscope and field geometry. Each setup folder gets its own
results folder and its own bulk analysis, and setups are never pooled. The lab's layout:

```
MFAE/
├── Asymmetric_Efield/          one setup (asymmetric microscope)
│   ├── 5ms_100V/               condition folders: optional, any number
│   │   ├── 260114_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-5ms-frame10/
│   │   └── ...
│   └── 100us_100V/
├── Symmetric_Efield/           another setup (symmetric microscope, .czi files)
│   └── 261119_MDAMB231_LifeAct_Chip1_Experiment2-1100Pa-100V-1ms-frame304.czi
└── Aspiration/                 aspiration-only (0 V) controls, shared by every setup (optional)
    └── 260326_MDAMB231_WT_Chip2_Experiment283-1100Pa-0V-0ms-frame0/
```

The rules:

- **The setup folder's name decides the results folder.** A name containing `symmetric` / `sym`,
  `asymmetric` / `asym` or `aspiration` (any case) goes to `Output/Symmetric_Efield/`,
  `Output/Asymmetric_Efield/` or `Output/Aspiration/` (see *Or list the folder that holds the
  setups* below). Any other name is used as it is (`Output/<name>/`). Nothing else in the
  analysis depends on it.
- **`Aspiration` is the one name with a meaning.** The bulk analysis adds the 0 V experiments in
  `Output/Aspiration/` as controls to every setup. If your controls are in a folder with another
  name, tell the bulk analysis with `--controls <name>` (see
  [Pooling experiments](#6-pooling-experiments-bulk-analysis)).
- **What is pulsed and what is a control comes from each experiment's name** (`0V` = aspiration
  only), not from the folder (see [Naming experiments](#7-naming-experiments)).
  Aspiration-only experiments can also sit inside a setup folder; they are that setup's controls.
- **Condition folders** inside a setup folder are optional and can have any name, as long as you
  list the **setup** folder. If you list a condition folder on its own instead, name it by its
  pulse (`5ms_100V`, or `100V_5ms`, `5 ms 100 V`) so its results still go to its setup. A folder
  that mentions a pulse but has other text too (e.g. `5ms_100V_new`) becomes a setup of its own;
  the run warns about that.

**Only one setup?** That works the same. Put your experiments in one folder (with or without
condition folders), list it, and the bulk analysis analyses that one setup. Without an
`Aspiration` folder, it says so in the log and uses the 0 V experiments inside the setup as
controls, if there are any.

**List the folders** under `data_folder` in the config, one line each:

```yaml
  data_folder:
    - 'M:\tnw\bn\gk\NN\2_Data-Analysis\MFAE\Asymmetric_Efield'
    - 'M:\tnw\bn\gk\NN\2_Data-Analysis\MFAE\Aspiration'
```

Every experiment in those folders is found, at any depth: each `.czi` file for a CZI config, each
folder of `.tif` images for a TIFF config. You can also give folders on the command line instead,
after `--batch`: `--batch "E:/Data/MFAE/Aspiration"`. A symmetric `.czi` file placed in an
asymmetric setup folder would be pooled with the asymmetric data. Nothing checks this, so keep each
setup's data in its own folder.

**Or list the folder that holds the setups.** A folder whose name contains `symmetric` or `sym`,
`asymmetric` or `asym`, or `aspiration` (upper or lower case, anything else around it) is recognised
as that setup wherever it sits inside a listed folder. So listing `C:\Data\MFAE`, which holds
`Symmetric_Efield\` and `Aspiration\` (or `symmetric data\`, `SYM\`, `2026 Asymmetric E-field\`,
`Asym_chip\`, `aspiration_controls\`, ...), sends each experiment to `Output/Symmetric_Efield/`,
`Output/Asymmetric_Efield/` or `Output/Aspiration/`. The results folders always get these standard
names, so data folders named differently still fill the same setup. The log shows how many
experiments go to each setup. A folder name with words of two setups (e.g. `symmetric_vs_aspiration`,
`sym_vs_asym`) counts as neither. Because `sym` is short, any other folder below the listed one
whose name contains it (e.g. `symposium`) would count as the symmetric setup too: avoid such names. Experiments that are in no such folder go to a results folder named after the
listed folder (here `Output/MFAE/`), and the run warns about that.

### Step 3: check everything first

Terminal (Windows, macOS, Linux; built-in terminal of VS Code, PyCharm, ...):

```bash
python run_experiment.py config/config_asymmetric.yaml --batch --check
```

Spyder (IPython console):

```
%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --check" --wdir
```

This opens no windows and writes no results. It validates every setting and scans the images of
every experiment with the same code the analysis uses, and reports for each: the number of frames
per channel, the frame interval, what it read from the name (e.g. `1100 Pa, 100 V, 5ms pulse at
frame 10`) and where the pulse falls. Fix anything marked `PROBLEM` before continuing.

### Step 4: run the analysis

Terminal (Windows, macOS, Linux; built-in terminal of VS Code, PyCharm, ...):

```bash
python run_experiment.py config/config_asymmetric.yaml --batch
```

Spyder (IPython console):

```
%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch" --wdir
```

What happens:

1. **Setup of every new experiment, one after another**: you draw the trap boxes, mark the
   entrances and pick thresholds (see [The setup windows](#3-the-setup-windows)). Esc stops the
   batch; the setups done so far are kept.
2. **Analysis of all of them, without further questions.** You can leave it running (e.g. overnight).
3. **A summary** (done / skipped / failed per experiment) is printed and saved as
   `Output/<setup>/batch_summary_<date>_<time>.txt`. A failure in one experiment doesn't stop the rest.

Results go to `Output/<setup>/<experiment>/`. The setup is the listed folder's name
(`Symmetric_Efield`, `Aspiration`) or, for a condition folder such as `5ms_100V`, the setup folder
that holds it (`Asymmetric_Efield`). So setups are never mixed, and the bulk analysis treats each
on its own. `--setup NAME` sets the results folder name yourself.

Experiment names that don't follow the [naming rule](#7-naming-experiments) are listed and skipped.

### Adding data later

Run the same line again. Experiments that already have results are skipped; only new ones are set
up and analysed.

### Only some experiments

| To | Add to the command (in Spyder: inside the quotes) |
|---|---|
| Only experiments whose name contains a text | `--only Experiment4` |
| A folder that isn't listed in the config | `--batch "E:/Data/MFAE/Aspiration"` |
| One experiment by its folder (or `.czi` file), instead of `--batch` | `--data-folder "M:/.../260114_MDAMB231_WT_Chip1_Experiment4-1100Pa-100V-5ms-frame10"` |

With `--data-folder`, results go to the same place the batch would put them, and a later batch skips
that experiment. For a `.czi` experiment, `--data-folder` is the `.czi` file itself.

---

## 3. The setup windows

For each new experiment a series of windows guides you through the trap geometry. Each window shows
its own key hints.

**The steps:**

1. **Rotate** the image so the channels are horizontal (`W`/`S` ±10°, `A`/`D` ±0.1°).
2. **Draw the ROI** around the first trap (drag with the mouse, fine-tune with `WASD`).
3. **Set the trap spacing** so the boxes line up with every trap.
4. **Mark the pipette entrance** (click).
5. **Select traps** to analyse (click to toggle).
6. **Per trap:** confirm the pipette line, then pick two thresholds: one for the **protrusion**
   (inside the channel, between the two guide lines) and one for the **cell body** (right of the
   pipette line). Drag the line in the histogram or use `W`/`S` ±10, `A`/`D` ±1 until the red mask
   follows the cell. The preview shows the mask the analysis will use: the median of the same 5 frames
   (`membrane_temporal_window`). In a pulsed experiment the windows show the frames just before the
   pulse, i.e. the cell that is analysed (an earlier, brighter cell would otherwise set the scale);
   in an aspiration-only experiment, the frame at `selection_frame_fraction` of the recording.

**Keys:**

| Key | Action |
|---|---|
| `Enter` | Confirm this step |
| `B` (or `Backspace`) | Entrance and threshold windows: go back one window (body threshold → protrusion threshold → entrance → the previous trap). Each window opens at the value you chose before, so `Enter` keeps it |
| `R` | Entrance and threshold windows: start again at the first trap (trap boxes kept, earlier values pre-filled). Rotation / trap-box windows: restart the setup from the beginning |
| `Esc` | Stop the analysis |
| `W` `A` `S` `D` | Adjust (rotation / ROI position / pipette position / threshold, depending on the step) |
| `F` | Threshold windows only: change the faint-cell smoothing (see below) |
| `J` / `L` | Decrease / increase display contrast (does not affect the analysis) |
| `I` / `K` | Decrease / increase display brightness (does not affect the analysis) |

Your choices are saved, so a re-run skips the setup and goes straight to the analysis (see
[The saved setup](#the-saved-setup-session_cachejson)).

### Choosing the threshold

The threshold windows show a **contrast-enhanced membrane image**, not the raw image: background is
black and the cell is bright (see [How the masks are made](#how-the-masks-are-made)). The threshold
is shown both as a number (0–255) and as **noise units above background**, e.g.
`Threshold: 64 (~10.0 sigma above bg)`.

- The histogram has a background peak on the left and the cell on the right. Put the line in the
  gap between them; anywhere in that gap gives nearly the same mask. Around 5–15 sigma suits most
  cells.
- Too low (below ~3 sigma) and background noise joins the mask; too high and the dim protrusion tip
  is lost.
- The starting value is chosen automatically and is usually close.

**Faint cells (`F`).** For dim cells the image is smoothed more along the channel, which raises the
protrusion's signal-to-noise ratio without blurring its upper and lower edges. Each trap starts at
a level chosen from how bright its cell is (1 px for bright cells, up to 5 px for very faint ones);
`F` cycles 1 → 2 → 3 → 5 px and the preview updates. The current level is shown in the window
(`F: faint-cell smoothing (3 px)`). Use the lowest level at which the mask follows the protrusion:
more smoothing helps faint cells but slightly rounds the tip of bright ones. The level is saved per
trap together with the thresholds.

---

## 4. Checking the results

Each experiment gets one folder. It contains a `README.txt` that lists every file in it, says what
it shows and explains the main columns, so you can hand the folder to someone else.

```
Output/<setup>/<experiment>/
├── README.txt                         what every folder and file holds (start here)
├── 0_Overview/
│   ├── trap_map.png                   which trap is which
│   └── trap_summary.csv               one row per trap: analysed cell, first/last frame, why
│                                      tracking ended, protrusion at the pulse, what was analysed,
│                                      dye onset and half-rise time per region
├── 1_Protrusion_and_Shape/            membrane channel
│   ├── Figures/                       All_traps_protrusion_length.pdf, All_traps_membrane_kymographs.pdf,
│   │                                  All_traps_area_change.pdf, All_traps_body_solidity.pdf
│   ├── Data/
│   │   ├── Traces/                    Trap_XX_protrusion_trace.csv (length, areas, solidity; every frame)
│   │   └── Kymographs/                Trap_XX_membrane_kymograph.csv
│   └── Movies/                        Trap_XX_tracking.avi (masks, tip and length trace per frame)
├── 2_Dye_Uptake/                      dye channel                       (if enabled)
│   ├── Figures/                       All_traps_dye_uptake.pdf, _dye_uptake_poles.pdf, _dye_onset.pdf,
│   │                                  _dye_kymographs.pdf, _dye_pole_kymographs.pdf, _dye_profiles_along_cell.pdf
│   ├── Data/Traces/                   Trap_XX_dye_uptake.csv (tip, protrusion, body pole, body per frame)
│   ├── Data/Kymographs/               Trap_XX_dye_kymograph.csv, Trap_XX_dye_pole_kymograph.csv
│   └── Movies/                        Trap_XX_dye_masks.avi (dye image, uptake map, region traces)
├── 3_Actin/                           actin channel                     (if enabled)
│   ├── Figures/                       All_traps_actin_kymographs.pdf, All_traps_actin_zones.pdf
│   ├── Data/Traces/                   Trap_XX_actin.csv
│   ├── Data/Kymographs/               Trap_XX_actin_kymograph.csv
│   └── Movies/                        Trap_XX_actin_zones.avi, Trap_XX_actin_cortex.avi
├── 4_Mechanics/                       Flow_conditions.csv/.pdf (wall shear stress, flow rate),
│                                      Viscoelastic_fits.csv             (if fitting is on)
└── Run_Info/                          effective_config.yaml, session_cache.json, analysis.log,
                                       cell_annotations.csv (your tags, see below)
```

**Start with the figures and the tracking movies.** Each plot type is one multipanel PDF with every
trap as a panel; panels share their axes and, for kymographs, one colour scale, so traps can be
compared at a glance. If a trap's length trace looks wrong, its tracking movie shows why: whether
the mask lost the tip, picked up debris, or the cell left the trap.

The tracking movies show the membrane image with the protrusion (magenta) and body (cyan) masks,
the pipette entrance, the tracked tip (yellow), the rupture-monitoring box (red) and the length
trace with a cursor. The status line shows the frame, time, length and tracking state (pre-entry /
tracking / exited / entry not confirmed), plus PULSE and RUPTURED when they apply. They are MJPG
`.avi` files; VLC plays them on any system. The masks in all three movies (tracking, dye, actin)
are the same masks the numbers were measured in.

**Frame numbers** in `trap_summary.csv` and the movies count from 1 (as in Fiji); the `Frame`
column of the Data CSVs counts from 0.

**Several cells in one trap.** A trap often holds more than one cell during a recording: a cell
passes through the channel and the next one arrives. Each trap is therefore split into cells. A
cell ends when

- its protrusion tip stays at the left edge of the trap box for 3 frames (`left ROI`; the true
  length is unknown from then on),
- the protrusion collapses for 3 frames (`slip`),
- the length falls below half its recent level and stays there, i.e. the cell passed through and
  a new, shorter protrusion appears (`cell change`), or
- the body is gone from the trap for 5 frames (`cell left`, `rupture_detection.exit_body_gone_frames`),
  whatever the channel still shows: faint haze left behind is not a cell.

**The analysed cell is the one in the trap at the pulse**, since that is the one that was
electroporated; for aspiration-only runs it is the longest-tracked cell. "In the trap" goes by the
body: a cell whose tip has already left the box (`left ROI`) but whose body is still there at the
pulse is the pulsed cell, pulsed while leaving; its length is unknown from the box edge on. If the
trap is empty at the pulse, the last cell before it is kept and the log warns that it was not
pulsed. `trap_summary.csv` gives `Left_trap_frame` (last frame the cell was in the trap) and
`Frames_after_pulse`; a cell that leaves within 30 frames after the pulse, or was pulsed while
leaving, is pointed out in the review hint, so you can decide with a tag whether to keep it. All
measurements (length, areas, rupture, dye uptake, actin) cover only the analysed cell, from its own
entry to its exit; other frames are empty (NaN). The log lists every cell found, e.g.
`Trap 4 held 2 cells (cell 1: frames 2-150 (cell change); cell 2: frames 151-504). Analysing cell 2
(in the trap at the pulse).` The trace CSV has a `Cell` column (which cell was in the trap in each
frame), `Tracked` (the analysed cell's frames) and `Exit_Reason`, and the tracking movie labels
the other cells as "not analysed". If many cells leave through the left edge, draw a wider trap box.

**Dye uptake** is measured at the two **poles of the cell** along the field, where the pulse
puts the highest voltage across the membrane and dye is expected to enter first: the **tip** of the
protrusion (its deepest 10% of pixels, `tip_fraction`; 0.05-0.15 is sensible) and the **body pole**
(the right-most 10% of the body's pixels, the outer end opposite the tip, `pole_fraction`). Both are
also measured as whole regions (protrusion, body), where the dye entering at a pole is diluted. The
pole regions are sized by area rather than by a fixed depth, so they grow with the cell and keep
enough pixels for a steady mean where the protrusion tapers to a point. `dye_uptake.csv` gives the
raw intensities and `Tip_dF_F0`, `Prot_dF_F0`, `Pole_dF_F0`, `Body_dF_F0` (rise over the
pre-pulse baseline F0). If the body reaches the right edge of the trap box, the log warns: the
"pole" there is the box edge, not the cell's own end.

The **uptake onset** is found separately in each of the four regions: the first frame from the pulse
on where the region's dye rises above its F0 by more than 3x its frame-to-frame noise and by at
least 5% of F0 (`onset_sigma`, `onset_min_rise`), for 2 frames in a row (`onset_frames`). The noise
is measured over every frame of the cell before the pulse, from the differences between
consecutive frames, so a slow drift or a single odd frame does not change it. `trap_summary.csv`
gives `Tip_onset_frame`, `Prot_onset_frame`, `Pole_onset_frame`, `Body_onset_frame`, the time of
each from the pulse, and the delays `Prot_minus_tip_onset_s` and `Body_minus_pole_onset_s` (> 0:
the whole region rises later than its pole, dye diluted from it) and `Pole_minus_tip_onset_s`.
`All_traps_dye_onset.pdf` plots, per trap, tip vs protrusion (top) and body pole vs body (bottom)
dF/F0 with their thresholds (dashed) and onsets, so you can check each onset by eye. The dye
kymographs mark the onsets at the two poles (tip dotted amber, body pole dotted magenta). The **dye
movie** (`Trap_XX_dye_masks.avi`, enlarged 3x) has three parts: the dye image at one fixed contrast
for the whole movie (so a cell that takes up dye gets brighter, instead of being rescaled away),
with the protrusion, body, tip and body-pole outlines; an **uptake map**, dF/F0 of every pixel in
the cell against that pixel's own pre-pulse value (so a part that was already brighter, e.g.
thicker, does not look like uptake) on a fixed colour scale with a colour bar; and the dF/F0
traces of tip, protrusion, body pole and body with their onsets and a cursor at the current frame.
The header gives the time from the pulse and the regions past their onset. In a dye-filled medium
the plain dye image can hide uptake (a filling cell approaches the brightness of the medium); the
uptake map shows it.

The **time to half rise** (`Tip/Prot/Pole/Body_t50_after_pulse_s` in `trap_summary.csv`) is the
time from the pulse until a region reaches half of its own final rise. The final rise is the median
of the last 10 frames before rupture or the cell's exit (`t50_end_frames`); the rise is smoothed
with a 5-frame running median. Brightness is not comparable between regions: in widefield it
scales with the thickness of the cell, and PI only fluoresces once bound to DNA or RNA, so it
collects where nucleic acids are (the nucleus). Both scale a region's whole curve and cancel in
the half-rise time, which can therefore be compared between regions; a region full of binding sites
still fills more slowly than one that saturates early. Empty without uptake (final rise below the
onset threshold). `dye_uptake.csv` gives the final rise (`Rise_End_*`) and whether it had levelled
off (`Plateau_*`); without a plateau the half-rise time depends on how long the recording ran. The
onset figure marks each half rise with a diamond. The bulk analysis pools these times over
experiments (see [Dye timing per region](#dye-timing-per-region)).

`All_traps_dye_uptake_poles.pdf` is the pole version of `All_traps_dye_uptake.pdf`: the mean dye
above F0 at the tip and at the body pole over time, one line per trap, cut at rupture, with each
onset as a dot. `dye_uptake.csv` also gives, per region, the onset threshold it had to pass
(`Onset_Threshold_*`, a.u. above F0) and the noise it came from (`Noise_*`), so you can see whether
3x the noise or 5% of F0 decided the onset.

The **pole kymograph** (`All_traps_dye_pole_kymographs.pdf`, and `Trap_XX_dye_pole_kymograph.pdf`
with the single-trap figures) shows only the tip and the body pole: the same position and time
axes as the dye kymograph, but each column inside a pole holds that pole's dye above its own F0,
and every other column is grey (F0 is subtracted from each column's mean, so pixel noise adds no
offset). The two bands follow the poles as the cell moves, so dye entering
at either end is not hidden by the rest of the cell. It uses the colours of the all-traps dye
kymographs and marks the tip onset across the channel side and the body-pole onset across the body
side. The values are in
`Trap_XX_dye_pole_kymograph.csv` (`Time_s, Position_um, Region, Intensity`, only pole columns).

In every kymograph figure and CSV, position is measured from the channel entrance: negative
into the channel (protrusion, left), positive on the body side (right).

The **dye kymographs** use colour categories instead of a continuous scale: each step is twice the
intensity of the one below (the top is the brightest cell; 7 steps reach 1/128 of it), so a cell
with little uptake gets its own colour next to one full of dye. Black is below the lowest step,
which is kept above 3x the frame-to-frame noise. In the all-traps figure the categories are shared
by every trap; to put several experiments on the same scale, give fixed edges, e.g.
`kymograph_levels: [25, 50, 100, 200, 400, 800, 1600]` under `dye_uptake_parameters`.

**Rupture markers** on the plots come from the automatic rupture detection, which is not reliable
enough to cut data on. All CSVs therefore contain every frame; treat the markers as hints.

### Tagging the cells (review)

The pipeline can't reliably tell a ruptured, dead or badly segmented cell from a good one, so you
decide, while watching the tracking movies. Your tags go into `Run_Info/cell_annotations.csv` of
the experiment, one row per trap. The bulk analysis reads them from there, and **a re-analysis
keeps them**.

**Review the movies and tag with one key per trap.** No config and no raw data are needed, only the
results:

Terminal (Windows, macOS, Linux; built-in terminal of VS Code, PyCharm, ...):

```bash
python run_experiment.py --review --only LifeAct_Chip1_Experiment5
```

Spyder (IPython console):

```
%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--review --only LifeAct_Chip1_Experiment5" --wdir
```

A window plays each trap's tracking movie (from just before the analysed cell arrives, on a loop),
starting at the first trap without a tag. Above the movie it shows the trap, the analysed cell and
its frames, the current tag with its meaning, and the pipeline's hint. Every change is saved
immediately, so you can stop at any time and continue later.

**Which experiments.** `--only TEXT` takes every experiment whose name contains TEXT, so it can be a
whole name, as above, or part of one: `--only LifeAct` reviews every LifeAct experiment, `--only Chip1`
every Chip1 experiment. Without `--only`, every analysed experiment in `Output/` is reviewed, in all
setups (Asymmetric, Symmetric, Aspiration), sorted by name, starting at the first trap without a tag:

| To review | Run |
|---|---|
| Everything | Terminal: `python run_experiment.py --review`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--review" --wdir` |
| Every experiment whose name contains a text | Terminal: `python run_experiment.py --review --only LifeAct`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--review --only LifeAct" --wdir` |
| One setup only | Terminal: `python run_experiment.py --review --output-dir C:/GitHub/MFAE_Analysis/Output/Asymmetric_Efield`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--review --output-dir C:/GitHub/MFAE_Analysis/Output/Asymmetric_Efield" --wdir` |

`--only` matches the experiment name, not the setup folder, so to review one setup point
`--output-dir` at its folder (change the path if your `Output` folder is elsewhere). Tagged traps
are skipped, so a long review can be done in several sittings: quit with Q or Esc and run the same
line again later.

Beside the movie is the trap's **dye-uptake kymograph** (`2_Dye_Uptake/Data/Kymographs`; dye
intensity along the cell over time, channel on the left as in the movie; colour categories as in the
figures, each step doubling the intensity, so faint uptake shows too). A white line follows the
movie frame, the dashed blue line is the pulse (as in the movie's trace), the dotted yellow line is the
channel entrance, and the green bar on the left marks the analysed
cell's frames. Dye that is already in the cell when it arrives points to dead on arrival (`D`); dye
that floods the whole cell, not only after the pulse, points to PI positive (`P`). `K` hides or
shows the kymograph. Experiments without a dye channel show the movie alone.

**Per trap: press the tag key(s), then `Enter`.** For a good cell, just press `Enter`.

| Key | Tag | Meaning | In the bulk analysis |
|---|---|---|---|
| `Enter` on an untagged trap | OK | Reviewed, nothing wrong | Analysed |
| `R` | R | **R**uptured (after the pulse) | Analysed (as ruptured) |
| `B` | R0 | Ruptured **b**efore the pulse | Excluded |
| `D` | DOA | **D**ead on arrival (not viable) | Excluded |
| `R` + `D` | R_DOA | Ruptured after the pulse and dead | Excluded |
| `B` + `D` | R0_DOA | Ruptured before the pulse and dead | Excluded |
| `P` | PI | **P**I positive (not viable) | Excluded |
| `L` | after | **L**ate: arrived after the pulse | Excluded |
| `M` / `S` / `I` | MASK / SHAPE / IRREGULAR | Detection failed: **m**ask / **s**hape / **i**rregular | Excluded |
| `C` or `Delete` | (none) | **C**lear the tag | Analysed (untagged) |

`R`, `B` and `D` combine, in either order; pressing a key again removes that part (so a wrong key
is undone by pressing it again). `P`, `L`, `M`, `S`, `I` stand alone and replace what was set.

| Key | Does |
|---|---|
| `Enter` | Accept the tag (an untagged trap becomes OK) and go to the next trap |
| `N` or `→` | Next trap without tagging (skip) |
| `Backspace` or `←` | Previous trap |
| `Space` | Pause / play |
| `,` `.` | One frame back / forward |
| `[` `]` | Slower / faster |
| `K` | Show / hide the dye kymograph |
| `Q` or `Esc` | Quit (everything is already saved) |

The arrow keys depend on how your OpenCV draws its windows; `N` and `Backspace` always work. If an
arrow key does nothing, the window shows the code it sent; pass that number on so it can be added.

Add `--traps 3,6` to review only some traps. Without `--only`, every analysed experiment in
`Output/` is reviewed.

**Or edit the table in a spreadsheet.** `cell_annotations.csv` opens in Excel:

| Trap | Analysed_cell | First_frame | Last_frame | Tag | Note | Pipeline_hint | Check |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 67 | 600 | OK | | | |
| 3 | 2 | 265 | 314 | R | PI after pulse | rupture? frame 302 (Intensity Step); 3 cells in trap | |
| 6 | 2 | 53 | 600 | MASK | wall lines | | |

- **You fill in** `Tag` (the tags above; case doesn't matter) and
  `Note`. An empty `Tag` means not reviewed, and counts as intact. You can add columns of your own;
  they are kept.
- **The pipeline fills in** which cell was analysed, so you know which cell you are judging (the
  same numbers as in the movie), plus `Pipeline_hint`: what it suspects (automatic rupture, entry
  not confirmed, no cell at the pulse, several cells in the trap). The hint is never used as a tag.
- **When the experiment is analysed again**, your tags and notes are kept, and the cell and hint
  columns are updated. If a different cell is analysed in a trap than the one you tagged,
  `Check` says `CHECK: analysed cell changed (tag was set for frames ...)` and the log warns. Look at
  the trap again (`--review --traps N`), which clears the message, or delete the text yourself.
- **Close the file in Excel** before analysing or reviewing: Windows locks open files. If it is
  open, the log says so and your tags stay as they were.


---

## 5. Redoing an analysis

| To | Run |
|---|---|
| Analyse again, keeping the saved trap setup | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4 --redo`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4 --redo" --wdir` |
| Redo the whole setup (boxes, entrances, thresholds) and analyse again | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4 --redo --fresh`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4 --redo --fresh" --wdir` |
| Redo the entrance and thresholds of single traps, then analyse again | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4 --traps 7,12`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4 --traps 7,12" --wdir` |
| Redo only the thresholds of one experiment (boxes and entrances kept) | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4 --thresholds`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4 --thresholds" --wdir` |
| Redo only the thresholds of single traps | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4 --traps 7 --thresholds`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4 --traps 7 --thresholds" --wdir` |
| Redo only the thresholds of every experiment | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --thresholds`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --thresholds" --wdir` |
| Re-analyse everything | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --redo`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --redo" --wdir` |

- Without `--only`, `--redo`, `--fresh` and `--thresholds` apply to every experiment in the
  config's folders.
- `--traps` needs exactly one experiment, so always pair it with `--only`. It keeps the trap box;
  to change a box or add a trap, use `--fresh`.
- `--traps` and `--thresholds` re-analyse by themselves; no `--redo` needed.
- After re-analysing experiments, run the bulk analysis again to update the pooled figures; to
  redo only some of them, see [Rerunning some parts](#rerunning-some-parts).

### The saved setup (session_cache.json)

Everything you chose in the setup windows is written to
`Output/<setup>/<experiment>/Run_Info/session_cache.json`. The next run of the same experiment
finds the file, skips the setup windows and goes straight to the analysis. (Results from older
versions kept it directly in the experiment folder; it is still found there and moved.)

```json
{
  "experiment_id": "261119_MDAMB231_LifeAct_Chip1_Experiment2-1100Pa-100V-1ms-frame304",
  "threshold_scale": "membrane SNR, 255 = 40 sigma",
  "rotation_angle": 0.7,
  "trap_configs": [
    {"trap_index": 0, "roi_coords": [240, 291, 112, 246], "pip": 76.0,
     "thr_prot": 64.0, "thr_body": 70.0, "smooth": 3.0}
  ],
  "source_files": ["..."]
}
```

| Field | Meaning |
|---|---|
| `rotation_angle` | Image rotation [degrees] |
| `trap_index` | Trap number minus one (`0` = Trap 1) |
| `roi_coords` | Trap box `[top, bottom, left, right]` in pixels of the rotated image |
| `pip` | Pipette entrance, in pixels from the left edge of the trap box |
| `thr_prot`, `thr_body` | Protrusion and cell-body thresholds (0–255) |
| `smooth` | Faint-cell smoothing along the channel [px] (the `F` key) |
| `threshold_scale` | What the thresholds are measured in (see below) |
| `source_files` | The image files the setup was made on |

Only these choices are stored. Every other setting is read from your config and
`config/pipeline/defaults.yaml` on each run, so you can change e.g. `scale_factor` or rupture
settings and re-run without repeating the setup.

- **Edit by hand:** the file is plain text. You can change a threshold, the pipette position or
  the smoothing of one trap, or delete a trap's entry to leave it out. Keep the JSON valid
  (commas, brackets). Deleting the file is the same as `--fresh`.
- **Thresholds and settings must match.** A threshold is only meaningful on the scale it was
  picked on. If `threshold_scale` doesn't match the current mask settings (`membrane_enhancement`,
  `membrane_snr_full_scale`), the file is ignored, a warning says why, and the setup runs again.
  Caches from before the contrast enhancement have no `threshold_scale` and count as the old
  CLAHE method, so they also trigger a new setup.
- **Changed data folder:** if the images differ from `source_files`, the log warns but the setup
  is still reused; check the results, or use `--fresh`.

---

## 6. Pooling experiments (bulk analysis)

After the experiments are analysed:

Terminal (Windows, macOS, Linux; built-in terminal of VS Code, PyCharm, ...):

```bash
python run_bulk_analysis.py
```

Spyder (IPython console):

```
%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --wdir
```

| To | Run |
|---|---|
| Statistics and figures per setup, aspiration experiments as controls | Terminal: `python run_bulk_analysis.py`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --wdir` |
| Same, without shared aspiration controls | Terminal: `python run_bulk_analysis.py --controls none`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--controls none" --wdir` |
| Results stored somewhere other than `Output/` | Terminal: `python run_bulk_analysis.py --output-root D:/MFAE_Output`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--output-root D:/MFAE_Output" --wdir` |
| Only some parts, e.g. uptake and actin ([details](#rerunning-some-parts)) | Terminal: `python run_bulk_analysis.py --parts uptake actin`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--parts uptake actin" --wdir` |
| Every figure, not only those for the central questions ([details](#the-central-questions)) | Terminal: `python run_bulk_analysis.py --extras`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--extras" --wdir` |
| Change the shortest pre-pulse / post-pulse recording a cell may have ([details](#common-time-windows)) | Terminal: `python run_bulk_analysis.py --min-prepulse-s 200 --min-postpulse-s 100`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--min-prepulse-s 200 --min-postpulse-s 100" --wdir` |
| Compare the setups again from their latest runs, without analysing again ([details](#comparing-setups)) | Terminal: `python run_bulk_analysis.py --compare-only`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--compare-only" --wdir` |

It reads the experiment results, groups the cells by condition (cell type, treatment, pressure,
voltage, duration from the experiment names; upper / lower case ignored, any treatment: see
[Naming experiments](#7-naming-experiments)) and writes one folder per run, named by today's date (`261207`; a re-run on the same day replaces it; a run of some parts only: `261207_uptake_actin`), with a `README.txt` that lists every file and
what it shows.

- **All bulk results are in `Output/Bulk_Analysis_results/`, one folder per setup.** Every folder
  in `Output/` that holds experiment results (e.g. `Symmetric_Efield/`, `Asymmetric_Efield/`) is
  one setup, analysed on its own and never pooled with another. Its results go to
  `Output/Bulk_Analysis_results/<setup>/<YYMMDD>/`. Experiments directly in `Output/` (no setup
  folder) go to `Bulk_Analysis_results/All_experiments/`.
- **Aspiration-only controls are shared.** The aspiration-only (0 V) experiments in
  `Output/Aspiration/` are added as the control group to every setup's analysis, so each setup's
  pulse-vs-aspiration figures use them. `Aspiration/` also gets its own bulk analysis
  (aspiration-only mechanics). Use `--controls FOLDER` for a different control folder, or
  `--controls none` for no shared controls. Without such a folder (e.g. you only run one setup),
  the log says so and each setup uses only its own 0 V experiments as controls.

```
Output/Bulk_Analysis_results/
├── Asymmetric_Efield/<YYMMDD>/   one run (the layout below)
└── Symmetric_Efield/<YYMMDD>/

<setup>/<YYMMDD>/
├── README.txt
├── 0_Tables/              mechanics_results_all_traps.csv (one row per trap: fate, every fitted
│                          parameter and fit-quality flag), attrition_per_experiment.csv (cells
│                          found / analysed / excluded and why), Cell_attrition_flow.pdf (the same
│                          as a flow figure), Figure_Data/ (every plotted value)
├── 1_Mechanics/           viscoelastic fits per cell and SuperPlots of their parameters (aspiration-only
│                          cells; pulsed cells before the pulse), maximum protrusion length, cell size
│                          and solidity, protrusion length before the pulse, trap-position and
│                          body-volume controls
├── 2_Electroporation/     fate (intact / ruptured) per pulse and trap, dye uptake over time (common
│                          window), uptake at the common time, dye timing per region (Dye_region_*)
├── 3_Actin/               actin baseline, over time, around the pulse, before vs after
└── 4_Combined/            model-free fits (power law of the whole trace, creep rates), and everything relating two of the
                           above: mechanics by fate, uptake vs mechanics, actin vs mechanics, protrusion
                           length around the pulse and over the whole recording, trap position

Inside each category (example: 1_Mechanics):
1_Mechanics/
├── Tables/                         every .csv and .tex of the category
│                                   (Cell_size_and_solidity_summary.csv/.tex, ...)
└── Figures/
    ├── Conditions_compared/        cohorts pooled and compared: SuperPlots of fitted parameters,
    │                               mean traces, correlations (Viscoelastic_parameters_before_pulse_
    │                               by_condition.pdf, Cell_body_area_by_condition.pdf, ...)
    └── Single_condition/           one cohort per folder: the fit of every cell, a value per trap
        ├── Aspiration_WT/          aspiration-only cells of one treatment
        ├── Aspiration_pooled/      all aspiration-only cells, as a cohort of the before-pulse comparisons
        └── 100V_5ms/               one pulse condition
```

**Single condition vs compared.** A figure in `Single_condition/<cohort>/` shows one cohort cell by
cell or trap by trap: `Viscoelastic_fit_per_cell_...`, `Model-free_fit_per_cell_...`,
`Uptake_fit_per_cell_...` (the fit of every cell, to check the fits), `..._per_trap_...`, `Fate_pie_...`.
A figure in `Conditions_compared/` pools the cells of each cohort and compares cohorts (SuperPlots
of the fitted parameters, mean traces, correlations). A table written for one cohort gets the cohort
at the end of its name.

A figure goes to the category of what it shows; a figure that relates two categories (e.g. uptake
against stiffness, or pre-pulse mechanics split by fate) goes to `4_Combined/`. The phase is in the
file name (`..._before_pulse_...`, `..._around_pulse_...`, `..._whole_recording_...`). The plot code
first writes into phase folders under `_staging/`; at the end of the run each file is renamed and
sorted into its category, then into `Tables/` or `Figures/` (`destination()` in `mfae/bulk/layout.py`;
a single-condition figure the plot code wrote among the comparisons is placed by the pulse in its name) (`CATEGORY_RULES` in `mfae/bulk/layout.py`; a name not in the table goes by
keyword, otherwise to `4_Combined/`). A `_staging/` folder left in a run means it was interrupted.

The treatment and pulse folders are made for the conditions in your data; folders a run writes
nothing to are removed. Figures can be redrawn from `0_Tables/Figure_Data/` without rerunning
(`mfae.bulk.figure_data.load_all(...)`).

### Rerunning some parts

To redo only some figures of a bulk analysis (e.g. after re-analysing an experiment, or to get
the uptake figures again), rerun the bulk analysis with `--parts`:

Terminal:

```bash
python run_bulk_analysis.py --parts uptake actin
```

Spyder:

```
%runfile C:/GitHub/MFAE_Analysis/run_bulk_analysis.py --args "--parts uptake actin" --wdir
```

Name one or more parts, separated by spaces or commas; upper / lower case and hyphens don't matter
(`pre-pulse` = `prepulse`). Without `--parts`, everything is made.

| Part | Makes |
|---|---|
| `aspiration` | aspiration-only mechanics: viscoelastic fits per cell and their SuperPlots, protrusion length, trap-position and cell-size controls |
| `prepulse` | mechanics before the pulse: viscoelastic fits per cell, SuperPlots, protrusion length by fate |
| `wholetrace` | mechanics over the whole recording: power law from cell entry to a common time after the pulse, creep rates, protrusion length by fate and around the pulse |
| `fate` | fate (intact / ruptured) per pulse and per trap |
| `uptake` | dye uptake: mean traces over the common window, uptake at the common time per condition and per trap (vs E field), uptake vs mechanics, dye timing per region |
| `actin` | actin: baseline, over time, around the pulse, before vs after, actin vs mechanics |
| `shape` | cell size and solidity |

Figures that relate two parts belong to the second one: uptake vs mechanics is `uptake`, actin vs
mechanics is `actin`.

- **A rerun starts from the experiment results in `Output/`, not from the earlier bulk run.** It
  loads every experiment and fits every cell again, then draws only the parts you named. So it
  includes experiments added or re-analysed since, and the latest figure style, but it takes about
  as long as a full run minus the figures skipped. `0_Tables/` (mechanics_results_all_traps.csv,
  attrition, Figure_Data) is always complete, and a figure that relates two parts has the fits it
  needs.
- **It goes to its own folder,** `<YYMMDD>_<parts>` (e.g. `261207_uptake_actin`), next to the full
  run, which it never replaces. Running the same parts again that day replaces that folder.
- It combines with the other options, e.g. `--parts prepulse --controls none`.
- To change a figure without rerunning at all, redraw it from the earlier run's
  `0_Tables/Figure_Data/` (`mfae.bulk.figure_data.load_all(...)`).

### The central questions

A bulk run draws only the figures that answer these five questions. The tables in `0_Tables/` are
always complete. Add `--extras` for every other figure as well (trap-position controls, fit
quality, per-condition boxplots, ...); the log says how many figures were left out.

| Question | Figures |
|---|---|
| 0. How many cells were analysed? | `Cell_attrition_flow` |
| 1. Mechanics before the pulse. Aspiration-only and pulsed cells overlap, because no pulse has been applied yet; intact vs ruptured | `Protrusion_length_before_pulse_by_fate`, `Viscoelastic_parameters_before_pulse_by_fate`, `Viscoelastic_parameters_by_treatment`, `Viscoelastic_fit_per_cell` |
| 2. Dye uptake per region over a common window, aspiration-only control; does uptake follow the field at each trap? | `Uptake_over_time_body_and_protrusion`, `Uptake_over_time_tip_and_pole`, `Uptake_over_time_by_region`, `Uptake_at_common_time_by_condition`, `Uptake_at_common_time_vs_trap`, `Dye_region_onset_t50` |
| 3. Mechanics after the pulse: does the pulse change the creep rate? | `Creep_rate_before_vs_after_pulse` (fit of every cell: `Creep_rate_fits_per_cell_<condition>`), `Protrusion_length_around_pulse`, `Protrusion_length_whole_recording_by_pulse_and_fate`, `Power_law_parameters_whole_recording`, `Model-free_fit_per_cell_whole_recording` |
| 4. Actin upon the pulse, aspiration-only control | `Actin_around_pulse_by_fate`, `Actin_before_vs_after_pulse_by_fate`, `Actin_over_time_before_pulse_by_condition`, `Actin_baseline_by_condition` |
| 5. Relations between trap number, protrusion length, viscoelastic parameters, cell size and uptake | `Parameter_correlation_matrix`, `Uptake_vs_mechanics_correlation_matrix` (scatter behind every dot: `Parameter_correlation_scatter`, `Uptake_vs_mechanics_scatter_<metric>`) |

The uptake-over-time figures:

| Figure | Quantity | Cells | Aligned to | Layout |
|---|---|---|---|---|
| `Uptake_over_time_body_and_protrusion` | volume-normalised uptake (I(t) − F0)/V(t), median and IQR | pulsed, intact (no fit gate) | the pulse | one panel per compartment, conditions overlaid |
| `Uptake_over_time_tip_and_pole` | dye ΔF/F0 from the kymograph, median (IQR band) | pulsed, intact; aspiration-only control | the pulse (control: typical pulse time) | one panel each for the protrusion tip and the body pole, conditions overlaid |
| `Uptake_over_time_by_region` | dye ΔF/F0, median (IQR band) | pulsed, intact; aspiration-only control | the pulse (control: typical pulse time) | one column per condition; protrusion (tip, whole) above, body (pole, whole) below |

All three run over the common post-pulse window (see [Common time windows](#common-time-windows)):
every condition from 30 s before the pulse to the end of the window, and only cells whose dye
recording reaches the end of the window, so the late part of a curve is not carried by the few
longest recordings.

`Uptake_over_time_by_condition` (volume-normalised, every accepted cell, aligned to the start of
aspiration, with the whole cell as a third panel) overlaps with these and is made only with
`--extras`.

Every figure keeps the pulse conditions apart: voltage and pulse length (and pressure when the
pulsed experiments use more than one), so 50, 100 and 150 V at 1 ms are three groups, never one
"1 ms" group. The aspiration-only controls are split by pressure in the same way, so each
pulse is compared with the control at its own pressure. Before-the-pulse figures (protrusion length, viscoelastic parameters) are in
`1_Mechanics/`. `Viscoelastic_parameters_by_treatment` is the exception: it is the fit of the
whole aspiration of the aspiration-only cells (0 V), compared between treatments; the pulsed cells
have no such fit, so their parameters before the pulse are in
`Viscoelastic_parameters_before_pulse_by_fate`, per condition.

**Supplementary figures** (what lies behind a summary figure) go to
`<category>/Figures/Supplementary/<topic>/`: `Creep_rate_fits_per_cell/` (protrusion length of
every cell around the pulse with both straight-line fits and rates, one file per condition and
fate), `Parameter_correlations/` and `Uptake_vs_mechanics_correlations/` (the scatter behind each
dot of the matrix, with the same ρ, p and n, points coloured by condition).

#### Common time windows

Every cell, treatment and condition is compared over the same span of time:

- **Before the pulse.** Cells with less than 200 s from cell entry (the first frame with a
  protrusion) to the pulse (`--min-prepulse-s`; aspiration-only cells: from entry to the end of
  the recording) are left out of every pre-pulse analysis. The time is counted from entry, not
  from the first frame: the recording starts before the cell arrives, so every cell of an
  experiment would otherwise seem to have the same long record. The window is the shortest pre-pulse recording among the cells that remain, so each of
  them covers it in full. Every cell is analysed from its own entry: from entry to entry + *window*,
  which for a pulsed cell always ends before its pulse (it used to be the last *window* seconds
  before the pulse, which for most cells started well after entry). This applies to the
  pre-pulse viscoelastic fits (`PrePulse_*`), the maximum protrusion length before the pulse
  (`Max_Prot_length_PrePulse_um`, now the maximum within the window, so a longer recording does
  not give a larger value), the before-the-pulse figures and `Actin_over_time_before_pulse_by_condition`.
  (It used to be the shortest of the per-group median pre-pulse durations, so up to half the cells
  of a group had less than the window.)
- **After the pulse (uptake).** The same with a 100 s minimum (`--min-postpulse-s`): the window is
  the shortest dye recording after the pulse among the cells with at least 100 s (pulsed cells of
  either fate, and the aspiration-only controls aligned to the typical pulse time). The uptake
  curves end there, and every cell's dye ΔF/F0 is read off its own trace at that time
  (`Uptake_<Tip|Prot|Pole|Body>_dFF0_at_T`, time in `Uptake_Read_Time_s`; the volume-normalised
  readings in the uptake correlation figures and tables, file names `Uptake_at_common_time_...`).
  Which cells enter the uptake curves and readings: intact pulsed cells whose dye record reaches
  the end of the window, with a value in at least 80% of the frames of the window in every region
  (gaps from failed segmentation otherwise put spikes in the mean), and **no efflux**: a pulsed
  cell whose ΔF/F0 in any region ends below −0.05 (more than 5% under its pre-pulse baseline,
  judged on the median of the last 20% of the window) is left out, since the experiment looks for
  influx. The aspiration-only control is kept whatever its sign. Columns `Uptake_Included`,
  `Uptake_Efflux`, `Uptake_Efflux_Regions`, `Uptake_Trace_Complete`; the log gives the counts
  (`EFFLUX_LIMIT`, `EFFLUX_TAIL_FRACTION`, `MIN_TRACE_COVERAGE` in `mfae/bulk/mechanics.py`).
  The uptake traces do not plateau within the recording, so the exponential plateau A and time
  constant τ are extrapolations: the run no longer draws or tabulates them (the fit columns stay
  in `mechanics_results_all_traps.csv`).
- **Cell entry and time alignment.** All pre-pulse analyses start at cell entry, not at the first
  frame of the recording: the pre-pulse and aspiration-only viscoelastic fits, the whole-recording
  fits, the before-the-pulse figures (x axis "Time from cell entry"), the actin trace before the
  pulse, the aspiration-only and whole-recording windows (median duration from entry) and the
  typical pulse time of the aspiration-only controls (the median time from entry to the pulse).
  The dye and actin CSVs of the single-experiment analysis start at cell entry while the
  protrusion trace has every frame, so the pulse is located by **time** (the protrusion time of
  the pulse frame, `mechanics.pulse_time`), never by indexing the dye or actin rows with the pulse
  frame. Earlier runs did the latter, which put t = 0 of the uptake curves and the actin
  before/after split late by the time the cell took to enter (`mechanics.align_to_pulse`).
- **Medians.** Averaged traces are drawn as the median over cells with the interquartile range
  as the band (`utils.median_iqr`), not mean ± SEM / SD, so a few cells with a large signal do not
  carry a curve; `Uptake_at_common_time_vs_trap` shows the median per trap with IQR bars.
- **Actin before vs after the pulse.** Mean I/F0 in two equal windows just before and just after
  the pulse (aspiration-only cells: around the typical pulse time), each as long as the shorter
  of the two windows above; cells that do not cover both are left out
  (`Actin_<Body|Prot>_<Before|After>Window_F0Norm`, `Actin_Window_s`). It used to compare the mean
  of the whole recording before the pulse with the mean of the whole recording after it.

The log and README.txt of each run give both windows and how many cells were left out.

How the new numbers are made:

- **Creep rate (question 3).** A straight line is fitted to the protrusion length in two windows
  of equal length: one ending at the pulse, one starting 2 s after it, so the jump at the pulse is
  left out. Each window is 60 s, or shorter when the recording does not allow 60 s on both sides
  (at least 5 s). Columns `Creep_Rate_Pre_um_s`, `Creep_Rate_Post_um_s`, `Creep_Window_s`, and
  the quality of the two lines. Only cells whose line describes **both** windows enter the figure
  and the setup comparison (`Creep_Fit_OK`). Per window: at least 80% of its frames have a length
  (`gaps`), no jump of more than 2 µm between consecutive frames (`jump`: detection errors; real
  creep moves well under 1 µm per frame), and R² ≥ 0.85 **or** a residual scatter (RMSE) of at most
  0.5 µm (`scatter`). R² alone cannot be the test: a cell that barely creeps has a nearly flat
  window, where even a perfect line explains almost none of the variance (R² ≈ 0) because there is
  no trend to explain; the RMSE accepts those lines when the points lie on them within the length
  noise. Columns `Creep_R2_*`, `Creep_RMSE_*_um`, `Creep_MaxJump_*_um`, `Creep_Coverage_*`,
  `Creep_Fit_Reason` (constants `CREEP_*` in `mfae/bulk/mechanics.py`; `CREEP_MAX_RMSE_UM = 0`
  gives the R² test alone). The log gives how many were left out and why, and
  `Creep_rate_fits_per_cell_*` shows every cell with its R² and RMSE, the left-out ones marked
  "excluded" with the reason. The figure joins each cell's
  two rates and gives a Wilcoxon signed-rank p value per condition.
- **Aspiration-only control.** Aspirated cells have no pulse. When their folder name gives no
  pulse frame (`frame0`), they are cut at the typical pulse time after their own entry: the median
  time from cell entry to the pulse over the pulsed cells of the run. This applies to the creep rate, the
  actin before/after (`Actin_<Body|Prot>_Control<Before|After>_F0Norm`), the region uptake fits
  and the mean traces.
- **Power law over the whole trace.** L = a t^b + c (t from cell entry) is the only fit of the
  whole trace; a straight line is fitted only for the creep rates. The window runs from cell entry
  to a common time T after the pulse (`utils.WHOLE_POST_S`, set by
  `mechanics.common_whole_post_duration`): T is the shortest protrusion recording after the pulse
  among the cells with at least `MIN_POSTPULSE_S` (100 s), so every fitted trace includes the
  pulse and the same stretch after it. Aspiration-only cells are fitted from entry to the typical
  entry-to-pulse time of the pulsed cells plus T, so they are the control over the matched window.
  Cells that entered after the pulse, or whose recording ends before pulse + T, have no fit
  (`mechanics.whole_trace_window`). The figure (`Power_law_parameters_whole_recording`) shows b and
  a for every fit with R² ≥ 0.80 (`POWER_LAW_R2_FLOOR`, also `MI_Whole_R2_Flag`), with brackets of
  each pulse against the aspiration-only control at its pressure and of intact against ruptured.
  The uptake correlations use the same fits (b and a, same R² floor). `MI_Whole_Pulse_Time_s` is
  the pulse time from entry (aspiration only: the typical pulse time) and
  `MI_Whole_Window_Duration_s` the end of the window from entry.
- **Uptake per region (question 2).** The dF/F0 of the protrusion tip, the whole protrusion, the
  body pole and the whole body (each trap's `Trap_XX_dye_uptake.csv`) is fitted with a mono- and a
  bi-exponential rise, and AICc picks one. Columns `Uptake_<Tip|Prot|Pole|Body>_dFF0_A`, `_tau`,
  `_Best_Model`, `_R2`. The volume-normalised body and protrusion fits are kept as before.
- **Uptake at the common time (question 2).** `Uptake_at_common_time_by_condition`: each cell's
  ΔF/F0 at the end of the common post-pulse window, per region (tip, protrusion, body pole, body)
  and condition, intact cells, with a Mann-Whitney p against the aspiration-only control at the
  same pressure. `Uptake_at_common_time_vs_trap`: the same reading per trap number (median with IQR,
  cells as points), one line per pulse, with the simulated electric field per trap on the right
  axis and Spearman ρ of uptake against trap number and against each field series. The field is
  read from `config/efield_per_trap.csv` (one column per series, the header is the legend; the
  series whose header starts with `All pockets filled` are drawn, `SHOWN_SERIES` in
  `mfae/bulk/efield.py`). The values in that file were read off the simulation plot by eye;
  replace them with the exported simulation values. Numbers per trap in the `.csv` next to the
  figure.
- **Parameter correlation matrix (question 5).** Both panels, and `Uptake_vs_mechanics_correlation_matrix`,
  use only cells that pass both the pre-pulse filter (viscoelastic fit over the common pre-pulse
  window with R² above the floor, `PrePulse_Visco_R2_Flag`) and the uptake filter
  (`Uptake_Included`), so every correlation is over the same cells
  (`mechanics.passes_prepulse_and_uptake`; the power-law rows of the uptake matrix also need a
  power-law fit with R² ≥ 0.80). Left: Spearman ρ between trap number, maximum
  protrusion length, the pre-pulse E, η1, τ (fits that passed the R² check), cell body area and
  solidity and actin F0, pooled over aspiration-only and pulsed cells (all are measured before the
  pulse, over the common window). E1 and η2 exist only for some models and are left out. Right:
  the uptake at the common time of the protrusion and the body against trap number, the simulated
  field at the trap, protrusion length, E, η1, τ and cell body area, one column per pulse
  condition (intact cells; pooling pulses would mix their different uptake levels). A filled dot
  is p < 0.05 after Benjamini-Hochberg correction, each panel on its own. The numbers are in
  `Parameter_correlation_matrix.csv` and `Parameter_correlation_matrix_uptake.csv`.

### Comparing setups

The setups (e.g. `Symmetric_Efield/` and `Asymmetric_Efield/`) are analysed separately and never
pooled. After they are all analysed, the bulk run compares them, but **only on matched
conditions**: pulsed cells with the same cell type, treatment, pressure, voltage and pulse
length in at least two setups. A difference between setups is then never a difference between
conditions. The aspiration-only controls are shared by all setups, so they are not compared.

Results go to `Output/Bulk_Analysis_results/Setup_comparison/<YYMMDD>/`:

| File | What it shows |
|---|---|
| `Setup_conditions.csv` | every pulsed condition, cells per setup, and whether it is matched |
| `Setup_comparison_stats.csv` | per matched condition: n and median per setup, and p (Fisher's exact test for the ruptured fraction, Mann-Whitney otherwise; chi² / Kruskal-Wallis for more than two setups) |
| `Setup_comparison.pdf` | setups side by side per matched condition: ruptured fraction, E before the pulse (should not differ, a check), change in creep rate, uptake plateau of tip, protrusion, body pole and body (intact cells) |

While no condition is matched yet, only `Setup_conditions.csv` is written and the log lists the
conditions of each setup. Once you have analysed the matching experiments, either run the bulk
analysis as usual or, to compare the latest runs without fitting everything again, run
`python run_bulk_analysis.py --compare-only`.

### Figure style

The bulk figures follow the usual standard for papers and theses:

- **No plot titles.** What a figure shows goes in its caption. Figures with several panels keep
  short panel labels (`Body`, `Protrusion`, `100 V, 5 ms`, ...).
- **Readable on A4.** Text is sized for a figure placed at the full A4 text width (16 cm): at
  least 8 pt for tick labels, legends and notes, and 9 pt for axis labels, at the printed size. A
  wider figure gets larger text, because it is shrunk to fit the page. Long axis labels wrap onto
  two lines, angled tick labels end at their tick, and a figure is made taller when its plots
  would be flat.
- **The y-axis starts at zero**, or a little below so points at zero are not cut in half. An axis
  whose data go below zero keeps its range. A log axis cannot reach zero and is left as it is.
  Set `Y_FROM_ZERO = False` in `paper.py` to turn this off.

This is applied to every figure when it is saved (`mfae/bulk/plots/paper.py`: the sizes are at
the top; set `ENABLED = False` there to save figures exactly as drawn).

### Colours and markers

The figures can be read without colour: every series that has its own colour also has its own
marker or line style, so they stay apart for colour-blind readers and in black-and-white print.

| What differs | Colour | Marker / line |
|---|---|---|
| Pulse condition (voltage and duration; pressure too when the pulses use several) | ColorBrewer blue-to-red scheme: no pulse dark navy, pulses blue, the strongest pulse darkest (longest, then highest voltage; `#1065AB`, `#3A93C3`, `#8EC4DE`, ...; with more than three conditions the shades in between) | no pulse ● circle; pulses ■ square, ▲ triangle, ◆ diamond, ▼, ... from the strongest pulse to the weakest |
| Treatment | WT blue end, CytD red end of the blue-to-red scheme; the next treatments purple and green (purple-to-green scheme), then further colours | WT ● circle, CytD ■ square, others ▲, ◆, ▼, ... |
| Fate | the condition's colour | intact: solid line, filled marker; ruptured: dashed line, open marker |
| Cell region | body, protrusion, total (and tip, pole) | body ■, protrusion ▲, total ●, tip ◆, pole ▼ |
| Model-free fit | linear, power law | linear ● and solid line, power law ■ and dashed line |

In figures that compare pulses the marker shows the pulse; in figures that compare treatments it
shows the treatment. The palettes are `BLUE_TO_RED` and `PURPLE_TO_GREEN` in `mfae/bulk/utils.py`,
the markers `PULSE_MARKERS`, `REGION_MARKERS` and `MODEL_MARKERS` there.

**Several voltages or pressures.** A pulse condition is its voltage and duration (`50 V, 1 ms`,
`100 V, 1 ms`, ...), so pulses of one duration at different voltages have their own shade,
marker, line and SuperPlot column. When the pulsed experiments use more than one aspiration
pressure, the pressure is part of the condition too (`50 V, 1 ms, 1100 Pa` and
`50 V, 1 ms, 1900 Pa` are never pooled; the log says so at the start of the run). The
whole-recording figure by fate has one panel per pulse condition.

**Aspiration-only controls by pressure.** When the run uses more than one aspiration pressure
(aspiration-only and pulsed experiments together), the aspiration-only cells form one group per
pressure (`No pulse, 1100 Pa`, `No pulse, 1900 Pa`), each with its own shade and marker. Each
pulse is compared with the control at its own pressure: the whole-recording panels, the uptake
and actin traces around the pulse take only that control, and the control's "pulse time" (where
its creep-rate and actin windows and its uptake trace are aligned) is the median pulse time of
the pulsed cells at the same pressure. Supplementary files carry the pressure
(`Creep_rate_fits_per_cell_aspiration_1900Pa.pdf`). The log names the pressures and warns about
a pulse pressure with no aspiration-only control.

**Any pulse duration.** The figures, tables and statistics take whatever durations are in the
experiment names (`100us`, `1ms`, `5ms`, `20ms`, ...), not only 5 ms and 100 µs. The uptake
kinetics table (`write_uptake_kinetics_table`; no longer made by the run, since the fits
extrapolate) has one column per duration, shortest first. With two
durations it compares the shorter with the longer as before (`p_MannWhitney`, `Cliffs_delta`).
With more, it compares each duration with the shortest one (`p_100us_vs_1ms`,
`delta_100us_vs_1ms`, ...; `p_MannWhitney` and `Cliffs_delta` hold the first of these pairs). The
correlation table (trap ID, pre-pulse mechanics, whole-recording power law against uptake) has a row for
every pulse present; a pulse with fewer than three cells gets its `n` and no ρ or p.

### Overview figures

Three figures give the whole picture at a glance; the numbers stay in the tables next to them.

| File | Shows |
|---|---|
| `0_Tables/Cell_attrition_flow.pdf` | where the n of every plot comes from, as a flow from left to right: each condition (`No pulse`, `50 V, 1 ms`, ...; treatment and pressure added when there are several) → analysed (intact, ruptured after the pulse) or excluded (ruptured before the pulse, not viable, arrived after the pulse, detection failure) → viscoelastic fit with R² ≥ 0.85, R² < 0.85, or not fitted (record too short). Band width = number of cells; every node is labelled with its count. Small groups get a minimum height so their label fits, so a very small node is drawn a little larger than its share. |
| `4_Combined/Figures/Conditions_compared/Uptake_vs_mechanics_correlation_matrix_<treatment>.pdf` | the whole uptake correlation sweep in one figure: rows = predictor and region (trap ID, protrusion length, power-law exponent b and prefactor a of the whole recording, pre-pulse E, η1, τ, each against protrusion and body uptake; the volume is matched to the region: protrusion volume before the pulse, `Prot_Volume_PrePulse_um3`, against protrusion uptake and body volume against body uptake), columns = each pulse; uptake is the volume-normalised reading at the common time. Dot area = \|Spearman ρ\|, red = positive, blue = negative, filled = p < 0.05, open = not significant, blank = fewer than 3 cells. The p values are not corrected for the number of tests; ρ, p and n are in `4_Combined/Tables/Uptake_at_common_time_correlations_<treatment>.csv`. |

In every SuperPlot the cell dots are laid out as a **beeswarm**: each dot is moved sideways only as
far as needed not to overlap the others, so the width of the swarm shows where the values cluster.
With many cells in one cohort the swarm is squeezed to stay inside its column, and dots may then
overlap.

### Dye timing per region

The bulk analysis pools the per-region dye timing of each experiment (see the dye uptake part of
[Checking the results](#4-checking-the-results)): the onset after the pulse, the time to half rise
(t50) and the onset delays of the tip, the whole protrusion, the body pole and the whole body, read
from each experiment's `0_Overview/trap_summary.csv`, and the `Tip/Prot/Pole/Body_dF_F0` traces from
`Trap_XX_dye_uptake.csv`. Only pulsed cells with dye data are used. Tables in `2_Electroporation/Tables/`,
figures in `2_Electroporation/Figures/Conditions_compared/`:

| File | Shows |
|---|---|
| `Dye_region_timing_per_trap.csv` | one row per pulsed trap: experiment, trap, treatment, pulse, fate (intact / ruptured) and every onset, t50 and delay column |
| `Dye_region_timing_summary.csv` | per treatment, pulse and fate: n, median and IQR of each onset, t50 and delay; for the delays also the fraction > 0 and a Wilcoxon signed-rank p against 0 (from 5 non-zero values) |
| `Dye_region_onset_t50_<treatment>.pdf` | onset (top) and t50 (bottom) per region, one column per pulse |
| `Dye_region_delays_<treatment>.pdf` | protrusion - tip, pole - tip, body - pole; > 0: the second region rises later |
| `Dye_region_mean_traces_<treatment>.pdf` | median dF/F0 (IQR band) per region aligned to the pulse (a time point is kept where at least 3 cells contribute) |

The figures show intact cells; the tables have both fates. Compare regions by their timing, not by
their dF/F0 level: brightness depends on cell thickness and, for PI, on nucleic acids (see the
half-rise paragraph above). Results analysed before these columns existed give only the mean
traces (the log says so); rerun the experiment analysis to get the timing.

`0_Tables/mechanics_results_all_traps.csv` is unchanged; the per-trap scalar table used inside the
pipeline now takes per-trap dye values (`F0_*`, `Onset_Threshold_*`, `Noise_*`, `Rise_End_*`,
`Plateau_*`) as they are rather than as a maximum over frames, and carries the timing columns as
`Dye_<column>`.

### Viscoelastic fits

`1_Mechanics/` holds two sets of viscoelastic fits. Burgers is the primary model; a cell whose trace
starts from zero (L(0), its first length from entry, at most 1 µm: `VISCO_L0_ZERO_UM`) is fitted with
Jeffreys instead, since Burgers' instantaneous elastic step L(0) = r·ΔP/(C·E1) is then not
identifiable. The model is set by this rule, not by AICc; Kelvin-Voigt is not used. A fit with a
parameter at its bound counts as failed. `Visco_L0_um` and `PrePulse_L0_um` give each cell's L(0):

| Fits | Every cell (`Figures/Single_condition/<cohort>/`) | Parameters compared (`Figures/Conditions_compared/`) |
|---|---|---|
| Aspiration-only cells, whole aspiration | `Aspiration_<treatment>/Viscoelastic_fit_per_cell_<treatment>.pdf` | `Viscoelastic_parameters_by_treatment.pdf` |
| Before the pulse, pulsed and aspiration-only cells on the same window (the last part before the pulse; aspiration-only cells: the same length from entry) | `<pulse>/` or `Aspiration_pooled/Viscoelastic_fit_per_cell_before_pulse_<cohort>.pdf` (R² below 0.85 in red; these cells are left out of the SuperPlot) | `Viscoelastic_parameters_before_pulse_by_condition.pdf` (E, E1, η1, η2, τ) |

A fit needs at least 15 frames. Pulsed cells with fewer frames before the pulse (e.g. a pulse at
frame 10) get no pre-pulse fit, and a setup without aspiration-only experiments gets no
aspiration fits; then `1_Mechanics/` has no viscoelastic figures and the log says
`Global Common MI Pre-Pulse Duration: None` / `aspiration -`. Such cells are still described by the
model-free fits of the whole recording (`4_Combined/`).

Cohorts in the SuperPlots are labelled `No pulse`, then each pulse with voltage, duration and fate
(`50 V, 1 ms (Intact)`, `100 V, 1 ms (Intact)`, ...), shortest pulse and lowest voltage first.

### Cell size and solidity

Body area, protrusion area and body solidity (body area / convex hull area, 1 = convex) per cohort,
figures in `1_Mechanics/Figures/Conditions_compared/`, tables in `1_Mechanics/Tables/`. Each value is the trap's median over the 10 frames before the
pulse (aspiration-only cells: the last 10 frames), so pulsed and aspiration-only cells are compared
before anything happened to them.

| File | Shows |
|---|---|
| `Cell_body_area_by_condition.pdf`, `Cell_protrusion_area_by_condition.pdf`, `Cell_body_solidity_by_condition.pdf` | one SuperPlot each: colour = experiment, shape = chip, large markers = experiment means, bar = mean of experiment means ± SEM, brackets = Mann-Whitney U between neighbouring cohorts |
| `Cell_size_and_solidity_per_trap.csv` | one row per trap |
| `Cell_size_and_solidity_summary.csv` | per cohort and quantity: cells, experiments, median, IQR, mean of experiment means ± SEM |
| `Cell_size_and_solidity_summary.tex` | the same as a LaTeX table (booktabs): median [IQR] per quantity, n cells (experiments) |

The columns (`Cell_Body_Area_um2`, `Cell_Prot_Area_um2`, `Cell_Body_Solidity`) are also in
`mechanics_results_all_traps.csv`.

**File names say what a figure shows, then how it is grouped, then the cohort**, e.g.
`Viscoelastic_parameters_before_pulse_by_fate.pdf`, `Protrusion_length_whole_recording_by_condition.pdf`,
`Max_protrusion_length_per_trap_100V_1ms_intact.pdf`, `Fate_pie_LifeAct_1ms.pdf`. The category folder gives
what kind of result it is, `Tables/` or `Figures/` the file type, and
`Single_condition/<cohort>/` or `Conditions_compared/` whether one cohort or several are shown. Words used:

| Word | Means |
|---|---|
| aspiration | aspiration only, no pulse |
| viscoelastic | Burgers fits of the protrusion length L(t) (Jeffreys where L(0) = 0) |
| model-free | fits of L(t) without a material model (power law of the whole trace; straight lines for the creep rates and the pre-pulse model-free fits) |
| by_condition / by_fate / by_treatment | cohorts overlaid or compared side by side |
| per_trap / per_cell | one value or panel per trap position / per cell |
| uptake_plateau | the fitted dye uptake amplitude |
| uptake_at_100s | dye uptake measured 100 s after the pulse |

Each run's `README.txt` describes every file. The names are set in one table, `RENAMES` in
`mfae/bulk/layout.py`.

### Cell tags

The bulk analysis takes what happened to each cell (ruptured, not viable, detection failed, ...)
from your tags in each experiment's `Run_Info/cell_annotations.csv`; see
[Tagging the cells](#tagging-the-cells-review). Excluded cells are only counted in the attrition
table (`0_Tables/attrition_per_experiment.csv`). An unknown tag is reported and counted as a
detection failure; a row marked `CHECK: analysed cell changed` is reported and its tag used as it is.

Tags written into file names the earlier way (`Trap_03_protrusion_trace_R.csv`, and older
`Trap_XX_protrusion_and_shape_<TAG>.csv`, `trap_XX_detection_full_<TAG>.csv`) still work: they
are copied into the table at the next analysis or review, and used when the table has no tag for
that trap.

The bulk analysis also reads older result layouts (`Protrusion Length Detection/...`,
`Dye Uptake/Uptake traces/`, ..., and the flat one) with their old file names
(`trap_XX_detection_full.csv`, `Trap_XX_Uptake_Data.csv`, ...).

---

## 7. Naming experiments

The pulse settings of a run and the condition groups of the bulk analysis are both read from the
experiment name, so every experiment must follow this pattern (details in
[`docs/experiment_naming.txt`](docs/experiment_naming.txt)):

```
YYMMDD_CellType_Treatment_Chip_Experiment-<P>Pa-<V>V-<D><ms|us|s>-frame<N>
260128_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-5ms-frame10      electroporated
260326_MDAMB231_WT_Chip2_Experiment283-1100Pa-0V-0ms-frame0       aspiration only
```

`…-100V-1ms-frame10` means a 100 V, 1 ms pulse at file number 10. Any voltage or duration works;
you never type them into the config. `0V` means aspiration only.

**Where the name goes depends on the image format:**

| Format | What carries the experiment name | The images |
|---|---|---|
| TIFF (`image_format: tiff`) | The **folder** holding the images: `YYMMDD_Cell_Treatment_Chip_Experiment-<P>Pa-<V>V-<D>ms-frame<N>/` | One `.tif` per channel and time point, named `[Channel Identifier]_tXXXX.tif` or `XXXX_[Channel Identifier]_tXXXX.tif` |
| CZI (`image_format: czi`) | The **`.czi` file itself**: `YYMMDD_Cell_Treatment_Chip_Experiment-<P>Pa-<V>V-<D>ms-frame<N>.czi` | All channels and frames are inside the file; the folder holding it is not part of the experiment name (it only decides the setup, see [Step 2](#step-2-organise-your-data-folders-and-list-them)) |

```
TIFF                                                          CZI
260114_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-5ms-frame10/   261119_MDAMB231_LifeAct_Chip1_Experiment2-1100Pa-100V-1ms-frame304.czi
├── C1_t0001.tif          membrane, time point 1
├── C1_t0002.tif
├── C2_t0001.tif          dye
└── ...
(or e.g. Exp3_EGFP_t0001.tif, Exp3_mCherry_t0001.tif)
```

For TIFF images:

- **`[Channel Identifier]`** is whatever names the channel in your export: `C1`, `C2`, `EGFP`,
  `mCherry`, ... Tell the config which is which: `membrane_channel_pattern`,
  `dye_channel_pattern` and `actin_parameters.channel_pattern` (e.g. `'C1'` / `'C2'`, or
  `'EGFP'`). A file belongs to a channel when its name contains that text, so the identifier must
  not also appear in the rest of the name (with `C1`, avoid a prefix such as `C1Exp_`).
- **`_tXXXX`** is the time point; files are put in order by this number (`_t2` before `_t10`;
  leading zeros are optional). `XXXX_` in front is optional and can be anything without the
  channel identifier in it.
- The folder name is what the analysis reads; the image names never carry the experiment name.

For CZI files, the channels are chosen by number in the config, not by name (see
[.czi files](#94-czi-files)).

**How the bulk analysis uses the name.** Every field is read, so any cell type and any treatment
work, not only `WT` and `CytD`:

- **Grouping.** Cells are pooled into one group when their cell type, treatment, pressure,
  voltage and duration are the same. The date and chip are kept for each cell (they set the
  experiment colours and chip markers in the SuperPlots, and a replicate is one date and chip).
- **Small spelling differences don't matter.** Upper / lower case, spaces, dots and leading zeros
  are ignored in every field: `WT` = `wt`; `Chip1` = `Chip01` = `CHIP 1`; `Experiment3` =
  `Experiment03`; `LifeAct` = `lifeact`. Treatments with the same meaning are also one:
  `WT` = `Wildtype` = `Wild Type`, and `CytD` = `CytochalasinD` (shown as `WT` and `CytD`; the list
  is `TREATMENT_ALIASES` in `mfae/bulk/loader.py`, add your own there). Otherwise the spelling used
  by most experiments is shown, and the log lists every merge. Different numbers stay different
  (`Chip1` and `Chip10`), and so do different words (`Blebb` and `Blebbistatin`, unless you add
  them to the list). Cell types work the same way: `MDAMV231` (a typo) = `MDA-MB-231` =
  `MDAMB231`, shown as `MDAMB231` (`CELL_TYPE_ALIASES`, same file).
- **Any treatment.** WT stays blue (circles) and CytD red (squares); every other treatment gets
  its own colour family and marker (see [Colours and markers](#colours-and-markers)). Figures list WT first, then CytD, then the others
  alphabetically. Statistics compare each treatment with WT (with no WT: the first treatment in
  that order).
- **Several cell types.** With one cell type, figures show the treatment alone (`WT`). With more,
  each group is shown as `<cell type> <treatment>` (`HeLa WT`, `MDAMB231 WT`), so cell types are
  never drawn as one group, and each treatment is compared with the WT of its own cell type. The
  `Cell_Type` column of the tables always holds the cell type.

`--check` shows what it read from the name and warns when a name does not match the rule or its
pressure differs from `constant_pressure`. If a name can't follow the rule, set
`dye_uptake_parameters.has_pulse` and `pulse_frame` in your config instead; the bulk analysis will
skip that experiment.

---

## 8. Troubleshooting

| Problem or message | What to do |
|---|---|
| `SyntaxError: invalid syntax` when running Terminal: `python run_experiment.py ...`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "..." --wdir` | It is a terminal command but was typed into a Python console. Run it in a terminal from the repository folder, or in Spyder use the `%runfile` form (see [How to run a command](#how-to-run-a-command)). |
| Pressing F5 only prints the help text | No config was given; see [How to run a command](#how-to-run-a-command). |
| `... has N problem(s): - section.key: ...` | The named setting is invalid; the message says why. |
| `unknown setting (typo, or not supported ...)` | The key is misspelled or not a real setting. Compare with `config/pipeline/defaults.yaml`. |
| `Config key '...' is ignored: ...` | The setting exists in older configs but has no effect; you can delete it. |
| `is not valid YAML` | Usually inconsistent indentation or an unclosed quote. Windows paths are safest in single quotes. |
| `No .tif files found` | Check `paths.data_folder`. |
| `Dye analysis is enabled but no file names contain 'C2'` | Set `dye_channel_pattern` to the text that identifies your dye images. |
| The setup windows don't appear on a re-run | A saved setup is being reused; add `--fresh` (or `--traps` / `--thresholds` for parts of it). |
| Windows are too small on a high-resolution screen | Raise `workflow_settings.window_scale_factor` (e.g. 1.5) in `config/pipeline/defaults.yaml`. |
| The computer becomes sluggish | Lower `workflow_settings.n_workers` in your config. |
| A faint cell is barely captured in the threshold window | Press `F` for more smoothing, then lower the threshold (stay above ~3 sigma). |
| The mask includes background noise | Raise the threshold, or press `F` to reduce smoothing if it is high. |
| The protrusion mask reaches the left edge of the box | The protrusion is longer than the trap box, so its true length can't be measured; tracking stops after 3 frames at the edge. Draw a wider ROI (`--fresh`). |
| `Entry not confirmed for this trap` in the log | No valid protrusion was found for 3 frames in a row, so rupture detection is off for that trap. Watch its tracking movie. If the protrusion is tracked fine but longer than 0.9 × `channel_length_um` (36 µm by default), check `scale_factor`: `--check` shows the file's pixel size next to it. |
| A faint cell's length still flickers | Raise `membrane_temporal_window` (masks from the median of more frames) in `config/pipeline/defaults.yaml`, or try `--tip-tracking kymograph`. |
| A tracking movie won't play | Open it in VLC, which plays MJPG `.avi` files on any system. |

---

## 9. Reference

### 9.1 All commands

The asymmetric config is used as the example; swap in `config/config_symmetric.yaml` for the
symmetric microscope.

**Analyse**

| To | Run |
|---|---|
| Analyse all new experiments (asymmetric) | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch" --wdir` |
| Analyse all new experiments (symmetric) | Terminal: `python run_experiment.py config/config_symmetric.yaml --batch`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_symmetric.yaml --batch" --wdir` |
| Check everything first (no windows, writes nothing) | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --check`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --check" --wdir` |
| Analyse a folder that isn't listed in the config | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch E:/Data/MFAE/Aspiration`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch E:/Data/MFAE/Aspiration" --wdir` |
| Only experiments whose name contains a text | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4" --wdir` |
| One experiment, by its folder (or `.czi` file) | Terminal: `python run_experiment.py config/config_asymmetric.yaml --data-folder M:/tnw/bn/gk/NN/2_Data-Analysis/MFAE/Asymmetric_Efield/5ms_100V/260114_MDAMB231_WT_Chip1_Experiment4-1100Pa-100V-5ms-frame10`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --data-folder M:/tnw/bn/gk/NN/2_Data-Analysis/MFAE/Asymmetric_Efield/5ms_100V/260114_MDAMB231_WT_Chip1_Experiment4-1100Pa-100V-5ms-frame10" --wdir` |
| Analyse with the kymograph tip tracker (this run only) | Terminal: `python run_experiment.py config/config_symmetric.yaml --batch --redo --tip-tracking kymograph`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_symmetric.yaml --batch --redo --tip-tracking kymograph" --wdir` |
| Review the movies and tag the cells (no config or raw data needed) | Terminal: `python run_experiment.py --review --only Experiment4`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--review --only Experiment4" --wdir` |
| Review and tag every analysed experiment | Terminal: `python run_experiment.py --review`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--review" --wdir` |

**Redo:** see [Redoing an analysis](#5-redoing-an-analysis). **Pool:** see
[Pooling experiments](#6-pooling-experiments-bulk-analysis).

**Settings, new setups, help**

| To | Run |
|---|---|
| Show every setting a run uses, and where it comes from | Terminal: `python run_experiment.py config/config_asymmetric.yaml --batch --only Experiment4 --show-config`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "config/config_asymmetric.yaml --batch --only Experiment4 --show-config" --wdir` |
| New config for data recorded with other settings | Terminal: `python run_experiment.py --init-config config/my_setup.yaml --data-folder D:/MFAE/260128_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-1ms-frame10`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--init-config config/my_setup.yaml --data-folder D:/MFAE/260128_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-1ms-frame10" --wdir` |
| See how a `.czi` file is organised (channels, frames) | Terminal: `python tools/czi_info.py D:/MFAE/261119_MDAMB231_LifeAct_Chip1_Experiment2-1100Pa-100V-1ms-frame304.czi`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/tools/czi_info.py --args "D:/MFAE/261119_MDAMB231_LifeAct_Chip1_Experiment2-1100Pa-100V-1ms-frame304.czi" --wdir` |
| List all options | Terminal: `python run_experiment.py --help`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--help" --wdir` |

### 9.2 Command-line options

| Option | What it does |
|---|---|
| `--batch [FOLDER ...]` | Analyse every experiment in the config's folders (or the folders given) |
| `--check` | Validate config and images, then exit |
| `--only TEXT` | With `--batch`: only experiments whose name contains TEXT |
| `--redo` | With `--batch`: also analyse experiments that already have results |
| `--fresh` | Ignore the saved trap setup and redo the setup windows |
| `--traps N[,N...]` | Redo the pipette/threshold setup of only these traps, keep the rest |
| `--thresholds` | Redo only the threshold windows (all saved traps, or `--traps`); boxes and entrances kept |
| `--tip-tracking mask\|kymograph` | How the protrusion tip is found, for this run only (the log line `Protrusion tip: ...` shows which was used) |
| `--data-folder PATH` | Use this image folder (or `.czi` file) instead of the one in the config |
| `--experiment-id NAME` | Name of the results folder (default: the data folder's name) |
| `--setup NAME` | With `--batch`: name of the setup results folder |
| `--output-dir PATH` | Write results somewhere other than `Output/` |
| `--show-config` | Print every setting the run would use, and which file set it |
| `--init-config FILE` | Create a new config from a template in `config/pipeline/` (or `--from OTHER.yaml`) |
| `--review` | Watch the tracking movies and tag each trap's cell (all analysed experiments; narrow with `--only TEXT` or `--output-dir`); `--traps N[,N...]` for single traps (see [Tagging the cells](#tagging-the-cells-review)) |
| `--export-traps N[,N...]\|all` | Developer export for this run: these traps' images to `Run_Info/Trap_images/` (see [For developers](#10-for-developers)) |
| `--debug` | Show detailed log messages |
| `--extras` | Bulk analysis: also draw the figures outside the [central questions](#the-central-questions) |
| `--compare-only` | Bulk analysis: only [compare the setups](#comparing-setups) from their latest runs |

### 9.3 Configs and settings

Settings live in two kinds of file that **never share a setting**:

| File | Contains | Who edits it |
|---|---|---|
| Your configs in `config/` (`config_asymmetric.yaml`, `config_symmetric.yaml`, and any made from the templates) | The user settings below | You |
| `config/pipeline/defaults.yaml` | Pipeline settings: image processing, detection, fitting, figures. The same for everyone | Developers only |

A user config holds these sections, and nothing else:

| Section | Settings |
|---|---|
| Experiment type | `experiment_type: ep` (electroporation) or `asp` (aspiration only); must agree with the name (`asp` needs `0V`) |
| Experiment | data folder(s), experiment name, microscope scale (`scale_factor`, µm per pixel), pressure, frame interval, max traps |
| Analyses (True / False) | dye uptake, actin, rupture detection, length smoothing, outlier rejection, viscoelastic fitting, kymographs; plus the channel names |
| Interactive setup | which frame is shown during setup, starting trap-box size |
| Computer | number of CPU cores |

Every one of these must be present. The pipeline refuses to start if a user config is missing a
user setting or contains a pipeline setting (a typo also ends up here), or if
`config/pipeline/defaults.yaml` contains a user setting.

- **To see exactly what a run will use**, add `--show-config`. Every value that doesn't come from
  `config/pipeline/defaults.yaml` is marked with where it came from.
- **Every run saves its complete settings** to `Run_Info/effective_config.yaml`. That file is a
  *full config* (it lists every setting and has no `experiment_type`), so you can rerun an old
  analysis with exactly the same settings even after the defaults have changed. Old full-length
  config files work the same way.

**A new config, for data recorded with other settings** (another objective, pressure or channel
order):

Terminal (Windows, macOS, Linux; built-in terminal of VS Code, PyCharm, ...):

```bash
python run_experiment.py --init-config config/my_setup.yaml --data-folder D:/MFAE/260128_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-1ms-frame10
```

Spyder (IPython console):

```
%runfile C:/GitHub/MFAE_Analysis/run_experiment.py --args "--init-config config/my_setup.yaml --data-folder D:/MFAE/260128_MDAMB231_WT_Chip1_Experiment3-1100Pa-100V-1ms-frame10" --wdir
```

This copies `config/pipeline/template_tiff.yaml` (or `template_czi.yaml` when `--data-folder` is a
`.czi` file) into `config/`, with the data folder filled in. The experiment name defaults to the
folder's (or file's) name, and `experiment_type` is set from its voltage. To start from one of your
own configs instead, add `--from config/<your config>.yaml`. Then open the file and check the
values, in particular `scale_factor` and the channel settings. Because `--data-folder` overrides
the config, one config can serve a whole series of experiments recorded with the same settings.

### 9.4 .czi files

The pipeline reads Zeiss `.czi` files directly (`config/config_symmetric.yaml`, or a config made
from `template_czi.yaml`). The experiment name is the file name without `.czi`, so name the file by
the [naming rule](#7-naming-experiments). A CZI config differs from a TIFF one in two places:

```yaml
paths:
  image_format: czi          # tiff for a folder of exported .tif files
  data_folder: 'D:\MFAE'    # the .czi file, or its folder

dye_uptake_parameters:
  membrane_channel_number: 2 # channel numbers as Fiji shows them (dye first)
  dye_channel_number: 1
actin_parameters:
  channel_number: 2
```

Channels are chosen by number because the order in the CZI file (dye = 1, membrane = 2) is not the
order of the exported TIFFs (`C1` = membrane). TIFF configs use name patterns instead; each
format's settings are refused in the other, so a TIFF config can't be applied to a CZI by mistake.

Frame numbers count from 1, as in Zen and Fiji, so `frame10` is the 10th frame. Frame times are
read from the file when it stores them; otherwise `frame_interval` is used. `--check` shows which,
the channel names, and the file's pixel size next to `scale_factor`. Only single-position,
single-plane time-lapses are supported. To see how a CZI file is organised, use `tools/czi_info.py`
(see [All commands](#91-all-commands)).

### 9.5 How the masks and the length are measured

All settings named here are in `config/pipeline/defaults.yaml` under `image_processing`, unless
stated otherwise.

#### How the masks are made

The membrane channel is used only to build two masks per frame: the **protrusion** and the
**cell body**. Because no intensity is measured from it, it is enhanced to make the cell outline
clear and consistent from frame to frame:

1. Each frame is replaced by the pixel-wise median of itself and its neighbours, so noise at the
   threshold doesn't make the tip jitter or a faint protrusion flicker in and out
   (`membrane_temporal_window`, 1 = off). The image is then smoothed (1 px across the channel;
   along the channel by the per-trap faint-cell level).
2. In every frame, the background level and its noise are measured from the background peak of
   the histogram.
3. Each pixel becomes "noise units above background", so one threshold means the same thing in
   every frame, regardless of bleaching, exposure, or a very bright protrusion tip.
4. A pixel must also be at least 30 % as bright (above background) as the brightest signal across
   the channel in its column (`membrane_relative_level`, 0 = off). Around a bright cell the
   out-of-focus halo is well above the noise but only 10–20 % of the cell's brightness, so without
   this the masks are wider and blobbier than the cell. Only 2 px either side along the channel
   count, so the dim shaft next to a bright spot in the protrusion is kept.
5. Dim and fading cells: the mask also grows from the thresholded cell, and from the cell's mask
   in the previous frame, into touching pixels down to 35 % of the threshold
   (`membrane_hysteresis`, 0 = off; never below `membrane_hysteresis_min_snr` = 4 noise units).
   Grown pixels must reach half the local cell signal, so a bright cell's edge doesn't move, and
   growth needs a seed of at least `min_area_threshold` pixels, so noise in an empty channel
   isn't picked up. A cell that bleaches below the threshold chosen on an early frame, or a dim
   tip, therefore stays in the mask.
6. After thresholding, background enclosed by the cell is filled in (membrane stains are brightest
   at the rim, which would otherwise give ring-shaped masks), and small specks are removed.
7. If the protrusion mask runs on to the edge of the box through faint signal ahead of the tip
   (out-of-focus light or debris in the channel), it is cut where the signal along the channel
   stays below 40 % of the protrusion's own level (`protrusion_leak_fraction`). Masks that end
   inside the box are never cut.
8. The body is the largest blob at the entrance (specks there are ignored). With a faint cell the
   medium next to the trap, or a passing cell, can join the body in single frames; a body mask more
   than 1.3× as large as the body in the frames around it keeps only the part within 3 px of that
   body (`body_temporal_check`, `False` = off).

**Dye and actin intensities are always measured on the raw pixels.** They only borrow the masks;
this also holds when actin is imaged in the same channel as the membrane.

The enhancement settings are `membrane_enhancement`, `membrane_denoise_sigma`,
`membrane_denoise_sigma_along`, `membrane_temporal_window`, `membrane_snr_full_scale`,
`membrane_fill_holes`, `membrane_max_hole_fraction`, `membrane_relative_level`,
`membrane_hysteresis` and `membrane_hysteresis_min_snr`. Set
`membrane_enhancement: False` to return to the older CLAHE-based segmentation; thresholds picked in
one mode are not comparable with the other.

#### Where the tip is (protrusion length)

There are two ways to find the tip, set by `tip_tracking` (or `--tip-tracking` for one run). In
both, *when* a cell is there (entry, exit, a new cell arriving) is decided from the masks, and
areas and shape come from the masks.

**`mask` (default): from each frame's mask.** The tip is placed on the protrusion's centre-line
profile, where the intensity drops to 25 % of the way from the channel background ahead of the tip
to the protrusion just inside it (`tip_level_fraction`; lower follows dimmer tips). If the profile
is still above that level 15 px beyond the mask edge (signal in the channel, not the tip), or the
contrast is too low, the mask edge is used instead (`max_tip_refinement_px`).

**`kymograph`: followed through time.** The membrane profile along the channel centre line is
followed through time, as you would read the edge on the kymograph. In every frame each position
gets a score for looking like the protrusion's outer edge (protrusion signal on the entrance side,
nothing left on the channel side, judged in noise units so a faint far end counts and an internal
step next to it does not), and the tip path through all frames is the one with the best total
score, with a penalty for jumping between frames (`tip_jump_cost`). A wrong edge in single frames
or short runs can't pull the path away; bright edges are followed however fast they move. Where a
faint far end drops below the threshold the mask gets shorter, but the tracked length does not.
Where the protrusion end is clearly above the mask threshold (at least 1.5×), the tip is placed
where the centre-line profile drops to that threshold, so it sits on the mask edge. The tracker
only moves the tip inside the analysed cell, tracked over that cell's frames alone. The trace CSV
also has the mask-based length (`Protrusion_Length_mask_um`) for comparison.

**Length spikes (faint cells).** With a faint cell the tip can jump for a frame or two onto faint
signal ahead of it, or lose the faint far end of the protrusion. Each frame's length is compared
with the median of the 7 frames around it; a frame that is at least 2 µm and 3 robust standard
deviations away is replaced by that median. Runs of up to 3 frames count as spikes; anything that
lasts longer (slip, a new cell, real growth) is kept, at its exact frame. This runs before entry
and exit detection, so a spike can't end tracking. The trace CSV keeps the measured value
(`Protrusion_Length_raw_um`) and marks the replaced frames (`Spike_Removed`). Settings, under
`rupture_detection`: `spike_filter_window` (0 = off), `spike_filter_min_jump_um`,
`spike_filter_n_mad`.

**When a cell ends** (see [Several cells in one trap](#4-checking-the-results)): the settings are
`rupture_detection.exit_at_roi_edge_frames` (tip at the box edge) and
`rupture_detection.cell_change_drop_ratio` (length drop that means a new cell).

#### Figures and movies

- One PDF per trap in addition to the multipanel PDFs: `plotting_parameters.save_individual_trap_plots: True`;
  panels per row: `plotting_parameters.multipanel_columns`.
- Tracking movies: `workflow_settings.save_tracking_movies` (on by default), frame rate and size
  `workflow_settings.tracking_movie_fps` and `tracking_movie_width_px`.

---

## 10. For developers

```bash
pip install -r requirements-dev.txt
```

```bash
pytest
```

The tests use synthetic data and need no microscope images; they also run on GitHub Actions for
every push (`.github/workflows/tests.yml`).

The code is one package, `mfae/`, with a sub-package per step. The two scripts in the project
folder only start it (`mfae.cli.main` and `mfae.bulk.run.main`). Optionally, `pip install -e .`
adds the same two commands, `mfae-experiment` and `mfae-bulk`, usable from any folder.

| Module | Role |
|---|---|
| `mfae/pipeline.py` | One experiment: setup, parallel per-trap workers, export (`MFAAnalysis`, `static_parallel_worker`) |
| `mfae/cli.py` | Command line of `run_experiment.py` (`--check`, `--init-config`, `--show-config`) |
| `mfae/batch.py` | `--batch`: find every experiment under a setup folder, setups first, then analyses |
| `mfae/paths.py` | Project, `config/` and default `Output/` folders |
| `mfae/config/schema.py` | Config validation (pydantic); every allowed setting is defined here |
| `mfae/config/loader.py` | Combining `config/pipeline/defaults.yaml` with a user config (`USER_KEYS` lists the user settings) |
| `mfae/config/naming.py` | The experiment-name rule (pulse settings, bulk condition groups) |
| `mfae/files/readers.py` | Finding images (.tif / .czi), channel matching, timestamps |
| `mfae/files/output_layout.py` | Folder layout and file names of the results (bulk readers use it too) |
| `mfae/files/trap_export.py` | Developer export of trap images (`--export-traps`) |
| `mfae/files/annotations.py`, `mfae/review.py` | Cell tags (`Run_Info/cell_annotations.csv`) and the `--review` window |
| `mfae/imaging/trap_rois.py` | Interactive rotation, ROI and trap selection, cropping |
| `mfae/membrane/detection.py` | Masks, protrusion length, cells per trap, entry/exit and rupture detection, threshold windows |
| `mfae/membrane/kymo_tip.py` | Tip tracking on the kymograph (`tip_tracking: kymograph`) |
| `mfae/membrane/kymograph.py`, `tracking_movie.py` | Membrane kymographs and per-trap tracking movies |
| `mfae/quantification/dye_uptake.py`, `actin.py` | Dye and actin channels, measured in the membrane masks (dye: tip, protrusion, body pole, body; onset and half rise) |
| `mfae/quantification/dye_movie.py` | The dye movie (dye image, per-pixel uptake map, region traces) |
| `mfae/mechanics/models.py`, `fitting.py` | Channel geometry and flow, viscoelastic models, fitting |
| `mfae/plotting/figures.py`, `multipanel.py` | Per-experiment figures (single-trap and all-trap) |
| `mfae/utils.py` | Shared helpers, including the membrane enhancement and mask generation |
| `mfae/bulk/` | Pooling experiments: `run.py` (pipeline), `loader.py`, `mechanics.py`, `layout.py`, `figure_data.py`, `plots/` (`plots/dye_regions.py`: dye timing per region; `plots/cell_shape.py`: cell size and solidity; `plots/visco_panels.py`: pre-pulse viscoelastic fit per cell) |

Import modules by their package path (`from mfae.membrane import detection`); the scripts and
tests put the project folder on the path. To change where results are written, edit
`mfae/files/output_layout.py` only; the pipeline and the bulk analysis both read it. The bulk
result layout is defined in `mfae/bulk/layout.py`.

**Exporting trap images to work on a dataset elsewhere.** A raw `.czi` is often too large to
share. The developer export writes each chosen trap's frames exactly as the analysis works on them
(rotated, cropped to the trap box, original bit depth, lossless), together with the trap's setup
(entrance, thresholds, smoothing), the frame times and the pixel size, to
`Run_Info/Trap_images/Trap_XX_images.npz`: about 4 MB per trap for the membrane channel, plus the
dye and actin channels when those analyses are on. It is off by default.

| To | Do |
|---|---|
| Export for one run | Add `--export-traps 1,5,6` (or `--export-traps all`) to the command |
| Export for every run | In `config/pipeline/defaults.yaml`, under `workflow_settings`: `export_trap_images: True`, and `export_trap_images_traps: [1, 5, 6]` (`[]` = every analysed trap) |
| Export from an experiment that was already analysed, without analysing again | Terminal: `python tools/export_trap_stacks.py Experiment5 --traps 1,5,6`<br>Spyder: `%runfile C:/GitHub/MFAE_Analysis/tools/export_trap_stacks.py --args "Experiment5 --traps 1,5,6" --wdir` |

The file is written before the detection runs, so it exists even when the detection fails for that
trap. The log says when the export is on. Read a file back with
`arrays, meta = mfae.files.trap_export.read(path)`: `arrays["membrane"]` is (frames, height, width),
and `meta` holds the setup and settings needed to rerun the detection on it.

When you add a config setting, define it in `mfae/config/schema.py` (unknown keys are rejected, so
typos can't be silently ignored). Then decide who owns it: a pipeline setting goes, with its value
and an explanation, in `config/pipeline/defaults.yaml`; a user setting goes in `USER_KEYS` in
`mfae/config/loader.py` and in every user config: the two templates in `config/pipeline/` and
`config/config_asymmetric.yaml`, `config/config_symmetric.yaml`.
