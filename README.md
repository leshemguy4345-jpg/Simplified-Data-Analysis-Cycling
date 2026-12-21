# Cycling FIT Lab Simple

A simplified Streamlit version of Cycling FIT Lab focused on core cycling biomechanics and gearing.

## Included variables

- Cadence (rpm)
- Power (W)
- Crank torque (N*m)
- Effective tangential pedal force (N)
- Pedal path velocity (m/s)
- Cyclic velocity (m/s^2)
- Matched gear ratio
- Calculated gear ratio
- Speed (km/h)

## Included analyses

- Single FIT-file analysis
- Compare 2-3 FIT files
- Stage-aligned or elapsed-time file comparison
- Folded increasing vs decreasing grade comparison
- 5-second **Sad gear** windows: mean of each variable during the 5 s immediately before every confirmed gear shift
- 5-second **Happy gear** windows: mean of each variable during the 5 s immediately before every protocol grade change
- Sad/Happy summaries split into **Increasing grade**, **Decreasing grade**, and **Whole trial**
- Event-level and summary CSV downloads

The event windows are averaged event-by-event first. Summary means and SDs are then calculated across those event-level window means.

## Protocol defaults

- 13 stages x 60 s
- 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 0%
- 0 s recorded before protocol start by default
- FIT-grade boundary refinement on by default

## Default drivetrain

- Straight-block cassette, 16T through 28T
- 3x chainrings: 28 / 41 / 57
- Wheel circumference: 2075 mm

## Deliberately omitted from the UI

- Shift-predictor AUC/transfer analyses
- Wheel-size simulation
- Normalized torque / torque impulse
- Local/phase cadence-error candidate variables

These omitted variables may still be computed internally by the preserved calculation pipeline, but they are not shown or exported by this simplified app.

## Run locally

```bash
bash run_mac_linux.sh
```

## Deploy

Deploy `app.py` with Streamlit Community Cloud, using the repository root as the working directory.

## Graph overlay
The main graph can overlay two selected variables at once using independent left and right Y-axes. Crank angular velocity (rad/s) is now available on either main-graph axis alongside the core variables. In multi-file comparison, both selected variables can be overlaid across conditions.


### Graph X axis
The main ride graph shows the laboratory protocol grade on the X axis (0 -> 6 -> 0%) while preserving the point-by-point order within each stage. Stage-aligned multi-file and folded graphs also show grade (%) on the X axis.

### Interactive inspection and section averages
- Move the cursor anywhere horizontally across the main graph. A vertical guide snaps to the nearest recorded sample.
- A readout box inside the chart is always visible. It starts on the first valid sample, updates to the nearest sample as the cursor moves horizontally, and keeps the last inspected sample visible when the cursor leaves the chart. It shows elapsed time, grade, stage/condition, and both selected variable values.
- Use the range slider directly below the graph to cut the trial to a time section. This avoids conflicts between hover inspection and drag-selection interactions.
- The app immediately recalculates mean, SD, minimum, maximum, and valid sample count for all nine core variables in the selected section.
- A second graph automatically displays the selected section zoomed in, with the same vertical guide and readout.
- Multi-file comparison has the same reliable range selection and condition-specific section statistics.

### Graph downloads
- In the Graph and Compare traces views, build explicit export graphs rather than selecting one flat variable list.
- Each export graph has two dropdowns: a left-axis variable and a right-axis variable. Use **Add graph** to create Graph 2, Graph 3, and so on.
- The same variable can be reused across many graphs, for example Matched gear ratio + Crank torque, Matched gear ratio + Cadence, and Matched gear ratio + Crank angular velocity.
- Crank angular velocity (rad/s) is available as an export graph variable in addition to the simplified app's nine core display variables.
- Export either the current selected/zoomed section or the whole protocol trial.
- CSV downloads contain the exact graph rows plus time, grade, stage, phase, and the union of every variable used in the requested graphs.
- Excel downloads contain the same data on a `Graph Data` sheet plus one native dual-axis Excel chart for every requested graph on a `Charts` sheet.
- CSV files cannot contain embedded charts, so use the Excel download when you want a workbook with charts already created.

### Excel graph export
Excel downloads reproduce the website graph style for every requested pair: solid primary-axis line, dashed secondary-axis line, grade labels in protocol order, and the same padded Y-axis limits used on the website. Multi-file exports keep condition colors consistent across both axes.

### Audit and download improvements
- Excel graph downloads can use **Grade (%)** on the X-axis (default) or elapsed time. Grade mode preserves the 0 -> 6 -> 0 protocol sequence.
- Single-file and multi-file **Folded comparison** views now provide graph-data CSV downloads and Excel downloads containing the folded chart.
- Each Increasing grade, Decreasing grade, and Whole trial **Sad vs Happy** view can be downloaded as a formatted Excel workbook with separate Summary, Sad gear events, and Happy gear events sheets. Event-level CSV downloads remain available.
- The Raw data tab now includes **Sad gear window**, **Happy gear window**, and **Gear window classification** audit columns. Happy-window samples are highlighted green and Sad-window samples red on screen and in the highlighted Excel download. If a sample belongs to both windows, red row highlighting takes precedence while both flags remain TRUE.


## Sad/Happy decision-cluster correction and grade-axis export fix
- Sad gear now uses the 5 s immediately before the first shift in a rider decision cluster.
- Additional confirmed shifts within 10 s of that first shift are grouped into the same decision and do not create additional Sad windows.
- Sad event tables show how many corrective shifts were grouped into each decision.
- Happy gear remains the final 5 s before each grade change, the settled end of the current grade stage.
- Single-file Sad/Happy analysis now has a Grade section selector for Increasing grade, Decreasing grade, or Whole trial.
- A single Excel download can contain all three grade sections together.
- Excel graph exports explicitly include hidden grade-label helper data so the 0% -> 6% -> 0% grade labels are visible on the X-axis.
- Raw-data red/green audit highlighting follows the corrected decision-cluster Sad windows.

### Multi-file crank comparison Excel download
The comparison export creates a workbook organized for crank-length analysis. The first visible sheet compares all entered crank conditions variable-by-variable. Additional visible sheets are named for each entered crank length (for example `135`, `155`, and `175`) and contain the requested two-variable dual-axis graphs. Grade (%) is the default X-axis on both the comparison and individual crank sheets.

Downloaded Y-axis limits are rounded for readability and shared across crank lengths. The multi-crank comparison determines the range for each variable once, and the 135/155/175 sheets reuse those exact limits. Cadence, power, speed, and similar larger-scale variables use whole-number axis labels. Gear ratio, crank torque, crank angular velocity, pedal path velocity, and cyclic velocity use one decimal place. This keeps every crank-length graph on the same visual scale as the comparison sheet.

### Paired Sad vs Happy gear analysis
Sad and Happy windows are matched to the same protocol grade transition. Happy is the final 5 s before the transition. Sad is the final 5 s before the first expected-direction shift in the stage entered after that transition: Easier after an increasing-grade step and Harder after a decreasing-grade step. Later shifts in that stage are not additional Sad events. Phase-specific summaries therefore compare matched transitions rather than unrelated collections of shifts and stage ends.

### Happy and Sad gear timing

Happy gear is the final 5 seconds before each scheduled stage boundary on the fixed protocol clock. With the default 60-second stages, those windows are 55-60 s, 115-120 s, 175-180 s, and so on. FIT-refined manual grade-change timing does not move the Happy window.

Sad gear is the final 5 seconds before each distinct expected-direction shift decision. During increasing grade the expected direction is Easier; during decreasing grade it is Harder. Extra shifts occurring within 10 seconds of the first shift are treated as part of that same decision. A later eligible shift after the 10-second decision window creates another Sad event, even if it occurs in the same stage.
