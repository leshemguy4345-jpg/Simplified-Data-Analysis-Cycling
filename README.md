# Cycling FIT Lab Simple

A simplified Streamlit version of Cycling FIT Lab focused on core cycling biomechanics and gearing.

## Included variables

- Graphs show vertical grade-change markers using the actual/refined stage-transition times, so hand-entered early/late grade changes are visible.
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
- **Sad gear** windows: for each distinct shift decision, search up to 7 s before the first shift and select the cadence-extreme contiguous 3 s window (lowest cadence during increasing grade, highest cadence during decreasing grade). The search is clipped at the current stage start and never crosses a previous shift. Each cluster is anchored to its first shift and lasts 5 s; follow-up shifts inside that fixed window are grouped and do not create another Sad event. Inside the selected 3 s Sad window, a 1 s **trigger cadence** is identified using the same phase-specific extreme criterion.
- 5-second **Happy gear** windows: mean of each variable during the 5 s immediately before every scheduled protocol stage boundary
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
- Crank angular velocity (rad/s) is available as an export graph variable in addition to the simplified app's core display variables.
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
- The Raw data tab now includes **Sad gear window**, **Sad trigger cadence**, **Happy gear window**, and **Gear window classification** audit columns. Happy-window samples are green, Sad-window samples are light red, and the 1 s trigger cadence is darker red on screen and in the highlighted Excel download. If windows overlap, Sad/trigger highlighting takes precedence while all flags remain visible.


## Current Sad/Happy gear definitions
- **Happy gear** = the final 5 seconds before each scheduled stage boundary on the fixed protocol clock. With 60-second stages, the windows are 55-60, 115-120, 175-180 s, etc.
- **Sad gear** = the cadence-extreme 3-second interval found within up to 7 seconds before the first qualifying shift of a cluster. Increasing grade uses the lowest-cadence 3 s before an Easier shift; decreasing grade uses the highest-cadence 3 s before a Harder shift. The search does not cross the stage boundary or a previous shift. **Trigger cadence** is the most extreme 1-second cadence inside that selected 3-second Sad window.
- Each gear-search cluster starts at its first shift and spans the next 5 seconds. Any additional shift inside that fixed window belongs to the same cluster and does not create another Sad event.
- Sad and Happy counts are intentionally allowed to differ because there is one Happy window per scheduled grade transition but there may be zero, one, or multiple qualifying shifts in a stage.
- Raw-data red/green audit highlighting uses these exact 3 s Sad and 5 s Happy windows.
- Single-file analysis can be viewed as Increasing grade, Decreasing grade, or Whole trial, and all three sections can be downloaded together.

### Multi-file crank comparison Excel download
The comparison export creates a workbook organized for crank-length analysis. The first visible sheet compares all entered crank conditions variable-by-variable. Additional visible sheets are named for each entered crank length (for example `135`, `155`, and `175`) and contain the requested two-variable dual-axis graphs. Grade (%) is the default X-axis on both the comparison and individual crank sheets.

Downloaded Y-axis limits are rounded for readability and shared across crank lengths. The multi-crank comparison determines the range for each variable once, and the 135/155/175 sheets reuse those exact limits. Cadence, power, speed, and similar larger-scale variables use whole-number axis labels. Gear ratio, crank torque, crank angular velocity, pedal path velocity, and cyclic velocity use one decimal place. This keeps every crank-length graph on the same visual scale as the comparison sheet.

### Sad vs Happy gear analysis
Happy and Sad are summarized as separate collections of windows within the selected phase. Happy contributes one scheduled 5 s steady-state window per grade transition. Sad contributes one cadence-selected window for each distinct shift decision in the expected direction. Isolated shifts use a 3 s Sad interval selected within up to 7 s before the shift. If a follow-up shift occurs strictly less than 7 s after the first shift, the decision is treated as a cluster and uses a 1 s Sad interval selected within the 3 s before the first shift.
### Happy and Sad gear timing
Happy gear uses the fixed protocol clock. For the default 60-second stages the windows are 55-60, 115-120, 175-180 s, and so on, even if a manually entered grade change is detected a few seconds late or early in the FIT file.

For an isolated shift, Sad gear searches up to 7 seconds before the shift. During increasing grade it selects the contiguous 3 s with the lowest mean cadence before an Easier shift; during decreasing grade it selects the contiguous 3 s with the highest mean cadence before a Harder shift. If another shift follows strictly less than 7 seconds after the first shift, the shifts are treated as one cluster anchored to the first shift. For that clustered decision, the app searches only the 3 seconds before the first shift and selects the most extreme contiguous 1-second cadence interval. The lookback is clipped at the current stage start and at the previous shift, so it never reaches into the prior grade state or prior gear state.


## Stateful drivetrain matching

Matched front/rear gear labels are inferred as a sequence rather than independently sample-by-sample. The matcher prioritizes the calculated speed/cadence gear ratio, mildly favors sensible cassette positions, and constrains front-chainring progression to realistic protocol behavior: larger to smaller rings as grade increases, then smaller to larger rings as grade decreases. A rider whose ratios indicate a lower starting gear can follow a medium-small-medium pattern without being forced onto the largest ring. This improves `gear_from` / `gear_to` plausibility, but front-chainring identity remains inferred because FIT speed and cadence do not directly report chainring position.

### Front-chainring inference and shift labels
The FIT file does not directly identify the front chainring, so front/rear gear combinations are inferred from speed, cadence, the entered drivetrain, and protocol phase. The matcher keeps the front-ring path monotonic through each half of the protocol. The robust shift detector also preserves the locally inferred chainring state when displaying `gear_from` and `gear_to`, preventing near-equivalent ratios from another part of the ride from creating implausible apparent front-ring reversals.

- Added optional automatic per-file FIT grade-channel lag correction for stage boundaries. It estimates the median detected response delay, preserves relative early/late transitions, and can be disabled to restore the previous boundary behavior.

### Sad gear decision rules
Sad gear uses two decision types. For an isolated qualifying shift, the app searches up to 7 seconds before the shift and selects the contiguous 3-second interval with the lowest mean cadence during increasing grade or highest mean cadence during decreasing grade. If a follow-up shift occurs strictly less than 7 seconds after the first shift, the shifts are treated as one cluster anchored to the first shift; the app searches the 3 seconds before that first shift and selects the most extreme contiguous 1-second cadence interval. The search does not cross the current stage start or a previous shift.

### Excel audit notes and crank sheets
Excel workbooks include an **Analysis Notes** worksheet explaining the analysis definitions and equations, including Happy/Sad gear, trigger cadence, calculated and matched gear ratios, grade detection, automatic FIT-grade delay correction, and raw-data highlighting. Multi-crank workbooks use crank length as the comparison-chart legend. Each individual crank sheet includes the crank length in chart titles and a highlighted raw-data audit table to the right of the charts with time, grade, cadence, crank torque, matched gear ratio, and Sad/Happy classifications.

### Excel grade-change labels
Exported Excel charts show crank length in the chart title when crank metadata are available. Vertical grade-change rules include the actual elapsed transition time at the bottom of each rule. In multi-crank comparison charts, the shared boundary label reports the transition time for each crank condition.

### Focused multi-file Sad/Happy Excel comparison
The multi-file Sad vs Happy section includes a single comparison workbook with Increasing grade, Decreasing grade, and Whole trial sheets. Each sheet focuses on Power, Cadence, Crank torque, Crank angular velocity, and Tangential pedal force, with rows grouped by variable and ordered by crank length for direct comparison across crank conditions.
