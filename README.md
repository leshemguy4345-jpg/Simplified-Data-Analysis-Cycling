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
The main graph can overlay two selected variables at once using independent left and right Y-axes. In multi-file comparison, both selected variables can be overlaid across conditions.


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
- In the Graph and Compare traces views, choose any combination of the nine core variables for export, independent of the two variables currently shown on the web graph.
- Export either the current selected/zoomed section or the whole protocol trial.
- CSV downloads contain the exact graph rows plus time, grade, stage, phase, and every selected variable.
- Excel downloads contain the same data on a `Graph Data` sheet plus native Excel charts on a `Charts` sheet.
- Excel creates one chart per selected variable so variables with very different units and scales remain readable. Multi-file Excel charts show one series per condition.
- CSV files cannot contain embedded charts, so use the Excel download when you want a workbook with charts already created.


### Excel graph export
Excel downloads reproduce the website graph style: selected variables are paired into dual-axis charts, with a solid primary-axis line, dashed secondary-axis line, grade labels in protocol order, and the same padded Y-axis limits used on the website. If more than two variables are selected, additional dual-axis charts are created in pairs so every selected variable remains readable.
