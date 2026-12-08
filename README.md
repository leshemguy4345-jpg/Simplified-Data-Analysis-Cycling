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
- Move the cursor anywhere horizontally across the main graph. A vertical guide snaps to the nearest recorded sample, and the tooltip shows elapsed time, grade, stage, and both selected variable values together. The cursor does not need to touch a plotted line.
- Drag horizontally across the graph to select a section. The app calculates mean, SD, minimum, maximum, and valid sample count for all nine core variables in that selected section.
- A second graph automatically displays the selected section zoomed in, with the same hover readout.
- The multi-file comparison supports the same horizontal section selection, with averages summarized separately for each condition.
- Double-click the overview graph to clear the selected section.
