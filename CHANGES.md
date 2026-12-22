## Core variable order and crank angular velocity
- Added **Crank angular velocity (rad/s)** to the core Sad/Happy summary variables.
- Reordered the core variables to begin with **Power, Cadence, Crank torque, Crank angular velocity**, followed by the remaining biomechanics, gearing, and speed variables.
- The same order now propagates through summary tables, section statistics, raw-data core columns, and graph/export selectors.

## Sad trigger cadence update

- Sad gear now searches up to **7 seconds before the first shift of a 5-second shift cluster**.
- The lookback is clipped at the current grade-stage start and never crosses a previous shift.
- The Sad state remains the cadence-extreme contiguous **3-second window**: lowest mean cadence during increasing grade, highest mean cadence during decreasing grade.
- Added a **1-second trigger cadence** inside each selected 3-second Sad window, using the same phase-specific extreme criterion.
- Added trigger-window start/end and trigger cadence columns to Sad event exports.
- Raw-data audit now includes a **Sad trigger cadence** flag; trigger samples are shown darker red than the surrounding Sad window, including in the highlighted Excel raw-data download.
- Full regression suite: 113 tests passing.

## Fixed first-shift clustering + exact pre-shift Sad timing
- Gear-search clusters are now **anchored to the first visible shift sample** and last a fixed 5 seconds; a follow-up shift does not extend the cluster.
- A second shift inside that fixed 5-second cluster does **not** create or extend a Sad window.
- A later shift occurring after the first-shift + 5-second boundary can start a new Sad decision, even if it is close to the previous follow-up shift.
- Sad timing now uses the exact `elapsed_time_s` of the displayed `gear_shift` row, keeping the red raw-data highlight aligned with the shift checkbox the user sees.
- The Sad 3-second interval is still selected anywhere inside the 5 seconds before the first shift: lowest mean cadence during increasing grade, highest mean cadence during decreasing grade.

## Cadence-extreme Sad windows with 5-second shift clustering
- Sad gear now searches the **5 seconds before a distinct shift decision** and selects the contiguous **3-second interval with the lowest mean cadence during increasing grade** or **highest mean cadence during decreasing grade**.
- All Sad variables are averaged over that selected 3-second interval, not necessarily the final 3 seconds before the shift.
- Rapid follow-up shifts are now grouped again: if shifts are separated by **5 seconds or less**, they are treated as the same gear-search cluster and only the first shift can create a Sad event.
- Added Sad event audit fields for search-window timing, selected-window timing, shift-cluster size, grouped follow-up shifts, and the selected cadence mean.
- Updated raw-data highlighting so red rows match the newly selected cadence-extreme Sad intervals.

## 3-second Sad windows for every qualifying shift
- Changed Sad gear from 5 seconds to the final **3 seconds** before each qualifying shift.
- Happy gear remains the final **5 seconds** before each scheduled 60-second stage boundary.
- Removed 10-second Sad shift clustering from the analysis. Every qualifying Easier shift during increasing grade and every qualifying Harder shift during decreasing grade can create its own Sad window, even when shifts occur only a few seconds apart.
- Raw-data red highlighting now marks each separate 3-second Sad window.
- Updated single-file and multi-file summaries, downloads, captions, and filenames to reflect 3 s Sad / 5 s Happy definitions.
- Full regression suite: 104 tests passing.

## Grade-axis, folded, Sad/Happy, and highlighted raw-data downloads
- Added an Excel chart X-axis selector with **Grade (%)** as the default so downloaded charts can show the protocol grade sequence directly.
- Forced Excel grade-axis labels to use every category position, preserving visible 0 -> 6 -> 0 stage labels.
- Added CSV and Excel-with-chart downloads for single-file and multi-file Folded comparison graphs.
- Added formatted Excel downloads for Sad/Happy tables, with separate Summary, Sad gear events, and Happy gear events sheets for each phase scope.
- Added multi-file Sad and Happy event-table downloads in addition to the summary.
- Added sample-level Sad/Happy audit flags to Raw data. Happy samples are green and Sad samples red in the Streamlit raw table and highlighted Excel export.
- Full regression suite: 97 tests passing.

## Crank angular velocity on main graphs
- Added **Crank angular velocity (rad/s)** to the left- and right-axis variable dropdowns on the Single FIT main graph.
- Added the same option to the multi-file Compare traces graph.
- Angular velocity remains outside the simplified Sad/Happy summary variable set.
- Full regression suite remains passing.

## Custom paired Excel graph builder
- Replaced the flat "Variables to include" export selector with explicit Graph 1, Graph 2, etc. builders.
- Every export graph has independent left-axis and right-axis variable dropdowns.
- Added **Add graph** and **Remove last** controls so users can export multiple website-style dual-axis charts in one workbook.
- The same variable can be reused across graphs, enabling comparisons such as Matched gear ratio + Crank torque, Matched gear ratio + Cadence, and Matched gear ratio + Crank angular velocity.
- Added Crank angular velocity (rad/s) to export graph choices without expanding the simplified Sad/Happy summary variable set.
- CSV export includes the union of all variables used across requested graphs.
- Full regression suite: 92 tests passing.

## Website-style Excel graph export
- Excel charts now mirror the website dual-axis graph instead of creating one single-axis chart per variable.
- Selected variables are paired in order: first on the solid left axis, second on the dashed right axis.
- Excel Y-axis minimum and maximum use the exact same padded-axis rule as the website for the exported range.
- Grade-axis exports use sparse protocol-order grade labels.
- Multi-file exports reuse condition colors across the primary and secondary series.
- Extra selected variables create additional dual-axis charts in pairs.


## Persistent cursor readout
- The graph readout box is now visible continuously rather than appearing only during hover.
- It initializes with the first valid sample, updates with the vertical cursor guide, and retains the last inspected sample when the pointer leaves the chart.
- Applied to single-file, zoomed-section, and multi-file graphs.

# Simplified version

This is a separate simplified build of Cycling FIT Lab. The full research application remains unchanged.

## Kept

- Core biomechanics: cadence, power, crank torque, tangential pedal force, pedal path velocity, cyclic velocity, speed
- Calculated and matched gear ratio
- Robust gear-shift detection
- Current 13 x 60 s, 0 -> 6 -> 0% protocol and FIT-grade boundary alignment
- Single-file analysis
- 2-3 file comparison
- Folded increasing vs decreasing comparison

## Added

- 5 s **Sad gear** windows immediately before confirmed shifts
- 5 s **Happy gear** windows immediately before protocol grade changes
- Summary across event-level window means and downloadable event tables

## Removed from the UI

- Shift predictor ranking / AUC / transfer
- Wheel-size simulation
- Candidate invariant/normalized-variable displays

Default protocol pre-roll is 0.0 s. Default cassette is the editable straight block.
## Dual-variable graph overlay
- Main single-file graph now overlays two selected variables with independent left and right Y-axes.
- Solid line uses the left Y-axis; dashed line uses the right Y-axis.
- Multi-file trace comparison now supports the same two-variable overlay across conditions.
- Stage statistics are shown separately for the two selected comparison variables.
- Folded comparison remains single-variable for clarity.
- No calculation formulas changed. Full simplified test suite: 80 passed.


## Grade on graph X axes
- Single-file main graph now uses protocol grade labels on the X axis while preserving within-stage sample order.
- Stage-aligned multi-file graphs use the same 0 -> 6 -> 0 grade labels.
- Folded graphs now show grade (%) on the X axis.
- Dual-variable left/right Y-axis overlays are unchanged.
- Full simplified regression suite: 80 tests passing.

## Interactive cursor and section zoom
- Added nearest-sample hover readout to the single-file graph with time, grade, stage, and both selected variable values.
- Added horizontal drag selection for a section of the graph.
- Selected sections now report mean, SD, min, max, and valid sample count for every core variable.
- Added an automatically zoomed graph of the selected section with the same hover readout.
- Added the same section-selection and condition-specific averages to multi-file comparison.
- Folded graph tooltips now also include elapsed time.
- Full simplified regression suite: 83 tests passing.

## Sad gear terminology fix
- Renamed the remaining `Bad vs happy gear` tabs to `Sad vs happy gear` in both single-file and multi-file views.
- Updated all user-visible bad-gear wording in the latest interactive build while preserving the hover tooltip, range selection, zoomed graph, and section statistics.

## Cursor-follow vertical guide
- Added a vertical guide that snaps to the nearest recorded sample as the cursor moves horizontally across the graph.
- The cursor no longer needs to touch a plotted trace to inspect the data.
- The tooltip is tied to the sample selected by the vertical guide and reports time, grade, stage/condition, and both plotted variable values.
- Applied to both overview and zoomed dual-variable graphs, including multi-file comparison.

## Reliable cursor readout, section averages, and phase-specific Sad/Happy gear
- Reworked the cursor interaction to use Altair's nearest-X selection pattern without competing chart-selection reruns.
- Added a visible in-chart readout box tied to the vertical guide, showing time, grade, stage/condition, and both plotted variables.
- Replaced the conflicting chart-drag section selection with a reliable range slider directly below the graph.
- The selected range drives the zoomed graph plus mean, SD, min, max, and valid sample count for all core variables.
- Multi-file comparison uses the same range-based section workflow.
- Sad gear and Happy gear analyses are now available separately for Increasing grade, Decreasing grade, and Whole trial.
- User-visible wording remains Sad gear throughout.
- Full simplified regression suite: 85 tests passing.


## Selectable graph CSV and Excel chart exports
- Added variable selection for graph downloads, independent of the two variables displayed in the web overlay.
- Users can export any combination of cadence, power, crank torque, tangential pedal force, pedal path velocity, cyclic velocity, matched gear ratio, calculated gear ratio, and speed.
- Added export scope choice for the current selected section or the whole protocol trial.
- CSV export contains the exact underlying graph rows and all selected variables.
- Excel export contains a `Graph Data` sheet plus native Excel charts, one chart per selected variable.
- Multi-file Excel exports chart each selected variable with one series per condition.
- Added `xlsxwriter` as the workbook/chart export dependency.
- Full regression suite: 88 tests passing.


## Sad decision clusters + visible Excel grade axis
- Corrected Sad gear to represent the 5 s before the **first shift decision**, not the 5 s before every corrective shift.
- Confirmed shifts within 10 s of the first shift are grouped into one Sad decision.
- Added `Shifts in decision cluster`, `Additional shifts grouped`, and cluster timing fields to Sad event tables.
- Happy gear remains the final 5 s before each grade change.
- Replaced the single-file phase tabs with a Grade section selector: Increasing grade, Decreasing grade, or Whole trial.
- Added one Excel download containing all three phase summaries and event tables.
- Fixed Excel graph grade labels by allowing the chart to plot the hidden grade-axis helper column.
- Raw-data Sad/Happy highlighting now uses the corrected clustered Sad decisions.
- Full simplified regression suite: 100 tests passing.

## Crank comparison workbook export
- Multi-file Excel downloads now create one visible comparison sheet across all crank lengths plus one visible sheet per entered crank length.
- The comparison sheet uses one chart per selected variable with all crank conditions overlaid.
- Each crank-length sheet recreates the requested two-variable graph pairs with independent left/right Y-axes.
- Grade (%) remains the default Excel X-axis and uses the same protocol-order grade labels on the comparison and individual crank sheets.
- The supporting Graph Data sheet is hidden to keep the downloaded workbook focused on the charts.

## Paired Sad/Happy transition analysis
- Sad/Happy summaries are now paired by the same grade transition.
- Increasing-grade transitions use the first Easier shift in the new stage as Sad.
- Decreasing-grade transitions use the first Harder shift in the new stage as Sad.
- Later shifts in the same stage no longer create additional Sad events.
- Raw-data Sad/Happy highlighting now reflects the exact paired windows used in the summary.
- Added a Paired transitions count to the summary for auditability.

## Shared rounded Y-axes across crank comparison sheets
- Downloaded Excel graph Y-axis limits are now rounded to clean values.
- Cadence, power, speed, and other larger-scale variables use whole-number axis labels.
- Gear ratio, crank torque, crank angular velocity, pedal path velocity, and cyclic velocity use one decimal place.
- The full multi-crank comparison determines one shared Y-axis range for each variable.
- Every individual crank-length sheet reuses those exact comparison-axis limits, so 135, 155, and 175 mm graphs can be compared directly without scale changes.
- Full regression suite: 104 tests passing.

## Happy/Sad timing correction

- Happy gear is now anchored to the fixed protocol clock, not FIT-refined manual grade-change times. For a 60 s protocol the windows are 55-60, 115-120, 175-180 s, etc.
- Sad gear now supports multiple genuine shift decisions within the same stage.
- Increasing-grade Sad decisions use Easier shifts; decreasing-grade Sad decisions use Harder shifts.
- Additional shifts within 10 s of the first shift are grouped into the same decision. A later eligible shift after that 10 s window creates a new Sad event, even in the same stage.
- Sad and Happy event counts are intentionally allowed to differ.
- Raw-data red/green audit highlighting follows these exact updated windows.

- Improved matched drivetrain inference: front-chainring state is now matched across the whole protocol instead of independently at every sample. The inferred chainring can progress big -> medium -> small on increasing grade and reverse on decreasing grade, while lower-ratio riders can naturally use medium -> small -> medium. This reduces implausible front-chainring hopping in raw-data `gear_from` / `gear_to` labels.

## Local chainring-consistent shift labels
- Fixed a shift-labeling edge case where near-equivalent gear ratios seen on different chainrings could cause `gear_from` / `gear_to` to show an implausible front-chainring reversal.
- Stable gear labels are now chosen locally within each contiguous detected state, preserving the phase-aware chainring path inferred for that part of the trial.
- During increasing grade, displayed shift labels therefore cannot borrow a larger-chainring label from another part of the ride; the analogous protection applies during decreasing grade.

## Grade-change markers
- Added strong vertical grade-change markers to the main and zoomed single-file graphs.
- Each single-file marker is labeled with the exact/refined elapsed time of the transition.
- Comparison graphs now show grade-change markers too; stage-aligned comparisons expose each condition's exact transition times in the marker tooltip.

- Added vertical gray grade-change rules to native Excel charts (single-file and multi-crank exports). The rules are chart-bound and remain aligned when resized.

- Added optional automatic per-file FIT grade-channel lag correction for stage boundaries. It estimates the median detected response delay, preserves relative early/late transitions, and can be disabled to restore the previous boundary behavior.

## Sad-window and Excel audit update
- Tightened Sad gear decisions into two explicit cases:
  - isolated shift: search up to 7 s before the shift and select the cadence-extreme 3 s mean window;
  - shift cluster: if a follow-up shift occurs strictly less than 7 s after the first shift, search the 3 s before the first shift and select the cadence-extreme 1 s interval.
- Cluster windows are anchored to the first shift and are not extended by later shifts.
- Increasing grade uses lowest cadence; decreasing grade uses highest cadence.
- Sad event exports now identify the Sad window type and duration.
- Added an Analysis Notes worksheet to Excel exports documenting Happy/Sad definitions, trigger cadence, calculated and matched gear ratios, shift handling, grade detection, grade timing and FIT/trainer delay correction, mechanical calculations, highlighting, and interpretation cautions.
- Analysis Notes include per-file metadata when available, including crank length, wheel circumference, drivetrain setup, grade-delay correction, transition MAD, and refined-boundary count.
- Multi-crank comparison chart legends now use crank length only.
- Individual crank chart titles now include crank length.
- Each individual crank worksheet now includes, to the right of the charts, a highlighted raw-data audit table with time, grade, cadence, crank torque, matched gear ratio, and Sad/trigger/Happy flags.

- Excel chart titles now place crank length at the end of each individual-crank chart title.
- Fixed dual-axis Excel legends so the right-axis variable remains visible and the Grade change helper stays hidden.

## Excel chart crank headers and grade-change time labels
- Added crank length to exported chart titles. Individual crank charts end with the crank length (for example, `Matched gear ratio + Cadence (rpm) 135 mm`). Combined crank-comparison chart titles list the compared crank lengths.
- Added the actual elapsed grade-change time below every vertical grade-change rule in Excel charts.
- Combined crank charts show crank-specific grade-change times at each shared stage boundary.
- Grade-change time labels are chart-attached data labels, so they remain aligned when charts are moved or resized.

## Multi-file Sad/Happy crank comparison workbook
- Added one focused Excel download with three phase sheets: Increasing grade, Decreasing grade, and Whole trial.
- Comparison rows are limited to Power, Cadence, Crank torque, Crank angular velocity, and Tangential pedal force.
- Rows are ordered by variable first, then crank length, e.g. Power 135/155/175 followed by Cadence 135/155/175.
- Detailed per-phase Sad/Happy event CSV downloads remain available in the app.
