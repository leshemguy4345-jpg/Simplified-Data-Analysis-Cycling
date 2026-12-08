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

- 5 s **Bad gear** windows immediately before confirmed shifts
- 5 s **Happy gear** windows immediately before protocol grade changes
- Summary across event-level window means and downloadable event tables

## Removed from the UI

- Shift predictor ranking / AUC / transfer
- Wheel-size simulation
- Candidate invariant/normalized-variable displays

Default protocol pre-roll is 0.0 s. Default cassette is the editable straight block.
