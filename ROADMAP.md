1. (DONE) Make waypoint planning possible with code-based waypoint generation and observation space additions, rewarding when clearing waypoints
Observation space new elements planned:
- normalized cumulative angle change over the upcoming 2 waypoints of the route
- normalized cumulative angle change over the waypoints 3-5 of the route
- normalized cumulative angle change over the waypoints 5-10 of the route
- normalized attack angle on centerline (difference with the -y car axis representing frontal direction)
- normalized distance to first waypoint
2. Custom Architecture, with CNN and CNN-outputs + scalars plus history (RNN history or frame-stacking)
3. Make CNN pre-loadable in the custom architecture, trainable and verifiable offline with beams (partly done: `distill` can pair a beams-only teacher with a student that reads the BEV image - the teacher's channels are re-derived from the student's observation - but the custom architecture and pre-loading its CNN weights are still to do)
4. (Maybe) Invalid action masking
