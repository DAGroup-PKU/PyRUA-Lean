# Operating the simulated grippers

Task descriptions can quote a simulator's original CLI. Use the Python API below
for control and the agent's finish tool for submission. Read available observations
from this episode's cameras and robot state. On ManiSkill, check the measured pose
after lifting and repeat the same absolute target if the hand drifts.

Use the task card's arm and camera names. Read `s = robo.state()`. For an arm named
`a`, copy `pose = list(s.arms[a]["pose"])` and change only the required coordinates.
Use `robo.move([{"arm": a, "pose": pose}], profile="precision")` for small displacements.
Group simultaneous arm targets in one list. Submit successive waypoints in separate calls.
The grasp site is measured in world metres. Orientation uses fixed XYZ radians.
Image indexing is [row, column]. View calibration, when present, uses optical coordinates.

Check measured positions, finger openings and images after motion. Arrival does not establish
contact. One call can use multiple native steps. The image after motion can contain a subset
of cameras. Call `robo.capture()` before comparing multiple views. A missing image should
be recovered by capturing again, never by repeating the motion.

When the task is complete, use the agent's finish tool with status success and describe
the evidence. If the environment has ended, stop moving. The benchmark decides the verdict.
