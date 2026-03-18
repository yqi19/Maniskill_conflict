# first you should collect the demos

# --traj-name: base name for .h5/.json (e.g. pick_cube_blue.h5); omit for timestamp
python scripts/run_verb_color_shape_motion_planning.py --verb pick --color blue --shape cube --traj-name trajectory --obj-xy-range -0.1 0.1 -0.1 0.1 --only-count-success -n 100
python scripts/run_verb_color_shape_motion_planning.py --verb pull --color red --shape cube --traj-name trajectory --obj-xy-range -0.1 0.1 -0.1 0.1 --only-count-success -n 100

python -m mani_skill.trajectory.replay_trajectory \
  --traj-path demos/PickCubeColor-v1/motionplanning/trajectory.h5 \
  --save-traj \
  --save-traj-name pick_cube_blue_rgb \
  --obs-mode rgb

python -m mani_skill.trajectory.replay_trajectory \
  --traj-path demos/PullCubeColor-v1/motionplanning/trajectory.h5 \
  --save-traj \
  --save-traj-name pull_cube_red_rgb \
  --obs-mode rgb