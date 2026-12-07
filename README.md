# Manipulator VLA project

I updated the collection and policy pipeline.
- The autonomous collector defaults to physical contact grasps and starts joint 5 at coordinate 0 with the π simulation offset. The existing task generator provides 15 distinct target pickup positions across five object tasks, with the other objects randomized as distractors. Kinematically assisted episodes are excluded from training export.
- The exporter produces LeRobot’s observation.images.agentview, observation.images.topview, six-value observation.state, six-value absolute-radian action, and task text. It now checks frame values, video frame counts, and FPS synchronization.
- The simulator feedback now reports its FPS. The manual recorder drains stale observations before capture and requires the video FPS to match the bridge.
See [dataset collection and export instructions](/D:/Naman_VLA/docs/VLA_DATASET.md) and [remote SmolVLA connection instructions](/D:/Naman_VLA/smolvla_feedback/README.md). Generate a 100-task suite, run the collector with --grasp-mode physical --limit 100, then export it with tools/export_lerobot_dataset.py. For your future server, run the policy adapter on the GPU host and start the local controller with --policy-url http://SERVER_IP:8781/predict; the README also covers an SSH tunnel option.

Validation: the scene XML parses, the 100-task manifest has 15 distinct pickup positions, and git diff --check passes. I could not run the MuJoCo collector or LeRobot exporter because this environment’s python.exe resolves to an unavailable Microsoft Store launcher. So physical pickup success still needs a one-episode run in your Python environment before collecting the full batch.

Run the commands below from the project root.

## Project layout

- `src/` contains the simulation bridge, bridge client, task generator, dataset
  recorder, and autonomous collector.
- `assets/` contains the MuJoCo scene, robot descriptions, dashboard, and other
  scene assets.
- `docs/` contains the bridge and dataset collection guides.
- `tools/` contains utilities for rebuilding or converting robot/scene assets.
- Generated demonstration runs are stored separately from the source code,
  including `vla_dataset_autonomous/`.

## Quick start

Install bridge dependencies and start the simulator:

```powershell
python -m pip install -r requirements-bridge.txt
python src/sim_bridge.py
```

The dashboard is served at `http://127.0.0.1:8765/`. For dataset collection,
see [docs/VLA_DATASET.md](docs/VLA_DATASET.md). For bridge details, see
[docs/BRIDGE.md](docs/BRIDGE.md).

The gripper uses the geometry from `Images/metal_2dof_gripper.urdf`, scaled
to 0.80×, with one actuated revolute joint and a mirrored revolute jaw. Its
motor range is −0.41 to 0 rad. Run `python tools/preview_parallel_gripper.py`
to watch its open/close motion, or select the gripper motor in the dashboard.
See [docs/GRIPPER_MODEL.md](docs/GRIPPER_MODEL.md) for its joint mapping and
the arm settling changes.
