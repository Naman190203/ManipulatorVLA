# VLA dataset collection

This project now records one self-contained raw episode per demonstration.
It is designed for high-quality VLA fine-tuning rather than only saving camera
videos.

## Required data

Every successful training sample needs:

- A natural-language instruction and stable task identifier.
- Synchronized `agentview.mp4` and `topview.mp4` RGB videos, plus a frame
  index that maps every video frame to the exact simulation timestamp.
- Robot proprioception: measured joint position and velocity.
- The action actually commanded at that frame. This bridge records absolute
  joint targets and also stores a frame-to-frame delta for model conversion.
- Six revolute coordinates in the fixed order `joint_1`, `joint_2`, `joint_3`,
  `joint_4`, `joint_5`, `gripper_motor_joint`. The final coordinate is the
  gripper motor angle; its mirrored revolute jaw is an internal constraint.
- Initial poses for every movable object, a reproducible random seed, scene
  name, camera names, and joint order.
- A terminal success label. Failed or interrupted demonstrations should be
  retained separately for debugging, not silently mixed into positive training.

The recorder writes these items in `episode.json`, `frames.jsonl`, one MP4 per
camera, and the dataset-level `index.jsonl`. Video avoids the file-count and
storage overhead of JPEG sequences; `frames.jsonl` remains the source of truth
for timestamps and actions.

## Generate diverse tasks

```powershell
python src/create_task_suite.py --episodes 100 --seed 42 --output dataset_tasks.json
```

The generator balances five plate-placement instructions and samples collision-
spaced positions for all movable balls and cubes. New manifests use schema 4
and identify the URDF-derived gripper. The shallow plate stays fixed because it
is a static part of the current scene. Target objects cycle through 15 source
poses spread across both tabletop axes; the other four objects are randomized
as separated distractors for every episode.

## Automatically collect varied pick demonstrations

The autonomous collector moves to the selected object, closes the gripper,
lifts it, and places it on the plate. It starts joint 5 at the same zero
coordinate/π physical offset as the bridge. Use `physical` grasp mode for data
intended for training; it relies on simulated contacts. `assist` mode attaches
the object kinematically for controller debugging and is refused by the
LeRobot exporter.

```powershell
python src/create_task_suite.py --episodes 100 --seed 42 --output dataset_tasks.json
python src/autonomous_vla_collector.py --tasks dataset_tasks.json --output vla_dataset_raw --limit 100 --grasp-mode physical
python tools/export_lerobot_dataset.py --raw vla_dataset_raw --output vla_dataset_lerobot
```

The collector records failed attempts as unsuccessful episodes. The exporter
uses only episodes marked successful and validates feature dimensions, joint
order, grasp mode, and recorded FPS. Review episode videos and success labels
before training.

## Record demonstrations

Start the bridge and dashboard in separate terminals:

```powershell
python src/sim_bridge.py
python src/record_vla_dataset.py --tasks dataset_tasks.json --output vla_dataset_raw --duration 60 --video-fps 10
```

For each task the recorder resets the robot and all movable objects to the
manifested positions. Demonstrate the task from the dashboard, start capture
when ready, then mark the result successful only if the target is visibly on
the plate. The recorder captures a demonstration; it does not autonomously
solve the manipulation task. Manually complete the pick and place with the
dashboard controls. It defaults to 60 seconds per episode; set `--duration` for
the task length you need. `--video-fps` must match the bridge's `--fps` (both
default to 10) so images and state stay synchronized.

## Before training

Review at least a sample of both camera streams and exclude episodes where the
target is occluded, the object is not placed correctly, or the action stream is
mostly stationary. Keep train/validation/test splits disjoint by randomized
placement seed. Convert only successful raw episodes into the final trainer
format (for example LeRobot video + Parquet), preserving the two camera names,
language, joint order, and action convention. Record only with the current
revolute-motor gripper. The exporter requires the new joint order and six-value
state/action arrays, so former finger-hinge recordings cannot be combined.
