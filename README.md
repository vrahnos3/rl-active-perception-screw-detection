# Active Screw Inspection with PPO and YOLO

This project trains a PPO camera-control policy in Webots and evaluates inspection of laptop screw locations. During evaluation, a scripted scan estimates target locations before PPO inspects the unverified targets.

## Setup

- Install **Webots R2025a** and **Python 3.10**. The included PPO checkpoint was created with Python 3.10.13.
- In your Python environment, install the dependencies:

```powershell
python -m pip install "stable-baselines3[extra]==2.6.0" "gymnasium==1.1.1" "torch==2.9.0" "numpy==2.2.6" ultralytics opencv-python scipy pyyaml
```

If Webots is installed outside `C:\Program Files\Webots`, set the `WEBOTS_HOME` environment variable to its installation folder. CUDA is optional; CPU training is supported by setting `train.ppo.device: cpu` in the configuration.

Keep the project folders together:

```text
code/
  controllers/   # Python scripts, configuration, databases, and utilities
  worlds/        # Webots world
  protos/        # Laptop meshes, materials, and textures
  YOLO/          # Detector weights
  logs/          # Included PPO policy and generated outputs
```

In `controllers/configs/config_v4.yaml`, update these settings for your installation:

```yaml
workspace_path: C:/path/to/code
laptop_metadata_path: controllers/laptop_database.json
yolo_model: YOLO/yolo_v2_weights/best.pt
```

Use the project root for `workspace_path`.

Open **this project's** `worlds/world.wbt` in Webots. The robot is configured as an external supervisor controller (`controller "<extern>"`). Start the simulation so it can connect to the Python script, and keep Webots open during training or evaluation.

Run all commands below from the **`code/controllers`** directory, using the Python environment containing the dependencies.

## Train a new policy

Set the training budget and a new output name in `configs/config_v4.yaml`. Change these fields while keeping the rest of the configuration:

```yaml
experiment_name: experiment_v4_100k
train:
  total_timesteps: 100000
  train_from_scratch: true
  resume_checkpoint: null
  resume_vecnormalize: null
```

Then run:

```powershell
python train.py --config configs/config_v4.yaml
```

Training uses ground-truth target locations and does not execute the initial scan. PPO finishes complete rollouts, so the total_timesteps count may exceed the requested budget. With one environment and `n_steps: 2048`, a 100,000-step request finishes at 100,352 steps.

The final policy is saved under `logs/<experiment_name>/<experiment_name>_<actual_steps>_steps.zip`. Use a different experiment name for each new run.

## Evaluate the included policy

This example evaluates one test laptop version, inspecting all four targets with detection visualization and ray overlays:

```powershell
python eval.py --method ppo --config configs/config_v4.yaml --checkpoint "../logs/experiment_v4/experiment_v4_11500320_steps.zip" --database-path laptop_database_test.json --laptops test_laptop3 --versions 0110 --setting nominal --episodes-per-condition 1 --visualize --visualize-rays
```

### Screw-presence versions

The `--versions` argument selects the screw arrangement in the simulated laptop. Each version ID contains four binary digits. From left to right, their target correspondence is:

| Digit position | Target |
|---|---|
| First | `left_down` |
| Second | `left_up` |
| Third | `right_down` |
| Fourth | `right_up` |

Each digit is `1` when a screw is present (`screw`) and `0` when it is absent (`noscrew`). For example, `--versions 0110` selects:

```text
Target:   left_down  left_up  right_down  right_up
Digit:        0         1         1          0
State:      absent   present   present    absent
```

Thus, `0000` means all screws are absent, and `1111` means all screws are present. Use `--versions all` to evaluate all 16 arrangements defined in the database. The version ID describes screw presence, whereas the agent's confirmation vector records which targets have been verified.

Useful options:

- Replace `--laptops test_laptop3 --versions 0110` with `--laptops all --versions all` to evaluate every laptop and version in the selected database.
- Remove `--visualize --visualize-rays` to disable the detection window and ray overlays.
- Add `--scan-verification` to allow repeated, consistent predictions to verify targets during the scan. By default, the scan uses holders for localization and PPO performs verification.
- Add `--target-order fixed` for the order `left_down`, `left_up`, `right_down`, `right_up`. The default order is shuffled using the episode seed.
- Add `--device cpu` to select CPU inference.
- Add `--no-return-home` to disable the scripted return after inspection completes.
- Add `--dry-run` to print the scenario setup without connecting to Webots. This does not validate a live simulation run.

To evaluate a newly trained policy, replace the `--checkpoint` path with that policy's ZIP file. Always select the checkpoint explicitly; the training budget in the YAML need not match the included policy's filename.

Evaluation outputs, including episode metrics, summaries, and prediction traces, are saved under `logs/actipercept_comparison_v2/<run_id>/`. A run ID is generated automatically unless supplied with `--run-id`.

If the laptop is not visible, reload the saved world from this project. Before starting the Python script, check `DEF LAPTOP_TRANSFORM` in the Webots scene tree:

- Its node type must be **Transform**. If it is **Pose**, right-click the node and select **Transform to → Transform**.
- Its `translation` must be **`5 5 5.62`**.
