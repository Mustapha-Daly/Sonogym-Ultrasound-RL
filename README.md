# Intercostal Robotic Ultrasound Imaging Using Reinforcement Learning

Master's thesis by Mustapha Daly Hassen, Technical University of Munich (CAMP). Supervisor: Yuan Bi. Professor: Prof. Dr. Nassir Navab.

A simulated robot learns to scan a tumour-like target in the liver by looking between the ribs, which cast shadows on ultrasound images. Built on [SonoGym](https://github.com/SonoGym/SonoGym) and NVIDIA Isaac Lab.

![Guidance policy scanning a target](docs/images/demo_guidance.gif)

*Guidance policy during a scan. Top left: the 3D target, turning from red to green as it is scanned. Bottom left: the image the policy sees.*

Two policies were trained:

- **Screening:** the target position is unknown, so the robot must search for it.
- **Guidance (main model):** the target position is known, for example from a CT scan.

## Branches

> **`main` is not the final project.** It holds an earlier development version and this README. The final code is on the two branches marked "final".

| Branch | What it is for |
|---|---|
| [`known-target-position`](https://github.com/Mustapha-Daly/Sonogym-Ultrasound-RL/tree/known-target-position) | **Final guidance model (main model).** 7 patients, target position given to the policy |
| [`multiple-patients`](https://github.com/Mustapha-Daly/Sonogym-Ultrasound-RL/tree/multiple-patients) | **Final screening model.** 7 patients, the policy searches for the target |
| [`fixed-init-pos`](https://github.com/Mustapha-Daly/Sonogym-Ultrasound-RL/tree/fixed-init-pos) | Earlier stage: one patient, fixed probe start position |
| `main` | Earlier stage: one patient, before 3D interpolation was added |

## What I changed in SonoGym

| | SonoGym navigation | This project |
|---|---|---|
| Anatomy | Vertebra, from the back | Liver, from the front |
| Goal | Reach a probe pose | Scan at least 90 % of a 3D target |
| Image | Rectangular | Fan-shaped, with rib shadows |
| Input | Current image | Last 6 images and poses, plus target position (guidance) |
| Actions | 3 | 4 (added probe tilt) |
| Reward | Distance to goal | Coverage, visibility, low shadow, speed, success bonus |
| Patients | 1 by default | 7 in parallel, random target positions |

![Simulated ultrasound slice](docs/images/simulated_ultrasound_slice.png)

*What the policy sees: target in green, liver in dark blue, shadows as black bands.*

## How coverage is measured

The target is a sphere of 15 mm radius, made of about 4,170 voxels, placed at a random position in the liver.

- A voxel counts as scanned the first time it appears in an image.
- Images with 20 % shadow or more do not count, so the robot has to look between the ribs.
- Probe poses between two steps are interpolated, so fast movements leave no gaps.
- An episode succeeds when at least 90 % of the voxels have been scanned.

## Network architecture

```mermaid
flowchart LR
    I["6 images<br/>200 × 150"] --> C["CNN, 3 layers<br/>512"] --> K["Concatenate<br/>640"]
    P["6 probe poses"] --> M1["MLP<br/>64"] --> K
    T["Target position<br/>(guidance only)"] --> M2["MLP<br/>64"] --> K
    K --> A["Policy head<br/>4 actions: slide x, slide z, rotate, tilt"]
    K --> V["Value head"]
```

Trained with PPO (skrl) for 200,000 steps per environment on an RTX 5070 Ti, with 7 patients in parallel:

![Seven parallel patients](docs/images/parallel_environments.png)

## Reward (guidance)

```
5 · coverage + 0.5 · visibility + 0.15 · shadow avoidance − 0.04 per step + success bonus (20 to 23)
```

Coverage rewards newly scanned voxels, visibility keeps the target in view, and the step penalty encourages short scans. Screening uses higher coverage (7) and visibility (4) weights, plus terms for exploring and staying on the liver.

## Results

| 100 episodes each | Screening | Guidance |
|---|---|---|
| Success rate | 87 % | **97 %** |
| Mean target coverage | 90.2 % | **92.4 %** |
| Mean steps when successful | 99.1 | **47.7** |

Target coverage during training:

| Screening | Guidance |
|---|---|
| ![Screening coverage](docs/images/screening_coverage.png) | ![Guidance coverage](docs/images/guidance_coverage.png) |

Knowing the target position makes scanning more reliable and about twice as fast.

**Ablation:** without the coverage reward, the screening policy succeeds in only 15 % of episodes, against 87 % for the final model. The ablation was trained for 50,000 steps, but over that same period its coverage also stays well below the full reward:

![Ablation of the coverage reward](docs/images/ablation_coverage_reward.png)

## Limitations and next steps

- Simulation only, with a static patient and no breathing. Next: tests on a phantom or real robot.
- The policy sees tissue label maps, not real ultrasound images. Next: add an image segmentation step.
- Evaluated on the same 7 patients used for training. Next: test on unseen patients.

## Usage

Clone the branch you want, here guidance (use `multiple-patients` for screening):

```bash
git clone -b known-target-position https://github.com/Mustapha-Daly/Sonogym-Ultrasound-RL.git
cd Sonogym-Ultrasound-RL
```

Install Isaac Lab 2.3.0 and the assets as described in [SonoGym](https://github.com/SonoGym/SonoGym), and set your own Weights & Biases `entity` in `train.py`. For guidance, set `sim.episode_length: 3` in `robotic_US_guidance.yaml` to get the 180-step episodes used in the thesis. Then:

```bash
python -m pip install -e source/spinal_surgery --no-dependencies
python workflows/skrl/train.py --task Isaac-robot-US-guidance-v0 --num_envs 7 --headless --enable_cameras
python workflows/skrl/play.py --task Isaac-robot-US-guidance-v0 --checkpoint /path/to/agent.pt --num_envs 7 --enable_cameras --noise_k 0.0
```

## References

- Ao et al., *SonoGym: High Performance Simulation for Challenging Surgical Tasks with Robotic Ultrasound*, 2025.
- Bi et al., *Autonomous path planning for intercostal robotic ultrasound imaging using reinforcement learning*, 2026.

## Licence

See [LICENCE](LICENCE). This project builds on [SonoGym](https://github.com/SonoGym/SonoGym).
