# Intercostal Robotic Ultrasound Imaging Using Reinforcement Learning

Master's thesis by Mustapha Daly Hassen, Technical University of Munich (CAMP). Supervisor: Yuan Bi. Professor: Prof. Dr. Nassir Navab.

A simulated robot learns to scan a tumour-like target in the liver by looking between the ribs, which cast shadows on ultrasound images. Built on [SonoGym](https://github.com/SonoGym/SonoGym) and NVIDIA Isaac Lab.

![Simulation setup](docs/images/simulation_setup.png)

Two policies were trained:

- **Screening:** the target position is unknown, so the robot must search for it.
- **Guidance (main model):** the target position is known, for example from a CT scan.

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

## Network architecture

```mermaid
flowchart LR
    I["6 images<br/>200 × 150"] --> C["CNN, 3 layers<br/>512"] --> K["Concatenate<br/>640"]
    P["6 probe poses"] --> M1["MLP<br/>64"] --> K
    T["Target position<br/>(guidance only)"] --> M2["MLP<br/>64"] --> K
    K --> A["Policy head<br/>4 actions: slide x, slide z, rotate, tilt"]
    K --> V["Value head"]
```

Trained with PPO (skrl) for 200,000 steps per environment on an RTX 5070 Ti.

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

Knowing the target position makes scanning more reliable and about twice as fast. Results are in simulation only, on the same 7 patients used for training.

## Code and usage

- Guidance: branch [`known-target-position`](https://github.com/Mustapha-Daly/Sonogym-Ultrasound-RL/tree/known-target-position)
- Screening: branch [`multiple-patients`](https://github.com/Mustapha-Daly/Sonogym-Ultrasound-RL/tree/multiple-patients)

Install Isaac Lab 2.3.0 and the assets as described in [SonoGym](https://github.com/SonoGym/SonoGym), and set your own Weights & Biases `entity` in `train.py`. Then:

```bash
python -m pip install -e source/spinal_surgery --no-dependencies
python workflows/skrl/train.py --task Isaac-robot-US-guidance-v0 --num_envs 7 --headless --enable_cameras
python workflows/skrl/play.py --task Isaac-robot-US-guidance-v0 --checkpoint /path/to/agent.pt --num_envs 7 --enable_cameras --noise_k 0.0
```

## References

- Ao et al., *SonoGym: High Performance Simulation for Challenging Surgical Tasks with Robotic Ultrasound*, 2025.
- Bi et al., *Autonomous path planning for intercostal robotic ultrasound imaging using reinforcement learning*, 2026.
