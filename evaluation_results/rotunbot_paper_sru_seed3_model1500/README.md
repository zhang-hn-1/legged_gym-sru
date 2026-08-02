# Rotunbot-Depth-Paper-SRU Seed3 Evaluation

## Training configuration

- Model: Rotunbot-Depth-Paper-SRU
- Seed: 3
- Training iterations: 1500
- Total interaction steps: 1,536,000
- Actor observation dimension: 2573
- Critic observation dimension: 5710
- Action dimension: 2
- Depth tensor: `depth_meters`
- Depth tensor shape: `72×128`
- Encoded depth feature shape: `64×5×8`
- Formal checkpoint: `model_formal_seed3_final.pt`

This run uses the legacy 5710-dimensional Critic interface, including the
3136-dimensional zero height-feature placeholder.

## Training results

- First 100 iterations mean reward: 23.1763
- Last 100 iterations mean reward: 232.8737
- Last 100 iterations reward standard deviation: 3.4642
- Best rolling 50-iteration reward: 234.7971
- Best rolling reward iteration: 1456
- Final reward: 222.4959

## Pillars zero-shot evaluation

The model was trained in the original flat target-point environment. It was not
trained or fine-tuned in the Pillars environment.

- Start position: `(-5.5,0.0,0.45)`
- Goal position: `(5.5,0.0)`
- Initial goal distance: `11.0m`
- Final goal distance: `8.0281m`
- Minimum goal distance: `8.0186m`
- Success: `False`

The video contains:

- Left panel: colored third-person Rotunbot rendering
- Right panel: synchronized `depth_meters` visualization

This result is a zero-shot qualitative evaluation and is not a formal obstacle
navigation benchmark result.

## Directory structure

```text
checkpoints/
├── model_1500.pt
└── model_formal_seed3_final.pt

pillars/
├── pillars_robot_rgb_depth.mp4
├── pillars_episode.csv
└── pillars_summary.txt

training/
└── available training diagnostics

