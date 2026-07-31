#!/usr/bin/env bash
set -euo pipefail

cd ~/autodl-tmp/legged_workspace/legged_gym

TASK=rotunbot_target_paper_sru_scene_eval
RUN_NAME=Jul31_15-52-31_formal_seed3_1p5m_steps
CHECKPOINT=1500

for SCENE in pillars maze stairs pits
do
    echo
    echo "======================================================================"
    echo "CHECKING_SCENE=$SCENE"
    echo "======================================================================"

    ROTUNBOT_EVAL_SCENE="$SCENE" \
    python legged_gym/scripts/check_rotunbot_paper_sru_eval_scene.py \
      --task="$TASK" \
      --headless

    echo
    echo "======================================================================"
    echo "RECORDING_SCENE=$SCENE"
    echo "======================================================================"

    ROTUNBOT_EVAL_SCENE="$SCENE" \
    VIDEO_SECONDS="${VIDEO_SECONDS:-40}" \
    VIDEO_FPS="${VIDEO_FPS:-20}" \
    python legged_gym/scripts/record_rotunbot_paper_sru_eval.py \
      --task="$TASK" \
      --load_run="$RUN_NAME" \
      --checkpoint="$CHECKPOINT" \
      --headless
done

echo
echo "ALL_ROTUNBOT_EVAL_SCENES=PASS"
