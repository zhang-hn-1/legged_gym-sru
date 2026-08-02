#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo; echo "FAILED_LINE=$LINENO"; echo "PUBLISH_FAILED"; exit 1' ERR

REPO="$HOME/autodl-tmp/legged_workspace/legged_gym"
BRANCH="feature/rotunbot-paper-sru-eval-scenes"
RUN_NAME="Jul31_15-52-31_formal_seed3_1p5m_steps"
RUN_DIR="logs/rotunbot_depth_paper_sru/$RUN_NAME"

cd "$REPO"

echo "======================================================================"
echo "1.检查仓库和分支"
echo "======================================================================"

git rev-parse --is-inside-work-tree

CURRENT_BRANCH="$(git branch --show-current)"
REMOTE_URL="$(git remote get-url origin)"

echo "CURRENT_BRANCH=$CURRENT_BRANCH"
echo "REMOTE_URL=$REMOTE_URL"

if [ "$CURRENT_BRANCH" != "$BRANCH" ]; then
    echo "当前分支不正确。"
    echo "当前分支：$CURRENT_BRANCH"
    echo "要求分支：$BRANCH"
    exit 1
fi

echo
echo "======================================================================"
echo "2.检查本次运行结果"
echo "======================================================================"

RESULT_FILES=(
    "$RUN_DIR/model_1500.pt"
    "$RUN_DIR/model_formal_seed3_final.pt"
    "$RUN_DIR/visual_results/pillars_robot_rgb_depth.mp4"
    "$RUN_DIR/visual_results/pillars_episode.csv"
    "$RUN_DIR/visual_results/pillars_summary.txt"
)

for FILE in "${RESULT_FILES[@]}"; do
    if [ ! -f "$FILE" ]; then
        echo "缺少运行结果：$FILE"
        exit 1
    fi

    ls -lh "$FILE"
done

echo "RESULT_FILES=PASS"

echo
echo "======================================================================"
echo "3.检查本轮代码"
echo "======================================================================"

REQUIRED_CODE_FILES=(
    "legged_gym/envs/__init__.py"
    "legged_gym/envs/rotunbot/target_point/paper_sru_eval_scene_meshes.py"
    "legged_gym/envs/rotunbot/target_point/rotunbot_target_paper_sru_eval.py"
    "legged_gym/envs/rotunbot/target_point/rotunbot_target_paper_sru_eval_config.py"
    "legged_gym/scripts/check_rotunbot_paper_sru_eval_scene.py"
    "legged_gym/scripts/record_rotunbot_paper_sru_eval.py"
    "legged_gym/scripts/run_rotunbot_paper_sru_all_scenes.sh"
)

OPTIONAL_CODE_FILES=(
    "legged_gym/envs/rotunbot/target_point/paper_sru_depth_encoder.py"
    "legged_gym/envs/rotunbot/target_point/rotunbot_target_paper_sru.py"
    "legged_gym/envs/rotunbot/target_point/rotunbot_target_paper_sru_config.py"
    "legged_gym/scripts/train_rotunbot_paper_sru.py"
    "legged_gym/scripts/train_rotunbot_paper_sru_formal.py"
)

for FILE in "${REQUIRED_CODE_FILES[@]}"; do
    if [ ! -f "$FILE" ]; then
        echo "缺少代码文件：$FILE"
        exit 1
    fi

    echo "CODE_FILE=PASS $FILE"
done

PYTHON_FILES=(
    "legged_gym/envs/rotunbot/target_point/paper_sru_eval_scene_meshes.py"
    "legged_gym/envs/rotunbot/target_point/rotunbot_target_paper_sru_eval.py"
    "legged_gym/envs/rotunbot/target_point/rotunbot_target_paper_sru_eval_config.py"
    "legged_gym/scripts/check_rotunbot_paper_sru_eval_scene.py"
    "legged_gym/scripts/record_rotunbot_paper_sru_eval.py"
)

for FILE in "${OPTIONAL_CODE_FILES[@]}"; do
    if [[ "$FILE" == *.py ]] && [ -f "$FILE" ]; then
        PYTHON_FILES+=("$FILE")
    fi
done

python -m py_compile "${PYTHON_FILES[@]}"

echo "PYTHON_COMPILE=PASS"

echo
echo "======================================================================"
echo "4.生成GitHub运行说明"
echo "======================================================================"

README_PATH="$RUN_DIR/visual_results/GITHUB_RUN_README.md"
SHA_PATH="$RUN_DIR/visual_results/GITHUB_SHA256SUMS.txt"

cat > "$README_PATH" <<'README_EOF'
# Rotunbot-Depth-Paper-SRU Seed3运行结果

## 正式训练

- Seed：3
- 训练迭代：1500
- 总交互步数：1,536,000
- Actor观测：2573维
- Critic观测：5710维
- 动作：2维
- 深度图：72×128
- 深度特征：64×5×8
- Checkpoint：model_1500.pt

本次模型使用旧版5710维Critic，其中包含3136维零高度特征占位。

## Pillars零样本测试

该模型在原始平面目标点环境中训练，没有在Pillars环境中训练或微调。

- 起点：(-5.5,0.0,0.45)
- 目标点：(5.5,0.0)
- 初始目标距离：11.0m
- 最终目标距离：8.0281m
- 最小目标距离：8.0186m
- 成功：False

视频左侧为彩色Rotunbot第三人称画面，右侧为同步depth_meters深度图。

该结果属于零样本定性测试，不属于正式障碍导航定量结果。
README_EOF

sha256sum \
    "$RUN_DIR/model_1500.pt" \
    "$RUN_DIR/model_formal_seed3_final.pt" \
    "$RUN_DIR/visual_results/pillars_robot_rgb_depth.mp4" \
    "$RUN_DIR/visual_results/pillars_episode.csv" \
    "$RUN_DIR/visual_results/pillars_summary.txt" \
    > "$SHA_PATH"

echo "RUN_DOCUMENTATION=PASS"

echo
echo "======================================================================"
echo "5.暂存本轮相关文件"
echo "======================================================================"

# 只清空暂存区，不删除或恢复工作区文件。
git reset

git add -- "${REQUIRED_CODE_FILES[@]}"

for FILE in "${OPTIONAL_CODE_FILES[@]}"; do
    if [ -f "$FILE" ]; then
        git add -- "$FILE"
        echo "OPTIONAL_CODE_STAGED=$FILE"
    fi
done

# logs目录通常在.gitignore中，因此明确使用-f。
git add -f -- \
    "$RUN_DIR/model_1500.pt" \
    "$RUN_DIR/model_formal_seed3_final.pt" \
    "$RUN_DIR/visual_results/pillars_robot_rgb_depth.mp4" \
    "$RUN_DIR/visual_results/pillars_episode.csv" \
    "$RUN_DIR/visual_results/pillars_summary.txt" \
    "$README_PATH" \
    "$SHA_PATH"

echo
echo "[暂存文件]"
git diff --cached --name-status

echo
echo "[提交统计]"
git diff --cached --stat

if git diff --cached --quiet; then
    echo "没有需要提交的新内容。"
else
    echo
    echo "======================================================================"
    echo "6.提交"
    echo "======================================================================"

    git commit -m "Add Paper-SRU Pillars evaluation result"
fi

COMMIT_SHA="$(git rev-parse HEAD)"

echo "COMMIT_SHA=$COMMIT_SHA"

echo
echo "======================================================================"
echo "7.推送GitHub"
echo "======================================================================"

git push -u origin "$BRANCH"

echo
echo "======================================================================"
echo "上传完成"
echo "======================================================================"

git log -1 --oneline
git status --short --branch

echo "REMOTE_URL=$REMOTE_URL"
echo "BRANCH=$BRANCH"
echo "COMMIT_SHA=$COMMIT_SHA"
echo "PUBLISH_PAPER_SRU_EVAL=PASS"
