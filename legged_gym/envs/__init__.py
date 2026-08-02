# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO
from .base.legged_robot import LeggedRobot
from .anymal_c.anymal import Anymal
from .anymal_c.mixed_terrains.anymal_c_rough_config import AnymalCRoughCfg, AnymalCRoughCfgPPO
from .anymal_c.flat.anymal_c_flat_config import AnymalCFlatCfg, AnymalCFlatCfgPPO
from .anymal_b.anymal_b_config import AnymalBRoughCfg, AnymalBRoughCfgPPO
from .cassie.cassie import Cassie
from .cassie.cassie_config import CassieRoughCfg, CassieRoughCfgPPO
from .a1.a1_config import A1RoughCfg, A1RoughCfgPPO


import os

from legged_gym.utils.task_registry import task_registry

task_registry.register( "anymal_c_rough", Anymal, AnymalCRoughCfg(), AnymalCRoughCfgPPO() )
task_registry.register( "anymal_c_flat", Anymal, AnymalCFlatCfg(), AnymalCFlatCfgPPO() )
task_registry.register( "anymal_b", Anymal, AnymalBRoughCfg(), AnymalBRoughCfgPPO() )
task_registry.register( "a1", LeggedRobot, A1RoughCfg(), A1RoughCfgPPO() )
task_registry.register( "cassie", Cassie, CassieRoughCfg(), CassieRoughCfgPPO() )

# SRU fixed-window smoke-test task
from legged_gym.envs.anymal_c.flat.anymal_c_flat_sru_config import (
    AnymalCFlatSRUCfg,
    AnymalCFlatSRUCfgPPO,
)

task_registry.register(
    "anymal_c_flat_sru",
    Anymal,
    AnymalCFlatSRUCfg(),
    AnymalCFlatSRUCfgPPO(),
)

# ANYmal ten-frame SRU task
from legged_gym.envs.anymal_c.flat.anymal_c_history import AnymalHistory
from legged_gym.envs.anymal_c.flat.anymal_c_flat_sru10_config import (
    AnymalCFlatSRU10Cfg,
    AnymalCFlatSRU10CfgPPO,
)

task_registry.register(
    "anymal_c_flat_sru10",
    AnymalHistory,
    AnymalCFlatSRU10Cfg(),
    AnymalCFlatSRU10CfgPPO(),
)

# Rotunbot target-point tasks
from .rotunbot.target_point.rotunbot_target_lh import (
    RotunbotTargetLH,
)
from .rotunbot.target_point.rotunbot_target_lh_config import (
    RotunbotTargetLHCfg,
    RotunbotTargetLHCfgPPO,
)
from .rotunbot.target_point.rotunbot_target_sru_lh_config import (
    RotunbotTargetSRULHCfg,
    RotunbotTargetSRULHCfgPPO,
)

task_registry.register(
    "rotunbot_target_lh",
    RotunbotTargetLH,
    RotunbotTargetLHCfg(),
    RotunbotTargetLHCfgPPO(),
)

task_registry.register(
    "rotunbot_target_sru_lh",
    RotunbotTargetLH,
    RotunbotTargetSRULHCfg(),
    RotunbotTargetSRULHCfgPPO(),
)

# Rotunbot depth-camera task
from .rotunbot.target_point.rotunbot_target_depth import (
    RotunbotTargetDepth,
)
from .rotunbot.target_point.rotunbot_target_depth_config import (
    RotunbotTargetDepthCfg,
    RotunbotTargetDepthCfgPPO,
)

task_registry.register(
    "rotunbot_target_depth",
    RotunbotTargetDepth,
    RotunbotTargetDepthCfg(),
    RotunbotTargetDepthCfgPPO(),
)

from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru import (
    RotunbotTargetPaperSRU,
)
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_config import (
    RotunbotTargetPaperSRUCfg,
    RotunbotTargetPaperSRUCfgPPO,
)

task_registry.register(
    "rotunbot_target_paper_sru",
    RotunbotTargetPaperSRU,
    RotunbotTargetPaperSRUCfg(),
    RotunbotTargetPaperSRUCfgPPO(),
)

# BEGIN ROTUNBOT PAPER SRU SCENE EVAL
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_eval import (
    RotunbotTargetPaperSRUEval,
)
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_eval_config import (
    RotunbotTargetPaperSRUEvalCfg,
    RotunbotTargetPaperSRUEvalCfgPPO,
)

task_registry.register(
    "rotunbot_target_paper_sru_scene_eval",
    RotunbotTargetPaperSRUEval,
    RotunbotTargetPaperSRUEvalCfg(),
    RotunbotTargetPaperSRUEvalCfgPPO(),
)
# END ROTUNBOT PAPER SRU SCENE EVAL

# BEGIN ROTUNBOT PAPER SRU MAZE
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_maze import (
    RotunbotTargetPaperSRUMaze,
)
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_maze_config import (
    RotunbotTargetPaperSRUMazeCfg,
    RotunbotTargetPaperSRUMazeCfgPPO,
)

task_registry.register(
    "rotunbot_target_paper_sru_maze_smoke",
    RotunbotTargetPaperSRUMaze,
    RotunbotTargetPaperSRUMazeCfg(),
    RotunbotTargetPaperSRUMazeCfgPPO(),
)
# END ROTUNBOT PAPER SRU MAZE

# BEGIN ROTUNBOT PAPER SRU MAZE 64
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_maze_64_config import (
    RotunbotTargetPaperSRUMaze64Cfg,
    RotunbotTargetPaperSRUMaze64CfgPPO,
)

task_registry.register(
    "rotunbot_target_paper_sru_maze_64_fixed",
    RotunbotTargetPaperSRUMaze,
    RotunbotTargetPaperSRUMaze64Cfg(),
    RotunbotTargetPaperSRUMaze64CfgPPO(),
)
# END ROTUNBOT PAPER SRU MAZE 64

# BEGIN ROTUNBOT PAPER SRU MAZE STABLE (STAGE 1)
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_maze_stable_config import (
    RotunbotTargetPaperSRUMazeStableCfg,
    RotunbotTargetPaperSRUMazeStableCfgPPO,
)

task_registry.register(
    "rotunbot_target_paper_sru_maze_stable_32",
    RotunbotTargetPaperSRUMaze,
    RotunbotTargetPaperSRUMazeStableCfg(),
    RotunbotTargetPaperSRUMazeStableCfgPPO(),
)
# END ROTUNBOT PAPER SRU MAZE STABLE (STAGE 1)

# BEGIN ROTUNBOT PAPER SRU MAZE SRU REWARD BASELINE
from legged_gym.envs.rotunbot.target_point.rotunbot_target_paper_sru_maze_sru_reward_config import (
    RotunbotTargetPaperSRUMazeSRURewardCfg,
    RotunbotTargetPaperSRUMazeSRURewardCfgPPO,
)

task_registry.register(
    "rotunbot_target_paper_sru_maze_sru_reward_baseline",
    RotunbotTargetPaperSRUMaze,
    RotunbotTargetPaperSRUMazeSRURewardCfg(),
    RotunbotTargetPaperSRUMazeSRURewardCfgPPO(),
)
# END ROTUNBOT PAPER SRU MAZE SRU REWARD BASELINE
