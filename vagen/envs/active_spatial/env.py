# Active Spatial Intelligence Environment
# This environment wraps ViewSuite's active spatial intelligence environment for VAGEN training.
#
# Rendering Architecture:
# ========================
# ViewSuite uses a client-server architecture for 3D rendering:
#
#   VAGEN (Client)                     Render Server (GPU)
#   ┌─────────────────┐                ┌─────────────────┐
#   │ ActiveSpatialEnv│  WebSocket     │ GS Render Server│
#   │ UnifiedRenderGS │ ─────────────▶ │ GaussianRenderer│
#   │ (client mode)   │ ◀───────────── │ (gsplat+CUDA)   │
#   └─────────────────┘   PNG images   └─────────────────┘
#
# Two rendering modes:
# 1. "client": Connect to remote render server via WebSocket (recommended for training)
# 2. "local": Render locally using GPU (requires gsplat, good for debugging)
# 3. None: Use pre-rendered images from dataset (no real-time rendering)
#
# Reward System:
# ==============
# This environment uses a Spatial Potential Field for dense rewards:
# - Each task type has a geometric scoring function
# - Score = f(position, orientation) ∈ [0, 1]
# - Reward = Δscore (positive when improving, negative when regressing)

import time
import asyncio
import json
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from PIL import Image
import os

from ._compat import BaseEnv, convert_numpy_to_PIL, PARSE_FUNC_MAP

from .env_config import ActiveSpatialEnvConfig
from .prompt import system_prompt, init_observation_template, action_template, format_prompt
from .utils import (
    ViewManipulator,
    count_lines,
    read_jsonl_line_by_index,
    resolve_rel_image,
    safe_open_rgb,
    parse_free_think,
    parse_actions,
    lenient_actions,
    check_actions,
    ALLOWED_ACTIONS,
    ACTION_SPACE_PRESETS,
    calculate_pose_score_smooth,
    c2w_extrinsic_to_se3,
    c2w_se3_to_extrinsic,
    format_pose6_deg,
    fallback_K,
    # Added from ActiveVLN alignment
    compute_translation_distance,
    compute_approach_reward,
    compute_progress_reward,
    is_goal_reached,
)
from .spatial_potential_field import SpatialPotentialField, ScoreResult, create_potential_field
from .collision_detector import CollisionDetector, CollisionResult, create_collision_detector
from .visibility_checker import VisibilityChecker, VisibilityResult, create_visibility_checker
from .delta_action import delta_feedback, displaced, is_delta_format, parse_answer, run_delta
from .canonical_camera import CANONICAL_CAMERA_H1_RESIZE_V1, build_canonical_camera
from .canonical_task_metrics import score_canonical_task, uses_canonical_backend
from .target_visibility import OccluderSet, new_milestones, score_with_visibility
from .reward_trace import (
    TurnRewardTrace,
    near_reward_values,
    potential_reward_values,
    visibility_reward_values,
)


def _run_async(coro):
    """Helper to run async coroutine in sync context."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    
    if loop is not None and loop.is_running():
        # We're in an async context, use nest_asyncio or run in executor
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)


def collision_text(cr: Any) -> str:
    """How a blocked move is described in the feedback ("blocked by sofa", "blocked by floor", ...)."""
    if cr.collision_type == "object":
        return f"blocked by {cr.collision_object}"
    return f"blocked by {cr.collision_type}"


_collision_text = collision_text


def collision_feedback(turn_moves: Sequence[str], turn_blocked: Sequence[Tuple[str, str]]) -> str:
    """The detailed feedback of a turn with blocked moves (collision_feedback_detail): how many of the turn's
    moves ran and which were blocked, e.g. "2 of 3 actions executed; blocked: move_backward (blocked by wall).".
    ``turn_blocked``: (action, collision_text) pairs.  Shared with the SFT export (release.py), whose inserted
    blocked turns must read exactly as the env writes them."""
    return (f"{len(turn_moves) - len(turn_blocked)} of {len(turn_moves)} actions executed; blocked: "
            + "; ".join(f"{a} ({text})" for a, text in turn_blocked) + ".")


def _canonical_shaping_score(metric: Dict[str, Any]) -> float:
    """Select the reward potential without changing canonical success."""
    return float(metric.get("shaping_score", metric["score"]))


def runtime_render_camera_parameters(
    item: Optional[Dict[str, Any]],
    c2w: np.ndarray,
    native_intrinsics: np.ndarray,
    render_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the K and w2c that must be sent to the runtime renderer.

    Historical rows retain the legacy unscaled environment intrinsics.  R1
    canonical rows instead reconstruct H1 from the immutable native K stored
    in the dataset row.  Rebuilding from that native K on every call prevents
    an already-resized matrix from being scaled repeatedly across steps.
    """
    pose = np.asarray(c2w, dtype=np.float64)
    if uses_canonical_backend(item):
        camera_version = item.get("camera_model_version")
        accepted_h1_versions = {
            CANONICAL_CAMERA_H1_RESIZE_V1,
            "canonical_h1_from_frozen_candidate_intrinsics_and_pose",
        }
        if camera_version not in accepted_h1_versions:
            raise ValueError(
                "R1 canonical runtime render requires "
                f"an H1 camera_model_version in {sorted(accepted_h1_versions)!r}, "
                f"got {camera_version!r}"
            )
        camera = build_canonical_camera(
            K_native=item["init_camera"]["intrinsics"],
            render_size=render_size,
            transform="resize",
            c2w=pose,
            item=item,
            camera_model_version=CANONICAL_CAMERA_H1_RESIZE_V1,
        )
        return (
            np.asarray(camera.K_effective, dtype=np.float64),
            np.asarray(camera.w2c, dtype=np.float64),
        )

    K = np.asarray(native_intrinsics, dtype=np.float64)
    if K.shape == (4, 4):
        K = K[:3, :3]
    return K, np.linalg.inv(pose)


class ActiveSpatialEnv(BaseEnv):
    """
    Active Spatial Intelligence Environment for VAGEN.
    
    This environment involves navigating a camera in a 3D scene to reach
    a target pose relative to an object.
    
    Control logging verbosity with environment variable:
        export ACTIVE_SPATIAL_ENV_VERBOSE=1  # Enable verbose logging
    """
    
    # Class variable for logging control
    VERBOSE = os.environ.get('ACTIVE_SPATIAL_ENV_VERBOSE', '0') == '1'
    
    # Available discrete actions (full superset; the effective per-env set
    # is selected by config.action_space + config.enable_explicit_done).
    ACTION_LOOKUP = {
        "move_forward": 1,
        "move_backward": 2,
        "turn_left": 3,
        "turn_right": 4,
        "look_up": 5,
        "look_down": 6,
        "move_left": 7,
        "move_right": 8,
        "done": 9,
    }
    TURN_ACTIONS = ("turn_left", "turn_right")  # experiment 3A: the in-place turns the footprint rule may block
    
    def __init__(self, config: ActiveSpatialEnvConfig):
        """Initialize the Active Spatial environment."""
        super().__init__()
        self.config = config
        
        # Dataset setup
        self.jsonl_path = Path(config.jsonl_path) if config.jsonl_path else None
        self.dataset_root = config.dataset_root if config.dataset_root else None
        self._line_indices: Optional[List[int]] = None
        
        include_task_types = set(config.include_task_types or [])
        exclude_task_types = set(config.exclude_task_types or [])

        if config.require_verified_dataset:
            from .dataset_contract import validate_contract
            with self.jsonl_path.open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            rows = [row for row in rows if (not include_task_types or row.get("task_type") in include_task_types)
                    and row.get("task_type") not in exclude_task_types]
            validate_contract(rows, config, config.dataset_contract_path or str(self.jsonl_path) + ".contract.json")

        # Count dataset lines, optionally filtering by task_type.
        if self.jsonl_path and self.jsonl_path.is_file():
            if include_task_types or exclude_task_types or config.total_lines <= 0:
                self._line_indices = []
                with self.jsonl_path.open("r", encoding="utf-8") as f:
                    for line_idx, line in enumerate(f):
                        if not line.strip():
                            continue
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"malformed dataset row {line_idx + 1} in {self.jsonl_path}") from exc
                        task_type = str(item.get("task_type", ""))
                        if include_task_types and task_type not in include_task_types:
                            continue
                        if exclude_task_types and task_type in exclude_task_types:
                            continue
                        self._line_indices.append(line_idx)
                self.total_lines = len(self._line_indices)
                if self.VERBOSE:
                    print(
                        f"[ActiveSpatialEnv] Filtered dataset lines: {self.total_lines} "
                        f"(include={sorted(include_task_types) or 'ALL'}, "
                        f"exclude={sorted(exclude_task_types) or 'NONE'})"
                    )
            elif config.total_lines > 0:
                self.total_lines = config.total_lines
            else:
                self.total_lines = count_lines(self.jsonl_path)
        else:
            self.total_lines = 0
        
        # View engine for camera manipulation
        self.view_engine = ViewManipulator(
            step_translation=config.step_translation,
            step_rotation_deg=config.step_rotation_deg,
            world_up_axis="Z",
        )
        
        # Rendering client (will be initialized when needed)
        self.renderer = None
        self._renderer_initialized = False
        
        # Episode state
        self.current_item: Optional[Dict[str, Any]] = None
        self.episode_done: bool = False
        self.camera_intrinsics: Optional[np.ndarray] = None
        self._current_step = 0
        self._units_used = 0.0  # the continuous action: units spent so far (delta_action)
        self._max_episode_steps = config.max_episode_steps
        self._episode_start_time = 0
        self.total_reward = 0
        self.reward = 0
        self._episode_serial = 0
        self.current_jsonl_idx = -1
        self.current_task_id = "unknown"
        self.current_episode_id = "unknown"
        self._reward_trace: Optional[TurnRewardTrace] = None
        self._last_score_snapshot: Dict[str, Any] = {}
        self.prev_score = 0.0
        self.prev_pos = None
        self.prev_distance = None  # For progress reward
        
        # Spatial Potential Field for task-driven dense rewards
        self.potential_field: Optional[SpatialPotentialField] = None
        if config.enable_potential_field:
            self.potential_field = create_potential_field({
                "position_weight": config.potential_field_position_weight,
                "orientation_weight": config.potential_field_orientation_weight,
                "max_distance": config.max_distance,
                "fov_horizontal": config.fov_horizontal,
                "fov_vertical": config.fov_vertical,
                "use_visual_bbox_scoring": config.use_visual_bbox_scoring,
            })
        
        # Task information (loaded from dataset item)
        self.current_task: Optional[Dict[str, Any]] = None
        self.prev_potential_score: float = 0.0  # Previous score for delta reward
        self.current_region_metrics: Dict[str, Any] = {}
        
        # Collision Detector for preventing camera from passing through objects
        self.collision_detector: Optional[CollisionDetector] = None
        if config.enable_collision_detection:
            self.collision_detector = create_collision_detector({
                "camera_radius": config.collision_camera_radius,
                "floor_height": config.collision_floor_height,
                "ceiling_height": config.collision_ceiling_height,
                "safety_margin": config.collision_safety_margin,
                "enable_object_collision": True,
                "enable_boundary_collision": True,
                "wall_model": getattr(config, "wall_model", "room_edges"),  # round 10: "thick" for v10 data
            })
        footprint = getattr(config, "turn_footprint_radius", None)
        if footprint is not None:  # experiment 3A: refuse a setting that cannot apply the rule
            if not float(footprint) > 0:
                raise ValueError(f"turn_footprint_radius must be positive, not {footprint!r}")
            if self.collision_detector is None:
                raise ValueError("turn_footprint_radius needs enable_collision_detection (the scene's boxes and walls)")
            if getattr(config, "wall_model", "room_edges") != "thick":
                raise ValueError("turn_footprint_radius is defined on the thick walls (wall_model thick)")
            if not getattr(config, "gs_root", None):  # without it reset() loads no scene: nothing to judge a turn by
                raise ValueError("turn_footprint_radius needs gs_root (the scenes' labels.json and structure.json)")
        
        # Collision tracking for episode
        self.collision_count: int = 0
        self.consecutive_collision_count: int = 0
        self.max_consecutive_collision_count: int = 0
        self.last_collision_result: Optional[CollisionResult] = None
        self.current_collision_convention: Optional[Dict[str, Any]] = None

        # Low-information frame tracking for wall/inside-surface failure modes
        self.low_info_frame_count: int = 0
        self.consecutive_low_info_frame_count: int = 0
        self.last_image_std: Optional[float] = None
        self.last_low_info_frame: bool = False
        
        # Consecutive invalid action tracking
        self.consecutive_invalid_count: int = 0
        
        # Visibility Checker for ensuring target is actually visible
        self.visibility_checker: Optional[VisibilityChecker] = None
        if config.enable_visibility_check:
            self.visibility_checker = create_visibility_checker({
                "fov_horizontal": config.fov_horizontal,
                "fov_vertical": config.fov_vertical,
                "min_visible_size": config.min_visible_screen_coverage,
            })
        
        # Visibility tracking
        self.prev_visibility: Optional[VisibilityResult] = None
        self.target_object_info: Optional[Dict[str, Any]] = None  # Target object bbox etc.
        
        # Multi-frame spatial prior
        self.spatial_prior_images: List[Image.Image] = []  # Cached prior images for current episode
        self.spatial_prior_poses: List[Dict[str, Any]] = []  # Camera poses for prior images
        
        # Store format prompt function
        self.format_prompt_func = format_prompt.get(config.prompt_format, format_prompt["free_think"])

        # ==== v17: resolve effective allowed-action set ====
        # Pick base set from action_space preset, then mask out `done` if
        # explicit-done is disabled. This is used by the parser to reject
        # invalid action names without breaking the legacy global set.
        _preset = ACTION_SPACE_PRESETS.get(
            getattr(config, "action_space", "legacy"),
            ACTION_SPACE_PRESETS["legacy"],
        )
        self._allowed_actions = set(_preset)
        if not getattr(config, "enable_explicit_done", True):
            self._allowed_actions.discard("done")
        
        # Get parse function
        self.parse_func = PARSE_FUNC_MAP.get(config.prompt_format, self._default_parse_func)

    def _build_scoring_task_params(self, pose: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Build task params with per-episode visual metadata for potential-field scoring."""
        params: Dict[str, Any] = {}
        if self.current_task and isinstance(self.current_task.get("task_params"), dict):
            params.update(self.current_task.get("task_params") or {})
        elif self.current_item and isinstance(self.current_item.get("task_params"), dict):
            params.update(self.current_item.get("task_params") or {})

        if self.current_item is not None:
            params["_target_object"] = self.current_item.get("target_object")
        if self.camera_intrinsics is not None:
            params["_camera_intrinsics"] = np.asarray(self.camera_intrinsics, dtype=np.float64).tolist()
        params["_image_width"] = int(getattr(self.config, "image_width", 512))
        params["_image_height"] = int(getattr(self.config, "image_height", 512))
        params["_fov_horizontal"] = float(getattr(self.config, "fov_horizontal", 90.0))
        params["_fov_vertical"] = float(getattr(self.config, "fov_vertical", 90.0))
        if pose is not None:
            params["_camera_pose_c2w"] = np.asarray(pose, dtype=np.float64).tolist()
        return params
    
    def _default_parse_func(self, response: str, **kwargs) -> Dict[str, Any]:
        """Default parse function for action parsing; with the config's lenient_parse (round 12 freeze, the user's
        3.1.2) an answer the strict reading finds no action in is read leniently (utils.lenient_actions), and the
        result names the rule that read it ("lenient_read")."""
        if self._delta_answers():  # the continuous action (2026-12-28): one JSON move per answer
            return parse_answer(response)
        rst = ActiveSpatialEnv._strict_parse_func(self, response, **kwargs)
        if rst["actions"] or not bool(getattr(getattr(self, "config", None), "lenient_parse", False)):
            return rst
        read = lenient_actions(response or "", sep=kwargs.get("action_sep", "|"),
                               allowed=getattr(self, "_allowed_actions", None))
        if read is None:
            return rst
        rule, names = read
        return dict(rst, format_correct=True, actions=names[: kwargs.get("max_actions", 5)], parse_error="",
                    missing_action_tag=False, empty_action_body=False, unknown_action_name=False,
                    lenient_read=rule)

    def _delta_answers(self) -> bool:
        """Answers are the continuous action's JSON moves (config prompt_format_example json_delta*)."""
        return is_delta_format(getattr(getattr(self, "config", None), "prompt_format_example", ""))

    def _play_delta_turn(self, values, metrics: Dict[str, Any],
                         info: Dict[str, Any]) -> Tuple[bool, List[CollisionResult], str]:
        """The continuous action's turn (delta_action.run_delta): (done, collisions, feedback text).  The rewards and
        the endings are the old actions' ones: a collision once per turn, success checked at the turn's end pose only,
        the episode over when its units are used up."""
        check = None
        if self.collision_detector is not None and self.config.enable_collision_detection:
            check = lambda position, previous: self.collision_detector.check_collision(  # noqa: E731
                position=position, previous_position=previous)
        limit = float(self._max_episode_steps)
        run = run_delta(values, self.view_engine.get_pose(), float(self.config.max_actions_per_step),
                        limit - self._units_used, float(self.config.step_translation),
                        float(self.config.step_rotation_deg), check)
        self.view_engine.reset(displaced(self.view_engine.get_pose(), run.executed))
        self._units_used += run.charged
        used_up = self._units_used >= limit - 1e-6
        # whole units, for everything that counts primitive steps (12 only when the episode's units are used up)
        self._current_step = (int(self._max_episode_steps) if used_up else
                              min(int(self._max_episode_steps) - 1, int(np.ceil(self._units_used - 1e-6))))
        info["delta_run"] = dict(run.as_dict(), units_used=round(self._units_used, 6))
        collisions: List[CollisionResult] = []
        blocked_by = ""
        if run.blocked is not None:
            hit = run.blocked
            collisions.append(hit)
            blocked_by = collision_text(hit)
            self.collision_count += 1
            self.consecutive_collision_count += 1
            self.max_consecutive_collision_count = max(self.max_consecutive_collision_count,
                                                       self.consecutive_collision_count)
            self.last_collision_result = hit
            self.reward += self.config.collision_penalty
            self._reward_trace.record("collision", raw=1.0, scale=self.config.collision_penalty,
                                      details={"last_collision_type": hit.collision_type})
        else:
            self.consecutive_collision_count = 0
        feedback = delta_feedback(run, blocked_by)
        done = False
        canonical_metric = self._calculate_canonical_metric()
        if canonical_metric is None:
            raise RuntimeError("the continuous action needs a task row with the env's own success rule")
        if bool(canonical_metric["success"]):
            done = True
            terminal_score = _canonical_shaping_score(canonical_metric)
            self.reward += self.config.success_reward
            self._reward_trace.record("success", raw=1.0, scale=self.config.success_reward)
            metrics["traj_metrics"]["success"] = True
            self.success_by_auto = True
            info["canonical_task_metric"] = canonical_metric
            info["final_score"] = terminal_score
            info["auto_terminated"] = True
            self.final_score = float(terminal_score)
        elif used_up:
            done = True
            info["truncated_max_primitive_steps"] = True
            info["canonical_task_metric"] = canonical_metric
            self.final_score = float(self._calculate_current_score())
        if done:
            self.episode_done = True
        return done, collisions, feedback

    def _invalid_penalty(self) -> float:
        """The penalty of an unreadable answer: the config's invalid_penalty_override when set (round 12 freeze, the
        user's 3.1.3), else invalid_format_penalty (the value the system prompt shows)."""
        override = self.config.get("invalid_penalty_override", None)
        return float(self.config.invalid_format_penalty if override is None else override)

    def _turn_footprint_block(self, action: str, position: np.ndarray) -> Optional[CollisionResult]:
        """Experiment 3A (config turn_footprint_radius, default None: off): what blocks this in-place turn at
        ``position`` (CollisionDetector.check_turn_footprint), or None (switch off, not a turn, footprint clear)."""
        radius = getattr(self.config, "turn_footprint_radius", None)
        if radius is None or action not in self.TURN_ACTIONS:
            return None
        if self.collision_detector is None or not self.collision_detector.scene_loaded:
            raise RuntimeError("turn_footprint_radius needs the scene's collision data")
        hit = self.collision_detector.check_turn_footprint(position, float(radius))
        return hit if hit.has_collision else None

    def _strict_parse_func(self, response: str, **kwargs) -> Dict[str, Any]:
        """The strict reading (every answer before round 12's lenient switch)."""
        response_text = response or ""
        response_lower = response_text.lower()
        action_tag_count = response_lower.count("<action>")
        has_action_tag = action_tag_count > 0
        has_action_close = "</action>" in response_lower
        truncated_before_action = bool(has_action_tag and not has_action_close)
        multiple_action_tag = action_tag_count > 1

        def _result(format_correct: bool, actions: list[str], think: str, parse_error: str) -> Dict[str, Any]:
            has_tool_call = "<tool_call>" in response_lower
            return {
                "format_correct": format_correct,
                "actions": actions,
                "think": think,
                "llm_raw_response": response,
                "parse_error": parse_error,
                "missing_action_tag": not has_action_tag,
                "empty_action_body": parse_error == "empty_action_body",
                "unknown_action_name": parse_error == "unknown_action_name",
                "truncated_before_action": truncated_before_action,
                "multiple_action_tag": multiple_action_tag,
                "has_tool_call": has_tool_call,
                "has_strict_action_tag": bool(has_action_tag) and not has_tool_call,
                "fallback_parse": bool(parse_error == "tool_call_protocol" or (has_tool_call and format_correct is False and len(actions) > 0)),
                "strict_parse_success": bool(format_correct and has_action_tag and not has_tool_call and len(actions) > 0),
            }

        ft = parse_free_think(response_text)
        if not ft["ok"]:
            parse_error = "truncated_before_action" if truncated_before_action else "missing_action_tag"
            return _result(False, [], "", parse_error)
        
        sep = kwargs.get("action_sep", "|")
        max_actions = kwargs.get("max_actions", 5)
        actions_blob = ft["actions_blob"]
        ok, parsed_actions = parse_actions(actions_blob, sep=sep)
        if not ok:
            stripped_blob = (actions_blob or "").strip().strip(sep).strip()
            parse_error = "empty_action_body" if not stripped_blob else "malformed_action_body"
            return _result(False, [], ft["think"], parse_error)
        
        if not check_actions(parsed_actions, allowed=getattr(self, "_allowed_actions", None)):
            return _result(False, [], ft["think"], "unknown_action_name")
        
        # Extract action names
        actions = [a.name for a in parsed_actions[:max_actions]]

        # Protocol unification: allow env to execute parsed actions for robustness,
        # but do NOT mark <tool_call> outputs as format_correct (so they take
        # invalid_format_penalty instead of silently matching <action> reward path).
        has_tool_call = "<tool_call>" in response_lower
        if has_tool_call:
            return _result(False, actions, ft["think"], "tool_call_protocol")
        
        return _result(True, actions, ft["think"], "")
    
    async def _init_renderer(self):
        """Initialize the rendering client if not already done."""
        if self._renderer_initialized:
            return
        
        render_backend = self.config.render_backend
        
        if render_backend is None or render_backend == "none":
            # No real-time rendering, use pre-rendered images from dataset
            self.renderer = None
            self._renderer_initialized = True
            if self.VERBOSE:
                print("[ActiveSpatialEnv] Using pre-rendered images from dataset (no real-time rendering)")
            return
        
        if render_backend in ("client", "http", "local"):
            try:
                # Import local render module (adapted from ViewSuite)
                from .render.unified_renderer import UnifiedRenderGS
                
                # Get GPU device
                gpu_device = self.config.get('gpu_device', None)
                
                self.renderer = UnifiedRenderGS(
                    render_backend=render_backend,
                    gs_root=self.config.gs_root,
                    client_url=self.config.client_url,
                    client_origin=self.config.client_origin,
                    scene_id=None,  # Will be set when loading episode
                    gpu_device=gpu_device,  # Pass GPU device
                )
                self._renderer_initialized = True
                if self.VERBOSE:
                    print(f"[ActiveSpatialEnv] Renderer initialized with backend: {render_backend}")
                    
                    if render_backend == "client":
                        print(f"[ActiveSpatialEnv] Client URL: {self.config.client_url}")
                    elif render_backend == "local":
                        print(f"[ActiveSpatialEnv] GS Root: {self.config.gs_root}")
                        if gpu_device is not None:
                            print(f"[ActiveSpatialEnv] GPU Device: cuda:{gpu_device}")
                    
            except ImportError as e:
                if getattr(self.config, "render_fail_fast", True):
                    raise
                print(f"[ActiveSpatialEnv] Warning: Renderer not available: {e}")
                print("[ActiveSpatialEnv] Falling back to pre-rendered images from dataset")
                self.renderer = None
                self._renderer_initialized = True
        else:
            raise ValueError(f"Unknown render_backend: {render_backend}. Use 'client', 'http', 'local', or None.")
    
    def reset(self, seed: int = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Reset the environment to a new episode.
        
        Args:
            seed: Random seed for episode selection
            
        Returns:
            Tuple of (observation, info)
        """
        # Initialize renderer on first reset
        if not self._renderer_initialized:
            _run_async(self._init_renderer())
        
        if seed is None:
            seed = 0
        
        if self.total_lines > 0 and not 0 <= seed < self.total_lines:
            raise IndexError(f"Active Spatial episode index {seed} outside [0, {self.total_lines})")
        idx = seed if self.total_lines > 0 else 0
        self.current_jsonl_idx = int(idx)
        self._episode_serial += 1
        
        # Reset episode state
        self.episode_done = False
        self._current_step = 0
        self._units_used = 0.0
        self._episode_start_time = time.time()
        self.total_reward = 0
        self.reward = 0
        self.prev_score = 0.0
        self.prev_pos = None
        self.prev_distance = None  # Will be set after loading target pose
        self.prev_potential_score = 0.0  # Reset potential field score
        self._milestones_reached = set()  # round 12 freeze, V6: groups fully met so far this episode
        self.current_region_metrics = {}
        self._last_score_snapshot = {}
        self._reward_trace = None
        
        # Load episode data
        if self.jsonl_path and self.total_lines > 0:
            physical_idx = self._line_indices[idx] if self._line_indices is not None else idx
            self.current_item = read_jsonl_line_by_index(self.jsonl_path, physical_idx)
        else:
            # Mock data for testing
            self.current_item = {
                "scene_id": "scene_test",
                "object_label": "chair",
                "preset": "front",
                "distance": 2.0,
                "init_camera": {
                    "intrinsics": fallback_K().tolist(),
                    "extrinsics": np.eye(4).tolist(),
                },
                "target_position": [0, 0, 2],
                "camera_params": {"forward": [0, 0, 1]},
                # Mock task information for potential field
                "task_type": "absolute_positioning",
                "task_params": {"target_distance": 2.0},
                "target_region": {
                    "type": "circle",
                    "params": {"center": [0, 0], "radius": 2.0, "object_center": [0, 0, 1]},
                    "sample_point": [0, -2, 1.5],
                    "sample_forward": [0, 1, 0],
                },
            }
        
        item = self.current_item
        self.current_task_id = str(
            item.get("task_id")
            or f"{item.get('scene_id', 'unknown')}/{item.get('object_label', 'unknown')}/"
               f"{item.get('preset', 'unknown')}/{item.get('source_index', idx)}"
        )
        self.current_episode_id = f"{self.current_task_id}#reset={self._episode_serial}"
        
        # Set scene for renderer (important for Gaussian Splatting)
        scene_id = item.get("scene_id", None)
        if self.renderer is not None and scene_id:
            self.renderer.set_scene(scene_id)
        
        # Load collision detection data for this scene (cached - only reloads if scene changes)
        if self.collision_detector is not None and scene_id and self.config.gs_root:
            # InteriorGS v10 rows may carry a calibrated structure Y sign for scenes the
            # v1 label-centre rule leaves "ambiguous" (data_gen/interiorgs_v10/coordinates.py).
            row_convention = item.get("collision_convention") if isinstance(item, dict) else None
            if isinstance(row_convention, dict) and row_convention.get("requires_env_override"):
                sign = float(row_convention["structure_y_sign"])
                if sign not in (-1.0, 1.0):
                    raise RuntimeError(f"invalid structure_y_sign override for {scene_id}: {sign}")
                previous = self.collision_detector.structure_y_sign_overrides.get(str(scene_id))
                if previous is not None and previous != sign:
                    raise RuntimeError(f"conflicting structure_y_sign overrides for {scene_id}")
                if previous is None:
                    self.collision_detector.structure_y_sign_overrides[str(scene_id)] = sign
                    if getattr(self.collision_detector, "_current_scene_id", None) == scene_id:
                        self.collision_detector._current_scene_id = None  # force reload with override
            self.collision_detector.load_scene_from_gs_root(self.config.gs_root, scene_id)
        if getattr(self.config, "turn_footprint_radius", None) is not None and (
                self.collision_detector is None or not self.collision_detector.scene_loaded
                or getattr(self.collision_detector, "_current_scene_id", None) != scene_id):
            # experiment 3A: the turn rule needs this row's scene (a failed load would leave none, or the last one);
            # refused here, at the episode's start, rather than at its first turn (_turn_footprint_block)
            raise RuntimeError(f"turn_footprint_radius needs the scene's collision data: scene {scene_id!r} not loaded "
                               f"from gs_root {self.config.gs_root!r}")
        self.current_collision_convention = None
        if uses_canonical_backend(item):
            if self.collision_detector is None or not self.collision_detector.scene_loaded:
                raise RuntimeError("R1 canonical rows require loaded collision scene data")
            convention = self.collision_detector.convention_record()
            if convention.get("status") != "frozen":
                raise RuntimeError(
                    f"R1 collision convention is not frozen for scene {scene_id}: {convention}"
                )
            expected = item.get("collision_convention")
            if expected is not None and (
                expected.get("version") != convention.get("version")
                or float(expected.get("structure_y_sign"))
                != float(convention.get("structure_y_sign"))
            ):
                raise RuntimeError(
                    f"R1 collision convention mismatch for scene {scene_id}: "
                    f"expected={expected}, runtime={convention}"
                )
            self.current_collision_convention = convention
        
        # Load visibility checker data for this scene (cached - only reloads if scene changes)
        if self.visibility_checker is not None and scene_id and self.config.gs_root:
            self.visibility_checker.load_scene_from_gs_root(self.config.gs_root, scene_id)
        
        # Reset collision tracking
        self.collision_count = 0
        self.consecutive_collision_count = 0
        self.max_consecutive_collision_count = 0
        self.last_collision_result = None

        # Reset low-information frame tracking
        self.low_info_frame_count = 0
        self.consecutive_low_info_frame_count = 0
        self.last_image_std = None
        self.last_low_info_frame = False
        
        # Reset consecutive invalid action tracking
        self.consecutive_invalid_count = 0

        # ==== v17: episode-level diagnostic counters ====
        self.invalid_action_count = 0      # total invalid-format turns
        self.env_turn_count = 0            # total LLM turns passed to step()
        self.empty_action_count = 0        # total turns with no parsed action
        self.contradictory_action_count = 0  # turns containing cancelling action pairs
        self.disallowed_done_count = 0     # times agent emitted `done` while disabled
        self.best_score = 0.0              # max potential score seen in the episode
        self.final_score = 0.0             # potential score at terminal step
        self.final_position_score = 0.0
        self.final_orientation_score = 0.0
        # v18: previous per-channel scores for "dual" progress_mode
        self.prev_position_score = 0.0
        self.prev_orientation_score = 0.0
        self.near_success_step_count = 0   # steps with score >= near_success_threshold
        self.near_success_bonus_total = 0.0
        self.success_by_done = False
        self.success_by_auto = False
        self.success_by_max_steps = False
        self.action_counts: Dict[str, int] = {}  # per-action call counts
        
        # Reset visibility tracking
        self.prev_visibility = None
        
        # Load target object info for visibility checking
        self.target_object_info = item.get("target_object", None)
        
        # Initialize camera from data
        init_cam = item.get("init_camera", {})
        if init_cam:
            K = np.array(init_cam.get("intrinsics", fallback_K()), dtype=np.float64)
            E = np.array(init_cam.get("extrinsics", np.eye(4)), dtype=np.float64)
            self.camera_intrinsics = K
            self.view_engine.reset(E)
        else:
            self.camera_intrinsics = fallback_K()
            self.view_engine.reset(None)
        
        # Store initial position for scoring
        self.prev_pos = self.view_engine.get_pose()[:3, 3].copy()
        
        # Load task information for potential field scoring
        self.current_task = {
            "task_type": item.get("task_type", "absolute_positioning"),
            "task_params": item.get("task_params", {}),
            "target_region": item.get("target_region", {}),
        }
        
        # Initialize potential field score
        if self.potential_field is not None and self.current_task.get("target_region"):
            curr_pose = self.view_engine.get_pose()
            curr_pos = curr_pose[:3, 3]
            curr_forward = curr_pose[:3, 2]  # ActiveSpatial movement/render convention: local +Z is forward
            canonical_metric = self._calculate_canonical_metric()
            if canonical_metric is not None:
                initial_total = _canonical_shaping_score(canonical_metric)
                initial_position = initial_total
                initial_orientation = initial_total
                if self.config.get("milestone_rewards", None) and canonical_metric.get("progress_groups"):
                    # V6: groups already met at the start count as reached and pay nothing
                    new_milestones(canonical_metric["progress_groups"], self._milestones_reached,
                                   self.config.get("milestone_rewards"))
                self.current_region_metrics = {
                    "backend": canonical_metric["metric_version"],
                    **canonical_metric,
                }
            else:
                initial_score = self.potential_field.compute_score(
                    camera_position=curr_pos,
                    camera_forward=curr_forward,
                    task_type=self.current_task["task_type"],
                    task_params=self._build_scoring_task_params(curr_pose),
                    target_region=self.current_task["target_region"],
                )
                initial_total = float(initial_score.total_score)
                initial_position = float(getattr(initial_score, "position_score", 0.0))
                initial_orientation = float(getattr(initial_score, "orientation_score", 0.0))
                self.current_region_metrics = (initial_score.details or {}).get("region_metrics", {})
            initial_details = {} if canonical_metric is not None else (initial_score.details or {})
            self._last_score_snapshot = {
                "phi": initial_total,
                "position_score": initial_position,
                "orientation_score": initial_orientation,
                "dynamic_position_weight": initial_details.get("dynamic_position_weight"),
                "dynamic_orientation_weight": initial_details.get("dynamic_orientation_weight"),
                "backend": (
                    canonical_metric["metric_version"]
                    if canonical_metric is not None
                    else self.current_region_metrics.get("backend", "spatial_potential_field")
                ),
            }
            self.prev_potential_score = initial_total
            self.prev_position_score = initial_position
            self.prev_orientation_score = initial_orientation
            self.best_score = initial_total
            self.final_score = initial_total
            self.final_position_score = initial_position
            self.final_orientation_score = initial_orientation
            
            if self.VERBOSE:
                print(f"[ActiveSpatialEnv] Initial score: {initial_total:.4f}")
                print(f"  Position: {initial_position:.4f}, Orientation: {initial_orientation:.4f}")
        
        # Initialize prev_distance for legacy progress reward
        target_pose = self._get_target_pose()
        if target_pose is not None:
            current_pose = c2w_extrinsic_to_se3(self.view_engine.get_pose())
            self.prev_distance = compute_translation_distance(current_pose, target_pose)
        else:
            self.prev_distance = None
        
        # Build task prompt from item or task description
        object_label = item.get("object_label", "object")
        preset = item.get("preset", "front")
        distance = item.get("distance", None)
        task_prompt = self._build_task_prompt(item)
        
        # Load spatial prior images if enabled
        self.spatial_prior_images = []
        self.spatial_prior_poses = []
        if self.config.enable_spatial_prior:
            self._load_spatial_prior(item, scene_id)
        
        # Build observation (render image)
        obs = self._render(init_obs=True, task_prompt=task_prompt)
        
        info = {
            "scene_id": scene_id,
            "object_label": object_label,
            "preset": preset,
            "distance": distance,
            "task_prompt": task_prompt,
            "jsonl_idx": idx,
            "task_id": self.current_task_id,
            "episode_id": self.current_episode_id,
            "current_pose": c2w_extrinsic_to_se3(self.view_engine.get_pose()),
            "task_type": self.current_task["task_type"],
            "initial_potential_score": self.prev_potential_score,
            "initial_region_metrics": self.current_region_metrics,
            "collision_convention": self.current_collision_convention,
        }
        if self.config.get("critic_features", False):  # the privileged critic (2026-11-13), default off
            self._add_critic_features(info)

        return obs, info

    def _add_critic_features(self, info: Dict[str, Any]) -> None:
        """The privileged critic's ground truth at the current pose, the pose the next observation is rendered from
        (critic_features.py; env critic_features): info["critic_features"], and info["critic_features_error"] when
        computing them failed (then None; the step itself is unchanged)."""
        from .critic_features import safe

        feats, error = safe(self.current_item, self.view_engine.get_pose(), self.config.get("critic_feature_tables_dir"),
                            getattr(self, "prev_potential_score", None))
        info["critic_features"] = feats
        if error is not None:
            info["critic_features_error"] = error

    def _build_task_prompt(self, item: Dict[str, Any]) -> str:
        object_label = item.get("object_label", "object")
        preset = item.get("preset", "front")
        distance = item.get("distance", None)

        task_description = None
        if self.config.get("use_task_description", True):
            task_description = item.get("task_description") or item.get("description")

        if task_description:
            task_prompt = str(task_description)
        elif distance:
            task_prompt = f"Move the camera to the {preset} view of the {object_label}, about {float(distance):.2f} meters away."
        else:
            task_prompt = f"Move the camera to the {preset} view of the {object_label}."

        if item.get("task_type") == "occlusion_alignment" and self.config.get("enable_occlusion_task_guidance", False):
            guidance = self._build_occlusion_guidance(item)
            if guidance:
                task_prompt = f"{task_prompt}\n{guidance}"

        return task_prompt

    def _build_occlusion_guidance(self, item: Dict[str, Any]) -> str:
        target_object = item.get("target_object", {})
        objects = target_object.get("objects", []) if isinstance(target_object, dict) else []
        region = item.get("target_region", {})
        params = region.get("params", {}) if isinstance(region, dict) else {}

        occluded_label = None
        occluder_label = None
        occluded_center = params.get("object_a_center")
        occluder_center = params.get("object_b_center")

        if isinstance(objects, list) and objects:
            if len(objects) >= 1 and isinstance(objects[0], dict):
                occluded_label = objects[0].get("label")
                occluded_center = occluded_center or objects[0].get("center")
            if len(objects) >= 2 and isinstance(objects[1], dict):
                occluder_label = objects[1].get("label")
                occluder_center = occluder_center or objects[1].get("center")

        if not occluded_label or not occluder_label:
            label = str(item.get("object_label", "target+occluder"))
            parts = [p.strip() for p in label.split("+") if p.strip()]
            if len(parts) >= 2:
                occluded_label = occluded_label or parts[0]
                occluder_label = occluder_label or parts[1]

        occluded_label = occluded_label or "the hidden target"
        occluder_label = occluder_label or "the occluder"

        lines = [
            (
                f"Occlusion strategy: position the camera so that {occluder_label} is between "
                f"you and {occluded_label}; do not simply move straight toward {occluded_label}."
            ),
            f"Navigate to the back side of {occluder_label} relative to {occluded_label}, then face along the occluder-target line.",
        ]

        if self.config.get("enable_occlusion_occluder_hint", False) and occluder_center is not None:
            hint = self._relative_object_hint(occluder_center)
            if hint:
                lines.append(f"Occluder hint: {occluder_label} is {hint}.")

        return "\n".join(lines)

    def _relative_object_hint(self, object_center: Any) -> str:
        try:
            center = np.array(object_center, dtype=np.float64)
            pose = self.view_engine.get_pose()
            cam_pos = pose[:3, 3]
            to_obj = center[:3] - cam_pos[:3]
            dist_2d = float(np.linalg.norm(to_obj[:2]))
            if dist_2d < 1e-6:
                return f"at the current position, distance {dist_2d:.2f} m"

            # Use the movement convention: move_forward translates along local +Z.
            forward = pose[:3, 2].copy()
            right = pose[:3, 0].copy()
            forward[2] = 0.0
            right[2] = 0.0
            to_obj_2d = np.array([to_obj[0], to_obj[1], 0.0], dtype=np.float64)
            forward_norm = np.linalg.norm(forward)
            right_norm = np.linalg.norm(right)
            obj_norm = np.linalg.norm(to_obj_2d)
            if forward_norm < 1e-6 or right_norm < 1e-6 or obj_norm < 1e-6:
                return f"distance {dist_2d:.2f} m"

            forward = forward / forward_norm
            right = right / right_norm
            to_obj_2d = to_obj_2d / obj_norm
            angle = np.degrees(np.arctan2(float(np.dot(to_obj_2d, right)), float(np.dot(to_obj_2d, forward))))
            sectors = [
                "front", "front-right", "right", "back-right",
                "back", "back-left", "left", "front-left",
            ]
            idx = int(np.round((angle % 360.0) / 45.0)) % 8
            return f"to your {sectors[idx]}, distance {dist_2d:.2f} m"
        except Exception:
            return ""
    
    def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute an action in the environment.
        
        Args:
            action_str: Raw text response from LLM
            
        Returns:
            Tuple of (observation, reward, done, info)
        """
        if self.episode_done:
            return {"obs_str": "Episode done", "multi_modal_data": {}}, 0.0, True, {"error": "episode_done"}
        
        assert self.current_item is not None, "reset() must be called before step()."
        item = self.current_item
        
        # Parse the LLM response
        rst = self._default_parse_func(
            action_str,
            action_sep=self.config.action_sep,
            max_actions=self.config.max_actions_per_step,
        )
        
        action_list = rst["actions"]
        format_correct = rst["format_correct"]
        self.env_turn_count += 1
        action_names = [str(a).lower() for a in action_list]
        empty_action = len(action_names) == 0
        contradictory_action = (
            ("turn_left" in action_names and "turn_right" in action_names)
            or ("look_up" in action_names and "look_down" in action_names)
            or ("move_forward" in action_names and "move_backward" in action_names)
            or ("move_left" in action_names and "move_right" in action_names)
        )
        if empty_action:
            self.empty_action_count += 1
        if contradictory_action:
            self.contradictory_action_count += 1
        
        # --- Temporary logging: print model output for debugging ---
        import random as _rnd
        if _rnd.random() < 0.05:  # Log ~5% of steps to avoid flooding
            _preview = action_str[:500].replace('\n', '\\n')
            print(f"[ENV_DEBUG] step={self._current_step} valid={len(action_list) > 0 and format_correct} "
                  f"actions={action_list} format_ok={format_correct} "
                  f"response_preview={_preview}", flush=True)
        
        # Metrics structure compatible with VAGEN BaseEnv expectations
        # Executable if we parsed project actions; strict format requires <action> without <tool_call>.
        action_executable = len(action_list) > 0
        strict_format_correct = bool(format_correct)
        metrics = {
            "turn_metrics": {
                # Keep historical meaning for success-path logging: executable actions present.
                "action_is_valid": action_executable,
                "action_is_effective": False,
                "strict_format_correct": strict_format_correct,
                "strict_action_tag": bool(rst.get("has_strict_action_tag", False)),
                "tool_call": bool(rst.get("has_tool_call", False)),
                "fallback_parse": bool(rst.get("fallback_parse", False)),
                "strict_parse_success": bool(rst.get("strict_parse_success", False)),
                "empty_action": empty_action,
                "contradictory_action": contradictory_action,
                "missing_action_tag": bool(rst.get("missing_action_tag", False)),
                "empty_action_body": bool(rst.get("empty_action_body", False)),
                "unknown_action_name": bool(rst.get("unknown_action_name", False)),
                # round 12 freeze: read only by the lenient reading (config lenient_parse)
                "lenient_read": bool(rst.get("lenient_read")),
                "truncated_before_action": bool(rst.get("truncated_before_action", False)),
                "multiple_action_tag": bool(rst.get("multiple_action_tag", False)),
            },
            "traj_metrics": {
                "success": False,
            }
        }
        
        self.reward = 0
        done = False
        info = {}
        info.update(rst)
        info["strict_format_correct"] = strict_format_correct
        info["action_executable"] = action_executable
        self._reward_trace = TurnRewardTrace(
            task_id=self.current_task_id,
            episode_id=self.current_episode_id,
            turn_id=self.env_turn_count,
            task_family=str(item.get("task_type", "unknown")),
            scene_id=str(item.get("scene_id", "unknown")),
            primitive_step_start=int(self._current_step),
            phi_prev=float(self.prev_potential_score),
        )
        
        prev_E = self.view_engine.get_pose()
        prev_pos = prev_E[:3, 3].copy()
        
        # Track collisions in this step
        step_collisions = []
        collision_suffix = ""
        delta_text = ""  # the continuous action's feedback
        turn_moves: List[str] = []  # movement/rotation actions attempted this turn, in order
        turn_blocked: List[Tuple[str, Any]] = []  # (action, collision) for the blocked ones
        footprint_blocks = 0  # experiment 3A: turns of this step blocked by the robot-base footprint
        
        # Execute parsed actions (strict or fallback). Strictness only affects format reward.
        if action_executable:
            self.consecutive_invalid_count = 0  # Reset when actions can be executed
            if rst.get("delta") is not None:  # the continuous action: one move, no list of names to play
                done, step_collisions, delta_text = self._play_delta_turn(rst["delta"], metrics, info)
                action_list = []
            for action in action_list:
                action_lower = action.lower()
                
                if action_lower == "done":
                    # Agent signals completion
                    done = True
                    self.episode_done = True
                    
                    # Calculate final success based on potential field score
                    final_score = self._calculate_current_score()
                    canonical_metric = self._calculate_canonical_metric()
                    success_threshold = (
                        "canonical_gates"
                        if canonical_metric is not None
                        else (self.config.success_score_threshold if self.config.enable_potential_field else 0.8)
                    )
                    success_hit = (
                        bool(canonical_metric["success"])
                        if canonical_metric is not None
                        else final_score >= float(success_threshold)
                    )
                    
                    if success_hit:
                        self.reward += self.config.success_reward
                        self._reward_trace.record(
                            "success", raw=1.0, scale=self.config.success_reward
                        )
                        metrics["traj_metrics"]["success"] = True
                        self.success_by_done = True
                    else:
                        # Penalize premature done (called without reaching target)
                        self.reward += self.config.premature_done_penalty
                        self._reward_trace.record(
                            "premature_done", raw=1.0, scale=self.config.premature_done_penalty
                        )
                        
                    # Store final score in info for logging
                    info["final_score"] = final_score
                    info["success_threshold"] = success_threshold
                    if canonical_metric is not None:
                        info["canonical_task_metric"] = canonical_metric
                    self.final_score = float(final_score)
                    break
                
                elif action_lower in self.ACTION_LOOKUP:
                    # v17 hard guard: drop any action that is not in the
                    # effective action set (e.g. `move_left` in a legacy run,
                    # or `look_up` in a strafe run). The parser already
                    # rejects them, but keep this as a defensive check.
                    if action_lower not in self._allowed_actions:
                        continue
                    # Track per-action counts (for diagnostics)
                    self.action_counts[action_lower] = self.action_counts.get(action_lower, 0) + 1
                    # Store position before action
                    pre_action_pos = self.view_engine.get_pose()[:3, 3].copy()
                    blocked = False  # this action hit something (its move was undone)
                    # experiment 3A (turn_footprint_radius, default off): a turn whose robot-base footprint meets an
                    # obstacle is not executed; it takes its step and is penalised and reported below like a blocked move
                    footprint_hit = self._turn_footprint_block(action_lower, pre_action_pos)
                    footprint_blocks += footprint_hit is not None
                    
                    # Execute action
                    if footprint_hit is None:
                        self.view_engine.step(action_lower)
                    turn_moves.append(action_lower)
                    self._current_step += 1
                    
                    # Check for collision after action
                    if self.collision_detector is not None and self.config.enable_collision_detection:
                        new_pos = self.view_engine.get_pose()[:3, 3]
                        # a footprint block takes the blocked branch below (its revert rewrites the same position)
                        collision_result = footprint_hit if footprint_hit is not None else \
                            self.collision_detector.check_collision(
                                position=new_pos,
                                previous_position=pre_action_pos
                            )
                        
                        if collision_result.has_collision:
                            blocked = True
                            self.collision_count += 1
                            self.consecutive_collision_count += 1
                            self.max_consecutive_collision_count = max(
                                self.max_consecutive_collision_count,
                                self.consecutive_collision_count,
                            )
                            self.last_collision_result = collision_result
                            step_collisions.append(collision_result)
                            turn_blocked.append((action_lower, collision_result))
                            
                            # Apply collision penalty
                            self.reward += self.config.collision_penalty
                            self._reward_trace.record(
                                "collision",
                                raw=1.0,
                                scale=self.config.collision_penalty,
                                details={"last_collision_type": collision_result.collision_type},
                            )
                            
                            # Invalidate action (revert to pre-action position)
                            if self.config.collision_invalidate_action:
                                # Revert camera to pre-action position
                                current_E = self.view_engine.get_pose()
                                current_E[:3, 3] = pre_action_pos
                                self.view_engine.reset(current_E)
                                
                                if self.VERBOSE:
                                    print(f"[Collision] Action '{action_lower}' blocked by {collision_result.collision_type}"
                                          f" ({collision_result.collision_object or 'boundary'})")

                            max_consecutive_collisions = int(getattr(self.config, "max_consecutive_collisions", 0) or 0)
                            if max_consecutive_collisions > 0 and self.consecutive_collision_count >= max_consecutive_collisions:
                                done = True
                                self.episode_done = True
                                self.reward += float(getattr(self.config, "consecutive_collision_penalty", 0.0) or 0.0)
                                self._reward_trace.record(
                                    "consecutive_collision",
                                    raw=1.0,
                                    scale=float(getattr(self.config, "consecutive_collision_penalty", 0.0) or 0.0),
                                )
                                info["early_terminated_collision"] = True
                                info["consecutive_collision_count"] = self.consecutive_collision_count
                                break
                        else:
                            self.consecutive_collision_count = 0
                    else:
                        self.consecutive_collision_count = 0

                    if self.config.success_check_each_action and self.config.enable_auto_termination and not blocked:
                        canonical_metric = self._calculate_canonical_metric()
                        if canonical_metric is not None and bool(canonical_metric["success"]):
                            # stop at the first action that meets the task; the rest of the turn is not executed
                            done = True
                            self.episode_done = True
                            self.reward += self.config.success_reward
                            self._reward_trace.record("success", raw=1.0, scale=self.config.success_reward)
                            metrics["traj_metrics"]["success"] = True
                            self.success_by_auto = True
                            terminal_score = _canonical_shaping_score(canonical_metric)
                            info["canonical_task_metric"] = canonical_metric
                            info["final_score"] = terminal_score
                            info["auto_terminated"] = True
                            info["success_mid_turn"] = True
                            self.final_score = float(terminal_score)
                            break

                    if self._current_step >= self._max_episode_steps:
                        done = True
                        self.episode_done = True
                        info["truncated_max_primitive_steps"] = True
                        # Check success at natural termination
                        final_score = self._calculate_current_score()
                        canonical_metric = self._calculate_canonical_metric()
                        success_hit = (
                            bool(canonical_metric["success"])
                            if canonical_metric is not None
                            else final_score >= self.config.success_score_threshold
                        )
                        if success_hit:
                            self.reward += self.config.success_reward
                            self._reward_trace.record(
                                "success", raw=1.0, scale=self.config.success_reward
                            )
                            metrics["traj_metrics"]["success"] = True
                            self.success_by_max_steps = True
                            info["final_score"] = final_score
                        if canonical_metric is not None:
                            info["canonical_task_metric"] = canonical_metric
                        self.final_score = float(final_score)
                        break
            
            # Format reward only for strict <think>/<action> protocol.
            # tool_call fallback remains executable for env robustness, but is penalized.
            if strict_format_correct:
                self.reward += self.config.format_reward
                self._reward_trace.record("format", raw=1.0, scale=self.config.format_reward)
                info["is_format_rewarded"] = True
                info["is_format_penalized"] = False
            else:
                self.reward += self._invalid_penalty()
                self._reward_trace.record("invalid", raw=1.0, scale=self._invalid_penalty())
                info["is_format_rewarded"] = False
                info["is_format_penalized"] = True
                info["format_penalty_reason"] = rst.get("parse_error") or "non_strict_protocol"
        else:
            # No executable actions: hard invalid path (no task reward this turn)
            self._reward_trace.add_override(
                "hard_invalid_reward_assignment",
                previous_reward=float(self.reward),
                assigned_reward=float(self._invalid_penalty()),
            )
            self.reward = self._invalid_penalty()
            self._reward_trace.record("invalid", raw=1.0, scale=self._invalid_penalty())
            self.consecutive_invalid_count += 1
            self.invalid_action_count += 1
            info["is_format_rewarded"] = False
            info["is_format_penalized"] = True
            
            # Early termination after too many consecutive invalid actions
            if self.consecutive_invalid_count >= self.config.max_consecutive_invalid_actions:
                done = True
                self.episode_done = True
                info["early_terminated_invalid"] = True
        
        # Build collision feedback message
        if step_collisions:
            collision_msgs = [_collision_text(cr) for cr in step_collisions]
            collision_suffix = f" [Collision: {', '.join(collision_msgs)}]"
        
        # Calculate pose-based reward if not done by explicit 'done' action
        if not done and metrics["turn_metrics"]["action_is_valid"]:
            pose_reward = self._calculate_pose_reward()
            self.reward += pose_reward
            
            # Auto-terminate when score(s) meet success criterion.
            # Default (success_require_both=False): single-gate on total_score >= success_score_threshold (legacy v17/v18).
            # AND-gate (success_require_both=True): position_score AND orientation_score must each clear their own
            # threshold. Total-score gate is not required in this mode. This forces the policy to learn BOTH
            # translation and rotation rather than satisfying total via one channel alone.
            if self.config.enable_auto_termination:
                canonical_metric = self._calculate_canonical_metric()
                if canonical_metric is not None:
                    success_hit = bool(canonical_metric["success"])
                    gate_desc = (
                        f"canonical={canonical_metric['metric_version']} "
                        f"success={success_hit}"
                    )
                    info["canonical_task_metric"] = canonical_metric
                elif getattr(self.config, "success_require_both", False):
                    pos_thr = float(getattr(self.config, "success_position_threshold", 0.5))
                    ori_thr = float(getattr(self.config, "success_orientation_threshold", 0.5))
                    success_hit = (
                        self.prev_position_score >= pos_thr
                        and self.prev_orientation_score >= ori_thr
                    )
                    gate_desc = f"pos={self.prev_position_score:.3f}>={pos_thr} AND ori={self.prev_orientation_score:.3f}>={ori_thr}"
                else:
                    success_hit = self.prev_potential_score >= self.config.success_score_threshold
                    gate_desc = f"score={self.prev_potential_score:.4f} >= {self.config.success_score_threshold}"
                if success_hit:
                    done = True
                    self.episode_done = True
                    self.reward += self.config.success_reward
                    self._reward_trace.record(
                        "success", raw=1.0, scale=self.config.success_reward
                    )
                    metrics["traj_metrics"]["success"] = True
                    self.success_by_auto = True
                    terminal_score = (
                        _canonical_shaping_score(canonical_metric)
                        if canonical_metric is not None
                        else self.prev_potential_score
                    )
                    info["final_score"] = terminal_score
                    info["auto_terminated"] = True
                    self.final_score = float(terminal_score)
                    if self.VERBOSE:
                        print(f"[AutoTerminate] {gate_desc}, granting success_reward={self.config.success_reward}")
        
        # Check if action was effective
        curr_E = self.view_engine.get_pose()
        metrics["turn_metrics"]["action_is_effective"] = not np.allclose(prev_E, curr_E)
        
        # Add collision metrics
        metrics["turn_metrics"]["collision_count"] = len(step_collisions)
        if getattr(self.config, "turn_footprint_radius", None) is not None:  # experiment 3A, only with the switch on
            metrics["turn_metrics"]["turn_footprint_blocks"] = int(footprint_blocks)
        metrics["turn_metrics"]["consecutive_collision_count"] = self.consecutive_collision_count
        metrics["traj_metrics"]["total_collisions"] = self.collision_count
        metrics["traj_metrics"]["max_consecutive_collisions"] = self.max_consecutive_collision_count
        
        # Add potential field metrics
        if self.config.enable_potential_field and self.potential_field is not None:
            metrics["turn_metrics"]["potential_score"] = self.prev_potential_score
            for _metric_key in ("region_score", "distance_to_region", "sample_target_distance"):
                _metric_value = self.current_region_metrics.get(_metric_key)
                if _metric_value is not None:
                    metrics["turn_metrics"][_metric_key] = _metric_value
            if self.current_task:
                metrics["traj_metrics"]["task_type"] = self.current_task.get("task_type", "unknown")

        # ==== v17 episode-level diagnostics (always present) ====
        # These are emitted every step; on the terminal step they reflect
        # the full trajectory, which is what the trainer aggregator picks up.
        metrics["traj_metrics"]["invalid_action_count"] = int(self.invalid_action_count)
        metrics["traj_metrics"]["empty_action_count"] = int(self.empty_action_count)
        metrics["traj_metrics"]["contradictory_action_count"] = int(self.contradictory_action_count)
        metrics["traj_metrics"]["empty_action_rate"] = float(self.empty_action_count / max(self.env_turn_count, 1))
        metrics["traj_metrics"]["contradictory_action_rate"] = float(self.contradictory_action_count / max(self.env_turn_count, 1))
        metrics["traj_metrics"]["best_score"] = float(self.best_score)
        metrics["traj_metrics"]["final_score"] = float(self.final_score)
        metrics["traj_metrics"]["final_position_score"] = float(self.final_position_score)
        metrics["traj_metrics"]["final_orientation_score"] = float(self.final_orientation_score)
        metrics["traj_metrics"]["near_success_step_count"] = int(self.near_success_step_count)
        metrics["traj_metrics"]["near_success_bonus_total"] = float(self.near_success_bonus_total)
        metrics["traj_metrics"]["success_by_done"] = bool(self.success_by_done)
        metrics["traj_metrics"]["success_by_auto"] = bool(self.success_by_auto)
        metrics["traj_metrics"]["success_by_max_steps"] = bool(self.success_by_max_steps)
        # action-mix diagnostics (one column per action so wandb shows a curve)
        for _a, _c in self.action_counts.items():
            metrics["traj_metrics"][f"action_count/{_a}"] = int(_c)
        
        # Update info
        info["metrics"] = metrics
        info["env_step"] = self._current_step
        info["episode_elapsed_seconds"] = time.time() - self._episode_start_time
        # ── traj_success propagation fix ─────────────────────────────────────
        # extract_success() in vagen.agent_loop.gym_agent_loop checks for keys
        # "success" / "is_success" (NOT "task_success"). The previous wiring
        # (info["task_success"] only) silently made val-aux/.../traj_success
        # always 0.0 even when success_reward was actually granted by the env.
        # Set all three keys to keep callers happy and unblock the val metric.
        _succ = bool(metrics["traj_metrics"]["success"])
        info["success"] = _succ           # ← consumed by extract_success()
        info["is_success"] = _succ        # ← alternate accepted key
        info["task_success"] = _succ      # legacy alias (kept for backward compat)
        info["current_pose"] = c2w_extrinsic_to_se3(self.view_engine.get_pose())
        info["current_potential_score"] = self.prev_potential_score
        info["current_region_metrics"] = self.current_region_metrics
        info["collision_count"] = self.collision_count
        info["consecutive_collision_count"] = self.consecutive_collision_count
        
        # Build env_feedback with collision info
        if delta_text:
            env_feedback = delta_text
        elif turn_blocked and getattr(self.config, "collision_feedback_detail", False):
            # round 9 switch: say how many of the turn's moves were executed and which ones were blocked
            env_feedback = collision_feedback(turn_moves, [(a, collision_text(cr)) for a, cr in turn_blocked])
        elif metrics["turn_metrics"]["action_is_effective"]:
            env_feedback = "Action executed."
        elif step_collisions:
            env_feedback = f"Action blocked by collision.{collision_suffix}"
        else:
            env_feedback = "Action had no effect."
        info["env_feedback"] = env_feedback
        
        self.total_reward += self.reward
        
        obs = self._render(init_obs=False, env_feedback=env_feedback)

        metrics["turn_metrics"]["image_std"] = self.last_image_std
        metrics["turn_metrics"]["low_info_frame"] = self.last_low_info_frame
        metrics["turn_metrics"]["consecutive_low_info_frames"] = self.consecutive_low_info_frame_count
        metrics["traj_metrics"]["low_info_frame_count"] = self.low_info_frame_count
        info["image_std"] = self.last_image_std
        info["low_info_frame"] = self.last_low_info_frame
        info["consecutive_low_info_frames"] = self.consecutive_low_info_frame_count

        max_low_info = int(getattr(self.config, "max_consecutive_low_info_frames", 0) or 0)
        if (
            not done
            and max_low_info > 0
            and self.consecutive_low_info_frame_count >= max_low_info
        ):
            done = True
            self.episode_done = True
            low_info_penalty = float(getattr(self.config, "low_info_frame_penalty", 0.0) or 0.0)
            self.reward += low_info_penalty
            self.total_reward += low_info_penalty
            self._reward_trace.record("low_info", raw=1.0, scale=low_info_penalty)
            info["early_terminated_low_info"] = True

        # Finalize the auditable turn ledger only after every environment-side
        # adjustment (including post-render low-information termination).
        if self._reward_trace.phi is None:
            snapshot = self._last_score_snapshot or {
                "phi": float(self.prev_potential_score),
                "position_score": float(self.prev_position_score),
                "orientation_score": float(self.prev_orientation_score),
                "dynamic_position_weight": None,
                "dynamic_orientation_weight": None,
                "backend": "unknown",
            }
            self._reward_trace.set_score(**snapshot)

        success = bool(metrics["traj_metrics"]["success"])
        truncated = bool(info.get("truncated_max_primitive_steps", False))
        terminated = bool(done and (success or not truncated))
        if info.get("early_terminated_low_info"):
            termination_reason = "low_info"
        elif info.get("early_terminated_collision"):
            termination_reason = "consecutive_collision"
        elif info.get("early_terminated_invalid"):
            termination_reason = "consecutive_invalid"
        elif info.get("truncated_max_primitive_steps"):
            termination_reason = "max_primitive_steps_success" if success else "max_primitive_steps"
        elif info.get("auto_terminated"):
            termination_reason = "success_auto"
        elif self.success_by_done:
            termination_reason = "success_explicit_done"
        elif done:
            termination_reason = "explicit_done_without_success"
        else:
            termination_reason = "continuing"

        self._reward_trace.finalize(
            actual_total_reward=float(self.reward),
            primitive_step_end=int(self._current_step),
            success=success,
            terminated=terminated,
            truncated=truncated,
            termination_reason=termination_reason,
        )
        info["terminated"] = terminated
        info["truncated"] = truncated
        info["termination_reason"] = termination_reason
        info["reward_trace"] = self._reward_trace.as_dict()
        info["reward_trace_flat"] = self._reward_trace.flat()
        if self.config.get("critic_features", False):  # the privileged critic (2026-11-13), default off
            self._add_critic_features(info)

        return obs, self.reward, done, info
    
    def _get_target_pose(self) -> Optional[List[float]]:
        """
        Extract target pose from episode data.
        
        Returns:
            6-DoF target pose [tx, ty, tz, rx, ry, rz] or None
        """
        item = self.current_item
        if item is None:
            return None
        
        # Try different possible keys for target pose
        if "target_pose" in item:
            return item["target_pose"]

        # Some data pipelines store sampled target point directly.
        # Prefer this when available because it reflects the task-specific goal.
        if "sample_target" in item and item["sample_target"] is not None:
            sample_target = item["sample_target"]
            if len(sample_target) >= 3:
                rx, ry, rz = 0.0, 0.0, 0.0
                tr = item.get("target_region", {})
                sample_forward = tr.get("sample_forward") if isinstance(tr, dict) else None
                if isinstance(sample_forward, (list, tuple)) and len(sample_forward) >= 2:
                    # Convert XY forward vector to yaw-only pose; keep pitch/roll as zero.
                    yaw = np.degrees(np.arctan2(float(sample_forward[1]), float(sample_forward[0])))
                    rz = float(yaw)
                return [float(sample_target[0]), float(sample_target[1]), float(sample_target[2]), rx, ry, rz]

        # Fallback: parse target region fields from generated datasets.
        if "target_region" in item and isinstance(item["target_region"], dict):
            region = item["target_region"]
            if "sample_point" in region and region["sample_point"] is not None:
                sp = region["sample_point"]
                if len(sp) >= 3:
                    rx, ry, rz = 0.0, 0.0, 0.0
                    sf = region.get("sample_forward")
                    if isinstance(sf, (list, tuple)) and len(sf) >= 2:
                        yaw = np.degrees(np.arctan2(float(sf[1]), float(sf[0])))
                        rz = float(yaw)
                    return [float(sp[0]), float(sp[1]), float(sp[2]), rx, ry, rz]

            params = region.get("params", {}) if isinstance(region.get("params", {}), dict) else {}
            if "object_center" in params and params["object_center"] is not None:
                oc = params["object_center"]
                if len(oc) >= 3:
                    return [float(oc[0]), float(oc[1]), float(oc[2]), 0.0, 0.0, 0.0]
        
        # Construct from position + orientation
        target_pos = item.get("target_position", None)
        if target_pos is not None:
            # If we have target position, construct pose with default orientation
            rx, ry, rz = 0.0, 0.0, 0.0
            if "target_orientation" in item:
                orient = item["target_orientation"]
                rx, ry, rz = orient[0], orient[1], orient[2]
            return [target_pos[0], target_pos[1], target_pos[2], rx, ry, rz]
        
        return None

    def _build_distance_suffix(self, current_pose: np.ndarray) -> str:
        """Build optional distance string for observation text."""
        if not self.config.get("enable_distance_in_obs", False):
            return ""
        try:
            target_pose = self._get_target_pose()
            if target_pose is None:
                return ""
            dist_to_target = compute_translation_distance(current_pose, target_pose)
            return f"\nDistance to target: {dist_to_target:.2f} m"
        except Exception:
            return ""
    
    def _calculate_canonical_metric(self) -> Optional[Dict[str, Any]]:
        """Return the canonical success metric only for explicitly versioned rows.

        Default: the canonical metric plus the visibility rule (target_visibility.py), the same function the
        InteriorGS v10 generator uses.  ``r1_legacy_success``: the R1 metric alone, unchanged."""
        if not uses_canonical_backend(self.current_item):
            return None
        pose = self.view_engine.get_pose()
        if self.config.get("r1_legacy_success", False):
            return score_canonical_task(self.current_item, pose)
        version = self.config.get("progress_version", "product")
        metric = score_with_visibility(self.current_item, pose, self._visibility_occluders(),
                                       progress_version="product" if version == "optimal" else version,
                                       progress_weights=self.config.get("progress_weights", None))
        if version == "optimal":  # round 13: the shaping score from the task's distance table (success unchanged)
            cache = getattr(self, "_distance_tables", None)
            if cache is None:
                from data_gen.interiorgs_v10.distance_table import TableCache

                if self.config.get("optimal_progress_near", False):  # reward line (phase 2): neighbour-cell fallback
                    from data_gen.interiorgs_v10.distance_table_near import NearTableCache as TableCache
                if not self.config.get("distance_tables_dir"):
                    raise ValueError("progress_version 'optimal' needs distance_tables_dir")
                cache = self._distance_tables = TableCache(self.config.get("distance_tables_dir"))
            opt = cache.progress(self.current_item, pose, bool(metric["success"]),
                                 int(self.config.get("optimal_progress_slack", 4)))
            metric = {**metric, **opt, "shaping_score": opt["optimal_progress"], "progress_version": "optimal"}
        return metric

    def _visibility_occluders(self) -> OccluderSet:
        """Occluders of the current scene (labels.json boxes + structure walls), cached per scene."""
        scene_id = self.current_item.get("scene_id") if isinstance(self.current_item, dict) else None
        cached = getattr(self, "_visibility_occluder_cache", None)
        if cached is not None and cached[0] == scene_id:
            return cached[1]
        detector = self.collision_detector
        if detector is None or getattr(detector, "_current_scene_id", None) != scene_id:
            detector = CollisionDetector()  # occluders only: load this scene's labels and walls
            if scene_id and self.config.gs_root:
                detector.load_scene_from_gs_root(self.config.gs_root, scene_id)
        occ = OccluderSet.from_detector(detector)
        self._visibility_occluder_cache = (scene_id, occ)
        return occ

    def _calculate_current_score(self) -> float:
        """
        Calculate current pose score using potential field or legacy method.
        
        Returns:
            Score in [0, 1] indicating how well the current pose satisfies the task.
        """
        curr_E = self.view_engine.get_pose()
        canonical_metric = self._calculate_canonical_metric()
        if canonical_metric is not None:
            self.current_region_metrics = {
                "backend": canonical_metric["metric_version"],
                "canonical_success": bool(canonical_metric["success"]),
                **canonical_metric,
            }
            score = _canonical_shaping_score(canonical_metric)
            self._last_score_snapshot = {
                "phi": score,
                "position_score": score,
                "orientation_score": score,
                "dynamic_position_weight": None,
                "dynamic_orientation_weight": None,
                "backend": canonical_metric["metric_version"],
            }
            return score
        curr_pos = curr_E[:3, 3]
        curr_forward = curr_E[:3, 2]  # ActiveSpatial movement/render convention: local +Z is forward
        
        # Use potential field if available
        if self.config.enable_potential_field and self.potential_field is not None:
            if self.current_task and self.current_task.get("target_region"):
                score_result = self.potential_field.compute_score(
                    camera_position=curr_pos,
                    camera_forward=curr_forward,
                    task_type=self.current_task["task_type"],
                    task_params=self._build_scoring_task_params(curr_E),
                    target_region=self.current_task["target_region"],
                )
                self.current_region_metrics = (score_result.details or {}).get("region_metrics", {})
                details = score_result.details or {}
                self._last_score_snapshot = {
                    "phi": float(score_result.total_score),
                    "position_score": float(score_result.position_score),
                    "orientation_score": float(score_result.orientation_score),
                    "dynamic_position_weight": details.get("dynamic_position_weight"),
                    "dynamic_orientation_weight": details.get("dynamic_orientation_weight"),
                    "backend": self.current_region_metrics.get("backend", "spatial_potential_field"),
                }
                return score_result.total_score
        
        # Legacy scoring method
        item = self.current_item
        target_pos = np.array(item.get("target_position", [0, 0, 2]), dtype=np.float64)
        target_dir = np.array(item.get("camera_params", {}).get("forward", [0, 0, 1]), dtype=np.float64)
        
        final_score, position_score, orientation_score, position_weight, orientation_weight = calculate_pose_score_smooth(
            curr_pos, curr_forward, target_pos, target_dir,
            transition_distance=self.config.transition_distance,
            max_distance=self.config.max_distance,
        )
        self._last_score_snapshot = {
            "phi": float(final_score),
            "position_score": float(position_score),
            "orientation_score": float(orientation_score),
            "dynamic_position_weight": float(position_weight),
            "dynamic_orientation_weight": float(orientation_weight),
            "backend": "legacy_pose_score",
        }
        return final_score
    
    def _calculate_pose_reward(self) -> float:
        """
        Calculate comprehensive pose-based reward.
        
        Reward Components:
        ==================
        1. Spatial Potential Field: Task-specific geometric scoring (main reward)
        2. Visibility Reward: Bonus for keeping target visible (secondary)
        3. Step Penalty: Small penalty per step (efficiency)
        
        The total reward guides the agent to:
        - Reach the correct position/orientation for the task
        - Keep the target object visible (not occluded)
        - Complete the task efficiently (fewer steps)
        """
        curr_E = self.view_engine.get_pose()
        curr_pos = curr_E[:3, 3]
        curr_forward = curr_E[:3, 2]  # ActiveSpatial movement/render convention: local +Z is forward
        curr_up = curr_E[:3, 1]  # Camera Y is up (in OpenCV convention, down)
        
        total_reward = 0.0
        
        # === 1. Spatial Potential Field Reward (Primary) ===
        if self.config.enable_potential_field and self.potential_field is not None:
            if self.current_task and self.current_task.get("target_region"):
                canonical_metric = self._calculate_canonical_metric()
                if canonical_metric is not None:
                    current_score = _canonical_shaping_score(canonical_metric)
                    cur_pos_score = current_score
                    cur_ori_score = current_score
                    self.current_region_metrics = {
                        "backend": canonical_metric["metric_version"],
                        **canonical_metric,
                    }
                else:
                    score_result = self.potential_field.compute_score(
                        camera_position=curr_pos,
                        camera_forward=curr_forward,
                        task_type=self.current_task["task_type"],
                        task_params=self._build_scoring_task_params(curr_E),
                        target_region=self.current_task["target_region"],
                    )
                    current_score = score_result.total_score
                    cur_pos_score = float(getattr(score_result, "position_score", 0.0))
                    cur_ori_score = float(getattr(score_result, "orientation_score", 0.0))
                    score_details = score_result.details or {}
                    self.current_region_metrics = score_details.get("region_metrics", {})

                if canonical_metric is not None:
                    score_details = {}

                self._last_score_snapshot = {
                    "phi": float(current_score),
                    "position_score": float(cur_pos_score),
                    "orientation_score": float(cur_ori_score),
                    "dynamic_position_weight": score_details.get("dynamic_position_weight"),
                    "dynamic_orientation_weight": score_details.get("dynamic_orientation_weight"),
                    "backend": (
                        canonical_metric["metric_version"]
                        if canonical_metric is not None
                        else self.current_region_metrics.get("backend", "spatial_potential_field")
                    ),
                }
                if self._reward_trace is not None:
                    self._reward_trace.set_score(**self._last_score_snapshot)

                progress_mode = self.config.potential_field_progress_mode
                scale = self.config.potential_field_reward_scale
                gamma = float(getattr(self.config, "potential_field_gamma", 1.0))
                a_pos = float(getattr(self.config, "position_reward_scale", 0.0))
                a_ori = float(getattr(self.config, "orientation_reward_scale", 0.0))
                potential_raw, potential_scaled, potential_details = potential_reward_values(
                    mode=progress_mode,
                    phi_prev=self.prev_potential_score,
                    phi=current_score,
                    scale=scale,
                    gamma=gamma,
                    position_prev=self.prev_position_score,
                    position=cur_pos_score,
                    orientation_prev=self.prev_orientation_score,
                    orientation=cur_ori_score,
                    position_scale=a_pos,
                    orientation_scale=a_ori,
                )
                potential_enabled = bool(
                    getattr(self.config, "enable_potential_shaping_reward", True)
                )
                potential_reward = potential_scaled if potential_enabled else 0.0
                milestone_values = self.config.get("milestone_rewards", None)
                if milestone_values:  # round 12 freeze, V6: one-off group milestones replace the potential difference
                    groups = (canonical_metric or {}).get("progress_groups")
                    if not groups:
                        raise ValueError("milestone_rewards needs a grouped progress_version (progress_groups)")
                    milestone_reward, newly = new_milestones(groups, self._milestones_reached, milestone_values)
                    potential_reward = milestone_reward
                    if self._reward_trace is not None:
                        self._reward_trace.record("milestone", raw=float(len(newly)), scale=1.0,
                                                  scaled=milestone_reward, details={"groups": newly})
                delta_score = current_score - self.prev_potential_score
                if self._reward_trace is not None:
                    self._reward_trace.record(
                        "potential",
                        raw=potential_raw,
                        scale=(1.0 if progress_mode == "dual" else scale),
                        scaled=potential_scaled,
                        enabled=potential_enabled and not milestone_values,  # V6: recorded, not applied
                        details={"mode": progress_mode, **potential_details},
                    )

                total_reward += potential_reward

                # Update previous score(s) for next step
                self.prev_potential_score = current_score
                self.prev_position_score = cur_pos_score
                self.prev_orientation_score = cur_ori_score

                # ==== v17 diagnostics: track best/final/component scores ====
                if current_score > self.best_score:
                    self.best_score = current_score
                self.final_score = current_score
                self.final_position_score = cur_pos_score
                self.final_orientation_score = cur_ori_score

                # ==== v17/v18 near-success bonus (state reward; constant or sigmoid) ====
                ns_thr = float(getattr(self.config, "near_success_threshold", 0.0))
                ns_bonus = float(getattr(self.config, "near_success_bonus", 0.0))
                ns_mode = getattr(self.config, "near_success_mode", "constant")
                if ns_bonus > 0.0:
                    k = float(getattr(self.config, "near_success_sigmoid_steepness", 10.0))
                    near_raw, near_scaled, near_hit = near_reward_values(
                        phi=current_score,
                        threshold=ns_thr,
                        bonus=ns_bonus,
                        mode=ns_mode,
                        steepness=k,
                    )
                    near_enabled = bool(getattr(self.config, "enable_near_success_reward", True))
                    near_applied = near_scaled if near_enabled else 0.0
                    total_reward += near_applied
                    if near_hit:
                        self.near_success_step_count += 1
                    self.near_success_bonus_total += near_applied
                    if self._reward_trace is not None:
                        self._reward_trace.record(
                            "near",
                            raw=near_raw,
                            scale=ns_bonus,
                            scaled=near_scaled,
                            enabled=near_enabled,
                            details={"mode": ns_mode, "threshold": ns_thr, "threshold_hit": near_hit},
                        )

                if self.VERBOSE:
                    print(f"[Potential Field] score={current_score:.4f} "
                          f"(pos={cur_pos_score:.3f} ori={cur_ori_score:.3f}), "
                          f"mode={progress_mode}, "
                          f"reward={potential_reward:.4f}")
        
        # === 2. Visibility Reward (Secondary) ===
        if self.config.enable_visibility_check and self.visibility_checker is not None:
            # Get target center from task
            target_center = self._get_target_center()
            
            if target_center is not None:
                # Get target bbox if available
                bbox_min, bbox_max = self._get_target_bbox()
                
                visibility = self.visibility_checker.check_visibility(
                    camera_position=curr_pos,
                    camera_forward=curr_forward,
                    camera_up=curr_up,
                    target_center=target_center,
                    target_bbox_min=bbox_min,
                    target_bbox_max=bbox_max,
                    target_label=self.current_item.get("object_label", ""),
                )
                
                visibility_raw, visibility_details = visibility_reward_values(
                    visibility, self.prev_visibility
                )
                visibility_scaled = visibility_raw * self.config.visibility_reward_scale
                visibility_enabled = bool(
                    getattr(self.config, "enable_visibility_shaping_reward", True)
                )
                visibility_reward = visibility_scaled if visibility_enabled else 0.0
                total_reward += visibility_reward
                if self._reward_trace is not None:
                    self._reward_trace.record(
                        "visibility",
                        raw=visibility_raw,
                        scale=self.config.visibility_reward_scale,
                        scaled=visibility_scaled,
                        enabled=visibility_enabled,
                        details=visibility_details,
                    )
                
                # Update previous visibility
                self.prev_visibility = visibility
                
                if self.VERBOSE:
                    print(f"[Visibility] in_fov={visibility.in_fov}, "
                          f"occlusion={visibility.occlusion_ratio:.2f}, "
                          f"screen={visibility.screen_coverage:.3f}, "
                          f"reward={visibility_reward:.4f}")
        
        # === 3. Step Penalty (Efficiency) ===
        if self.config.enable_step_penalty:
            total_reward += self.config.step_penalty  # Small negative value
            if self._reward_trace is not None:
                self._reward_trace.record("step", raw=1.0, scale=self.config.step_penalty)
        
        # If potential field is disabled, use legacy reward
        if not self.config.enable_potential_field or self.potential_field is None:
            legacy_reward = self._calculate_legacy_reward()
            total_reward += legacy_reward
            if self._reward_trace is not None:
                self._reward_trace.record("legacy", raw=legacy_reward, scale=1.0)
        
        return total_reward
    
    def _get_target_center(self) -> Optional[np.ndarray]:
        """Get target center position from task data."""
        # Try from target_region
        if self.current_task and self.current_task.get("target_region"):
            region = self.current_task["target_region"]
            params = region.get("params", {})
            
            # Try object_center first
            if "object_center" in params:
                return np.array(params["object_center"], dtype=np.float64)
            
            # Try sample_point
            if "sample_point" in region:
                return np.array(region["sample_point"], dtype=np.float64)
        
        # Fallback to target_position
        if self.current_item and "target_position" in self.current_item:
            return np.array(self.current_item["target_position"], dtype=np.float64)
        
        return None
    
    def _get_target_bbox(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get target object bounding box."""
        if self.target_object_info is None:
            return None, None
        
        # Handle single object
        if "bbox_min" in self.target_object_info:
            return (
                np.array(self.target_object_info["bbox_min"], dtype=np.float64),
                np.array(self.target_object_info["bbox_max"], dtype=np.float64),
            )
        
        # Handle multiple objects (use primary)
        if "primary" in self.target_object_info and self.target_object_info["primary"]:
            primary = self.target_object_info["primary"]
            if "bbox_min" in primary:
                return (
                    np.array(primary["bbox_min"], dtype=np.float64),
                    np.array(primary["bbox_max"], dtype=np.float64),
                )
        
        return None, None
    
    def _calculate_legacy_reward(self) -> float:
        """Legacy reward calculation for backwards compatibility."""
        item = self.current_item
        
        # Get current pose as 6-DoF
        current_pose = c2w_extrinsic_to_se3(self.view_engine.get_pose())
        
        # Get target pose
        target_pose = self._get_target_pose()
        
        if target_pose is None:
            return self._calculate_pose_reward_legacy()
        
        total_reward = 0.0
        current_distance = compute_translation_distance(current_pose, target_pose)
        
        # Per-step progress reward
        if self.config.enable_progress_reward and self.prev_distance is not None:
            progress_reward = compute_progress_reward(
                current_distance=current_distance,
                previous_distance=self.prev_distance,
                success_distance=self.config.success_distance,
                max_distance=self.config.max_distance,
                reward_scale=self.config.progress_reward_scale,
                reward_mode=self.config.progress_reward_mode,
            )
            total_reward += progress_reward
        
        # Approach reward
        if self.config.enable_approach_reward:
            approach_reward = compute_approach_reward(
                current_pose=current_pose,
                target_pose=target_pose,
                success_distance=self.config.success_distance,
                max_distance=self.config.max_distance,
                reward_base=self.config.pose_reward_base,
                reward_shaping=self.config.approach_reward_shaping,
            )
            total_reward += approach_reward
        
        # Success reward
        if is_goal_reached(current_pose, target_pose, self.config.success_distance):
            total_reward += self.config.success_reward
        
        self.prev_distance = current_distance
        return total_reward
    
    def _calculate_pose_reward_legacy(self) -> float:
        """Legacy pose reward calculation using score improvement."""
        item = self.current_item
        target_pos = np.array(item.get("target_position", [0, 0, 2]), dtype=np.float64)
        target_dir = np.array(item.get("camera_params", {}).get("forward", [0, 0, 1]), dtype=np.float64)
        
        curr_E = self.view_engine.get_pose()
        curr_pos = curr_E[:3, 3]
        curr_forward = curr_E[:3, 2]
        
        final_score, _, _, _, _ = calculate_pose_score_smooth(
            curr_pos, curr_forward, target_pos, target_dir,
            transition_distance=self.config.transition_distance,
            max_distance=self.config.max_distance,
        )
        
        # Reward is the improvement in score
        delta = final_score - self.prev_score
        self.prev_score = final_score
        
        # Information gain reward for movement
        if self.prev_pos is not None:
            move_dist = np.linalg.norm(curr_pos - self.prev_pos)
            info_reward = 0.05 * min(move_dist / 1.0, 1.0)
        else:
            info_reward = 0.0
        
        self.prev_pos = curr_pos.copy()
        
        return delta + info_reward
    
    def _load_spatial_prior(self, item: Dict[str, Any], scene_id: str):
        """
        Load multi-frame spatial prior images from the dataset item.
        
        The dataset is responsible for providing the prior images - this method
        simply reads whatever is available in the data. Supports:
        - "spatial_prior_images": List of {image_path, view_name, pose} dicts
        - "prior_image_paths": Simple list of image paths
        
        Args:
            item: Current episode data item
            scene_id: Scene identifier (for logging)
        """
        self.spatial_prior_images = []
        self.spatial_prior_poses = []
        
        # Method 1: Structured prior images with metadata
        prior_images_data = item.get("spatial_prior_images", None)
        if prior_images_data and isinstance(prior_images_data, list):
            for prior_item in prior_images_data:
                img_path = prior_item.get("image_path", None)
                if img_path:
                    if self.jsonl_path:
                        full_path = resolve_rel_image(self.jsonl_path, img_path, self.dataset_root)
                    else:
                        full_path = img_path
                    img = safe_open_rgb(full_path)
                    if img is not None:
                        self.spatial_prior_images.append(img)
                        self.spatial_prior_poses.append({
                            "view_name": prior_item.get("view_name", f"view_{len(self.spatial_prior_images)}"),
                            "pose": prior_item.get("pose", None),
                        })
            
            if self.VERBOSE:
                print(f"[ActiveSpatialEnv] Loaded {len(self.spatial_prior_images)} prior images from spatial_prior_images")
            return
        
        # Method 2: Simple list of image paths
        prior_paths = item.get("prior_image_paths", None)
        if prior_paths and isinstance(prior_paths, list):
            for i, img_path in enumerate(prior_paths):
                if self.jsonl_path:
                    full_path = resolve_rel_image(self.jsonl_path, img_path, self.dataset_root)
                else:
                    full_path = img_path
                
                img = safe_open_rgb(full_path)
                if img is not None:
                    self.spatial_prior_images.append(img)
                    self.spatial_prior_poses.append({
                        "view_name": f"view_{i+1}",
                        "pose": None,
                    })
            
            if self.VERBOSE:
                print(f"[ActiveSpatialEnv] Loaded {len(self.spatial_prior_images)} prior images from prior_image_paths")
            return
        
        if self.VERBOSE:
            print("[ActiveSpatialEnv] Spatial prior enabled but no prior images found in dataset item")
    
    def _render_image(self) -> Optional[Image.Image]:
        """
        Render the current view using the 3D renderer.
        
        Returns:
            PIL Image if rendering is available, None otherwise.
        """
        if self.renderer is None:
            # No renderer - try to use pre-rendered image from dataset
            item = self.current_item
            if item is None:
                return None
            
            # Check if item has pre-rendered image path
            img_path = item.get("image_path", None) or item.get("init_image", None)
            if img_path:
                # Resolve relative path
                if self.jsonl_path:
                    full_path = resolve_rel_image(self.jsonl_path, img_path, self.dataset_root)
                    return safe_open_rgb(full_path)
            return None
        
        # Use real-time rendering
        try:
            # Get current camera extrinsics (camera-to-world)
            c2w = self.view_engine.get_pose()
            # Get image size from config
            width = self.config.image_width
            height = self.config.image_height

            # The formal renderer must use the same versioned camera as the
            # canonical scorer.  Legacy rows intentionally keep their old
            # unscaled K; only explicitly versioned R1 rows select H1.
            K, w2c = runtime_render_camera_parameters(
                self.current_item,
                c2w,
                self.camera_intrinsics,
                (width, height),
            )
            
            # Render (async call)
            image = _run_async(self.renderer.render_image_from_cam_param(
                camera_intrinsics=K,
                camera_extrinsics=w2c,
                width=width,
                height=height,
            ))
            
            return image
            
        except Exception as e:
            import traceback as _tb
            if getattr(self.config, "render_fail_fast", True):
                raise RuntimeError(f"ActiveSpatial rendering failed: {e}") from e
            print(f"[ActiveSpatialEnv] Rendering error: {e}\n{_tb.format_exc()}")
            return None
    
    def _record_image_quality(self, image: Optional[Image.Image]) -> None:
        """Track low-information frames caused by wall/inside-surface views."""
        if image is None or not getattr(self.config, "enable_low_info_frame_check", True):
            self.last_image_std = None
            self.last_low_info_frame = False
            return
        try:
            arr = np.asarray(image.convert("RGB"), dtype=np.float32)
            img_std = float(arr.std())
        except Exception:
            self.last_image_std = None
            self.last_low_info_frame = False
            return

        threshold = float(getattr(self.config, "low_info_image_std_threshold", 8.0))
        self.last_image_std = img_std
        self.last_low_info_frame = img_std < threshold
        if self.last_low_info_frame:
            self.low_info_frame_count += 1
            self.consecutive_low_info_frame_count += 1
        else:
            self.consecutive_low_info_frame_count = 0

    def _render(self, init_obs: bool = True, task_prompt: str = "", env_feedback: str = "") -> Dict[str, Any]:
        """
        Render the current observation.
        
        Args:
            init_obs: Whether this is the initial observation
            task_prompt: Task description for initial observation
            env_feedback: Environment feedback for action observations
            
        Returns:
            Observation dictionary with text and images
        """
        img_placeholder = self.config.get("image_placeholder", "<image>")
        prior_placeholder = self.config.get("spatial_prior_placeholder", "<prior_images>")
        
        # Get current pose info
        current_pose = c2w_extrinsic_to_se3(self.view_engine.get_pose())
        pose_str = format_pose6_deg(current_pose, normalize_zero=bool(self.config.get("pose_normalize_negative_zero", False)))
        
        # Render the current view image
        rendered_image = self._render_image()
        
        # Build spatial prior text for initial observation
        spatial_prior_text = ""
        if init_obs and self.config.enable_spatial_prior and self.spatial_prior_images:
            num_prior = len(self.spatial_prior_images)
            
            # Build view labels from poses metadata
            view_labels = []
            for i, pose_info in enumerate(self.spatial_prior_poses):
                view_name = pose_info.get("view_name", f"view_{i+1}")
                view_labels.append(f"[{view_name.replace('_', ' ').title()}]")
            
            # Build prior text with placeholders for each image
            prior_images_text = " ".join([f"{prior_placeholder}" for _ in range(num_prior)])
            view_labels_text = " | ".join(view_labels) if view_labels else ""
            
            spatial_prior_text = f"""Below are {num_prior} viewpoint images showing different perspectives of the scene. Use these to understand the spatial layout before navigating.
{prior_images_text}"""
            if view_labels_text:
                spatial_prior_text += f"\nViews: {view_labels_text}"
        
        # Optionally compute distance-to-target for metric-distance tasks
        dist_suffix = self._build_distance_suffix(current_pose)

        # Build observation string
        if init_obs:
            obs_str = init_observation_template(
                observation=f"{img_placeholder}\nCurrent camera pose: {pose_str}{dist_suffix}",
                task_prompt=task_prompt,
                spatial_prior=spatial_prior_text,
            )
        else:
            obs_str = action_template(
                observation=f"{img_placeholder}\nCurrent camera pose: {pose_str}{dist_suffix}",
                env_feedback=env_feedback,
                task_prompt=self._build_task_prompt(self.current_item),
            )
        
        # Add format prompt
        format_prompt_text = self.format_prompt_func(
            max_actions_per_step=self.config.max_actions_per_step,
            action_sep=self.config.action_sep,
            add_example=init_obs,
            format_example=self.config.get("prompt_format_example", "placeholder"),
        )
        obs_str += "\n" + format_prompt_text
        
        # Build images list - current view
        images = []
        if rendered_image is not None:
            images.append(rendered_image)
        else:
            # Rendering failed but obs_str still contains <image> placeholder.
            # Provide a blank gray placeholder so the observation structure stays
            # consistent (avoids "#images (0) != #<image> (1)" assertion failure).
            w = getattr(self.config, "image_width", 512)
            h = getattr(self.config, "image_height", 512)
            from PIL import Image as _PILImage
            images.append(_PILImage.new("RGB", (w, h), color=(128, 128, 128)))

        self._record_image_quality(images[0] if images else None)

        # Build multi-modal data
        multi_modal_data = {
            img_placeholder: images,
        }
        
        # Add spatial prior images for initial observation
        if init_obs and self.config.enable_spatial_prior and self.spatial_prior_images:
            multi_modal_data[prior_placeholder] = self.spatial_prior_images.copy()
        
        obs = {
            "obs_str": obs_str,
            "multi_modal_data": multi_modal_data,
        }
        
        return obs
    
    def _build_observation_from_image(
        self, 
        image: Image.Image, 
        init_obs: bool = True,
        task_prompt: str = "",
        env_feedback: str = "",
    ) -> Dict[str, Any]:
        """
        Build observation from an externally rendered image.
        
        This is used when rendering is handled by an external service
        (e.g., Ray Actor Pool) instead of the internal renderer.
        
        Args:
            image: PIL Image from external renderer
            init_obs: Whether this is the initial observation
            task_prompt: Task description for initial observation
            env_feedback: Environment feedback for action observations
            
        Returns:
            Observation dictionary with text and images
        """
        img_placeholder = self.config.get("image_placeholder", "<image>")
        prior_placeholder = self.config.get("spatial_prior_placeholder", "<prior_images>")
        
        # Get current pose info
        current_pose = c2w_extrinsic_to_se3(self.view_engine.get_pose())
        pose_str = format_pose6_deg(current_pose, normalize_zero=bool(self.config.get("pose_normalize_negative_zero", False)))
        
        # Build task prompt if not provided
        if not task_prompt and init_obs and self.current_item:
            task_prompt = self._build_task_prompt(self.current_item)
        
        # Build spatial prior text for initial observation
        spatial_prior_text = ""
        if init_obs and self.config.enable_spatial_prior and self.spatial_prior_images:
            num_prior = len(self.spatial_prior_images)
            
            # Build view labels from poses metadata
            view_labels = []
            for i, pose_info in enumerate(self.spatial_prior_poses):
                view_name = pose_info.get("view_name", f"view_{i+1}")
                view_labels.append(f"[{view_name.replace('_', ' ').title()}]")
            
            # Build prior text with placeholders for each image
            prior_images_text = " ".join([f"{prior_placeholder}" for _ in range(num_prior)])
            view_labels_text = " | ".join(view_labels) if view_labels else ""
            
            spatial_prior_text = f"""Below are {num_prior} viewpoint images showing different perspectives of the scene. Use these to understand the spatial layout before navigating.
{prior_images_text}"""
            if view_labels_text:
                spatial_prior_text += f"\nViews: {view_labels_text}"

        # Keep distance hint consistent with the normal _render path.
        dist_suffix = self._build_distance_suffix(current_pose)
        
        # Build observation string
        if init_obs:
            obs_str = init_observation_template(
                observation=f"{img_placeholder}\nCurrent camera pose: {pose_str}{dist_suffix}",
                task_prompt=task_prompt,
                spatial_prior=spatial_prior_text,
            )
        else:
            obs_str = action_template(
                observation=f"{img_placeholder}\nCurrent camera pose: {pose_str}{dist_suffix}",
                env_feedback=env_feedback if env_feedback else "Action executed.",
                task_prompt=self._build_task_prompt(self.current_item),
            )
        
        # Add format prompt
        format_prompt_text = self.format_prompt_func(
            max_actions_per_step=self.config.max_actions_per_step,
            action_sep=self.config.action_sep,
            add_example=init_obs,
            format_example=self.config.get("prompt_format_example", "placeholder"),
        )
        obs_str += "\n" + format_prompt_text
        
        # Build images list - current view
        images = []
        if image is not None:
            images.append(image)
        
        # Build multi-modal data
        multi_modal_data = {
            img_placeholder: images,
        }
        
        # Add spatial prior images for initial observation
        if init_obs and self.config.enable_spatial_prior and self.spatial_prior_images:
            multi_modal_data[prior_placeholder] = self.spatial_prior_images.copy()
        
        obs = {
            "obs_str": obs_str,
            "multi_modal_data": multi_modal_data,
        }
        
        return obs
    
    def system_prompt(self) -> str:
        """Get the system prompt for this environment (the arguments come from the config, so the SFT export
        check can build the same prompt: ActiveSpatialEnvConfig.system_prompt_arguments)."""
        return system_prompt(**self.config.system_prompt_arguments((self.current_item or {}).get("task_type", "")))
    
    def compute_reward(self) -> float:
        """Compute final reward for the episode."""
        return 0.0
    
    def close(self):
        """Close the environment and release resources."""
        if self.renderer is not None:
            try:
                # Close the async renderer
                _run_async(self.renderer.close())
            except Exception as e:
                print(f"[ActiveSpatialEnv] Error closing renderer: {e}")
            finally:
                self.renderer = None
                self._renderer_initialized = False
