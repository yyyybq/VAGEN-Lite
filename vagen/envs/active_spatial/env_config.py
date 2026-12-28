from ._compat import BaseEnvConfig
from dataclasses import dataclass, field, fields
from typing import Optional, List

# Reward type constants (aligned with ActiveVLN)
REWARD_ANSWER = "answer"
REWARD_POSE = "pose"
REWARD_COMBINED = "combined"

@dataclass
class ActiveSpatialEnvConfig(BaseEnvConfig):
    """Configuration class for the Active Spatial Intelligence environment.
    
    This environment involves navigating a camera in a 3D scene to reach a target pose
    relative to an object (e.g., moving to the front/back/left/right view of an object).
    
    Rendering Modes:
    ----------------
    - render_backend="client": Connect to remote GPU render server.
      Uses WebSocket for ws:// URLs and HTTP multipart for http:// URLs.
      Requires: client_url to be set (e.g., "ws://gpu-node:8777/render/interiorgs"
      or "http://gpu-node:8767/render")

    - render_backend="http": Connect to HTTP multipart render server.
      Requires: client_url to be set (e.g., "http://gpu-node:8767/render")
      
    - render_backend="local": Render locally using GPU
      Requires: gs_root pointing to directory containing {scene_id}.ply files
      
    - render_backend=None or "none": Use pre-rendered images from dataset
      Requires: dataset items to have "image_path" field
      
    Aligned with ActiveVLN's viewsuite_server/env_config.py for compatibility.
    """
    env_name: str = "active_spatial"
    
    # ====== Dataset Configuration ======
    jsonl_path: str = ""  # Path to dataset JSONL file
    require_verified_dataset: bool = False  # Frozen legacy runs retain their original contract.
    dataset_contract_path: str = ""
    dataset_root: str = ""  # Root path for resolving relative image paths
    total_lines: int = -1  # Number of lines in JSONL (-1 = auto-count)
    include_task_types: Optional[List[str]] = None  # Optional allow-list for JSONL task_type
    exclude_task_types: List[str] = field(default_factory=lambda: ["delta_control"])
    
    # ====== Rendering Configuration ======
    # Choose one of: "client", "http", "local", or None/empty
    render_backend: Optional[str] = "local"  # None = use pre-rendered images
    gpu_device: Optional[int] = None  # GPU device ID for local rendering (None = auto-detect from environment)
    
    # For render_backend="local" - local Gaussian Splatting rendering
    gs_root: str = ""  # Directory containing {scene_id}.ply files
    
    # For render_backend="client" - remote render server
    client_url: str = "ws://127.0.0.1:8777/render/interiorgs"  # WebSocket or HTTP render URL
    client_origin: Optional[str] = None  # Origin header for WebSocket connection
    render_fail_fast: bool = True  # Raise render errors instead of returning gray placeholder images
    
    # Image dimensions for rendering
    image_width: int = 512
    image_height: int = 512
    
    # Legacy compatibility (deprecated, use image_width/image_height)
    render_width: int = 512
    render_height: int = 512
    
    # ====== Camera Control Configuration ======
    # NOTE: ActiveVLN uses 0.3m/30deg as defaults, but we use smaller steps for finer control
    step_translation: float = 0.3  # Step size for translation (meters) - aligned with ActiveVLN
    step_rotation_deg: float = 30.0  # Step size for rotation (degrees) - aligned with ActiveVLN
    
    # ====== Reward Configuration ======
    reward_type: str = REWARD_COMBINED  # "answer", "pose", or "combined"
    format_reward: float = 0.2  # Reward for correct format
    answer_reward: float = 0.8  # Reward for correct answer (for QA tasks)
    success_reward: float = 1.0  # Reward for reaching target pose
    
    # ====== Spatial Potential Field Configuration ======
    # This enables task-driven dense reward based on geometric scoring
    enable_potential_field: bool = True  # Enable task-specific potential field scoring
    potential_field_position_weight: float = 0.7  # Weight for position component (used by total_score blending)
    potential_field_orientation_weight: float = 0.3  # Weight for orientation component (used by total_score blending)
    potential_field_reward_scale: float = 1.0  # Scale factor for potential field reward (used by delta/absolute/potential modes)
    use_visual_bbox_scoring: bool = True  # Use projected 3D bbox metrics as the main score for visual-relation tasks
    # ─── progress_mode ──────────────────────────────────────────────────────
    # "delta"     : r_t = scale·(Φ_t − Φ_{t-1})         (v17 default, telescoping ΔΦ shaping)
    # "absolute"  : r_t = scale·Φ_t·0.1                  (legacy "absolute" mode, NOT potential-based)
    # "potential" : r_t = scale·(γ·Φ_t − Φ_{t-1})        ★ v18_potential: true Ng1999 potential-based
    # "dual"      : r_t = α_p·(pos_t − pos_{t-1}) + α_o·(ori_t − ori_{t-1})  ★ v18_dual: decoupled channels
    potential_field_progress_mode: str = "delta"
    # Round 12 freeze (the user's decision of 2026-10-22, D-cond): the progress the canonical shaping score carries
    # (target_visibility.PROGRESS_VERSIONS): "product" (default, every condition score multiplied, unchanged) or
    # "grouped_gated" (0.25 frame + 0.25 face + 0.5 relation, the relation group only once the target is in frame).
    progress_version: str = "product"
    # Round 12 freeze, the dense-reward design variants (the user's 10th supplement of 2026-10-23), default off:
    # progress_weights: the frame, face and relation weights of a grouped progress version (None: 0.25 / 0.25 / 0.5);
    # milestone_rewards: the frame, face and relation rewards paid once, the first time in an episode each group is
    # fully met (target_visibility.new_milestones), replacing the per-turn potential difference (needs a grouped
    # progress version; None: the potential reward as before).
    progress_weights: Optional[List[float]] = None
    milestone_rewards: Optional[List[float]] = None
    # Round 13 (the user's 12th supplement, section 3, the optimal dense reward), default off: progress_version
    # "optimal" makes the shaping score phi = 1 - d / (d_star + optimal_progress_slack), clipped to [0, 1], 1 on
    # success, from the task's distance table in distance_tables_dir (data_gen.interiorgs_v10.distance_table:
    # <task_id>.npz, d = the pose's remaining minimum number of actions; a pose missing from the table counts 0).
    distance_tables_dir: Optional[str] = None
    optimal_progress_slack: int = 4
    # Reward line (phase 2, direction 1), default off: a pose missing from the table takes the smallest reachable
    # distance among its 26 neighbour cells (data_gen.interiorgs_v10.distance_table_near).
    optimal_progress_near: bool = False
    # The privileged critic (the user's supplement of 2026-11-13, gate 1 of docs/PREREG_PPO2.md;
    # vagen/feature_critic.py), default off: critic_features adds info["critic_features"] at reset and after every
    # step (critic_features.py: the pose's remaining minimum number of actions from the task's distance table in
    # critic_feature_tables_dir, the bearing sector and the distance condition of the task's object A, the family).
    # No reward, success rule or termination changes.
    critic_features: bool = False
    critic_feature_tables_dir: Optional[str] = None
    potential_field_gamma: float = 1.0   # ★ Ng1999 γ for "potential" mode. 1.0 ⇒ equivalent to "delta".
    # Reward-only ablation switches.  These do not disable the potential-field
    # scorer, canonical gate, success decision, or termination.  Defaults keep
    # the historical behavior byte-for-byte at the formula level.
    enable_potential_shaping_reward: bool = True
    enable_near_success_reward: bool = True
    enable_visibility_shaping_reward: bool = True
    # Per-channel reward scales for "dual" mode (S1 decoupled pos/ori shaping)
    position_reward_scale: float = 0.0     # ★ α_pos: scale for Δposition_score in "dual" mode
    orientation_reward_scale: float = 0.0  # ★ α_ori: scale for Δorientation_score in "dual" mode
    success_score_threshold: float = 0.95  # Score threshold for task success
    enable_auto_termination: bool = True  # Auto-terminate episode when score >= threshold (no need for 'done' action)
    # Round 9 switch: with auto-termination, check success after every executed action and stop at the first
    # success (canonical-metric tasks).  Default False: checked once, after all actions of the turn (R1, v10).
    success_check_each_action: bool = False

    # ─── AND-gate success criterion (S1 follow-up) ────────────────────────
    # When success_require_both=True, auto-termination requires BOTH the
    # position score AND the orientation score to clear their own thresholds
    # (success_position_threshold / success_orientation_threshold). This is
    # stricter than the default total-score gate (0.7·pos + 0.3·ori), which
    # can be satisfied by one channel alone (e.g. pos=0.43, ori=0 ⇒ total=0.30).
    # Set this to True (with reasonable per-channel thresholds, e.g. 0.5/0.5)
    # to force the policy to learn BOTH translation and rotation.
    success_require_both: bool = False
    success_position_threshold: float = 0.5
    success_orientation_threshold: float = 0.5

    # ====== v17 additions: action-space + reward-shape switches ======
    # Action-space preset. "legacy" = forward/back + turn + look_up/down (v11..v16),
    # "strafe" = forward/back/left/right + turn (no pitch). v17 uses "strafe".
    action_space: str = "legacy"
    # Whether the model is allowed to call the explicit `done` action. When
    # False, `done` becomes an invalid action and episodes can only end via
    # auto-termination or max_episode_steps. v17 disables explicit done to
    # remove the asymmetry between explicit-done penalty and auto-success.
    enable_explicit_done: bool = True
    # Non-telescoping "near-success" bonus: state reward that depends on the
    # current potential score (not its delta).
    #   near_success_mode = "constant":  bonus = near_success_bonus  iff score >= near_success_threshold
    #                                    (v17 default — sharp step function)
    #   near_success_mode = "sigmoid" :  bonus = near_success_bonus · σ(k·(score − near_success_threshold))
    #                                    ★ v18_sigmoid: smooth ramp, no cliff at threshold.
    #                                    near_success_bonus acts as the asymptotic peak amplitude;
    #                                    near_success_sigmoid_steepness controls slope (k).
    # Set near_success_bonus=0 to disable in either mode.
    near_success_threshold: float = 0.0
    near_success_bonus: float = 0.0
    near_success_mode: str = "constant"
    near_success_sigmoid_steepness: float = 10.0
    
    # ====== Legacy Per-Step Progress Reward Configuration ======
    # (Deprecated: Use potential field instead)
    enable_progress_reward: bool = False  # Whether to enable legacy per-step progress reward
    progress_reward_scale: float = 0.5  # Scale factor for progress reward
    progress_reward_mode: str = "delta"  # "delta", "delta_normalized", "potential", "scaled_delta"
    
    # ====== Legacy Approach Reward Configuration (aligned with ActiveVLN) ======
    # (Deprecated: Use potential field instead)
    enable_approach_reward: bool = False  # Whether to enable legacy pose-based approach reward
    pose_reward_base: float = 1.0  # Base reward for approach task
    success_distance: float = 1.0  # Distance threshold for success (meters)
    max_distance: float = 5.0  # Maximum distance for reward calculation
    transition_distance: float = 2.0  # Distance threshold for weight transition
    approach_reward_shaping: str = "weighted"  # "binary", "linear", "weighted", "exponential"
    
    # ====== Collision Detection Configuration ======
    # Prevents camera from passing through walls and objects
    enable_collision_detection: bool = True  # Enable collision detection
    collision_camera_radius: float = 0.15  # Camera collision sphere radius (meters)
    collision_floor_height: float = 0.3  # Minimum camera height (meters)
    collision_ceiling_height: float = 2.5  # Maximum camera height (meters)
    collision_safety_margin: float = 0.05  # Additional safety margin around objects
    collision_penalty: float = -0.15  # Penalty for collision attempts
    collision_invalidate_action: bool = True  # If True, collision actions don't move camera
    max_consecutive_collisions: int = 3  # Terminate only after repeated collision attempts
    consecutive_collision_penalty: float = -0.5  # Extra penalty when repeated collisions terminate
    # Round 10: how structure.json walls block movement and sight (collision_detector.WALL_MODELS).
    # "room_edges": the historical rule (R1, v10 up to round 9); "thick": walls are slabs of their thickness
    # with doors and floor-level openings cut out (v10 from round 10; the generator must use the same model).
    wall_model: str = "room_edges"
    # Round 9 switch: when a move of the turn is blocked, the feedback says how many of the turn's actions were
    # executed and which were blocked ("2 of 3 actions executed; blocked: move_backward (blocked by wall).").
    # Default False: "Action executed." whenever any move took effect, the collision message only when none did.
    collision_feedback_detail: bool = False
    # Experiment 3A (the user's decision 甲 of 2026-11-06, turn-mismatch RL), default None = off: an in-place turn
    # (turn_left / turn_right) is blocked when a disc of this radius (m; 0.25 = the PandaOmron base half-width) around
    # the camera's ground point meets a wall or an object box reaching into 0.1-1.0 m (CollisionDetector.
    # check_turn_footprint, the offline replay's rule; wall_model thick).  A blocked turn takes its step, leaves the
    # camera as it was, costs collision_penalty and is reported like a blocked move; translations keep their rule.
    # Not shown in the system prompt, not part of the dataset protocol.
    turn_footprint_radius: Optional[float] = None

    # ====== Low-Information Frame Configuration ======
    enable_low_info_frame_check: bool = True
    low_info_image_std_threshold: float = 8.0
    max_consecutive_low_info_frames: int = 3
    low_info_frame_penalty: float = -0.2
    
    # ====== Invalid Action Configuration ======
    invalid_format_penalty: float = -0.1  # Penalty for invalid format/actions
    # Round 12 freeze (the user's 3.1.2): when the strict reading finds no action, read the answer leniently
    # (utils.lenient_actions: spaces instead of underscores, the first complete action block, a missing opening
    # tag).  Default off: every answer is read as before.
    lenient_parse: bool = False
    # Round 12 freeze (the user's 3.1.3): the penalty the env applies to an answer it reads no action in, when set
    # (e.g. -0.5); None (default): invalid_format_penalty.  The system prompt keeps showing invalid_format_penalty,
    # the SFT conversations' text, as it does not show the dense reward's progress term either.
    invalid_penalty_override: Optional[float] = None
    max_consecutive_invalid_actions: int = 3  # Terminate episode after this many consecutive invalid actions
    premature_done_penalty: float = -0.3  # Penalty when 'done' is called without reaching the target
    
    # ====== Visibility & Occlusion Configuration ======
    # Ensures the agent can actually SEE the target, not just reach correct position
    enable_visibility_check: bool = True  # Enable visibility-based rewards
    visibility_reward_scale: float = 0.3  # Scale for visibility reward component
    fov_horizontal: float = 90.0  # Horizontal field of view (degrees)  [was 60 pre-v20]
    fov_vertical: float = 90.0    # Vertical field of view (degrees)  [was 60 pre-v20]
    min_visible_screen_coverage: float = 0.02  # Minimum screen coverage to be "visible"
    
    # ====== Action Efficiency Configuration ======
    # Penalizes unnecessary steps to encourage efficient navigation
    enable_step_penalty: bool = True  # Enable per-step penalty
    step_penalty: float = -0.01  # Small penalty per step (encourages efficiency)
    
    # ====== Prompt Configuration ======
    prompt_format: str = "free_think"  # "free_think", "no_think", "approach"
    # Round 9 (next data version; default "legacy", the text R1 and v10 trained with): "actual" makes the system
    # prompt's Rewards block list the reward terms this env applies.  The SFT export's system_prompt.reward_text
    # (and any non-default reward setting) must match.
    prompt_reward_text: str = "legacy"
    # Round 12 freeze (the user's 3.1.1): the format line shows "placeholder" names (default, the text every model up
    # to round 12 trained with: action1|action2|...) or real "action_names" (prompt.FORMAT_EXAMPLES).  The SFT
    # export's format_example must match (training_prep rl-config checks it against the start model's SFT
    # conversations).
    prompt_format_example: str = "placeholder"
    history_window_size: int = 1  # Observations retained, including the current frame
    max_actions_per_step: int = 5  # Maximum actions allowed per step
    action_sep: str = "|"  # Separator for multiple actions
    image_placeholder: str = "<image>"  # Placeholder for image in prompt
    use_task_description: bool = True  # Prefer dataset task_description over generic preset text
    # Round 9 (next data version; default off): print a pose value that rounds to zero as "0.00", never "-0.00"
    # (the SFT export option of the same name must match).
    pose_normalize_negative_zero: bool = False
    enable_occlusion_task_guidance: bool = False  # Add occlusion-specific strategy text to the Task line (off: privileged hints)
    enable_occlusion_occluder_hint: bool = False  # Add occluder relative direction/distance from the live pose (off: privileged)
    # Success rule.  Default: the canonical metric AND every target the task needs is clearly visible
    # (target_visibility.py: at least one face in frame, unhidden and large enough).  True: the R1 rule
    # (canonical metric only), for evaluating R1 models exactly as they were trained.
    r1_legacy_success: bool = False
    special_token_list: Optional[List[str]] = field(
        default_factory=lambda: ["<think>", "</think>", "<action>", "</action>"]
    )
    
    # ====== Episode Configuration ======
    max_episode_steps: int = 50  # step_budget in ActiveVLN
    turn_budget: int = 20  # Max turns (for multi-turn interaction)
    
    # ====== Multi-Frame Spatial Prior Configuration ======
    # When enabled, the environment will look for pre-rendered spatial prior images
    # in the dataset (fields: "spatial_prior_images" or "prior_image_paths")
    # The number and type of prior images is determined by the dataset, not here.
    enable_spatial_prior: bool = False  # Enable reading spatial prior from dataset
    spatial_prior_placeholder: str = "<prior_images>"  # Placeholder for prior images in prompt

    # ── Distance-to-target in observation ─────────────────────────────────────
    # When True, each observation includes "Distance to target: X.XX m".
    # This gives the model explicit odometry for metric-distance tasks
    # (e.g. delta_control: "move to 0.69 m away") where single-image depth
    # estimation is not reliable and WINDOW_SIZE=1 provides no history.
    enable_distance_in_obs: bool = False

    def __post_init__(self):
        """Post-initialization validation."""
        if self.history_window_size < 1:
            raise ValueError("history_window_size must be positive")
        # the answer format rides on prompt_format_example (2026-12-28): an unknown value must not silently fall back
        # to the old reading (every answer would be unreadable)
        from .prompt import FORMAT_EXAMPLES

        if self.prompt_format_example not in FORMAT_EXAMPLES:
            raise ValueError(f"prompt_format_example must be one of {FORMAT_EXAMPLES}, not "
                             f"{self.prompt_format_example!r}")
        if self.prompt_format_example in ("json_delta", "json_delta_think"):
            wrong = [name for name, bad in (
                ("lenient_parse", bool(self.lenient_parse)), ("enable_explicit_done", bool(self.enable_explicit_done)),
                ("turn_footprint_radius", getattr(self, "turn_footprint_radius", None) is not None),
                ("r1_legacy_success", bool(self.r1_legacy_success)),
                ("collision_invalidate_action", not self.collision_invalidate_action),
                ("enable_auto_termination", not self.enable_auto_termination),
                ("max_consecutive_collisions", bool(self.max_consecutive_collisions)),
                ("prompt_format", self.prompt_format != "no_think"),
                ("prompt_reward_text", self.prompt_reward_text != "actual"),
                ("max_actions_per_step", self.max_actions_per_step * self.step_rotation_deg >= 180.0)) if bad]
            if wrong:
                raise ValueError(f"the continuous action does not support this setting of {wrong}")
        # Sync legacy render dimensions
        if self.image_width == 512 and self.render_width != 512:
            self.image_width = self.render_width
        if self.image_height == 512 and self.render_height != 512:
            self.image_height = self.render_height
        
        # Note: gpu_device will be auto-detected at render time if None
        # Don't set it here to avoid saving CPU-detected value to dataset
    
    def get(self, key: str, default=None):
        """Get configuration value by key."""
        return getattr(self, key, default)

    def system_prompt_arguments(self, task_type: str = "") -> dict:
        """The arguments the env passes to prompt.system_prompt (ActiveSpatialEnv.system_prompt).  Shared with the
        SFT export check (data_gen/interiorgs_v10/training_prep.py prompt_mismatches), so RL and SFT prompts are
        compared with every setting the env itself uses."""
        return dict(
            format=self.prompt_format,
            step_translation=self.step_translation,
            step_rotation_deg=self.step_rotation_deg,
            # Thread the per-step action budget and reward scalars from config so the system prompt agrees
            # with the user-side format prompt (which already parameterises `max_actions_per_step`).
            max_actions_per_step=getattr(self, "max_actions_per_step", 1),
            action_sep=getattr(self, "action_sep", "|"),
            format_reward=getattr(self, "format_reward", 0.2),
            invalid_format_penalty=getattr(self, "invalid_format_penalty", -0.1),
            success_reward=getattr(self, "success_reward", 1.0),
            task_type=task_type,
            # v17: action-space + done switch
            action_space=getattr(self, "action_space", "legacy"),
            enable_explicit_done=getattr(self, "enable_explicit_done", True),
            # round 9: "actual" lists the reward terms below instead of the legacy lines
            reward_text=getattr(self, "prompt_reward_text", "legacy"),
            # round 12 freeze: placeholder or real action names in the "Response format" line
            format_example=getattr(self, "prompt_format_example", "placeholder"),
            max_consecutive_invalid_actions=self.max_consecutive_invalid_actions,
            enable_step_penalty=self.enable_step_penalty,
            step_penalty=self.step_penalty,
            collision_penalty=self.collision_penalty,
            max_consecutive_collisions=self.max_consecutive_collisions,
            consecutive_collision_penalty=self.consecutive_collision_penalty,
            enable_low_info_frame_check=self.enable_low_info_frame_check,
            max_consecutive_low_info_frames=self.max_consecutive_low_info_frames,
            low_info_frame_penalty=self.low_info_frame_penalty,
        )
    
    @property
    def cache_key(self) -> str:
        """Cache key for resource pool reuse (aligned with ActiveVLN)."""
        import hashlib
        import json
        cache_fields = ["render_backend", "gs_root", "client_url"]
        cache_dict = {f: getattr(self, f, "") for f in cache_fields}
        return hashlib.sha256(json.dumps(cache_dict, sort_keys=True).encode()).hexdigest()[:16]
    
    def config_id(self) -> str:
        """Generate a unique identifier for this configuration."""
        id_fields = ["render_backend", "max_actions_per_step", "step_translation", "step_rotation_deg"]
        id_str = ",".join([f"{field.name}={getattr(self, field.name)}" for field in fields(self) if field.name in id_fields])
        return f"ActiveSpatialEnvConfig({id_str})"


if __name__ == "__main__":
    config = ActiveSpatialEnvConfig()
    print(config.config_id())
