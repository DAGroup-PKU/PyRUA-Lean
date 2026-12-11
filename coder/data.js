/* Single source of truth for the PyRUA-Coder 1.0 Blog.
 * Update metrics, curves, or real-robot demo paths here; charts and widgets re-render automatically. */
window.BLOG_DATA = {
  FINAL_MODE: true,

  palette: {
    ours: "#8C0000",
    sft: "#525352",
    oursMid: "#525352",
    oursLight: "#C89090",
    oursSoft: "#F3F3F3",
    vla: "#7E7E7E",
    pear: "#9E9E9E",
    vlm: "#B3B3B3",
    base: "#C7C7C7",
    ink: "#191919",
    mute: "#666666",
    grid: "#E6E6E6",
    axis: "#7A7A7A",
  },

  heroDemos: [
    {
      id: "drawing",
      tab: "Pen Drawing",
      badge: "1× REAL-TIME · RTX 4090",
      telemetry: "Single RTX 4090 Local · 176.5 s · 8 calls",
      video: "media/real_coder_draw_portrait_raw_1x.mp4",
      hudMode: false,
      live: "draw",
      liveSync: "drawClip",
      goal: "assets/goal_portrait.jpg",
      goalAlt: "Reference line-art portrait to draw",
      objPos: "25% 50%",
      title: "Line-Art Portrait Drawing with a Pen (1× Real-Time)",
      caption: "<b>Pen drawing, 1× real time.</b> Given a reference portrait, PyRUA-Coder 1.0 extracts single-line strokes in Python, maps 21 strokes onto the whiteboard, calibrates contact height by touch, and draws all strokes in five batches (176.5 s, 8 model calls).",
    },
    {
      id: "realtime",
      tab: "4-Block Goal Stacking",
      badge: "1× REAL-TIME · RTX 4090",
      telemetry: "Single RTX 4090 Local · 97.1 s · 14 calls",
      video: "media/real_coder_goal_stack_raw_1x.mp4",
      hudMode: false,
      live: "coder",
      liveSync: "coderClip",
      goal: "assets/goal_stack.jpg",
      goalAlt: "Target 4-block stacking goal",
      title: "Visual Goal-Conditioned 4-Block Stacking (1× Real-Time)",
      caption: "<b>4-block visual goal stacking, 1× real time.</b> Unedited dual-arm Franka execution running locally on a single RTX 4090 GPU: finishes in 97.1 s across 14 compact Python cells with zero real-robot training data.",
    },
    {
      id: "codereplay",
      tab: "Executed Code & Self-Correction",
      badge: "1× REAL-TIME · EXECUTED CODE",
      telemetry: "14 executed Python cells · calls 10–13 inspect and re-seat the top block",
      video: "media/real_coder_goal_stack_code_1x.mp4",
      hudMode: true,
      goal: "assets/goal_stack.jpg",
      goalAlt: "Target 4-block stacking goal",
      title: "Every Executed Python Cell Synced to 1× Real-Time Control",
      caption: "<b>Executed code &amp; closed-loop recovery.</b> On calls 10–13, PyRUA-Coder 1.0 zooms in on the top yellow block, detects a slight tilt, regrasps it, squares its orientation, and re-seats it before finishing.",
    },
  ],

  // §2.1 Unified Harness Embodiment Cards (exact physical specs across 4 sims + real Franka)
  embodimentCards: [
    {
      key: "libero", tab: "LIBERO", badge: "In-Domain · MuJoCo",
      name: "Single-Arm Franka Panda",
      arms: "Single arm ('right'), 7-DOF revolute, operational-space control",
      base: "Right [0.000, −0.450, 0.777] m (+1.2 cm above table)",
      gripper: "Parallel two-finger (0.001–0.077 m opening)",
      cameras: "cam_head (fixed, whole table) + cam_right_wrist (480×640, RGB-D)",
      budget: "220–520 native actions (suite horizon) · 100 Python calls",
      role: "In-domain single-arm training & evaluation + counterfactual LIBERO-PRO",
    },
    {
      key: "robodojo", tab: "RoboDojo", badge: "In-Domain · Isaac Sim",
      name: "Dual-Arm ARX-X5",
      arms: "Dual arms ('left', 'right'), 6-DOF revolute each, joint-position control",
      base: "Left [−0.300, −0.450, 0.765] m · Right [+0.300, −0.450, 0.765] m",
      gripper: "Parallel two-finger (0.002–0.111 m opening)",
      cameras: "cam_head (96×80°) + left/right wrists (78×62°, 480×640, RGB-D)",
      budget: "Task-specific native action horizon · 100 Python calls",
      role: "In-domain 54-task bimanual training & held-out evaluation",
    },
    {
      key: "robotwin", tab: "RoboTwin 2.0", badge: "Zero-Shot · SAPIEN 3",
      name: "Dual-Arm Aloha-Agilex",
      arms: "Dual arms ('left', 'right'), 6-DOF revolute each, joint-position control",
      base: "Left [−0.302, −0.451, 0.814] m · Right [+0.302, −0.450, 0.813] m",
      gripper: "Parallel two-finger (0.000–0.088 m opening)",
      cameras: "cam_head (48×37°) + left/right wrists (48×37°, 480×640, RGB-D)",
      budget: "1,500 native actions · 100 Python calls",
      role: "100% zero-shot unseen 50-task bimanual benchmark",
    },
    {
      key: "robolab", tab: "RoboLab-120", badge: "Zero-Shot · Isaac Sim",
      name: "Single-Arm Panda + Robotiq 2F-85",
      arms: "Single arm ('right'), 7-DOF revolute, joint-position control",
      base: "Right [0.000, −0.450, 0.761] m (left-shoulder angled head view, 38°)",
      gripper: "Robotiq 2F-85 parallel two-finger (0.001–0.084 m opening)",
      cameras: "cam_head (104×72°) + cam_right_wrist (88×57°, RGB-D)",
      budget: "900 native actions · 100 Python calls",
      role: "100% zero-shot unseen 120-task tabletop benchmark & new gripper",
    },
    {
      key: "franka", tab: "Real Dual-Arm Franka", badge: "Zero-Shot · Physical",
      name: "Dual-Arm Franka Research 3 + Robotiq 2F-85",
      arms: "Dual arms ('left', 'right'), 7-DOF revolute each, canonical table frame",
      base: "Left [−0.052, −0.450, 0.995] m · Right [+0.052, −0.450, 1.001] m",
      gripper: "Dual Robotiq 2F-85 parallel two-finger (0.000–0.086 m opening)",
      cameras: "Head ZED-M stereo (51×40°) + dual wrist RealSense D405 (78×63°)",
      budget: "Local single 48 GB RTX 4090 FP8 serving · 0 real-robot demonstrations",
      role: "100% zero-shot sim-to-real deployment with identical prompt prefix",
    },
  ],

  // §2.2 Unified action is Table 1, written directly in index.html (12-04).

  // §2.3 Perception stack ablation (weakest -> strongest on LIBERO-PRO, plus dual-arm RoboDojo)
  perceptionAblation: {
    steps: ["Full", "−SAM3", "−Depth", "−Calib"],
    stepNames: ["Full Harness", "No SAM3 (locate/segment)", "No Depth (calib kept)", "RGB Only (no calib)"],
    rows: [
      { model: "Qwen3.8-27B (xhigh)", bench: "LIBERO-PRO", n: 160, sr: [28.8, 22.5, 12.5, 0.0], k: [46, 36, 20, 0],
        step: ["", "−6.3 pp", "−10.0 pp", "−12.5 pp"],
        badge: "Collapses to 0.0%", calib: "−12.5", total: "−28.8" },
      { model: "GPT-6 Astra (high)", bench: "LIBERO-PRO", n: 800, sr: [69.3, 66.0, 67.1, 36.9], k: [554, 528, 537, 295],
        step: ["", "−3.3 pp", "+1.1 pp", "−30.2 pp"],
        badge: "−Calib −30.2 pp", calib: "−30.2", total: "−32.4" },
      { model: "GPT-6.1 Sol (high)", bench: "LIBERO-PRO", n: 800, sr: [70.0, 69.9, 65.4, 22.4], k: [560, 559, 523, 179],
        step: ["", "−0.1 pp", "−4.5 pp", "−43.0 pp"],
        badge: "−Calib −43.0 pp", calib: "−43.0", total: "−47.6" },
      { model: "GPT-6.2 Astra (high)", bench: "LIBERO-PRO", n: 800, sr: [81.8, 85.8, 81.4, 77.6], k: [654, 686, 651, 621],
        step: ["", "+4.0 pp", "−4.4 pp", "−3.8 pp"],
        badge: "−Calib −3.8 pp (Robust)", calib: "−3.8", total: "−4.2", mild: true },
      { model: "Qwen3.8-27B (xhigh)", bench: "RoboDojo", n: 270, sr: [8.5, 6.3, 2.2, 0.4], k: [23, 17, 6, 1], rd: true,
        step: ["", "−2.2 pp", "−4.1 pp", "−1.8 pp"],
        badge: "Collapses to 0.4%", calib: "−1.8", total: "−8.1" },
      { model: "GPT-6 Astra (high)", bench: "RoboDojo", n: 270, sr: [46.7, 44.1, 38.9, 22.6], k: [126, 119, 105, 61], rd: true,
        step: ["", "−2.6 pp", "−5.2 pp", "−16.3 pp"],
        badge: "−Calib −16.3 pp", calib: "−16.3", total: "−24.1" },
      { model: "GPT-6.1 Sol (high)", bench: "RoboDojo", n: 270, sr: [44.1, 37.0, 38.1, 22.6], k: [119, 100, 103, 61], rd: true,
        step: ["", "−7.1 pp", "+1.1 pp", "−15.5 pp"],
        badge: "−Calib −15.5 pp", calib: "−15.5", total: "−21.5" },
      { model: "GPT-6.2 Astra (high)", bench: "RoboDojo", n: 270, sr: [60.7, 57.8, 52.6, 44.8], k: [164, 156, 142, 121], rd: true,
        step: ["", "−2.9 pp", "−5.2 pp", "−7.8 pp"],
        badge: "−Calib −7.8 pp", calib: "−7.8", total: "−15.9", mild: true },
    ],
  },

  // §3.3 Controlled SFT Ablation: With # Comments vs. Without # Comments
  sftCommentsAblation: [
    { bench: "LIBERO", sub: "200 eps", zone: "id", notes: 75.5, plain: 76.5, nTok: 1768, pTok: 1173 },
    { bench: "LIBERO-PRO", sub: "800 eps", zone: "id", notes: 66.1, plain: 65.1, nTok: 1910, pTok: 1205 },
    { bench: "RoboDojo", sub: "270 eps", zone: "id", notes: 19.6, plain: 18.9, nTok: 8497, pTok: 6290 },
    { bench: "RoboTwin 2.0", sub: "245 eps", zone: "ood", notes: 48.6, plain: 42.0, nTok: 3921, pTok: 2683 },
    { bench: "RoboLab-120", sub: "240 eps", zone: "ood", notes: 52.5, plain: 40.4, nTok: 8015, pTok: 6781 },
  ],

  // §3.1 Live Multi-Sim RL Overall Reward Curve (0..1 balanced mean; 195 rollouts -> steps 2..390; final checkpoint it195 = step 390;
  // paper/pyrua-coder/_scratch/it195_curve/curve_it195.json, rollouts 0-164 equal the it165 arrays)
  rlCurves: {
    stepsPerRollout: 2,
    rollouts: 195,
    raw:    [0.57,0.434,0.525,0.579,0.485,0.564,0.555,0.532,0.478,0.563,0.533,0.568,0.605,0.576,0.549,0.523,0.547,0.558,0.479,0.509,0.567,0.539,0.512,0.554,0.456,0.555,0.6,0.513,0.584,0.489,0.653,0.545,0.586,0.609,0.57,0.574,0.575,0.674,0.54,0.485,0.462,0.665,0.574,0.57,0.554,0.632,0.575,0.55,0.579,0.594,0.533,0.546,0.634,0.592,0.575,0.582,0.627,0.542,0.678,0.636,0.57,0.646,0.573,0.561,0.605,0.489,0.688,0.571,0.598,0.618,0.655,0.673,0.618,0.566,0.655,0.622,0.606,0.649,0.611,0.61,0.662,0.658,0.697,0.648,0.663,0.628,0.689,0.607,0.67,0.685,0.655,0.666,0.715,0.651,0.621,0.646,0.625,0.65,0.652,0.62,0.599,0.619,0.719,0.521,0.693,0.684,0.654,0.707,0.689,0.637,0.667,0.591,0.671,0.689,0.679,0.642,0.696,0.627,0.663,0.745,0.676,0.621,0.718,0.599,0.714,0.7,0.709,0.721,0.686,0.726,0.702,0.726,0.65,0.721,0.747,0.709,0.758,0.689,0.729,0.71,0.749,0.726,0.708,0.577,0.741,0.665,0.725,0.699,0.736,0.696,0.744,0.724,0.77,0.717,0.742,0.721,0.7,0.715,0.711,0.746,0.72,0.76,0.768,0.694,0.722,0.78,0.759,0.761,0.691,0.769,0.75,0.757,0.748,0.706,0.761,0.752,0.701,0.743,0.727,0.555,0.758,0.756,0.78,0.795,0.767,0.773,0.741,0.714,0.812,0.712,0.727,0.753,0.743,0.749,0.763],
    sm:     [0.527,0.519,0.526,0.53,0.525,0.531,0.537,0.53,0.542,0.548,0.551,0.553,0.56,0.557,0.561,0.548,0.534,0.533,0.532,0.53,0.531,0.517,0.527,0.54,0.533,0.539,0.536,0.55,0.563,0.567,0.568,0.577,0.575,0.587,0.59,0.59,0.575,0.554,0.568,0.568,0.567,0.55,0.563,0.576,0.589,0.576,0.579,0.574,0.573,0.573,0.575,0.579,0.579,0.584,0.585,0.604,0.605,0.601,0.612,0.61,0.601,0.61,0.583,0.59,0.59,0.584,0.59,0.603,0.613,0.632,0.614,0.626,0.63,0.628,0.627,0.618,0.617,0.631,0.631,0.642,0.648,0.65,0.652,0.664,0.656,0.657,0.656,0.657,0.657,0.67,0.664,0.666,0.663,0.654,0.653,0.651,0.638,0.63,0.63,0.641,0.626,0.632,0.636,0.641,0.657,0.667,0.655,0.676,0.661,0.659,0.664,0.66,0.654,0.662,0.656,0.667,0.677,0.675,0.667,0.678,0.664,0.677,0.682,0.677,0.683,0.692,0.694,0.708,0.71,0.703,0.705,0.708,0.712,0.716,0.714,0.715,0.723,0.727,0.724,0.724,0.698,0.706,0.697,0.699,0.692,0.693,0.691,0.715,0.713,0.728,0.727,0.733,0.731,0.731,0.727,0.725,0.722,0.722,0.725,0.731,0.731,0.732,0.741,0.743,0.749,0.739,0.739,0.747,0.752,0.748,0.74,0.74,0.749,0.739,0.738,0.734,0.706,0.714,0.713,0.717,0.731,0.734,0.741,0.767,0.761,0.769,0.759,0.749,0.747,0.743,0.744,0.751,0.741,0.747,0.752],
    libRaw: [0.768,0.562,0.674,0.638,0.6,0.733,0.72,0.625,0.574,0.653,0.695,0.683,0.802,0.72,0.642,0.659,0.606,0.684,0.594,0.658,0.713,0.705,0.598,0.693,0.708,0.635,0.725,0.611,0.77,0.596,0.793,0.704,0.68,0.685,0.694,0.682,0.707,0.807,0.688,0.601,0.574,0.839,0.688,0.708,0.683,0.817,0.7,0.668,0.677,0.643,0.649,0.567,0.737,0.648,0.71,0.716,0.763,0.66,0.814,0.792,0.662,0.741,0.686,0.65,0.714,0.728,0.794,0.65,0.688,0.79,0.764,0.836,0.719,0.722,0.747,0.659,0.758,0.773,0.69,0.757,0.783,0.782,0.82,0.725,0.744,0.691,0.853,0.722,0.688,0.811,0.754,0.859,0.845,0.706,0.708,0.637,0.805,0.711,0.808,0.691,0.707,0.758,0.851,0.779,0.798,0.774,0.753,0.811,0.868,0.713,0.763,0.695,0.812,0.798,0.767,0.731,0.871,0.73,0.792,0.886,0.826,0.726,0.801,0.675,0.824,0.875,0.828,0.823,0.821,0.849,0.747,0.803,0.812,0.786,0.912,0.864,0.886,0.805,0.832,0.81,0.836,0.845,0.801,0.822,0.838,0.814,0.81,0.774,0.808,0.797,0.8,0.859,0.822,0.84,0.81,0.845,0.777,0.768,0.832,0.821,0.803,0.878,0.861,0.776,0.824,0.848,0.843,0.885,0.804,0.869,0.845,0.904,0.813,0.845,0.852,0.869,0.841,0.847,0.839,0.803,0.812,0.877,0.844,0.885,0.881,0.862,0.847,0.775,0.874,0.816,0.798,0.852,0.86,0.819,0.896],
    rdRaw:  [0.371,0.305,0.376,0.52,0.369,0.394,0.391,0.438,0.382,0.473,0.372,0.453,0.409,0.431,0.456,0.388,0.488,0.432,0.364,0.361,0.421,0.373,0.426,0.415,0.203,0.476,0.474,0.416,0.399,0.381,0.512,0.386,0.493,0.532,0.447,0.467,0.443,0.541,0.392,0.369,0.351,0.49,0.461,0.431,0.425,0.447,0.45,0.432,0.481,0.544,0.417,0.524,0.531,0.536,0.441,0.448,0.49,0.425,0.541,0.479,0.477,0.55,0.461,0.471,0.497,0.249,0.581,0.492,0.508,0.446,0.546,0.51,0.517,0.41,0.563,0.584,0.453,0.526,0.532,0.462,0.541,0.534,0.575,0.57,0.582,0.565,0.524,0.493,0.653,0.559,0.556,0.472,0.585,0.596,0.534,0.655,0.445,0.589,0.495,0.55,0.491,0.48,0.587,0.263,0.588,0.594,0.556,0.603,0.511,0.561,0.571,0.487,0.529,0.58,0.59,0.553,0.521,0.525,0.534,0.605,0.527,0.516,0.634,0.523,0.605,0.525,0.589,0.62,0.551,0.603,0.656,0.649,0.488,0.656,0.581,0.554,0.629,0.573,0.627,0.61,0.662,0.606,0.616,0.332,0.644,0.515,0.639,0.624,0.665,0.594,0.688,0.59,0.719,0.594,0.674,0.596,0.622,0.662,0.59,0.67,0.636,0.641,0.675,0.612,0.621,0.712,0.675,0.637,0.578,0.67,0.655,0.61,0.684,0.566,0.67,0.636,0.562,0.638,0.614,0.308,0.705,0.636,0.716,0.706,0.652,0.685,0.634,0.653,0.75,0.608,0.656,0.655,0.627,0.68,0.631],
  },

  // §3.1 Right panel: In-domain held-out Base (direct) -> SFT -> RL gains + GPT-6 Astra direct EEF reference
  rlInDomainEval: [
    { bench: "LIBERO", sub: "200 eps", base: 3.0, sft: 75.5, rl: 88.5, gpt6: 77.5, gpt6Src: "PEAR EEF-as-Action harness (155/200)" },
    { bench: "LIBERO-PRO", sub: "800 eps", base: 3.6, sft: 66.1, rl: 80.6, gpt6: 73.1, gpt6Src: "PEAR EEF-as-Action harness (585/800)" },
    { bench: "RoboDojo", sub: "270 eps", base: 2.6, sft: 19.6, rl: 34.1, gpt6: 22.48, gpt6Src: "RoboDojo public leaderboard (22.48%)" },
  ],

  // §3.2 Unified 5-Benchmark Visual Overview (1,755 eps/model; full table in Appendix Table A2)
  // PEAR uses our identical-protocol own-harness reproduction across all 5 benchmarks (1,755 eps).
  // 12-02 night: success rates over the protocol totals (an episode that fails to run counts as a failure); this block is not rendered.
  mainBenchmarks: [
    {
      key: "libero", name: "LIBERO", sub: "In-Domain · 200 eps",
      rows: [
        { name: "Qwen3.8 Base (direct)", sr: 2.0, tok: "2.6k", grp: "base" },
        { name: "Qwen3.8 Base (xhigh)", sr: 21.0, tok: "72.6k", grp: "vlm", key: true },
        { name: "Flash-Next (xhigh)", sr: 48.5, tok: "42.6k", grp: "vlm" },
        { name: "GPT-6 Astra (high)", sr: 64.0, tok: "1.8k", grp: "vla" },
        { name: "GPT-6.1 Sol (high)", sr: 68.0, tok: "2.0k", grp: "vla" },
        { name: "PyRUA-Coder 1.0 (SFT)", sr: 73.5, tok: "1.8k", grp: "oursMid", key: true },
        { name: "PEAR", sr: 75.5, tok: "48.4k", grp: "pear", key: true },
        { name: "GPT-6 Astra (max)", sr: 76.5, tok: "4.7k", grp: "vla" },
        { name: "Gemini-4 Neon (high)", sr: 78.0, tok: "13.6k", grp: "vla" },
        { name: "GPT-6.2 Astra (high)", sr: 85.5, tok: "1.3k", grp: "vla", key: true },
        { name: "PyRUA-Coder 1.0 (RL)", sr: 85.5, tok: "1.7k", grp: "ours", key: true },
      ],
    },
    {
      key: "libpro", name: "LIBERO-PRO", sub: "Counterfactual · 800 eps",
      rows: [
        { name: "Qwen3.8 Base (direct)", sr: 2.1, tok: "2.9k", grp: "base" },
        { name: "Qwen3.8 Base (xhigh)", sr: 19.4, tok: "69.3k", grp: "vlm", key: true },
        { name: "Flash-Next (xhigh)", sr: 41.8, tok: "44.3k", grp: "vlm" },
        { name: "π0.5 (VLA, reported)", sr: 53.3, tok: "—", grp: "base" },  // from PEAR's blog (its Fig. 3); the π0.5 paper does not report it
        { name: "PEAR", sr: 62.4, tok: "55.0k", grp: "pear", key: true },
        { name: "PyRUA-Coder 1.0 (SFT)", sr: 63.2, tok: "1.9k", grp: "oursMid", key: true },
        { name: "GPT-6.1 Sol (high)", sr: 65.0, tok: "2.0k", grp: "vla" },
        { name: "GPT-6 Astra (high)", sr: 65.3, tok: "1.9k", grp: "vla" },
        { name: "Gemini-4 Neon (high)", sr: 74.8, tok: "16.8k", grp: "vla" },
        { name: "GPT-6 Astra (max)", sr: 76.1, tok: "5.1k", grp: "vla" },
        { name: "GPT-6.2 Astra (high)", sr: 77.4, tok: "1.4k", grp: "vla", key: true },
        { name: "PyRUA-Coder 1.0 (RL)", sr: 75.1, tok: "1.8k", grp: "ours", key: true },
      ],
    },
    {
      key: "robodojo", name: "RoboDojo", sub: "54-Task Bimanual · 270 eps",
      rows: [
        { name: "Qwen3.8 Base (direct)", sr: 2.6, tok: "14.5k", grp: "base" },
        { name: "PEAR", sr: 2.6, tok: "159.9k", grp: "pear", key: true },
        { name: "Qwen3.8 Base (xhigh)", sr: 8.5, tok: "151.3k", grp: "vlm", key: true },
        { name: "Flash-Next (xhigh)", sr: 15.9, tok: "114.8k", grp: "vlm" },
        { name: "PyRUA-Coder 1.0 (SFT)", sr: 19.6, tok: "8.5k", grp: "oursMid", key: true },
        { name: "GPT-6.1 Sol (high)", sr: 43.7, tok: "8.0k", grp: "vla" },
        { name: "GPT-6 Astra (high)", sr: 46.7, tok: "6.2k", grp: "vla" },
        { name: "Gemini-4 Neon (high)", sr: 47.4, tok: "70.3k", grp: "vla" },
        { name: "GPT-6 Astra (max)", sr: 53.0, tok: "21.4k", grp: "vla" },
        { name: "GPT-6.2 Astra (high)", sr: 60.7, tok: "4.5k", grp: "vla", key: true },
        { name: "PyRUA-Coder 1.0 (RL)", sr: 27.4, tok: "8.5k", grp: "ours", key: true },
      ],
    },
    {
      key: "robotwin", name: "RoboTwin 2.0", sub: "Zero-Shot Bimanual · 245 eps",
      rows: [
        { name: "PEAR", sr: 12.2, tok: "175.9k", grp: "pear", key: true },
        { name: "Qwen3.8 Base (direct)", sr: 18.0, tok: "8.7k", grp: "base" },
        { name: "PyRUA-Coder 1.0 (SFT)", sr: 45.3, tok: "3.9k", grp: "oursMid", key: true },
        { name: "Qwen3.8 Base (xhigh)", sr: 48.2, tok: "85.3k", grp: "vlm", key: true },
        { name: "Flash-Next (xhigh)", sr: 50.6, tok: "52.2k", grp: "vlm" },
        { name: "GPT-6 Astra (high)", sr: 66.9, tok: "2.1k", grp: "vla" },
        { name: "GPT-6.1 Sol (high)", sr: 72.5, tok: "2.6k", grp: "vla" },
        { name: "GPT-6 Astra (max)", sr: 77.0, tok: "5.9k", grp: "vla" },
        { name: "Gemini-4 Neon (high)", sr: 80.3, tok: "20.4k", grp: "vla" },
        { name: "GPT-6.2 Astra (high)", sr: 80.0, tok: "1.3k", grp: "vla", key: true },
        { name: "PyRUA-Coder 1.0 (RL)", sr: 49.4, tok: "3.6k", grp: "ours", key: true },
      ],
    },
    {
      key: "robolab", name: "RoboLab-120", sub: "Zero-Shot 120 Tasks · 240 eps",
      rows: [
        { name: "Qwen3.8 Base (direct)", sr: 16.7, tok: "9.2k", grp: "base" },
        { name: "π0.5 (VLA, reported)", sr: 28.0, tok: "—", grp: "base" },  // Cosmos 3, Table 19 (π0.5, default prompts); not in the π0.5 paper
        { name: "PEAR", sr: 33.3, tok: "142.1k", grp: "pear", key: true },
        { name: "Qwen3.8 Base (xhigh)", sr: 40.0, tok: "126.4k", grp: "vlm", key: true },
        { name: "PyRUA-Coder 1.0 (SFT)", sr: 47.5, tok: "8.0k", grp: "oursMid", key: true },
        { name: "Flash-Next (xhigh)", sr: 52.9, tok: "84.0k", grp: "vlm" },
        { name: "GPT-6 Astra (high)", sr: 78.8, tok: "2.7k", grp: "vla" },
        { name: "GPT-6.1 Sol (high)", sr: 78.8, tok: "3.9k", grp: "vla" },
        { name: "GPT-6.2 Astra (high)", sr: 82.5, tok: "2.6k", grp: "vla", key: true },
        { name: "Gemini-4 Neon (high)", sr: 83.3, tok: "34.0k", grp: "vla" },
        { name: "GPT-6 Astra (max)", sr: 85.4, tok: "11.0k", grp: "vla" },
        { name: "PyRUA-Coder 1.0 (RL)", sr: 54.2, tok: "7.4k", grp: "ours", key: true },
      ],
    },
  ],

  // §3.2 Direct 5-Benchmark Comparison: PyRUA-Coder 1.0 (RL checkpoint it195, step 390) vs. PEAR (identical protocol)
  tokenCompare: [
    { bench: "LIBERO", short: "LIBERO", sub: "200 eps · In-Domain", pear: 48449, ours: 1657, pearSr: 75.5, oursSr: 88.5, ratio: "29.2×", srDelta: "+13.0" },
    { bench: "LIBERO-PRO", short: "LIBERO-PRO", sub: "800 eps · Perturbed", pear: 55011, ours: 1813, pearSr: 62.4, oursSr: 80.6, ratio: "30.3×", srDelta: "+18.2" },
    { bench: "RoboDojo", short: "RoboDojo", sub: "270 eps · 54-Task Bimanual", pear: 159863, ours: 8844, pearSr: 2.6, oursSr: 34.1, ratio: "18.1×", srDelta: "+31.5" },
    { bench: "RoboTwin 2.0", short: "RoboTwin", sub: "245 eps · Zero-Shot OOD", pear: 175919, ours: 3917, pearSr: 12.2, oursSr: 57.1, ratio: "44.9×", srDelta: "+44.9" },
    { bench: "RoboLab-120", short: "RoboLab", sub: "240 eps · Zero-Shot OOD", pear: 142134, ours: 7220, pearSr: 33.3, oursSr: 61.2, ratio: "19.7×", srDelta: "+27.9" },
  ],

  // §3.4 Zero-Shot Cross-Simulator Transfer (Base direct -> SFT -> RL; RL checkpoint it195)
  robolab: [
    { name: "Qwen3.8-27B", sub: "base (direct)", sr: 20.0, tok: "9.2k", grp: "base" },
    { name: "Ours", sub: "SFT", sr: 52.5, tok: "8.0k", grp: "oursMid" },
    { name: "Ours", sub: "SFT + RL", sr: 61.2, tok: "7.2k", grp: "ours" },
  ],
  robotwin: [
    { name: "Qwen3.8-27B", sub: "base (direct)", sr: 23.3, tok: "8.7k", grp: "base" },
    { name: "Ours", sub: "SFT", sr: 48.6, tok: "3.9k", grp: "oursMid" },
    { name: "Ours", sub: "SFT + RL", sr: 57.1, tok: "3.9k", grp: "ours" },
  ],

  // §4.1 Left: MTP Speculative Acceptance (tokens/step); Right: Local Turn Latency (s)
  mtpAccept: [
    { name: "Base MTP", subLabel: "held-out mean", val: 3.75, txt: "3.75", sub: "Pre-trained 0.4B MTP head on held-out rollouts (standard verification, without Block Verification)", grp: "base" },
    { name: "Distilled MTP", subLabel: "held-out mean", val: 5.75, txt: "5.75 (+53%)", sub: "Self-trained MTP head on robot Python trajectories (standard verification, without Block Verification)", grp: "sft" },
    { name: "Live Franka", subLabel: "+ Block Verify (peak)", dividerBefore: true, val: 7.90, txt: "7.90 (peak)", sub: "Peak acceptance with lossless Block Verification enabled on live Franka runs", grp: "ours" },
  ],
  // 12-05: s/turn = mean generated tokens per turn on the 200 LIBERO
  // episodes / decoding speed (ours 154.5 tok at it195 since 12-06, 164.9 at it165; PEAR 2,850 tok; 169 tok/s on the RTX 4090, PEAR's reported 221 / 747 tok/s,
  // 1,026 tok/s measured on two B300s, tmp/b300-latency-1205/README.md). Rows with `to` point their arrow at that row.
  // GPT-6 Astra: max reasoning effort through its API (Hexa relay), measured on the real Franka, 11 runs / 123 turns
  // on 2026-12-01 22:43 .. 12-02 00:44, mean model-call time 22.3 s per turn (median 19.6 s). The chart label omits
  // "(max)" by the user's choice; §4.1 text and the Figure 11 caption say it. Source: tmp/franka-latency-1202/REPORT.md
  edgeLatency: [
    { name: "GPT-6 Astra", sec: 22.3, tok: "API, max reasoning effort · measured on our Franka, 123 turns", grp: "vla" },
    { name: "PEAR (RTX 5090)", sec: 12.9, tok: "On LIBERO · at PEAR's reported speed · NVFP4 + DFlash2 + its megakernel", grp: "pear" },
    { name: "Ours (RTX 4090, 48 GB)", sec: 0.914, txt: "0.91 s", tok: "On LIBERO · a single 48 GB RTX 4090 · FP8 + self-trained MTP", grp: "ours" },
    { name: "PEAR (GB300)", sec: 3.8, tok: "On LIBERO · at PEAR's reported speed", grp: "pear", to: "Ours (2× B300)", gapBefore: true },
    { name: "Ours (2× B300)", sec: 0.151, txt: "0.15 s", tok: "On LIBERO · two B300 GPUs · NVFP4 + DFlash2 + FlashRobo's two-GPU megakernel", grp: "ours" },
  ],

  // §4.2 Own Real-World Demos (extensible array — append more demos here anytime)
  realDemos: [
    {
      id: "draw-portrait",
      tab: "Line-Art Portrait Drawing",
      badge: "1× REAL-TIME · 8 CALLS · RTX 4090",
      video: "media/real_coder_draw_portrait_raw_1x.mp4",
      live: "draw",
      liveSync: "drawClip",
      goal: "assets/goal_portrait.jpg",
      goalLabel: "Target Portrait",
      title: "Drawing a Line-Art Portrait on a Whiteboard",
      desc: "<b>Line-art portrait drawing (1× real time, no cuts).</b> PyRUA-Coder 1.0 executes stroke extraction in Python, maps 21 strokes onto the board coordinate frame, probes contact height at the margin, and traces all strokes in five batches (176.5 s total, 8 model calls).",
    },
    {
      id: "goal-stack",
      tab: "4-Block Visual Goal Stacking",
      badge: "1× REAL-TIME · 14 CALLS · SELF-CORRECTION",
      video: "media/real_coder_goal_stack_raw_1x.mp4",
      live: "coder",
      liveSync: "coderClip",
      goal: "assets/goal_stack.jpg",
      goalLabel: "Target Stack Order",
      title: "Dual-Arm 4-Block Goal Stacking with Self-Correction",
      desc: "<b>4-block visual goal stacking (1× real time, no cuts).</b> Running zero-shot on dual-arm Franka, PyRUA-Coder 1.0 completes the four-block tower in 97.1 s across 14 compact cells. On calls 10–13 it zooms in on the top yellow block, detects a slight tilt, regrasps, rotates, and re-seats it squarely before calling <code>finish</code>.",
    },
    {
      id: "goal-stack-code",
      tab: "Executed Code Full Replay",
      badge: "1× REAL-TIME · SIDE-BY-SIDE CODE",
      video: "media/real_coder_goal_stack_code_1x.mp4",
      live: null,
      goal: "assets/goal_stack.jpg",
      goalLabel: "Target Stack Order",
      title: "Full Executed Python Cell Trace Alongside 1× Video",
      desc: "<b>Complete cell-by-cell replay.</b> Every executed Python cell displayed verbatim at execution time — zero Python exceptions, concise inline <code># comments</code>, and closed-loop visual verification.",
    },
  ],
};
