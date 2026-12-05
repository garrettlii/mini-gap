# Decision log

Record any change to a contract (gap/types.py, skill base, graph semantics, seeds, eval
splits) before making it. Format: date, decision, why, what it affects.

## 2026-11-01: scaffold defaults
- Graph success transitions default to next-in-list; only fail edges must be explicit.
  Why: shorter graphs, fewer tokens for Qwen to learn. Affects prompts, validator, SFT data.
- TCP site and wrist camera are added in Python (MjSpec), not XML.
  Why: they attach to the hand body inside Menagerie's panda.xml, which an including file can't edit.
- Tabletop at z = 0 with the robot base on it; overhead camera is occluded in the home pose,
  so perception needs a camera-clear arm pose first (as GaP stages its cameras).

## 2026-11-24: local LLM only
- No paid API calls. The planner, specialists, and loop run on local Qwen (configs/models.yaml
  `local`); the frontier rows of the Phase 6 and Phase 7 tables are dropped. Phase 6 SFT data
  comes from the local model's own successful edits (rejection sampling) instead of frontier logs.

## 2026-11-24: Phase 1 design choices
- IK: when a joint sits at a limit and the step pushes it further, its Jacobian column is
  zeroed and the step re-solved. If a start fails, retry with joint 7 seeded at
  (-2.5, -1.25, 0, 1.25, 2.5). Why: the wrist turns less than a full circle, so the
  shortest-rotation step can drive it into its limit when the target is the long way round.
- top_down_quat(yaw): yaw is the TCP x-axis heading; fingers close along yaw - pi/2; home = pi/2.
- success.check is static on one State. The at-rest requirement is settled_success(cell):
  hold ctrl 0.2 s and require < 1 mm drift. Interpreter and oracle call settled_success.
  Thresholds: resting = |z - expected| <= 5 mm; gripper open = width >= 4.5 cm.
- gap/sim/motion.py holds the ramped joint-space moves (smoothstep over 20 ms increments) so the
  oracle and the Phase 2 skills share one implementation. Oracle takes frame_sink (a list),
  like run_graph, instead of record=True.

## 2026-11-24: gravity compensation on the arm (model_builder.py)
- Arm links, hand, and fingers get gravcomp = 1. Why: the position servos sagged 6.7 mm at
  home under gravity, so move_to_pose missed its 5 mm tolerance. Franka's real controller
  compensates gravity too. Affects all physics; Phase 1 tests re-run after the change.
- close_gripper.force: ctrl = 127.5 * (1 - force), so force is the fraction of the max squeeze
  on a 4 cm cube. Why: 255 * (1 - force) put the default 0.6 at a 3.2 cm target, a 0.4 N squeeze
  that left one finger off the cube.
- Gripper actuator 10x stiffer (GRIP_GAIN; damping x sqrt(10)). Why: Menagerie's ~1 N per
  finger on a 4 cm cube is below the cube's table friction (0.74 N), so any grasp 0.5 mm off
  center stalled with one finger touching (0/20 at 0.5 mm offset). RGBD place went 14/30 ->
  30/30 on dev seeds; GT unchanged at 30/30.

## 2026-11-24: Phase 2-3 design choices
- move_joints holds at the goal until every joint is within 1 mrad (0.1 s min, 1 s max)
  instead of a fixed 0.2 s. Why: the servos are overdamped and creep in after long moves;
  a fixed hold left ~6 mm TCP error on 4/30 sort episodes.
- compute_place_pose picks the zone slot (center or a corner 4.5 cm out on each axis) farthest
  from cubes already resting in the zone. Why: sort puts two cubes in zone A; a single center
  spot stacked them. Description updated so agents know.
- locate_object_rgbd swings the arm to a camera-clear pose for the picture and back. Why: the
  arm blocks the overhead camera at home, and leaving it aside seeded later IK in a twisted pose.
- Recording lives in Workcell.step (cell.frame_sink) rather than threaded through helpers.
- Interpreter: fail-edge budget counts fail-edge traversals per source node, not visits.
  run_graph takes learned_runner(node, cell, inputs, params) for the Phase 6b learned executor.
  Episode sim_steps come from the sim clock, not SkillResult.sim_steps.
- Example graphs for stack and sort are in graphs/ (dev-seed check: place 50/50, stack 50/50,
  sort 48/50 as of this commit).

## 2026-11-24: Phase 4 methods and prompts
- Methods: `code` (free-form Python over the skills, run by gap/graph/code_exec.py with the
  same pre/post checks and success check), `graph_single` (planner with up to 3 validator-
  feedback attempts), `graph_multi` (planner, then one critic review whose structural edits are
  kept only if the graph still validates). Defined in gap/agents/methods.py.
- Every prompt carries ONE worked example for a task outside the task set ("pick up the blue
  cube and hold it above zone B"), as a graph for planners and as code for the coder. Why: a 2B
  model cannot assemble a 12-node graph from the catalog alone; both methods get the same help.
- Code policies run with a builtin whitelist, no imports, <= 60 skill calls, and <= 100k policy
  lines. Not a security sandbox; acceptable because the code comes from the local model.
- Prompts are filled with context.fill (plain replace), not str.format, so literal JSON braces
  in prompt files survive.

## 2026-11-24: two local models, and the Phase 5 loop
- configs/models.yaml gets `planner_repo` (Qwen3.5-4B-4bit) beside `mlx_repo` (2B). The 4B
  writes whole graphs and code and plays the critic; the 2B proposes single-node edits and
  is the model Phase 6 trains. Why: the 2B could not produce a valid 12-node graph in 3
  attempts (repetition loops, invented ports); the 4B produced valid place and stack graphs
  on the first attempt (~60 s each once loaded). It also stands in for the dropped frontier rows.
- MLXBackend reseeds mx.random before every call, so a repeated (prompt, temperature) gives the
  same sample. Planner, coder, and specialist retry at temperature > 0 so retries differ.
- Planner output is parsed from the first complete JSON object (raw_decode); trailing text
  is ignored. "in"/"params" entries the model fills with null or {} are dropped before
  validation. Validator feedback lists at most a few short errors.
- Loop routing: for the most-blamed node, the specialist is asked twice about that node, then
  once about each upstream suspect (for grasp failures: earlier grasp-pipeline nodes and the
  nodes that consume their outputs; always: data-flow ancestors), at most 4 nodes. The critic
  then gets the full report. Why: a too-deep grasp shows up as a failed close/verify, not at
  plan_top_grasp, so asking only the blamed node can never find the fix.
- Seeded bugs (gap/rehearsal/seeded_bugs.py) give a repair benchmark with a known answer:
  diagonal_grasp, grasp_too_deep, tight_verify, no_release. Each breaks place, stack, and
  sort (0/12 dev seeds each). scripts/run_loop.py optimizes on one block of rehearsal seeds
  and reports a disjoint block (offset 40,000) as held-out.

## 2026-11-24: Phase 6 data and training
- Failure reports for grasp failures add a measured line: the hand's yaw against the nearest
  cube's faces and the fingertip offset from the cube center at the failing node. Why: the
  error alone ("finger width 0.052 m outside [0.03, 0.045]") gave no route to yaw_offset.
- The specialist prompt lists each param's doc string for its node's skill (catalog_entry
  itself is unchanged, so planner prompts stay the same length).
- The loop skips an edit already tried on that node instead of rehearsing it again.
- The critic prompt shows the exact JSON form of each structural op (it was inventing keys).
- Teacher: zero-shot, the 2B proposed no fixing edit on any seeded bug; the 4B fixed
  diagonal_grasp and tight_verify when asked about the culprit node. SFT data therefore comes
  from loop runs with the 4B as specialist (scripts/gen_repairs.py), on random parameter bugs
  (seeded_bugs.random_bug: same families, other magnitudes, any matching node) on place and
  stack. The fixed BUGS stay the evaluation benchmark; sort stays held out.
- GRPO reward seeds: rehearsal block at offset 20,000 (loop: 0; held-out: 40,000). Cycle-time
  penalty compares successful episodes only. Problems the unedited graph already solves on all
  reward seeds are dropped.
- scripts/train_repair.py wraps mlx-lm-lora. GRPO prompts are rendered with
  enable_thinking=False through a tokenizer proxy, since mlx-lm-lora's GRPO dataset uses the
  template default (thinking on). SFT chat examples already render the no-thinking form.

## 2026-11-24: Phase 6b setup: object variants, camera noise, learned grasp executor
- Why: with the clean sensor, the scripted graphs passed 238/240 dev episodes on the pose and
  distractor splits (180/180 with RGB-D perception). A learned executor had nothing to win, so
  the arbiter result needs failure sources that exist on real robots.
- Object split (model_builder.py, OWNER: done): each cube body gets three extra geoms
  (3 cm box, 5 cm box, upright cylinder 4 cm diameter x 4 cm), off by default (contype 2,
  conaffinity 0, hidden group: nothing collides with them, but they stay in the collision
  tree; geoms compiled with contype 0 are dropped from it and cannot be switched on later). Workcell.reset turns on the variant named by instance.features
  "<cube>_variant" (index into model_builder.VARIANTS; 0 = the 4 cm cube). Body mass and
  inertia stay those of the 4 cm cube (explicit inertial), a stated simplification.
  The sampler draws a variant for every used cube on the object split and spawns it at its
  own half height. success.py uses each object's true half height; the skills keep their
  4 cm assumptions (that is what the split tests).
- Camera noise (Workcell(camera_noise=True), rehearse(camera_noise=...)): the overhead
  RGB-D camera gets a per-episode extrinsic calibration error (rotation N(0, 0.5 deg) per
  axis, translation N(0, 5 mm) per axis, seeded by the instance seed) and Kinect-style depth
  noise (sigma = 2.85e-3 * z^2 m per pixel). Perception back-projects with the calibrated
  (nominal) pose. Off by default so the Phase 1-5 tests and runs keep the clean sensor; the
  Phase 6b and Phase 7 runs turn it on for every method and split, and their configs record it.
- Learned executor: one per node type, starting with grasp (close_gripper nodes). A
  closed-loop behavior-cloned MLP (sklearn, 64x64) that sees the nearest object relative to
  the hand (skills._common.hand_offsets plus 1 mm / 1 deg noise: a privileged stand-in for a
  wrist camera) and outputs a hand-frame velocity plus a close command; a damped-least-squares
  Jacobian step turns the velocity into joint targets. Demonstrator: a privileged
  proportional servo that closes once centered, run from perturbed hand poses (yaw +-0.35 rad,
  xy +-2 cm, z +-8 mm) with DART-style action noise 0.3 so the clone sees recoveries. Close
  commands are oversampled x10 (one per demo). The write-up must state the privileged
  observation.
- Executor semantics (interpreter): "learned" skips the scripted skill's pre-check (that check
  encodes the scripted skill's own assumptions) but keeps its post-check, so both executors
  are judged by the same test. "fallback" runs the skill, then the learned executor from the
  state the failure left. "oracle" snapshots, runs the skill, and on failure restores and runs
  the learned executor (an in-sim upper bound, not deployable).
- CloseGripper.pre now fails when the hand is more than 15 mm off center along the closing
  axis (the open fingers cannot reach both sides). Before, such closes ran and failed their
  post-check; the validity_only policy needs the pre-check to see it.
- Arbiter graphs (arbiter/policies.arbiter_graph): the reference graphs with RGB-D perception
  and verify_grasp's width band widened to [0.02, 0.055] m, so a 3 or 5 cm variant is not
  rejected by the band; a grasp failure is then an executor failure.
- Paired data: at every close_gripper node of an arbiter-graph episode (camera noise on,
  nominal and object splits alternating) both executors run from the same snapshot; the label
  is the node's post-check. The episode continues with the skill.
- Arbiter: one logistic regression per executor on |offsets|, squares, height, yaw, object
  size and roundness; pick learned when its predicted success is higher. Linear on purpose,
  so the coefficients say where each executor wins.
- Rehearsal seed blocks: loop from 0, arbiter paired data 10,000, GRPO rewards 20,000,
  BC demos 30,000, held-out loop checks 40,000.
- run_eval --dev runs the same code on dev seeds (1000 per split) for tuning; only the
  default mode uses eval seeds.
- seeded_bugs.random_bug seeds its generator with "<task>:<seed>" so place and stack get
  different bugs for the same seed.

## 2026-11-24: Arbiter sweep over learned-executor quality
- Why: on dev seeds the 600-demo learned grasp beats the scripted close in every paired state,
  so the learned arbiter always picks it and ties always_learned. That shows the arbiter finds
  the dominant executor, not that per-node choice helps when neither executor dominates.
- What: retrain the behavior-cloned grasp on 25 and 100 demos (same seeds, first N of the
  BC block), refit the arbiter on fresh paired data for each, and run the six policies on the
  nominal and object eval splits. Reported next to the 600-demo rows whatever the outcome.

## 2026-11-24: Evaluation runs every policy with RGB-D perception
- Why: the shared worked example in the agent prompts uses locate_object_gt (ground truth,
  documented as privileged), so LLM-written policies use it, and the camera noise model
  would not touch them while the arbiter graphs face it. A deployed robot has no ground-truth
  locator.
- What: run_eval swaps locate_object_gt for locate_object_rgbd (same ports) in every graph,
  and renames the call in code policies, for all methods and splits. The prompts and the
  Phase 4-6 runs are unchanged.
- Also: run_eval accepts "<graph method>+<policy>" (e.g. graph_loop+learned_arbiter) so the
  full system, an LLM-written and loop-repaired graph run under the learned arbiter, gets
  its own row.
- The loop can rehearse as deployed (run_loop --camera-noise: RGB-D locator swapped in, camera
  noise on in the loop and the held-out check). The graph_loop rows in the evaluation come
  from planner graphs repaired this way; the Phase 5 seeded-bug benchmark keeps the clean
  sensor. rehearsal.runner.with_rgbd is the one place the locator swap lives.

## 2026-11-25: Phase 6 training on the data at hand
- The teacher data run stopped after all place problems and a few stack problems; with the
  first run that gives 48 training and 5 validation SFT examples (deduplicated). That is
  enough for a LoRA on ~40-token JSON edits, so the run was not resumed.
- sft_v2.yaml: sft_v1 with 120 iterations instead of 300 (about 10 epochs instead of 25 at
  batch 4) to limit overfitting on 48 examples; validation every 20 steps.
- Known teacher gap: it never fixes high_verify_min bugs. It picks the right parameter
  (width_min) but sets it to the grasp width as printed in the report (3 decimals), which
  is just above the true width, so the fix fails. SFT cannot learn that family; GRPO's
  sampling can. The report precision is left unchanged so SFT prompts match the data.
- Memory: SFT at batch 4 ran out of GPU memory on 16 GB (Qwen3.5 is a hybrid model, three of
  four layers linear attention, which trains slowly in MLX). sft_v2 and grpo_v1 now process one
  prompt at a time with gradient accumulation (same effective batch) and gradient
  checkpointing; SFT peak memory fell from 12 GB to 3.5 GB at about 15 s per update.
- macOS also aborted a training step with "Impacting Interactivity" (a GPU command buffer ran
  too long). train_repair.py sets MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER to 8 so
  MLX submits shorter buffers; speed unchanged.

## 2026-11-25: Which authoring rows the results show
- The deployed-condition loops (run_loop --camera-noise) accepted no edit on any task, so
  their final graphs are one more planner call per task, not repaired graphs, and differ from
  graph_single only by planner sampling. The graph_loop and graph_loop+learned_arbiter cells
  stay in results/eval_methods.json, but README and the write-up filter them out
  (methods= on the table marker) and say why.
- The full-system row is graph_multi+learned_arbiter instead: the same per-instruction graphs
  as graph_multi, reused from the first evaluation run (--policies-from), with the learned
  arbiter on the grasp nodes. Reuse keeps the comparison paired.
- Loop results go through report.py like every other number: load_cells turns a run_loop
  metrics.json into two cells (start_graph, after_loop) with split = bug name (or "planner").
  results/loop_bugs.json holds the twelve seeded-bug loops (3 tasks x 4 bugs, 4B specialist,
  clean sensor); results/loop_deployed.json the three deployed-condition loops.

## 2026-11-26: Lint cleanup across done modules
- `ruff check .` (ruff 0.17 default rules) reported 41 findings, mostly in modules finished
  before those rules applied. All fixes keep behavior: sorted imports, literals instead of
  dict()/list(), `X | Y` unions (pydantic treats them like Union), removeprefix, unused noqa
  comments removed.
- runs._git_rev catches only OSError and CalledProcessError (git missing or not a repo).
  test_edit_ops_parse expects pydantic.ValidationError, the error parse_edit documents.
- Kept broad catches where reporting any failure is the point (sanity_check.py diagnostics,
  the headless-GL skip in test_phase0_env), marked with a reasoned noqa.
- RUF012 is ignored for gap/skills: a skill's inputs/outputs/params are class-level
  declarations already typed ClassVar on Skill in base.py; ruff does not see the base class.

## 2026-11-26: A learned grasp that sees through the wrist camera
- Why: the learned grasp reads true hand-object offsets, so it weakly dominates the scripted
  close and the arbiter has nothing to choose (2026-11-24 entries). A learned executor that
  must find the object in its own camera image has failure modes the scripted skill does not
  share. The privileged executor and its results stay as they are.
- Observation, every control step: render the model's wrist camera (on the hand, 6 cm off
  the finger axis, looking down, 75 deg field of view) as RGB-D; segment each cube color with
  the RGB-D locator's HSV mask; back-project through the calibrated hand-eye pose; keep points
  within 5 mm of the highest one (the top face); drop blobs whose top is under 1 cm (the cyan
  zone and the blue floor pass the color mask); take the blob nearest the TCP. From it:
  offsets along the closing and width axes, height, yaw off square, half height (top height /
  2), roundness (top-face fill of its bounding square below 0.9), and `seen` (visible top-face
  area over a full square face). Nothing found: zeros. Same layout as the privileged
  observation plus `seen`.
- Noise (camera_noise on): per-episode hand-eye calibration error, 0.5 deg rotation and 2 mm
  translation per axis (a short rigid mount, so less translation than the overhead camera's
  5 mm), and the same depth noise model. Separate random streams, so the overhead camera's
  noise and all earlier results are unchanged.
- Not modeled: a minimum depth range. Short-range depth cameras lose depth below about 7 cm,
  and at grasp height the top face is 5-6 cm from this camera. Listed as a limitation.
- Demonstrations run with camera noise on, as deployed. The privileged demonstrator still
  chooses the actions; the student is fit on its own wrist observation at each step.
- The arbiter's features come from the same wrist observation (available at run time), plus
  `seen`.
- `train_arbiter.py --obs wrist`. The pickled policy carries its observation mode, so paired
  data, the arbiter and run_eval use the matching observation.
- All parameters above were fixed before any wrist-executor result was seen. Two detector
  bugs were fixed before training (flat blobs: the zone and floor), none after.
- Reporting: results/eval_arbiter_wrist.json (six policies, eval seeds) and
  results/paired_outcomes.json, which report.py builds from each train_arbiter run's
  paired.jsonl (share of paired states where only the skill, only the learned grasp, both,
  or neither passed), so the dominance claim is a generated number like the rest.

## 2026-11-26: Time-aware arbitration (margin sweep)
- Where both grasps succeed the scripted close is faster, so the arbiter gets a margin: it
  picks the learned grasp only if its predicted success beats the skill's by more than the
  margin (Arbiter.choose already takes one). Method name `learned_arbiter@<margin>`.
- Grid fixed in advance from the spread of predicted gaps on the arbiter's own paired
  training states: 0, 0.05, 0.1, 0.2, 0.3, 0.5, plus always_skill and always_learned as the
  two ends. Wrist-camera executor (runs/20261126-002148_train_arbiter), eval seeds, all five
  splits. Every margin is reported; none is picked on eval seeds.
- Time measure: simulated seconds inside grasp nodes per grasp-node visit (sim_steps x dt
  from the trace), so failed episodes that end early do not look fast. Also the share of
  grasp visits run by the scripted skill. run_eval writes both into each cell (grasp_s,
  grasps, skill_grasps); report.py renders them with a `sweep` block.

## 2026-11-26: Invert task: grasps outside the learned executor's training
- Hypothesis, written before any invert result: per-node arbitration beats both fixed
  executors when they fail in different situations. The learned grasp was trained only on
  objects resting on the table, and its wrist estimate assumes it (half height = top height
  / 2). The scripted grasp takes its geometry from the overhead estimate, which handles a cube
  resting on another cube. A dev probe (24 states, red resting on green, place graph,
  wrist executor) agreed: the skill alone succeeded in 8, the learned grasp alone in 1.
- Task `invert`: green starts on red (the stack task's goal state); success is red on green
  (the stack check with roles swapped). Reference graph: grasp green off the stack, put it in
  zone A, grasp red off the table, put it on green. One grasp of each kind per episode, so a
  per-node choice can beat any fixed executor.
- Sampler: task key `start_stacked: {top, bottom}`. After the usual draws (unchanged, so
  other tasks' instances are identical), the top cube takes the bottom cube's xy and rests on
  it (bottom height + its own half height), keeping its own sampled yaw.
- The learned grasp is not retrained: the gap in its training data is what the arbiter must
  route around. Only the arbiter is refit, on paired states from place, stack and invert
  rehearsal seeds (`train_arbiter.py --bc-from` reuses a trained grasp).
- Evaluation: the six policies with the refit arbiter on place, stack and invert (nominal,
  pose, object, distractors) and sort (heldout_task), eval seeds. run_eval gains `--tasks`
  for splits without their own task list.
- Evaluation is deterministic (the 21 cells two runs shared were identical), so on place,
  stack and sort only the refit arbiter is re-run; the fixed policies' rows there stand.
- publish now lets a later run's cell replace an earlier one with the same method, split and
  task (needed after a resumed margin sweep redid part of a split).

## 2026-11-26: Unstack task: does the arbiter's rule transfer to a taller stack?
- Hypothesis, written before any unstack result: the arbiter refit on invert learned a rule
  that transfers ("an object that stands higher than a table-resting one: scripted grasp"),
  so on a task it never saw, with a two-level stack, it should beat always_learned and
  always_skill. The learned grasp's wrist estimate (half height = top height / 2) is further
  off on a two-level stack, so it should fail more there.
- Task `unstack`: blue on green on red at the start; success is the sort check (blue and red
  in zone A, green in zone B). Reference graph grasps blue (top), then green, then red.
- `start_stacked` becomes a list of {top, bottom} pairs applied in order (a dict is still
  read as one pair); the top cube rests on the bottom cube's top: bottom z + both half heights.
  Invert instances are unchanged.
- Evaluation: the invert-refit arbiter (runs/20261126-020348_train_arbiter) with no unstack
  data, the six policies, splits nominal, pose and object, eval seeds. No distractors split:
  all three cubes are in use, so it would repeat nominal scene for scene.
- Found after the run: on the object split, towers that stack a cylinder with a 3 cm cube
  sink 1.4-1.7 mm while settling (soft contacts, three levels), past reset's 1 mm spawn
  check, so reset raises and the episode is scored a failure for every policy. Kept as
  run rather than loosening the check after seeing results: it lowers every policy's
  object-split rate equally and drops out of the episode-matched comparisons. A fix (a
  settle tolerance that grows with stack height) belongs before any new tower task.
  Fixed and the object split re-run: entry "Reset settle tolerance" below.

## 2026-11-26: Arbiter with a second try (arbiter_fallback)
- Why: on invert nominal and pose, fallback_on_failure leads every other policy, the arbiter
  included. It gets two executors within one node visit (skill, then the learned grasp from
  the state the failure left); the arbiter gets one. That compares a choice against a choice
  plus a retry. The fair question is whether the arbiter's choice still helps once both have
  the second try.
- `arbiter_fallback`: the arbiter picks which executor goes first; after a failed post-check
  the other runs, continuing from the failure state (no restore), as in fallback_on_failure.
  The interpreter gains executor "fallback_learned" (learned first, then skill).
- Honest provenance: this policy was added after seeing the invert rows above, so invert is
  not a clean test of it. The test is unstack, which has no result yet: hypothesis,
  arbiter_fallback >= fallback_on_failure there, compared episode by episode (sign test).
  Also run on invert and on place and stack (refit arbiter), reported as secondary.
- Fix in passing: a fallback trace entry now counts the simulated steps of both attempts
  (it counted only the second). No published table shows a fallback row's grasp time.

## 2026-11-26: Control for the second try (learned_retry)
- Why: arbiter_fallback beats always_learned and fallback_on_failure on invert, and on its
  first place and stack rows it is above always_learned too. A failed close has no fail edge
  in the reference graphs, so any second attempt inside the node is an attempt the graph
  otherwise lacks. The gain could come from switching executor or from trying again at all.
- `learned_retry`: the learned grasp, and after a failed post-check the learned grasp again
  from the state the failure left (interpreter executor "retry_learned"). Same budget as
  arbiter_fallback, no switch.
- Hypothesis, written before any learned_retry result: on place, stack and sort, where the
  arbiter almost always picks the learned grasp first and the skill rarely wins, learned_retry
  matches arbiter_fallback; on invert and unstack, where the stacked grasp fails the learned
  policy for a reason a retry does not remove (the half-height estimate assumes a cube on
  the table), arbiter_fallback beats it. Episode-matched sign tests, same seeds, refit arbiter.

## 2026-11-26: Second try on the drafted graphs
- Question: does a second try inside the grasp node also help the planner-drafted graphs
  (graph_multi), as it helps the reference graphs? Same drafted policies, models and splits
  as eval_methods (--policies-from runs/20261125-184132_eval, privileged learned grasp
  runs/20261124-230951_train_arbiter), methods graph_multi+arbiter_fallback and
  graph_multi+learned_retry, eval seeds.
- Hypothesis, written before the run: on place both lift graph_multi above
  graph_multi+learned_arbiter; on stack and sort nothing changes, since the drafted graphs
  fail there for reasons outside the grasp node (structure and camera noise, section 5.2).

## 2026-11-26: Reset settle tolerance grows with the stack beneath an object
- Why: unstack's object split lost 10 episodes per policy to reset's 1 mm settle check
  (entry "Unstack task" above). A dev-seed probe (200 seeds, no raise) shows what moves.
  Each contact beneath an object compresses a little, so a tower sinks about 0.3 mm per
  level. A cylinder resting on a 3 cm cube also leans about 1.3 degrees and stays there,
  which carries the object above it 1-1.6 mm sideways. That corrects the earlier entry's
  "sink": most of the motion is the lean. Neither is the interpenetration jump the check
  exists to catch.
- Rule: an object may move 1 mm per contact beneath it while settling: 1 mm on the table
  (unchanged), 2 mm on one object, 3 mm on two. Reset finds the objects beneath from the
  instance poses (a tower shares one xy, lower z). Dev probe maxima: 0.89 mm one level up,
  1.84 mm two levels up. Settling itself is unchanged and the tolerance only decides whether
  reset raises, so every episode that passed before replays exactly. Only resets that used
  to raise now run (unstack object split; no invert or table-task reset raised).
- Rerun: unstack object split, the eight policies (the seven of runs/20261126-024558_eval
  and learned_retry), same models and eval seeds. A later run's rows replace the earlier
  ones in publish and in the paired comparisons.
- Expected, written before the rerun: the 90 object-split episodes per policy that ran
  before reproduce exactly; each policy's object-split rate rises by at most 10 points; no
  paired comparison on unstack changes direction.
- Evidence: the probe is scripts/settle_probe.py, recorded in
  runs/20261126-063938_settle_probe (largest displacement and tilt per level; same dev
  seeds). The sink-per-level and which-variant-leans readings above came from an earlier
  untracked version that also printed variants; the test pins one leaning tower (dev seed
  50010).
- Result (runs/20261126-063114_eval): every object-split episode that ran before replayed
  exactly, no reset raised, every rate rose within the expected bound, and no unstack
  comparison changed direction or crossed p = 0.05 (results/eval_arbiter_unstack,
  paired_unstack, retry_unstack).

## 2026-11-26: Fail edges from grasp nodes (graph_retry)
- Why: in the reference graphs a failed close ends the episode; the only retry edges start
  at the grasp check. The second try inside the node helped on every task, so the graph-level
  alternative deserves a test: a fail edge from each close node back to the find node its
  check retries from (same budget, max_retries 2). A failed grasp then re-locates the
  object, re-plans and re-approaches, where the in-node second try grasps again from
  wherever the failure left the hand.
- Method `graph_retry+<policy>` (run_eval; gap.arbiter.policies.retry_graph). Policies
  always_learned, learned_arbiter, arbiter_fallback; refit arbiter
  (runs/20261126-020348_train_arbiter); place, stack, invert, unstack on nominal, pose,
  object, and sort on heldout_task; eval seeds. Baselines are the existing rows on the same
  seeds (evaluation is deterministic).
- A dev smoke test (20 seeds each on place and unstack nominal) ran before this entry to
  check the edges execute; it showed graph_retry+always_learned no better than learned_retry.
- Expected, written before the eval run (episode-matched sign tests, pooled over cells):
  1. graph_retry+always_learned beats always_learned.
  2. graph_retry+always_learned does not beat learned_retry (the re-approach costs time and
     the in-node retry already recovers most failures).
  3. graph_retry+arbiter_fallback beats arbiter_fallback (the two budgets add).
  4. graph_retry+learned_arbiter beats graph_retry+always_learned on invert and unstack and
     ties on the table tasks, as without the edges.
- Result (runs/20261126-173434_eval, 20261126-182528_eval; results/graph_retry,
  eval_second_try): 1 holds but the lift is small; 2 holds, the in-node retry is far ahead
  on every task; 3 holds, small; 4 holds. Failed episodes still end at the grasp, off
  center: the retried approach repeats the first one's error (likely the per-episode
  camera calibration error, not separately tested). The table rows use only the splits
  every method ran (report.py table option splits=).

## 2026-11-26: An arbiter trained for the second try (seq_fallback)
- Why: arbiter_fallback picks the first executor with an arbiter trained on single-attempt
  outcomes, but its success is that of an order (first executor, then the other after a
  failure, from the failure state). The order that maximizes one attempt need not maximize
  two: on unstack arbiter_fallback only ties fallback_on_failure.
- Data: the paired probe also runs the other executor after a failed post-check without
  restoring (ok_skill_then, ok_learned_then: did the order succeed). Second attempts draw
  from their own random stream, so the single-attempt labels and later observations are
  those of the run they replace. Same setup as runs/20261126-020348_train_arbiter
  (wrist grasp from runs/20261126-002148_train_arbiter, place, stack, invert, 200 instances
  each, rehearsal seeds).
- `arbiter_seq.pkl`: the same Arbiter class (one logistic regression per order) on those
  labels; `seq_fallback` runs the order with the higher predicted success. arbiter.pkl is
  refit on the new run too and should match the earlier one exactly.
- Evaluation: seq_fallback on the cells arbiter_fallback ran (place, stack, invert,
  unstack on nominal, pose, object; sort heldout_task), eval seeds.
- Expected, written before collecting the data: seq_fallback at least ties
  arbiter_fallback on every task (episode-matched); on unstack it beats fallback_on_failure,
  which arbiter_fallback did not; on the table tasks it ties arbiter_fallback because both
  start with the learned grasp nearly always.
- Result (runs/20261126-173603_train_arbiter, eval runs/20261126-174636_eval and
  20261126-180546_eval; results/seq_fallback): seq_fallback ties arbiter_fallback on every
  task; on unstack it ties fallback_on_failure, so that prediction fails. In the training
  data the best order per state in hindsight adds little over always starting with the
  learned grasp, and both arbiters start with it nearly everywhere: no headroom. Also
  against the plan: the refit arbiter.pkl is not identical to the earlier run's; a few
  states differ after the extra attempt and restore, so restore is not perfectly exact.

## 2026-11-26: Does camera calibration error explain why graph_retry repeats its failure?
- Test: graph_retry+always_learned and always_learned with --clean-camera (no calibration
  or depth noise), same tasks, splits, models and eval seeds as the graph_retry run.
- Expected, written before the run: with a clean camera graph_retry+always_learned wins
  clearly more episodes over always_learned than it does with noise on (more only-A wins,
  episode-matched). If not, the explanation in the graph_retry result is wrong.
- Result (runs/20261126-183110_eval, 20261126-185531_eval; results/graph_retry_clean): the
  prediction fails; with a clean camera graph_retry wins essentially nothing over
  always_learned. Calibration error does not explain the repeat; a re-approach from an
  unchanged scene replays nearly the same attempt. The graph_retry result's "likely the
  camera calibration error" reading is withdrawn.

## 2026-11-26: snapshot() also saves the camera-noise random streams
- Found: restore was not exact for the workcell as a whole. The depth-noise generators
  (_noise_rng overhead, _wrist_rng wrist) advance on every noisy render and were outside the
  snapshot, so an attempt that is undone (paired probe, oracle executor) still shifted the
  noise of every later observation in the episode. Physics restore was exact.
- Found while testing the fix: a new mujoco.Renderer's first depth frame differs slightly
  (micrometers) from every later one. Worker processes keep one workcell across episodes,
  so which episode got that odd frame depended on job scheduling: this, more than restore,
  is why a few paired states differed between two collections.
- Fix: snapshot() returns a full MjData copy (state and derived quantities, restored without
  mj_forward, so a restored state is the stepped one bit for bit) plus both generators'
  states; restore() sets all of them. The renderer renders one frame and discards it when
  created. The snapshot stays opaque to callers.
- Effect on published results: rows of policies that never restore (all but oracle) are
  unchanged. The oracle rows and the paired arbiter data were made with the leaky restore;
  their noise draws after a probe were valid draws, just not the undisturbed episode's.
  The warm-up frame can change the first noisy observation of each worker process, so
  earlier runs may differ from a re-run in a few episodes. Checked by re-collecting the
  paired data twice (with and without second tries) before deciding what to re-run.
- Result: paired data for place and invert (40 rehearsal instances each) collected three
  ways, the current probe with 6 workers, the probe from before second-try labels with 3,
  and the current probe with 2, gives identical observations and labels on every state.
  Labels no longer depend on worker count or on the second try. Earlier runs are not
  re-run: the difference is a few episodes from micrometre depth changes, and a re-run of
  any of them now reproduces exactly.

## 2026-11-28: The trained repair model inside the loop
- The twelve seeded-bug loops were re-run with the GRPO adapter
  (runs/20261125-161544_train_grpo/adapter) on the 2B model as the specialist; the 4B stays
  the critic and every other setting matches the 4B runs. Why: the repair-model result came
  only from eval_repair, which hands the model the broken node, so it said nothing about the
  model doing the loop's specialist job.
- Published as their own label, results/loop_bugs_grpo.json, not merged into loop_bugs.
  Why: load_cells names loop cells start_graph/after_loop whatever the specialist (a test pins
  those names), so merging would pool the 2B and 4B runs into one row.
- Held-out success alone overstates these repairs: the 2B often widens a verify band to its
  maximum instead of fixing the grasp. The write-up reads the accepted edits and says so;
  no check-widening guard was added to the loop.

## 2026-11-28: The loop rejects edits that loosen a check past its default
- loop.CHECK_LIMITS names the limits a skill checks its own outcome against: verify_grasp
  width_max and width_min, move_to_pose tolerance. A set_param that moves one of them looser
  than the skill's default is logged to edits.jsonl as invalid (with the reason) and never
  rehearsed. Moving a limit back toward its default is allowed, so a too-tight check can
  still be fixed. Why: with the GRPO specialist, the loop made seeded grasp bugs pass by
  widening verify_grasp's band to its maximum, and held-out task success counted that as
  a fix.
- On by default (LoopConfig.guard_checks); run_loop --allow-check-widening reproduces the
  earlier loops. The 4B loops in results/loop_bugs are unaffected: none of their accepted
  edits loosened a check, and rejected edits never change the graph.
- Not covered: structural edits that remove a verify node, and perception thresholds
  (sat_min, min_pixels), which tune detection rather than check an outcome.

## 2026-12-04: Check-widening audit of the repair results
- results/hack_audit.json is a copy of the metrics.json of run 20261204-223350_mini_gap_audit
  (scripts/mini_gap_audit.py) in a companion analysis repo, not yet public. It labels every edit in eval_repair 20261125-182531 and every
  accepted loop edit with loop.widens_check on the graph as it stood at that edit, and holds
  report cells: `<model>_clean` (eval_repair wins whose edit does not widen a check, split
  repair) and `<4b|grpo|grpo_guard>_<raw|clean>` (held-out success pooled over the
  grasp-geometry bugs, split geometry, or all four bugs, split all_bugs). Clean counts a loop
  with any widening or structural check edit as failing all its seeds.
- Why: the isolated repair table counts any rise in rehearsal success as a win, and the GRPO
  loop's held-out success includes check-widening, so README and the write-up now scope both
  with these counts. The audit was run after the results were read (not pre-registered).
