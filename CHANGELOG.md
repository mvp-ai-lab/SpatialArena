# Changelog

SpatialArena changes. The history before the split is in FeedForward-Benchmark's CHANGELOG.md.

## Unreleased

### Added

- SfM benchmark datasets: TerraSky3D (`mattia-durso/TerraSky3D`, CC BY 4.0, CVPR 3DMV Workshop 2026) integrated as
  `SfM/terrasky3d_ground` (9 ground landmark test scenes; 858 evaluated images at up to 100 equispaced frames/scene)
  and `SfM/terrasky3d_aerial2ground` (3 mixed aerial+ground Udine test scenes; 300 evaluated images at 100 equispaced
  frames/scene). Includes a pinned-revision Hugging Face downloader (`scripts/download/terrasky3d.sh`, ~17.5 GB),
  streaming tar/dir materializer (`scripts/preprocess/materialize_terrasky3d.py`), pinned split manifest
  (`scripts/preprocess/assets/terrasky3d_sfm_split.json`), sparse-depth prior wiring (`rgb_sparse_depth` and
  `rgb_sparse_depth_cameras`; no dense depths), and temporary `LEADERBOARD_EXCLUDED_DATASETS` rollout exclusion until
  registered SfM methods finish evaluating on the 12 new scenes.
- Three methods, on the `rgb` track of every task (MonoDepth, VideoDepth, SfM, SLAM, MVRecon):
  - `LOOPMAP` (facebookresearch/loopmap): VGGT-Omega looped at test time with adaptive stopping. Its weights are
    gated (`facebook/loopmap`): the HF account needs access.
  - `SOLV3R` (ubc-vision/solv3r): a looped Transformer solving all views offline (16 calls, cameras fitted to the
    predicted rays, as in its offline benchmark).
  - `PI4` (yyfz/Pi4): geometry heads only, metric scale applied, intrinsics fitted to its camera-frame points. It
    needs torch 2.12.1, so its inference runs in its own `pi4` env (`scripts/slurm/build_pi4_env.sh`); the engine's
    new `INFER_PYTHON` picks it, and evaluation stays in `si_bench`.
  Each is restored to the source images from its own loader's resize. On SLAM they are attempted on every range,
  the large one included. LoopMap follows its paper's SLAM protocol (memory-efficient inference with host offload
  above 1M patches, every second frame above 2.0M patches with interpolated poses), and Solv3R runs its official
  streaming solver (`L8`) there. The engine passes the case's task to inference as `BENCHMARK_TASK`.
- Config dataset entries take an `env` mapping, applied to every model run on that dataset (a model's own `env` wins).
  `full_mvrecon.yaml` and `all_tracks.yaml` use it to score SpatialArena MVRecon by direct backprojection
  (`SPATIALARENA_MVRECON_BACKEND: direct_backprojection`); the engine default stays TSDF.
- `models.utils`: `pure_resize_transforms` (moved from `pi3.py`), `patch_grid_crop_transforms` and
  `intrinsics_from_camera_points`.

### Added

- Issue forms (`.github/ISSUE_TEMPLATE/`): a bug report that asks for the area, the steps, the logs, the job system
  and the environment, a results question for leaderboard numbers, and a feature request; blank issues are off, and
  model submissions are pointed to the submission guide. `python -m spatialarena.collect_env` prints the environment
  the bug report asks for: the OS, the Python version and environment kind (conda, venv, uv or system), the dependency
  versions, the PyTorch CUDA build, the GPUs and driver, Slurm, and the git commit, with the home directory shown as
  `~`. Tested in `test/test_collect_env.py`.
- CI: a pull-request workflow (`.github/workflows/pr-checks.yml`). The style job runs
  `scripts/test/check_style.py` (yapf on the changed lines only, the copyright/SPDX header of new files, and over the
  whole repository: compile, the 120-character limit, `bash -n`, JSON parsing and `node --check` of the webpage
  scripts) and pylint. The runnable job installs the package and runs `scripts/test/smoke_runnable.sh`: it imports
  every module (skipping those that need only the optional pyrender or textual), runs each CLI's `--help` and plans
  every config in `configs/benchmark/`. Both scripts run locally as well.
- Webpage: a Submit tab for model submissions that we evaluate on our servers (`app/webpage/js/submit.js`). The form
  takes the model, its code and the licenses of the code and of the weights, the tasks and tracks (checked against
  `task_track_matrix.py`), the command template (it runs from our checkout, so repository files are
  `{code_path}/...`; the page lists the outputs each task needs), the checkpoint, an install command or a Docker image,
  the GPU memory (up to 32 GB on V100 or 128 GB on H200; less memory gets higher priority) and a contact. It validates
  the fields, keeps a draft in the browser, previews the submission file and the benchmark config we would plan from
  it, and downloads the file.
- Submissions are sent by email while there is no backend (GitHub Pages cannot host one): for public models (code and
  weights reachable without a login), Submit saves the submission file and opens the visitor's email app addressed to
  the `spatialarena-submit-email` and `spatialarena-submit-cc` meta tags in `index.html`. When the whole file does not
  fit in the email, the message lists every field needed to start the evaluation and asks for the file as an
  attachment. Once a backend exists, the `spatialarena-submit-api` meta tag switches the form to it; the API it expects
  is described at the top of `submit.js`.
- Docs: `docs/benchmark/submitting_a_model.md`, how to write an inference script the pipeline can run (how the command
  is run, its placeholders, the depth and COLMAP files each task reads, local testing), linked from the README and the
  Submit page. `scripts/inference/submission_template.py` is a template to copy into a model's repository (NumPy and
  Pillow only; it writes the depth maps and the COLMAP model), and `scripts/inference/check_submission_output.py`
  checks one scene's output the way the evaluator reads it. Tested in `test/test_submission_template.py`.

### Changed

- Webpage navbar: GitHub and Hugging Face dataset links at the top right. The dark-mode switch is hidden for now; the
  page still follows a saved choice or the system setting.
- README: the logo sits on the title line at a smaller size, and a News section starts with the release.
- README News: Depth Pro 2 (H+) added to the benchmark (30 Nov 2026).
- Webpage: Depth Pro 2 H+ (`DEPTH_PRO_2_H`) results on MonoDepth and VideoDepth, with its display name, links and
  model type.
- Webpage data: Depth Pro 2 H+ is re-scored from its fresh predictions (Hugging Face
  `Predictions/depth-pro-2-h-fresh-20261127`) under the same protocol as the other methods. All 123 scenes are scored
  (MonoDepth 34, VideoDepth 89), with the normal MAE where the other methods have it. MonoDepth covers every frame of
  each scene, as the API models do, rather than the 100-frame subsets of the older runs (aerialmetric 3,596 frames,
  synth4k 1,959). Its overall score goes from 34.87 to 37.18 and it stays 19th; no other method's rank changes.
  The earlier Depth Pro 2 H+ reports (2026-11-26) are superseded.
- Webpage Artifact Viewer: the released subset (`artifacts/`) is re-exported for the new leaderboard, so Depth Pro 2
  H+ is among the methods shown on every MonoDepth and VideoDepth scene. Per `top_methods`, it takes the place of
  InfiniDepth on MonoDepth and of DVD on Bonn and DyCheck; on SpatialArena's ChrispAlley1 the camera-conditioned
  Pi3X [+C] and MapAnything [+C] (now with viewer assets there) also replace VGGT, OmniVGGT and IGGT.
- README: rewritten for readability. It now has a header with the logo, authors, and badges (arXiv, Hugging Face
  dataset, leaderboard, tests, coverage, Python, license), the benchmark at a glance, and a task/dataset table. Its
  quick start follows the dashboard's four steps with their code and terminal output (install, describe your model
  as one command template, plan and evaluate, compare in the dashboard). It also has a BibTeX citation. The long command references (engine submission, data and artifact formats,
  evaluator commands, case utilities) keep their content in collapsible sections.
- Dashboard home: the project links row adds the arXiv paper (https://arxiv.org/abs/2611.32816), before GitHub and
  the Hugging Face dataset, with arXiv's logomark (`assets/logos/arxiv.svg`, from Simple Icons, CC0).
- CI: `.github/workflows/tests.yml` runs `pytest test/` on CPU (Python 3.11, CPU PyTorch) for pushes to `main` and
  for pull requests, and measures the coverage of the `spatialarena` package. On a push to `main` it writes the
  coverage to the `badges` branch as a shields.io endpoint file (`coverage.json`), which the README's coverage
  badge reads. It uses only the workflow's own token, with no third-party service.
- CI: the webpage deployment runs in its own job after the build job. Deploying from the build job sometimes looked
  up the uploaded artifact before it was registered and failed with "No artifacts named github-pages were found".
- CI: the test workflow installs the EGL/GL and OpenMP runtimes `open3d` needs on the bare runner. Without them, test
  collection stopped at the first module importing `open3d`, so no coverage was measured and the badge was never
  written.
- Tests: the suite passes without the benchmark data (782 passed), as it must on CI.
  - The planner tests in `test_evaluator.py` and `test_run_config.py` now use a stand-in benchmark root (the new
    `benchmark_root` fixture in `test/conftest.py`) instead of the real datasets. It holds one `metadata.json` per
    selected dataset, listing the scenes of the canonical case lists, with an empty folder per scene. VGGT's
    checkpoint is given as a stand-in file through `VGGT_CKPT_PATH`.
  - Two dashboard tests still treated SpatialArena as unscored. It has been scored like every other dataset since it
    left `LEADERBOARD_EXCLUDED_DATASETS`, so VideoDepth [+C] counts for its track's average once SpatialArena is
    evaluated. The "not scored" label is now tested with ScanNet++, and two stale docstrings in
    `benchmark_analyzer.py` are corrected.
  - Two `materialize_spatialarena` tests checked the masked block of a random-noise JPEG for a maximum of 8. JPEG
    ringing at quality 95 reaches ~70 there, so they now check the block's mean (~11 masked, ~127 unmasked). One
    also checked the heatmap at a pixel without a LiDAR point; it now checks the first point outside the mask.
- The Hugging Face dataset moves to `mvp-lab/SpatialArena-Dataset` (from `Bluefish2333/SpatialArena-Dataset`): the
  dashboard links and download commands, the download and release scripts' default repository, the dataset license
  homepage, and the benchmark docs use the new repository.
- `scripts/slurm/pack_and_upload_benchmark_datasets.sh` is removed: `scripts/release/upload_benchmark_release.sh`
  does the same stage + upload (plus the method manifests and per-scene archives) and the quickstart now uses it.
  `aggregate_full_standard_reports.sh` and `build_come_extensions.sh` default to the `si_bench` env, not `dogs`.
- Lint: no pylint warnings repo-wide either (with W enabled; the repo config gates E/F). Real fixes: tab indentation
  in `7scenes_preprocessing.py`, `fuse_depth_map_dtu.py` / `eval_tnt_mesh.py` run in `main()` (no argument parsing on
  import), unused imports and variables, self-assignments, chained re-raises, `cv2` fallbacks catching `ImportError`
  only, and single-element unpacking in tests checked by `only()`. Deliberate patterns (best-effort broad excepts,
  tests reaching private members, mocks keeping real signatures) carry inline disables. No behavior changes.
- `scripts/inference/` keeps only the engine's entry point `run_model.py`, the `adapter_utils` alias,
  `single_view_groups.py`, `external_command_adapter.py` and the two in-interpreter launchers. The 40 per-method
  scripts and module aliases (`vggt.py`, `moge.py`, `streaming_slam.py`, `single_image_depth.py`, ...) are removed:
  the engine already ran every method through `run_model.py --model METHOD`, and they only re-exported
  `spatialarena.models`. Use `run_model.py --model METHOD` (same options) in their place. `MethodSpec.adapter` now
  names the method's module under `spatialarena/models`, and the resolution smoke runs once per model class.
- `spatialarena/models` drops code nothing called: `amb3r.run_amb3r`, `single_image.run_single_image_depth`,
  `utils.load_depth_priors` (`load_optional_depth_priors` is the one the models use), `utils.transform_intrinsics`,
  the unused preprocessor registry (`register_preprocessor` / `prepare_model_input`), three COLMAP lookup helpers and
  `point_query.METHOD_NAMES`. No behavior changes.
- `scripts/inference/` drops two unused files: `official_depth_utils.py` (a staging helper no adapter imports) and
  `unavailable_method.py` (a not-runnable stub no registry entry or engine branch uses).
- `scripts/inference/da3_mipnerf360.sh` and `da3_tanks_and_temples.sh` are removed: unused one-off loops that wrote
  DA3 COLMAP models into each dataset's own `sparse/0` (a 3DGS experiment, not a benchmark run).
- `docs/design_language.md` is the "API reference" appendix of `docs/benchmark/evaluator_quickstart.md` (its
  refactor-planning sections and duplicate examples dropped); every citation in the code points there. README's SLAM
  case-list example covers the large range, and its outdated note that MVRecon metrics are not implemented is gone.
- `scripts/preprocess/` drops four unused files: `fuse_7scenes_gt_mesh.py` (its all-sequence mesh was never scored),
  and the sbatch wrappers `sync_benchmark_data_doc.sh`, `finalize_7scenes_layout.sh` (the quickstart lists its two
  commands) and `consolidate_texturepoorsfm.sh` (the one-time v2 split build; `consolidate_texturepoorsfm.py` stays).
- The old CSV pipeline is removed: `run_benchmark.py` and its wrappers `scripts/run_benchmark_dtu.sh` /
  `scripts/run_benchmark_eth3d.sh` (and the two tests of its command builders). DTU and ETH3D run through
  `run_config` with the full-suite configs; the engine builds the adapter commands.
- `docs/benchmark/`: the four depth-method notes (`native_depth_alignment.md`, `marigold_versions.md`,
  `point_query_grid_protocol.md`, `videodepth_diffusion_baselines.md`) are one `depth_methods.md`, and
  `mvrecon_scoring.md` is a section of `docs/evaluation.md` (MVRecon scoring); links updated. The MindCloud scene
  selection is referenced as FeedForward-Benchmark's `docs/mindcloud_benchmark_scene_selection.md`.
- `docs/benchmark/plans/output_resolution_alignment.md` (a finished plan) is removed; `method_preprocessing.md` is
  the per-method reference it pointed to.
- Tests: `test/` goes from 91 to 42 files. Small files on one subject are merged (e.g. eleven depth-alignment-protocol
  files into `test_depth_alignment_protocols.py`, six MVRecon/DTU files into `test_mvrecon_evaluator.py`, the dataset
  materializers into `test_materializers.py`, the per-method adapters into `test_model_adapters.py`); every test is
  kept (two renamed: `test_materialize_{nrgbd,tum_dynamics}_end_to_end`) except one duplicate protocol check, now a
  case of `test_protocol`. `scripts/test/` drops 28 unused files: the per-method `run_da3_*` / `run_vggt_*` sbatch
  wrappers and the helpers only they used, five stale or duplicate case lists and three one-off audit/smoke scripts.
- `marigold_v2_eth3d.yaml` is merged into `full_monodepth.yaml`: MARIGOLD_V2 is one of its models, at the native
  size except Marigold's ETH3D subset at 1008x672 (`MARIGOLD_V2_SCENE_SIZES`, new in `marigold_v2.py`: per
  `<dataset>/<scene>`), with one adapter call per size group and 96 GB of inference memory; `all_tracks.yaml` has
  the same entry. `dycheck_videodepth.yaml`
  is merged into `full_videodepth.yaml`, which already ran DyCheck with the same settings (100 frames, seed 42, each
  model's native-space protocol); docs/benchmark/dycheck_videodepth.md points there.
- TRIDENT is removed: its adapter (`scripts/inference/trident.py`), registry entry, engine branch and environment
  defaults, SLAM budget, `trident_only.yaml` and its comparison baseline `vggt_omega_da3_baseline.yaml`, its tests,
  the `"trident"` spatial-policy alias and the dashboard's `UNLISTED_METHODS` (which only hid it). Examples and tests
  that used it as the all-tracks method now use PI3_X; the protocol matrix in `docs/evaluation.md` drops it.
- `scripts/preprocess/mindcloud/` is `scripts/preprocess/spatialarena_benchmark/` and `materialize_mindcloud.py` is
  `materialize_spatialarena.py` (its test `test_materialize_spatialarena.py`): they hold and write the SpatialArena
  benchmark (scene selection, review labels), not MindCloud tooling. Not `scripts/preprocess/spatialarena/`, which
  would shadow the `spatialarena` package for scripts run from `scripts/preprocess/`.
- `scripts/preprocess/dl3dv/` is removed: the helpers `eval_scannetpp_depth.py` used from it (scene listing, COLMAP
  cameras, sidecar files, depth loading) are `spatialarena/eval/scene_files.py`. `scripts/env/` (DetectorFreeSfM setup
  and COLMAP notes) is removed too; FeedForward-Benchmark keeps it.
- `scripts/mapping/database.py` is `scripts/preprocess/data_conversion/colmap_database.py`, next to its only user
  `tnt_to_colmap.py` (as in FeedForward-Benchmark); `scripts/mapping/` is gone. `dtu_to_colmap.py` parses its arguments
  in `main()` instead of on import.
- Dashboard: a case that failed in the method's own code, an operator it uses or an output the scorer rejects (int32
  index limit, CUDA illegal memory access, runtime error, constant prediction, empty evaluation region, too few
  poses, too many frames) is a method limitation (`METHOD_LIMITATION_NOTES`,
  `method_limitations`): its row carries a "Method limitation" badge whose tooltip names each one and its cause, and
  its failed cells are marked (`benchmarkLimitationBadge`, `.benchmark-limitation` in `css/benchmark.css`). No score
  changes. Failures of the evaluation itself (missing dependency, full disk, an adapter that rejects the runner's
  arguments or exports no cameras) stay plain failures. `docs/ffb_20261106_release_issues.md` no longer lists them.
- SLAM `rgb_depth` ([+D]) runs only on sequences with depth maps: not on Oxford Spires, KITTI Odometry or VBR
  (`TRACK_DATASETS`), nor on SpatialArena's sequences without LiDAR depth (new `TRACK_EXCLUDED_SCENES`,
  `track_runs_on_case`). The generated case files and `run_config` coverage leave those cases out, the engine skips
  them as `skipped_not_applicable` (`SLAM_RGB_DEPTH_DATASETS`, `SLAM_RGB_DEPTH_EXCLUDED_SCENES`, kept in step by
  `test_task_track_matrix.py`), and the dashboard neither expects them nor shows their old `skipped_missing_depths`
  records; a [+D] method's SLAM score and coverage count only the sequences it runs on, so the [+D] short / long
  scores rise (e.g. Pi3X [+D] short 66.0 -> 91.1).
- Dashboard failure labels: the causes of the 2026-11-20 per-case triage (`docs/case_failure.csv`) are new
  case-failure statuses (`CASE_FAILURE_LABELS`): "Int32 index limit", "Missing dependency", "Adapter argument error",
  "CUDA illegal access", "Runtime error", "No camera export", "Empty eval region", "Time limit", "Not reached (time
  limit)", "Not scored" (predictions exist, the scoring job was never submitted) and "Not re-scored" (scored only
  under the dropped MVRecon TSDF protocol). The dashboard data marks 439 more cases with their cause; 64 have none
  and stay unlabelled. No score changes. `docs/ffb_20261106_release_issues.md` lists every non-OOM gap with
  its cause.
- SfM `rgb_depth` ([+D]) runs only where the released SfM ground truth has depth maps: ETH3D, HiRoom, IMC, ScanNet++
  and SpatialArena (`TRACK_DATASETS` in `spatialarena/task_track_matrix.py`; the engine skips the other datasets with
  `SFM_RGB_DEPTH_DATASETS`, kept in step by `test_task_track_matrix.py`). DTU, Tanks and Temples and Weak-Texture SfM
  have none, so the track had nothing to give there and was never run; the dashboard no longer lists those cases as
  missing. No score changes.
- Dashboard tables: a table wider than the page can be dragged sideways with the mouse instead of only with the
  bottom scroll bar, and the columns through Method (Rank and Method in the leaderboard) stay in place while the
  metric columns scroll under them (`js/table_drag.js`; sticky columns in `css/benchmark.css`). A drag never sorts the
  column it starts on. The SLAM tables' blank corner above Method and the score is split in two so the Method column's
  header stays in place too.
- ABot-Recon now runs with its loop-closure backend on, its own default (DINO-SALAD retrieval and sparse pose-graph
  optimization, with the SALAD and DINOv2 weights shared with VGGT-Long / Pi-Long); before, its streaming model alone
  was scored. `metrics.json` records the backend's summary (`loop_closure`: candidates, loop edges, timings). Its SLAM
  results need a rerun.
- The dashboard folder `app/benchmark_dashboard` is renamed `app/webpage` (imports `app.webpage.python...`); every
  script, test and doc that named it follows. The page is static files only (`server.py` is a local no-cache file
  server), so it can be published as is, e.g. on GitHub Pages.
- GitHub Pages: `.github/workflows/pages.yml` publishes the webpage on every push to `main` that changes
  `app/webpage/` (or by hand, *Run workflow*). It publishes only what the page loads (`index.html`, `css/`, `js/`,
  `assets/`, `artifacts/`, `data/results.json`, `data/results_live.json`), not the Python tools, docs, local server
  or the data folder's TSVs. One-time setup: Settings -> Pages -> Source: GitHub Actions.
- Dashboard home: the author list (names, MVP Lab, the project-leader / corresponding-author notes) is shown on the
  first slide again (it was hidden for a while with `hidden` on `.home-authors` in `index.html`).
- Evolving curves: SenseNova-Vision is drawn as its logo too (`assets/logos/models/sensenova.svg`, SenseTime's GitHub
  avatar in the same white badge as the others), and the hover tooltip's marker is the point's own (the model's logo,
  or its circle / triangle) instead of Chart.js's colour square.
- Evolving curves: the "N runs" badge beside the title is removed.
- Dashboard home: the hero point cloud's fly-in (from above the roof down into the chapter house) replays every time
  the home view is opened again, not only on the first visit (`js/home_scene.js`); the points are not re-streamed.
- Dashboard Overview: the Task Overview card is removed, together with what only it held: the per-task best-method
  tiles, the data-date badge, the Auxiliary Input filter (the Leaderboard tables, which it also filtered, list every
  method, as they did by default) and the Evaluation Coverage table. The Overview's own filters (tracks, datasets,
  model types) are unchanged.
- Dashboard home: the hero links to the GitHub repository (https://github.com/mvp-ai-lab/SpatialArena) and the Hugging
  Face dataset (https://huggingface.co/datasets/Bluefish2333/benchmark), each with its logo, under the author list
  (`assets/logos/huggingface.svg`, Hugging Face's own logo; the GitHub mark is inline and takes the text colour).
- Dependencies: `requirements.txt` and `setup.py` list every third-party package that the `spatialarena` package and
  its tests import. Added: `torch`, `torchvision`, `safetensors`, `pycolmap`, `scikit-learn`, `joblib`, `imageio` and
  `requests` (plus `easydict` in `requirements.txt`; `jinja2` and `pytest` as the `test` extra). Removed:
  `tensorboard`, which nothing imports. `pyrender` (used only by the Tanks and Temples mesh-culling tool, which the
  evaluator does not import) and the method checkouts' own packages are still not listed.
  Pins moved to the newest releases (tested here): `huggingface_hub` 2.4.0, `matplotlib` 3.11.2, `open3d` 0.20.0,
  `opencv-python` 5.1.0.95, `plyfile` 1.1.5, `trimesh` 5.2.1, `tyro` 1.0.17, `viser` 1.1.1, and `websockets` 16.1.1
  (the newest that `viser` allows); `Brotli` is added because huggingface_hub 2.x's `httpx2` fails downloads with an
  older `brotlicffi`. For huggingface_hub 2.x: the release upload uses `HfApi.upload_folder` (`upload_large_folder`
  is gone), with `--upload_workers` capping hf_xet's upload concurrency (`HF_XET_MAX_CONCURRENT_FILE_INGESTION`,
  `HF_XET_CLIENT_AC_MAX_UPLOAD_CONCURRENCY`); `huggingface-cli` (removed) is `hf` in the docs, the release scripts
  and `da3_bench.sh`, which also drops the removed `--resume-download` (downloads resume by default).
- `build_viewer_assets.py`: an MVRecon case whose release has the scored `fused_points.ply` but not the depth
  predictions (most SpatialArena direct-backprojection cases) gets a cloud-only viewer (no cameras, so no frustums or
  confidence) instead of failing with "No MVRecon depth predictions match GT views". Tanks and Temples still needs the
  predictions (its GT crop is registered through the predicted cameras).
- Dashboard, trimmed for the public release (FeedForward-Benchmark keeps the full internal copy): the Datasets
  gallery is replaced by a **Download** view (`#download`, `js/download.js`) that walks through fetching the Hugging
  Face release with `hf download` (a task picker builds the command, SpatialArena-only tracks included), unpacking
  it, linking the five datasets two tasks share, and verifying it, with a release-contents table of every dataset's
  size. The Coverage view and the Artifact Viewer's *Single case* and *Demo replay* modes are removed (the viewer
  opens on trajectory comparison), with their scripts, styles and data (`gallery.js`, `coverage.js`,
  `scene_viewer.js`, `demo_replay.js`, `dataset_gallery.json`, `artifacts.json`), the depth/point-cloud CGI (the
  server now serves static files only), `build_demo_assets.py`, the demo index and the collector's
  `--with-artifacts`. Task Metrics is merged into the Leaderboard: an Overall tab (the ranking) and one tab per task
  with its dataset tabs and metric tables (`#leaderboard?task=<Task>&dataset=<dataset>`). Old `#datasets` /
  `#coverage` / `#tasks` links open Download / Overview / the Leaderboard's first task. The Overview's Camera Pose
  AUC chart is removed (the SfM pose AUCs stay in the Leaderboard's SfM tables), and so are its row of stat cards
  (Methods / Tasks / Metrics / Best Overall) and the method, task and metric reference panels they opened.
- Artifact Viewer reads a released subset committed with the dashboard (`app/webpage/artifacts/`, about
  110 MB) instead of the eval root: three scenes per task (a SpatialArena scene and two public ones), each with the
  task's 10 best-ranked methods (plus GPT-6 Astra, Gemini 4 Argon and Claude Opus 5.5 on MonoDepth), capped to 6
  MonoDepth / 24 VideoDepth frames and 60k MVRecon points. `release_artifacts.json` lists them;
  `python/export_release_artifacts.py` rebuilds the folder from the eval root and writes its README with each source
  dataset's license. Each comparison mode opens on its first released scene, and the viewer loads nothing until it is
  opened.
- Home: "Score vs. release date" is renamed **Evolving Curves for Geometric Foundation Models**, and VLM points are
  drawn as their maker's logo (DepthVLM: Tencent Hunyuan; DepthLM: Meta; Qwen3-VL: Qwen; Gemini 4 Argon, Claude Opus
  5.5, GPT-6 Astra: the Gemini, Anthropic and OpenAI icons openrouter.ai uses; badges in `assets/logos/models/`).
  The plot is taller (up to 640 px), and same-month runs with nearly equal scores are spread sideways so they do
  not cover each other. The trajectory comparison opens SfM
  scenes with camera frustums and SLAM scenes with trajectories. The home page's first slide lists the authors, each
  linked to their homepage: Yu Chen (project leader), Haosen Yang, Su Ee Tan, Zhensong Zhang, Jifei Song and Jiankang
  Deng (corresponding author), MVP Lab (with its logo).
- Home: the Hierarchical composition, Scene coverage and 52 model configurations slides are one slide,
  **SpatialArena at a Glance**, with a tab for each.

### Changed (public release)

- Prediction maps are float32 compressed `.npz` (`np.savez_compressed`): depth in `depths/<stem>.npz` (array
  `depth`), the method's confidence in `confidences/<stem>.npz` (`confidence`, float16, clipped to its range), and the
  raw disparities of disparity models. Every adapter writes them through `adapter_utils.save_prediction_map`, which
  also removes a frame's older `.npy`. On real predictions (DA3-L, iBims-1) a depth map takes 15% of its fp32 `.npy`
  size. The evaluators, viewer builders and FFB's demo builder read both formats (`.npz` first;
  `prediction_artifacts.frame_file` / `load_confidence_map`), so cached and imported `.npy` predictions still score
  unchanged.

- Data paths: every default is under `SPATIALARENA_ROOT` (default `~/spatialarena`; `spatialarena/paths.py`) instead of
  the internal cluster mount. Python defaults use it, shell scripts `${SPATIALARENA_ROOT:-$HOME/spatialarena}`, run
  configs `${SPATIALARENA_ROOT}/...` (expanded by `BenchmarkEvaluator.configure`), and generated Slurm scripts record
  the root they were generated with, since `sbatch --export=NIL` drops the environment. The per-folder variables
  still override. On the cluster, `export SPATIALARENA_ROOT=<the shared dataset_aux folder>`.
- Removed internal-only files: the FFB release-issues doc, the view-curriculum ablation configs and the full-standard
  job submission / monitoring scripts. Personal paths are gone from the TnT mesh culling helper, the resolution
  smoke test (`SI_BENCH_PYTHON`) and the ScanNet++ evaluator (`SCANNETPP_ROOT`, `SCANNETPP_COLMAP_ROOT`); the
  si_bench freeze no longer lists the private FFB repository.
- Dashboard data: `data/results.json` and `results_live.json` are stripped of the collection record, source paths and
  coverage matrix (`python/public_results.py`; the collector's `--public`).

### Fixed

- DA3 `--load_from_colmap` (the camera-conditioned tracks): the dense-points branch used an undefined `manager`
  (`NameError`) after the camera priors moved to `resolve_camera_conditioned_inputs`; it now reads the same COLMAP
  prior model (`load_prior_model`, tested). `da3.py` no longer imports a `find_image_paths` it redefines.
- The pre-commit hook passes on the whole tree. `scripts/inference`, `scripts/test`, `scripts/download`,
  `scripts/release`, `scripts/benchmark`, `scripts/visualization`, `scripts/preprocess/data_conversion`,
  `spatialarena/{utils,geometry,eval/tnt_tools}` and `app/webpage{,/python}` are packages (`__init__.py`), so pylint
  no longer reads a file named after an upstream package (`vggt.py`, `amb3r.py`, `scripts/download/spatialarena.py`)
  as that package (false E0611). Every Python line is within 120 characters.
- DVD failed every VideoDepth case at start-up (argparse exit 2): the engine forwards a configured `SPATIAL_POLICY`
  to every depth-only adapter, and `dvd.py` had no `--spatial_policy`. It now takes `shared`, its only policy (the
  official resize, predictions restored to each frame's source grid), and records it in `metrics.json`.
- AMB3R and RobustVGGT MVRecon cases were never scored ("No camera export"): the engine's `depth_only_exports_poses`
  left them out, so their depth-only inference ran without `--export_colmap` and wrote no `sparse/0` to fuse with,
  although both adapters export the cameras (`amb3r.py`; `robustvggt.py` through `vggt.py`). Both are listed now
  (MVRecon and VideoDepth), covered by `test_task_track_matrix.py` and a new `test_amb3r_adapter.py` test. Their
  MVRecon cases, and DVD's VideoDepth ones, need a re-run.
- Dashboard tables: a method track with no result and no recorded failure on any task gets no "-" rows
  (`add_missing_method_rows`), so the masked- and sparse-depth tracks ([+mD], [+mDC], [+sD], [+sDC]), which have not
  been run, and VLM3, which has no released weights, no longer appear. A track that was run keeps its rows where cases
  are missing.
- Dashboard failure labels: the collector (`report_discovery.read_case_failures`) read only the runner's
  `case_failures*.tsv`, so failures recorded elsewhere showed as plain missing cells -- e.g. DUSt3R and Pow3R on SfM
  IMC / ScanNet++ / Tanks and Temples and on VideoDepth (all CUDA out of memory), and IGGT's GPU OOM on MonoDepth
  AerialMetric wild. It now also reads a scene's `inference_failure.tsv`, failed `eval_*.json` reports (`CUDA_OOM` ->
  GPU OOM, `HOST_MEMORY_OOM` -> RAM OOM, a constant prediction, an empty point cloud) and job watchdog outcomes
  (`OUT_OF_MEMORY` -> OOM), and takes a `case_failures*.tsv` row's `reason` (gpu_oom, ...) over its exit code. The
  dashboard data is rebuilt with them; scores are unchanged.
- Webpage trajectory and reconstruction comparisons: the free view is now fully free. It used an orbit control, which
  keeps the scene's up axis up, so a drag could not turn the view past straight above or below, or roll it; it now uses
  a trackball control (the trajectory comparison's X / Y / Z views keep pan and zoom only, and the reconstruction
  comparison's arrow keys turn the view over the top too). Fitting the view sets it upright again.
- Webpage chart export: the model logos on the evolving curves (the VLMs) were linked by their site path
  (`assets/logos/models/<logo>.svg`), so a saved SVG showed none; they are now embedded as PNGs at 4x their drawn size,
  which the PDF export also picks up.
- DepthLM and Qwen3-VL were scored from a single point query per image: the point-query adapter's grid size
  (`POINT_QUERY_DEPTH_GRID_SIZE`) defaulted to 1, the image centre, so every "dense" map was one constant value and the
  two models, after per-image scale alignment, scored identically on every MonoDepth dataset but SpatialArena. The
  registry now sets `point_grid_size=16` for both (256 queries per image, the grid of their SpatialArena rerun already
  on the dashboard), the engine passes it to the adapter, and it
  keys the prediction cache (old centre-only predictions are not reused; every other method's keys are unchanged)
  and is recorded in the run summary. Their MonoDepth / VideoDepth results stay on the dashboard tagged "rerun
  pending" (`BENCHMARK_METHOD_FLAGS` in `js/benchmark.js`) until the non-SpatialArena datasets and VideoDepth are
  rerun on the cluster. The 2026-11-18 rerun (`MonoDepth/supplement-pointgrid16-standard-20261118`) covers iBims-1,
  the five Synth4K scenes and AerialMetric wild, and `VideoDepth/supplement-pointgrid16-20261118` all 74 VideoDepth
  scenes (Bonn, Sintel, DyCheck, KITTI). `MonoDepth/supplement-pointgrid16-standard-completion-20261118` (imported
  2026-11-19) covers the rest (AerialMetric decoupled / oblique, Hammer, Marigold DIODE / ETH3D / KITTI / NYUv2,
  Spring), so the "rerun pending" flags are removed. Qwen3-VL on AerialMetric oblique has no score: two of its 100
  images got 100 m for all 256 queries, a constant map that the evaluator rejects ("Degenerate constant prediction"),
  which aborts the case; its row reads "2/3 scenes · 1 degenerate constant prediction" instead of keeping the old
  centre-query score.

- SfM Tanks and Temples resolves in a downloaded release: the registry falls back to `SfM/tanks_and_temples` (where
  the Hugging Face release ships it) when `3DGS/tanks_and_temples` does not exist. Roots that have the 3DGS folder
  keep resolving to it, so their prediction cache keys do not change.
- Reconstruction comparison: a window added while a render was queued no longer throws before its first layout.

### Added

- Synced from FFB's `eval_refactor_hsy` (commits since 2026-11-20, ported to this layout):
  - `6010d62` strict point-depth queries: `--require_spatial_queries` / `POINT_QUERY_REQUIRE_SPATIAL=1` in
    `point_query_depth_adapter.py` (a grid of at least 2x2; an image with no valid answer fails instead of borrowing a
    depth), with per-image query evidence (`point_query_outputs.jsonl` written as it goes, `point_query_coverage.json`)
    and coverage in `metrics.json` (`docs/benchmark/point_query_grid_protocol.md`). Size-group merging
    (`single_view_groups.py`) concatenates the new coverage file and list, so grouped MonoDepth runs keep working.
  - `45300bb` Marigold V2 (`MARIGOLD_V2`, Log-stage2, `marigold_v2.py`): the official `scripts/infer.py` on the
    selected images only, raw normalized log depth in `raw_log_depths/` (`.npz`), registered with
    `depth_output_space="log_depth"` so it is scored by `log_huber_irls_gt` (already here); `MARIGOLD_V2_WIDTH` /
    `MARIGOLD_V2_HEIGHT`, per scene `MARIGOLD_V2_SCENE_SIZES` (its `full_monodepth.yaml` entry: ETH3D at 1008x672);
    `MARIGOLD_PROCESSING_RES` for the v1 adapter; size-group merging keeps (and requires) `raw_log_depths/`
    (`docs/benchmark/marigold_versions.md`). MARIGOLD_V2 now joins the MonoDepth `rgb` plan.
  - `03f5c26` bounded MVRecon scoring: exact nearest-neighbour metrics in chunks (`MVRECON_METRIC_WORKERS`,
    `MVRECON_METRIC_CHUNK_POINTS`), opt-in memory tracing (`FFB_SCORE_MEMORY_TRACE=1`), empty or non-finite fused/GT
    clouds and DTU point sets fail explicitly instead of scoring NaN (`eval_dtu_mesh.py`, whose standalone-CLI imports
    are now lazy), and an opt-in SpatialArena-only direct-backprojection backend
    (`SPATIALARENA_MVRECON_BACKEND=direct_backprojection`; TSDF stays the default) recorded in each report's
    `metric_protocol.reconstruction_backend` (`docs/benchmark/mvrecon_scoring.md`).
  - Two fixes their tests needed: `run_config` coverage honours a dataset item's `scenes:`, and validation checks a
    config's own checkpoint override (`<METHOD>_CKPT_PATH` in `env:`) instead of the registry default.
- SpatialArena repository, split out of FeedForward-Benchmark (2026-11-17): the benchmark evaluation code, model
  adapters, benchmark dataset preparation and release scripts, Slurm job generation, reports, the results dashboard
  and their tests. The Python package `benchmark_suite` is renamed `spatialarena` (`import spatialarena`,
  `python -m spatialarena.run_config ...`); job scripts default `PROJECT_ROOT` to `~/Projects/SpatialArena`, and
  `run_benchmark.py` reads `SPATIALARENA_PROJECT_ROOT` (the old `FEEDFORWARD_BENCHMARK_ROOT` still works).
  The geometry and point/depth helpers the evaluators use (`spatialarena/geometry`, `spatialarena/utils`) and a few
  shared scripts (DL3DV mask helpers, DTU / Tanks-and-Temples COLMAP converters, TexturePoorSfM consolidation,
  DetectorFreeSfM setup) are copies of FeedForward-Benchmark's.
