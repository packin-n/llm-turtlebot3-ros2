# Language-Commanded TurtleBot3 with LLM + VLM (ROS 2 Jazzy, Nav2) — "An Intelligent AI Robot in a World Model"

A simulated TurtleBot3 (Waffle Pi) that you command in natural language. It drives to numbered rooms (Nav2), describes what its camera sees and answers questions about it (VLM), and drives up to objects you name (VLM grounding + lidar).

```
User ──> terminal chat ──> LLM parser (JSON command) ──┬─> goto_room ──> Nav2 ──> (auto describe)
  ^                                                     ├─> describe / VQA ──> camera frames ──> VLM
  └──────────── robot reply (natural language) <────────┼─> approach ──> VLM bbox + lidar + odometry ──> /cmd_vel
                                                        ├─> find_room (bonus: rooms by content)
                                                        └─> stop / chat
```

NUS EE5112 (Human-Robot Interaction) group project, Group 16 — **Chen ZiHan** and **Qiu Yuxin**

Task split — **Task 2** (natural-language commanded room navigation) by **Chen ZiHan**, **Task 4**
(language-directed object approach) by **Qiu Yuxin**, and **Tasks 1, 3 and 5** (simulation platform and
five-room world; VLM scene understanding and visual Q&A; integration, end-to-end evaluation and demo video)
by **both members together**. In the layout below, `[T2 · ZiHan]`, `[T4 · Yuxin]` and `[T1/T3/T5 · both]`
mark the owner of each file; the same information is in the `Contribution:` line at the top of every source file.


<p align="center">
  <img src="docs/media/world.png" width="49%" alt="Five-room Gazebo world">
  <img src="docs/media/five_room_map.png" width="49%" alt="Cartographer map of the five-room house">
</p>

**Results (from [`eval/results`](eval/results))**: LLM command parser 100 % on 64 test utterances vs 56 % for a keyword
baseline; language-directed object approach 9/14 successful with no contacts (mean final gap 0.23 m); 22 offline unit
tests; 20-trial end-to-end evaluation. 📄 [Report (PDF)](docs/report.pdf) · 🎬 [Demo video](docs/media/demo.mp4)

---

## 1. Platform

| Item | Used here |
|---|---|
| OS | Ubuntu 24.04 (native or **WSL2** on Windows 11) |
| ROS | ROS 2 **Jazzy** (the handout uses Humble; Jazzy is the ROS 2 release for 24.04 — see report §Task 1) |
| Simulator | Gazebo Harmonic via `ros_gz`, TurtleBot3 **waffle_pi** (has the RGB camera) |
| Mapping / navigation | Cartographer SLAM, Nav2 (`nav2_simple_commander`) |
| Language / vision models | default `qwen_flash` (Qwen3.7 Flash via OpenRouter) for parser, VLM and grounder; `gemma4`, `mistral_small`, `deepseek_flash`, `gemini`, `openai` and local `ollama` profiles are in `config/models.yaml` |
| Python | system Python 3.12 (no conda in ROS terminals) |

The code also runs on Humble: the `/cmd_vel` message type (Twist vs TwistStamped) is detected automatically.

## 2. Repository layout (project-brief task · owner in brackets)

```
project_2/
├── README.md
├── ros2_ws/src/hri_robot/            ROS 2 package (ament_python)
│   ├── hri_robot/
│   │   ├── dialogue_manager.py       main program: chat loop, dispatch, logging   [T5 both, T2 ZiHan]
│   │   ├── command_schema.py         JSON command schema + validation                [T2 · ZiHan]
│   │   ├── command_parser.py         LLM parser, prompt design, self-repair          [T2 · ZiHan]
│   │   ├── navigator.py              room table -> Nav2 goal -> reply                [T2 · ZiHan]
│   │   ├── chat_gui.py               Tkinter chat window (bonus)                     [T2 · ZiHan]
│   │   ├── scene_describer.py        360° scan, description, VQA, room matching       [T3 · both]
│   │   ├── grounding.py              VLM bounding boxes (Gemini/Qwen/GPT conventions) [T4 · Yuxin]
│   │   ├── approach.py               search + align + lidar approach + detours        [T4 · Yuxin]
│   │   ├── mock_robot.py             2-D stand-in robot + fake model for tests        [T4 · Yuxin]
│   │   ├── robot_interface.py        ROS node: camera + lidar/odom [T1/T3 both], safety clamp [T4 Yuxin]
│   │   ├── llm_client.py             OpenAI / Gemini / compatible clients, call log        [both]
│   │   ├── world_layout.py           geometry of the house (source of truth)          [T1 · both]
│   │   ├── gz_tools.py, tools_ros.py ground truth / teleport, small CLI tools         [T5 · both]
│   │   ├── config.py, voice.py       config loading, optional speech I/O (bonus)           [both]
│   ├── config/rooms.yaml             room waypoint table (world frame)               [T2 · ZiHan]
│   ├── config/robot.yaml             topics, safety, describe [T3 both] / approach [T4 Yuxin]
│   ├── config/models.yaml            model profiles and prices                            [both]
│   ├── config/objects.yaml           ground-truth object positions (evaluation only)
│   ├── worlds/five_rooms*.world      generated Gazebo worlds (5 rooms, 18 objects)
│   ├── maps/five_rooms_reference.*   map generated from the geometry (until SLAM exists)
│   ├── models/                       8 textured furniture/object models (from Gazebo Fuel)
│   ├── launch/five_rooms.launch.py   world + robot;  launch/navigation.launch.py  Nav2
│   ├── tools/generate_world.py       regenerates worlds / objects.yaml / reference map
│   ├── tools/label_map.py            labelled floor plan from your SLAM map
│   ├── docs/floorplan_reference.svg  labelled reference floor plan
│   └── test/test_core.py             offline unit tests (no ROS, no keys)
├── eval/                             evaluation scripts + test sets; results/ is written here
│   ├── eval_parser.py + parser_testset.yaml        Task 2.iv   [ZiHan]
│   ├── capture_scenes.py, eval_vlm.py, scenes.yaml Task 3.iii  [both]
│   ├── eval_approach.py + approach_trials.yaml     Task 4.iii  [Yuxin]
│   ├── eval_e2e.py, summarize_logs.py              Task 5.ii   [both]
├── scripts/                          one-terminal launchers (build, mapping, demo, ...)
└── docs/                             setup problems log, demo video script
```

The report (PDF) and the demo video sit next to this folder in the submission zip.

## 3. The world

`worlds/five_rooms.world` is a 10 m × 8 m house with five rooms of different sizes. It is deliberately asymmetric: Room 1 is L-shaped (a hall alcove leads north to the study), the 1.0–1.2 m doors are off-centre, and the doors form two loops (1-2-3 and 1-4-5), so there is more than one route between some rooms. It is much lighter than the TurtleBot3 house world, and its objects are easy for a VLM to recognise. The realistic textured models (originally from Gazebo Fuel) are stored in `ros2_ws/src/hri_robot/models/`, so no internet is needed. `primitives:=true` loads a version built only from simple shapes, for very slow PCs.

| Room | Name | Objects |
|---|---|---|
| 1 | living room | sofa, cardboard box, television |
| 2 | kitchen | kitchen counter, fridge, orange traffic cone, trash bin |
| 3 | dining room | coffee table with a **blue mug** on it, wooden chair, **red ball** on the floor |
| 4 | bedroom | bed, bedside table, wardrobe, green potted plant |
| 5 | study | white desk, bookshelf, yellow floor lamp |

The robot spawns in Room 1 at (−2, −2). The floor plan with the goal poses is in `ros2_ws/src/hri_robot/docs/floorplan_reference.svg`. To change the layout, edit `hri_robot/world_layout.py` and run `python3 tools/generate_world.py`.

## 4. Installation (once)

Install ROS 2 Jazzy, Gazebo Harmonic, Nav2, Cartographer and TurtleBot3 (Ubuntu 24.04):

```bash
sudo apt install -y ros-jazzy-desktop ros-jazzy-nav2-bringup ros-jazzy-nav2-simple-commander \
                    ros-jazzy-cartographer-ros ros-jazzy-ros-gz 'ros-jazzy-turtlebot3*'
echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && source ~/.bashrc
```

Then:

```bash
# get the project into the Linux home (not /mnt/c: building there is slow)
cp -r /mnt/c/Users/<you>/Desktop/EE5112/miniLab_Proj/project_2 ~/
cd ~/project_2

sudo apt install -y python3-pip python3-opencv python3-yaml python3-numpy python3-pytest
python3 -m pip install --user --break-system-packages openai google-genai

scripts/build.sh
echo "source ~/project_2/ros2_ws/install/setup.bash" >> ~/.bashrc
echo 'export TURTLEBOT3_MODEL=waffle_pi' >> ~/.bashrc
echo 'export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST' >> ~/.bashrc
```

**API keys**: read from environment variables only, never committed and never written into this file. Add them to `~/.bashrc`:

```bash
# required: the default profiles (qwen_flash, gemma4,
# mistral_small, deepseek_flash) all go through OpenRouter
export OPENROUTER_API_KEY="<your OpenRouter key>"  
# optional: only for the `gemini` / `gemini_lite` profiles
export GEMINI_API_KEY="<your Gemini key>"       
```

Nothing else is needed. `config/models.yaml` also ships `openai` and `ollama` profiles for reference, but the
final system and every measurement in the report use OpenRouter, so `OPENAI_API_KEY` is not required.

**Check everything without the simulator:**

```bash
source ~/.bashrc
cd ~/project_2/ros2_ws/src/hri_robot && python3 -m pytest test -q    # 22 offline tests
python3 -m hri_robot.dialogue_manager --mock                          # chat with the 2-D stand-in
ros2 run hri_robot check_models qwen_flash gemma4                     # is the API key working?
```

## 5. Running (each step needs only one terminal)

All scripts start Gazebo, Nav2 and the other ROS programs in the background (logs in `~/.hri_logs/`). You use the same terminal for the foreground part, and **Ctrl+C** or `quit` shuts everything down. If something is left running, use `scripts/stop_all.sh`. Set `GUI=false` to hide the Gazebo window, which makes the simulation faster.

**Step 1: Task 1, drive around and check the camera**
```bash
scripts/sim_only.sh ros2 run turtlebot3_teleop teleop_keyboard
# in another run: save a camera frame, optionally with a VLM box drawn on it
scripts/sim_only.sh ros2 run hri_robot capture_frame --ground "blue mug" --profile qwen_flash
```

**Step 2: Task 2.ii, build the map**
```bash
scripts/mapping.sh          # drive through all 5 rooms, then Ctrl+C -> ~/maps/five_rooms.{pgm,yaml}
python3 ros2_ws/src/hri_robot/tools/label_map.py ~/maps/five_rooms.yaml -o report/floorplan_labelled.png
```
Do not move the spawn point between mapping and navigation: `rooms.yaml` assumes the map origin is at the spawn pose (−2, −2, 0). To check a room goal, run `scripts/sim_nav.sh ros2 run hri_robot record_pose` while the robot stands in the room.

**Step 3: Task 5, the full system**
```bash
scripts/demo.sh                                            # defaults from config/models.yaml
scripts/demo.sh --parser qwen_flash --vlm gemma4 --grounder qwen_flash   # the profiles used for the demo video
```
Example session:
```
You: Go to Room 3 and have a look. What can you see?
You: Move to the cup.
You: Is there anything on the floor?
You: Move to the ball.
You: Find the room with a bed.
```
Ctrl+C while the robot is moving cancels the action and stops the robot. Each turn is logged to `logs/turns.jsonl`, and each model call to `logs/calls.jsonl`.

Optional voice mode (bonus): run `sudo apt install portaudio19-dev mpg123` and `python3 -m pip install --user --break-system-packages SpeechRecognition pyaudio gTTS`, then use `scripts/demo.sh --voice`. On WSL, microphone access depends on WSLg audio: PyAudio talks to ALSA, so route ALSA to WSLg's PulseAudio server with `sudo apt install libasound2-plugins pulseaudio-utils` and `printf 'pcm.!default pulse\nctl.!default pulse\n' > ~/.asoundrc`, and allow desktop apps to use the microphone in Windows Settings → Privacy & security → Microphone. If no microphone is found, the demo falls back to keyboard input.

## 6. Evaluation (fills the report tables)

| Task | Command | Needs |
|---|---|---|
| 2.iv parser (32 utterances × 2) | `python3 eval/eval_parser.py --profiles qwen_flash gemma4 mistral_small deepseek_flash --repeats 2` | keys only |
| 3.iii capture 17 scenes | `scripts/sim_only.sh python3 eval/capture_scenes.py` | simulation |
| 3.iii VLM comparison | `python3 eval/eval_vlm.py --profiles qwen_flash gemma4 mistral_small` | keys only |
| 4.iii grounding + approach (15 trials) | `scripts/sim_only.sh python3 eval/eval_approach.py --grounder qwen_flash` (repeat with `gemma4`) | simulation |
| 5.ii end-to-end (20 trials) | `scripts/sim_nav.sh python3 eval/eval_e2e.py --trials 20 --parser deepseek_flash --vlm qwen_flash --grounder qwen_flash` | simulation + Nav2 |
| log summary | `python3 eval/summarize_logs.py logs` | – |

Results are written as Markdown and CSV to `eval/results/`, and each script's header documents how it defines success. `eval_parser.py`, `eval_approach.py` and `eval_e2e.py` also accept `--mock`, which checks the script itself without ROS or keys. On the Gemini free tier, add `--delay 5` if you hit rate limits.

After `capture_scenes.py`, check each `eval/scenes/S*.json` against its image. The object lists come from geometry, so furniture blocking the view is ignored.

## 7. Demo video (Task 5.iii)

Record on Windows with **OBS Studio in Display Capture** mode; the Xbox Game Bar (Win+G) captures a single focused window and generally refuses WSLg windows, so it cannot be used here. The video must cover 2 rooms and 2 object approaches, one of them with the object not initially visible.

## 8. Troubleshooting

See `docs/setup_problems.md` (the problems we hit and how we fixed them). Quick checks:
- Robot slow or jerky: check `ros2 topic info /cmd_vel` (the publisher count must be 1) and the real-time factor (`gz topic -e -t /stats`).
- Gazebo window stays black and the log shows `Failed to download model`: you are running an old build. Rebuild with `scripts/build.sh`, since the models now ship with the package.
- No internet inside WSL on the company network (API calls fail too): see `docs/setup_problems.md` #12.
- `pip` fails with `.../pyenv-win/shims/pip: cannot execute`: use `python3 -m pip ...` (see setup problems).
- `Nav2 is not active`: `~/.hri_logs/nav2.log`; make sure the map file exists (`ls ~/maps`).

## 9. Submission

The submitted zip is `project_2_group_16.zip` and contains:

```
EE5112_Project/            this folder (source, configs, worlds, maps, eval results, docs)
EE5112_Report.pdf          the report, in PDF
EE5112_Project2_demo.mp4   the 3-5 min demo video (or an unlisted link in the report)
```

```bash
cd ~ && zip -r project_2_group_16.zip project_2 -x 'project_2/ros2_ws/build/*' 'project_2/ros2_ws/install/*' \
    'project_2/ros2_ws/log/*' '*/__pycache__/*' 'project_2/logs/*/*.jpg'
```

The SLAM map built in Task 2.ii ships in `ros2_ws/src/hri_robot/maps/five_rooms.{pgm,yaml}`; copy it back to `~/maps/` before running `scripts/demo.sh`, which looks there. **Never include API keys.**
