# Setup problems, solutions and experience (Task 1.iv)

Problems we actually hit while setting up Ubuntu 24.04 (WSL2) + ROS 2 Jazzy + Gazebo Harmonic + TurtleBot3. Add your own as you go; the report section Task 1.iv is written from this list.

| # | Problem (symptom) | Cause | Solution |
|---|---|---|---|
| 1 | The handout targets Ubuntu 22.04 + ROS 2 Humble, but our machine runs Ubuntu 24.04 | Humble has no official packages for 24.04 | Used ROS 2 Jazzy + Gazebo Harmonic (the pairing for 24.04) and the *Jazzy* tab of the TurtleBot3 e-Manual. Our code auto-detects Twist/TwistStamped on `/cmd_vel`, so it runs on both. |
| 2 | Only Windows 11 laptops available (company-managed) | – | WSL2 + WSLg: runs the GUI and uses the NVIDIA GPU through D3D12. Distro stored on drive D (`wsl --install -d Ubuntu-24.04 --location D:\WSL\Ubuntu-24.04`) because C: was nearly full. |
| 3 | Terminal opened in `/mnt/c/Users/...` | WSL starts in the Windows folder it was launched from | `cd ~` and keep all ROS work in the Linux home; builds under `/mnt/c` are slow. |
| 4 | `pip install ...` → `/mnt/c/Users/.../pyenv-win/shims/pip: cannot execute: required file not found` | WSL appends the Windows PATH, and Ubuntu had no pip yet, so bash found the Windows pyenv shim | `sudo apt install python3-pip`, `hash -r`, always use `python3 -m pip install --user --break-system-packages ...`; set `[interop] appendWindowsPath=false` in `/etc/wsl.conf` |
| 5 | Gazebo log: `Could not resolve file [Wood_Floor_Dark.jpg]`, `[Maple.jpg]` | Old Gazebo-classic texture references in the TurtleBot3 worlds | Harmless (untextured surfaces). Our own world uses explicit colours and Fuel models. |
| 6 | Robot moves very slowly with teleop | Two `teleop_keyboard` nodes were running (`ros2 topic info /cmd_vel -v` showed 2 publishers); the idle one kept publishing zero velocity. Also, each `w` press only adds 0.01 m/s. | `pkill -f teleop_keyboard`, start exactly one teleop, press `w` repeatedly. |
| 7 | `map_saver_cli`: `Failed to spin map subscription` | Saver waited only ~2 s for `/map`; QoS mismatch (Cartographer's map is not transient-local) | Keep Cartographer running and add `-p map_subscribe_transient_local:=false -p save_map_timeout:=10.0 -p use_sim_time:=true` (now in `scripts/mapping.sh`). |
| 8 | RViz shows no robot model; `/robot_description` missing from the RobotModel dropdown | `robot_state_publisher` not running / RViz started without sim time / wrong durability | Check `ros2 node list`; start RViz with `use_sim_time:=true`; RobotModel → Topic `/robot_description`, Durability *Transient Local*; Fixed Frame `odom` when no map. |
| 9 | Too many terminals | Gazebo, SLAM/Nav2, teleop and the chat each block a terminal | `scripts/*.sh` start the background parts with logs in `~/.hri_logs` and keep one foreground program; Ctrl+C cleans up. |
| 10 | Objects in the stock worlds are poor targets for a VLM (pillars; dark, cluttered house); the house world is heavy | – | Built our own 4-room world (`tools/generate_world.py`) with Fuel furniture and everyday objects; low coffee table so the 10 cm-high camera can see the mug. |
| 11 | New world: Gazebo window black; log `libcurl: (7) Failed to connect to fuel.gazebosim.org port 443` / `Failed to download model` | WSL on the company network could not reach the Fuel model server, and Gazebo waits for the downloads | Downloaded the 8 models once on Windows and stored them in the package (`models/`, found via `GZ_SIM_RESOURCE_PATH`); the world now uses `model://` URIs, so no internet is needed |
| 12 | *(if it happens)* API calls from WSL time out | Same network restriction | In `%USERPROFILE%\.wslconfig` under `[wsl2]`, add `networkingMode=mirrored`, `dnsTunneling=true` and `autoProxy=true`, then run `wsl --shutdown` |
| 13 | *(add)* real-time factor | | `gz topic -e -t /stats \| grep real_time_factor`; see `gazebo_lag_fix.txt` |
| 14 | Gazebo window does not show the world correctly (frozen or blank 3D view, GUI at 100 % CPU); log shows `D3D12: Removing Device` / `failed to create dri2 screen`; once the Windows GPU driver reset (Event Viewer: `LiveKernelEvent 141`) and all WSL windows disappeared | The ogre2 GUI renderer through Mesa D3D12 is unstable on this hybrid NVIDIA + Intel laptop (on the Intel adapter it segfaults) | `four_rooms.launch.py` now renders only the GUI window in software (`GALLIUM_DRIVER=llvmpipe`, `LIBGL_ALWAYS_SOFTWARE=1`); the server and the robot camera still use the GPU (RTF ≈ 0.9–1.0, camera ≈ 18 Hz). `gui_gpu:=true` restores GPU rendering. If the simulation looks frozen, check `gz topic -e -t /stats -n 1` for `paused: true` and press ▶ |

## Experience / lessons
- Diagnose with ROS introspection first (`ros2 topic list/info -v/hz`, `ros2 node list`, `tf2_echo`) before changing code.
- Keep exactly one publisher per command topic; stop background programs with Ctrl+C rather than closing the window.
- Save maps while SLAM is still running; never run Cartographer and Nav2 together.
- On WSL, keep the Windows PATH out of Linux and work in the Linux home directory.
