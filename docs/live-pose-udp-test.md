# Live pose UDP integration check

The YOLO bench can send pose observations to the Pi prototype on UDP 41020 when
started with --pi-host. Each source frame carries one motion.v03 SkeletonFrame
per visible person (up to four), followed by FrameStatus with the same frame and
session IDs. The publisher preserves COCO joint indices and normalized image
coordinates. It uses a nonblocking socket and the 1,200-byte datagram limit.
Local send failures and discarded old frames appear in report.json under
results.pose_udp. Use the Pi's counters to verify reception.

The bench timestamps frame delivery on its native clock. Poses carry
timing_valid=false and a placeholder calibration ID for this diagnostic path.
The current Pi prototype ages poses from packet arrival and can use these
observations for the lab check. Calibrated exposure timing and Pi clock mapping
are still needed for a hardware timing claim.

## 1. Baseline without a camera

Put the Windows laptop and the Raspberry Pi on the same test LAN. Build and
test pi_node from the physics checkout on the Pi. Install the simulator
dependencies from tools/requirements.txt of the physics checkout on the
Windows laptop. Use the UDP prototype and its matching simulator, as specified
in the [Pi runbook](https://github.com/motion-tennis/motion-tennis-physics-engine/blob/b3696a68/docs/integration-test.md).

On Windows, start fake Unity in its own terminal from the physics checkout:

~~~powershell
python tools/fake_unity.py --hit-every 2
~~~

On the Pi, use the Windows LAN IPv4 address as WINDOWS_IP and disable the camera
binding for controller 1:

~~~sh
read -r -p "Windows LAN IPv4: " WINDOWS_IP
./build/pi_node --unity-host "$WINDOWS_IP" --controller 1:1:0:R --journal no-camera.csv
~~~

On Windows, start a short controller run from the physics checkout:

~~~powershell
$PiIp = Read-Host "Pi LAN IPv4"
python tools/fake_controller.py --pi-host $PiIp --ids 1 --duration-s 15 --journal controller-baseline.csv
~~~

Check that the controller receives one matching result per sample with no
duplicate or unknown reply. The Pi's open count should return to zero.
The pose counter pos stays at zero with no camera binding.

## 2. Camera interface with generated poses

Restart the Pi with --controller 1:1:1:R to bind the simulated controller to
person 1. Keep fake Unity running. In another Windows terminal in the physics
checkout, start:

~~~powershell
$PiIp = Read-Host "Pi LAN IPv4"
python tools/fake_camera.py --pi-host $PiIp --person 1 --rate 30
~~~

Run the controller again. The Pi's cam and pos counters should increase, and
the fake Unity output should show valid racket positions. Stop the fake camera
while the controller is still sending. The Pi should age out the position and
continue accounting for the controller samples.

## 3. Replace the simulated camera with the sender

Stop fake_camera before starting another source for person 1. Keep the
1:1:1:R binding on the Pi. Run the command from experiments/motion_yolo on
Windows using the environment that already runs the YOLO bench:

~~~powershell
$PiIp = Read-Host "Pi LAN IPv4"
python -B -m motion_yolo run --source demo --fps 15 --frames 180 --model yolo11n-pose.pt --device cpu --fp32 --no-trt --no-display --pi-host $PiIp
~~~

The shared documentation checkout should be next to the tracking repo. To
use a schema in a different location, pass --motion-schema followed by
documentation/spec/motion.proto or the Pi's proto/motion_v03.proto. UDP output
uses the installed Protobuf runtime and grpc_tools or protoc. If those are
missing, install the tracking repo's requirements-codec.txt in the bench
environment.

For one person in the real webcam preview, use:

~~~powershell
python -B -m motion_yolo run --source webcam:0 --expect 1 --model yolo11n-pose.pt --device cpu --fp32 --no-trt --pi-host $PiIp
~~~

Keep both shoulders and the right wrist inside the image. Start the controller
simulator again. The Pi combines its IMU samples with the latest usable camera
position and sends `racket_input` to fake Unity. While the camera is sending
usable poses, compare the cumulative counters in successive console lines.

| Console | Expected in a healthy run |
|---|---|
| Pi | `cam` rises for received pose and status packets. `pos` rises for inputs that use a valid camera position. The second `errors decode` count, for camera packets, stays at zero. |
| `fake_unity` | `inputs`, `results` and `pos` increase. `pos` counts received inputs with `position_valid=true`. `--hit-every 2` generates test hits on a timer to exercise the feedback path. |
| `fake_controller` | `matched` catches up to `sent` after the run. `timeouts`, `duplicate`, `unknown` and `invalid` stay at zero. Test hits appear in `cues hit`. |

Stop tracking while the controller is still sending. With the default Pi
configuration, a position expires 80 ms after its last valid receipt. Both
`pos` counters then stop increasing while Unity inputs and controller replies
continue. Restart tracking and check that both `pos` counters resume increasing.
If `cam` increases but `pos` stalls, check the person 1 binding, camera decode
errors and shoulder and wrist visibility. Keep report.json, the Pi journal and
the controller summary. Evaluate the CPU bench's frame-rate target separately
from packet delivery.

## Host verification on 2026-12-17

- The 64 offline adapter tests and 39 YOLO bench tests passed, including three UDP loopback tests.
- A paced run with 12 generated frames sent 48 poses and 13 status packets, including shutdown. The local UDP receiver saw all 61 datagrams. The largest payload was 445 bytes and the sender recorded zero send errors.
- The Pi's C++ wire decoder accepted all 61 captured datagrams and its fusion function found 35 usable right-handed grip observations. This check ran on the Windows host with recorded datagrams. The LAN procedure above verifies the running Pi with the selected source.

## Scope of the change

The user authorized this S2 sender slice on 2026-12-17. The shared stage
record remains S1 at documentation revision b75b01fa. The change builds on
tracking revision 326c470b and the Pi v0.3 pose interface checked at b3696a68.
It covers opt-in pose publication from the existing bench and local
protocol checks. The real camera, LAN run, calibrated pose age and shared
stage acceptance still require evidence. The Pi–Unity contract and controller
control channel are separate work.
