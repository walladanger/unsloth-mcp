# Checking the monitor's numbers

**Status: a plan. None of it has been run.** Every result box is empty on purpose. Tolerances are
starting proposals to confirm or change in step 1, before any result is seen.

The monitor is only useful if its numbers are right. This plan says how to find out whether they
are, on the real PC, and what to do when they are not. It covers three separate questions, because a
wrong number can come from any of them:

1. **Source**: does the reading match a trusted tool at the same moment?
2. **Path**: does the screen show exactly what was read, on time, for the right card?
3. **Cost**: does watching change what is being measured?

## What is shown, and where it comes from

| Reading | Read from | What it means | Known traps |
|---|---|---|---|
| GPU load % | NVML utilisation (or `nvidia-smi`) | Share of a short sample period in which any work ran on the GPU. | It is not how hard the GPU works: 100% can be a light load. NVIDIA gives the sample period as 1 second to 1/6 second depending on the product [1]. |
| GPU memory | NVML memory info v2 | Memory in use, without what the driver keeps for itself | The older NVML call includes the reserved part, so tools can differ by hundreds of MB. Task Manager shows its own count. |
| GPU temperature | NVML GPU sensor | Core temperature, whole degrees | Not the hot spot or the memory temperature, which run hotter. |
| GPU power | NVML power | Whole board, in watts | From Ampere on (RTX 30 series and later) it is an average over about a second, not an instant [1]. One study found errors of about ±5% rather than a fixed ±5 W, and about -4.6% on an RTX 3090 [2]. |
| GPU power limit | NVML enforced limit | The limit in force now | Changes if a tuning tool changes it. |
| CPU % | Change in Windows' own busy and total time per thread | Time not idle, averaged over all threads | Older Task Manager versions scale by clock speed, so they read differently. Windows 11 with KB5064081 or later uses the time-based formula; "CPU Utility" is the old one [3]. |
| RAM | psutil total minus available | What programs could not get right away | Includes less cache than "committed". Compare with Task Manager's "In use". |

Not shown, so not checked: hot spot, memory temperature, fan speed, per-program use.

`GET /api/monitor` returns the reading behind the screen: a number (`seq`), the time (`at`), the
source (`gpu_source`), how long the read took (`gpu_read_ms`), the span CPU use covers
(`cpu.window_ms`) and any value thrown out as impossible (`rejected`).

## Before starting

- Use the release build of the branch, with `pip install ".[monitor]"`. Write down the commit, the
  Windows build, the NVIDIA driver, the versions of `pywebview` and `nvidia-ml-py`, and the style and
  Effects setting.
- Close other GPU programs. Leave the displays on the display card as usual. Do not change clocks or limits.
- Let the PC sit for 10 minutes so temperatures settle. Write down the room temperature.
- Reference tools: `nvidia-smi` (driver), Performance Monitor's `Processor Information(_Total)\% Processor
  Time`, Task Manager, and HWiNFO as a second opinion that this project did not write. A wall-plug
  meter is optional and is the only one here that does not rely on NVIDIA's own sensor.
- **Agreement between the monitor and `nvidia-smi` shows that we copy the driver correctly. It does
  not show that the driver is right.** Only an outside reference can (step 7).

### Safety

Stop a load test at once if any GPU reaches 85 °C, its fans stop, the screen flickers or the PC smells
hot. The driver's own limits stay on. Nobody leaves the PC while a load test runs. Do not run these
tests while a model is doing real work. Power limits and clocks are never changed by this plan.

## Steps

### 1. Fix the rules first
Agree on the tolerances below and write the date next to them. A tolerance changed after seeing a
result makes the result void, and the step is run again.

| Reading | Allowed difference, same moment | Reference |
|---|---|---|
| GPU load | 2 points on a steady load; 5 points as an average over 60 s of changing load | `nvidia-smi` |
| GPU memory | 32 MiB | `nvidia-smi` `memory.used` |
| Total GPU memory, name, index | exact | `nvidia-smi` |
| Temperature | 1 °C | `nvidia-smi` |
| Power, steady load | 3% or 5 W, whichever is larger | `nvidia-smi` |
| Power limit | 1 W | `nvidia-smi` |
| CPU | 3 points as an average over 60 s | Performance Monitor |
| RAM in use | 256 MiB | Task Manager |

### 2. Is it the right card?
Two cards of the same model are easy to swap.
1. Compare index, name, total memory and PCI address in `nvidia-smi -L` and
   `nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv`.
2. Load a small model on one card only, then on the next. Only that card's gauge may rise, in its own
   colour, in all six styles.

Pass: every card is right in every style. Any swap is a failure that blocks release.

### 3. Steady points
Hold each state for 5 minutes. Drop the first 2 minutes. Record the monitor and the references once a
second for the other 3 (180 pairs per card).

| State | How |
|---|---|
| Idle | nothing loaded |
| Memory only | a model loaded, no request |
| Part load | one short request at a time with pauses |
| Full load | one long generation |
| CPU only | a CPU stress tool at 25%, 50% and 100% of threads |

Match each monitor reading to the reference reading nearest in time, never more than 500 ms apart.
Drop pairs further apart and count them; more than 5% dropped makes the run void.

Report for each reading and state: the average difference (bias), the average size of the difference,
the 95th percentile and the largest. Pass: bias and 95th percentile are both within the tolerance.
Do not report a correlation as proof: two numbers can move together and still be apart.

### 4. Changes and delay
Start and stop a full load 20 times, 15 seconds on and 15 off, at slightly random moments so the steps
do not line up with the once-a-second reading. Measure from the reference's first change to the
monitor's.
- Pass: 95% of changes appear within 2.5 s with NVML, 4 s with `nvidia-smi`.
- Power rises over about a second because the sensor averages. Report its delay on its own.
- Peaks shorter than a second can be missed. That is expected, and is written in the results.

### 5. Does the screen show what was read?
For 100 readings, compare the `/api/monitor` answer with the text on screen, in every style, in the
panel, expanded and in the window.
- Numbers match after rounding: whole % and °C and W, one decimal for GB (1 GB = 1024 MiB here).
- The gauge's length is within 1% of the number beside it once it has stopped moving. In Thermal the
  gauge is a ball of fire whose surface moves, so check there that a higher reading is bigger and hotter
  when averaged over 10 s, at 0, 25, 50, 75 and 100%, and that an unknown reading has no ball.
- `seq` only goes up. Lines in the chart have no invented points.

### 6. Faults
Each must show an unknown or old value as such. It must never show 0 or a frozen number as if it were live.

| Fault | Expected |
|---|---|
| Uninstall `nvidia-ml-py` | `gpu_source` becomes `nvidia-smi`, numbers stay right |
| `nvidia-smi` also not on the path | "No NVIDIA GPU readings"; CPU and RAM go on |
| A sensor the card lacks | that value is left out, the others stay |
| Impossible value (fake reader) | left out, and named on screen |
| Server stopped | "No reading since …" within 7 s, gauges dimmed, recovers by itself |
| Driver restart (Win+Ctrl+Shift+B) | readings return within 10 s |
| PC sleeps and wakes | the first CPU value covers 0.25 s, not the hours asleep |
| Two windows and the panel open | same `seq`, one read per second in total |

### 7. Calibration
Calibration here means measuring the error of the driver's power reading. Everything else is a count
from the driver or Windows and has nothing to adjust: a mismatch there is a bug to fix.

1. Optional equipment: a wall-plug meter that logs, with a stated accuracy of 1% or better.
2. Record wall power with the PC idle, then with one card at five steady loads. Hold each for at least
   60 seconds, four times, with a random pause between, so the sensor's averaging does not line up
   with the load [2]. Go up and then down, to see if heat shifts the result.
3. The *change* in wall power, times the power supply's efficiency at that load, should match the
   *change* in GPU power plus the change in CPU power. The supply's efficiency is only known to about
   2 points, so this finds an error of 5% or more, not 1%.
4. Fit `real = a × shown + b` for each card on half of the points. Check it on the other half.
5. **No correction is applied by default.** Propose one only if the error is over 5% on the points held
   back and the same on two different days. If accepted, show it as "corrected", keep the raw
   number in `/api/monitor`, and tie it to that card's UUID, driver version and date. Repeat after a
   new driver.

### 8. What watching costs
Ten minutes each, idle PC, in this order and then in reverse: nothing open; window with Effects Off,
Calm, Full; the same Full window minimised. Use Task Manager's process view for the server, the window and
its WebView2 processes, and `nvidia-smi` for the display card.

| Cost over "nothing open" | Off | Calm | Full | Minimised |
|---|---|---|---|---|
| CPU, whole PC | 1% | 1% | 2% | 0.5% |
| RAM, window and its helpers | 350 MB | 400 MB | 450 MB | 450 MB |
| Memory on the display card | 150 MB | 250 MB | 300 MB | 300 MB |
| Load on the display card | 2 points | 3 points | 10 points | 1 point |

Then compare tokens per second for one fixed prompt, 10 runs with the window closed and 10 with it on Full, in mixed
order. Pass: less than 2% slower. If a budget is missed, lower the frame rate in `static/scenes.js`
first (it is 20 a second in the monitor, 30 while something moves).

### 9. Long run
Leave the Full window open for 8 hours of normal work. Pass: its memory grows by less than 50 MB after the
first hour, no gap longer than 5 s, the time of the last reading is never behind the clock by more than 5 s.

## Recording results

One file per run, `monitor-check-<date>.csv`, kept outside the repository because it describes a
private PC. Columns:

`utc_ms, seq, source, gpu_index, reading, monitor_value, reference_tool, reference_value, state, style, note`

Keep raw rows. Never delete an outlier: mark it in `note` with the reason and report the result with
and without it.

| Step | Date | Commit | Driver | Result (pass / fail / void) | Largest difference | Notes |
|---|---|---|---|---|---|---|
| 1 Rules agreed | | | | | | |
| 2 Right card | | | | | | |
| 3 Steady points | | | | | | |
| 4 Changes | | | | | | |
| 5 Screen | | | | | | |
| 6 Faults | | | | | | |
| 7 Calibration | | | | | | |
| 8 Cost | | | | | | |
| 9 Long run | | | | | | |

## Deciding

- **Ready**: steps 2 to 6 pass, 8 is within budget, 9 passes. Step 7 may be left out if the readme says that power
  is the driver's own figure.
- **Fix first**: any wrong card, any unknown shown as a number, any bias outside tolerance.
- **Run again** after a change to `telemetry.py`, `static/monitor.js`, `static/scenes.js`, a new driver
  branch or a new card. Steps 2, 3 and 5 are enough for a new driver.

About half a day at the PC, plus the 8-hour run. The recorder for steps 3 to 5 and 8 is not written
yet. It should only read, and be kept out of the normal test run.

## Sources

1. NVIDIA, [nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi)
2. [Part-time Power Measurements: nvidia-smi's Lack of Attention](https://arxiv.org/html/2312.02741v3)
3. BleepingComputer, [KB5064081 clears up CPU usage metrics in Task Manager](https://www.bleepingcomputer.com/news/microsoft/windows-11-kb5064081-update-clears-up-cpu-usage-metrics-in-task-manager/)
