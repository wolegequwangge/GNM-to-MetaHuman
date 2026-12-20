# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Linux job-local CPU guard. Does not touch system settings."""

import argparse, ctypes, fcntl, os, signal, subprocess, sys, time
from pathlib import Path


def sensor_path():
    for d in Path("/sys/class/hwmon").glob("hwmon*"):
        if not (d / "name").exists():
            continue
        if (d / "name").read_text().strip() not in ("k10temp", "coretemp"):
            continue
        for k in d.glob("temp*_label"):
            if k.read_text().strip() in ("Tctl", "Package id 0"):
                return d / (k.name.split("_")[0] + "_input")
    raise RuntimeError("No CPU package temperature sensor. Refusing to launch.")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duty", type=float, default=0.10)
    parser.add_argument("--resume", type=int, choices=range(60, 65), default=60)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0.05 <= args.duty <= 0.10 or not args.command:
        parser.error("Set duty in 0.05..0.10 and give a command")
    logdir = Path("motion_fit")
    logdir.mkdir(exist_ok=True)
    log = (logdir / "temperature.csv").open("a", buffering=1)
    try:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another job is active in this runtime.")
    path = sensor_path()

    def temp():
        x = float(path.read_text().strip()) / 1000
        if not 5 < x < 120:
            raise RuntimeError("Invalid temperature")
        return x

    def report(stage, x):
        log.write(f"{time.strftime('%FT%T')},{os.getpid()},{stage},{x:.3f}\n")

    cores = sorted(os.sched_getaffinity(0))

    def prepare():
        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
        os.sched_setaffinity(0, {cores[-1]})
        os.nice(12)

    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
        "OPENCV_FOR_THREADS_NUM",
        "RAYON_NUM_THREADS",
    ):
        env[k] = "1"
    env.update(
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_gpu_force_compilation_parallelism=1",
    )
    x = temp()
    report("start", x)
    t0 = time.monotonic()
    while x > 63:
        if x >= 74 or time.monotonic() - t0 > 90:
            raise RuntimeError("CPU warm before launch")
        time.sleep(0.5)
        x = temp()
    print("Guard:", path, "CPU", cores[-1], "duty", args.duty, "start", x, flush=True)
    proc = subprocess.Popen(
        ["uclampset", "-M", "192"] + args.command, start_new_session=True, env=env, preexec_fn=prepare
    )

    def stop(*unused):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    peak = x
    paused = False
    cool = False
    try:
        last = 0
        while proc.poll() is None:
            x = temp()
            peak = max(peak, x)
            if x >= 74:
                raise RuntimeError(f"CPU limit reached ({x} C)")
            if x >= 68 and not cool:
                cool = True
                since = time.monotonic()
            elif cool and x <= args.resume:
                cool = False
            if cool and time.monotonic() - since > 120:
                raise RuntimeError("cooldown timeout")
            if time.monotonic() - last > 0.1:
                report("cool" if cool else "sample", x)
                last = time.monotonic()
            if cool:
                if not paused:
                    os.killpg(proc.pid, signal.SIGSTOP)
                paused = True
                time.sleep(0.25)
                continue
            # Reduce the active window again when the CPU is already warm.
            duty = min(args.duty, 0.07) if x >= 62 else args.duty
            if paused:
                os.killpg(proc.pid, signal.SIGCONT)
            time.sleep(0.020 * duty)
            if proc.poll() is not None:
                break
            os.killpg(proc.pid, signal.SIGSTOP)
            paused = True
            time.sleep(0.020 * (1 - duty))
        return proc.returncode
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        report("peak", peak)
        print("CPU peak", peak, "C elapsed", round(time.monotonic() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    sys.exit(run())
