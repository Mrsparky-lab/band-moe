"""A short report for a GitHub issue: python tests/report.py [--model model] [--speed]

Shows the card, driver, system version, memory, and how far the installation got. It prints only what is listed in this
file: no user or computer names, no folder names, no addresses. Error messages are cut down to their type for that reason.
Sends nothing anywhere. Works with any Python 3.8 or newer, also when the installation failed.

--speed also loads the model and measures it (a few minutes)."""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = os.name == "nt"
VENV = os.path.join(ROOT, ".venv", *(("Scripts", "python.exe") if WINDOWS else ("bin", "python")))
SMI = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else None)


def run(command, timeout=120):
    """-> exit code, output. Neither is printed as it is."""
    try:
        r = subprocess.run(command, capture_output=True, timeout=timeout, cwd=ROOT)
        return r.returncode, (r.stdout + b"\n" + r.stderr).replace(b"\0", b"").decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return "timeout", ""
    except OSError:
        return "could not start", ""


def versions(text):
    return re.findall(r"\d+(?:\.\d+){1,3}", text)


def line(name, value):
    print(f"{name + ':':<24}{value}")


def result(code, text):
    """ok, or the exit code and the type of error"""
    if code == 0:
        return "ok"
    kind = re.findall(r"^(?:[A-Za-z_]+\.)*([A-Z][A-Za-z]*(?:Error|Exception|Interrupt))\b", text, re.M)
    if isinstance(code, int) and not -1000 < code < 1000:
        code = hex(code & 0xFFFFFFFF)       # how Windows reports a crash
    return f"FAILED ({code}{', ' + kind[-1] if kind else ''})"


def system():
    wsl = False
    if WINDOWS:
        line("system", f"Windows, build {sys.getwindowsversion().build}")
    else:
        release = platform.release()
        wsl = "microsoft" in release.lower()
        distro = {}
        if os.path.exists("/etc/os-release"):
            with open("/etc/os-release") as f:
                distro = dict(x.strip().split("=", 1) for x in f if "=" in x)
        name = " ".join(re.sub(r"[^\w.]", "", distro.get(k, "")) for k in ("ID", "VERSION_ID"))
        line("system", f"Linux{' in WSL' if wsl else ''}, {name}, kernel {(versions(release) or ['?'])[0]}")
        if wsl:
            found = versions(run(["wsl.exe", "--version"], 20)[1])      # the first is WSL's, the last Windows' own
            line("WSL / Windows", f"{found[0]} / {found[-1]}" if len(found) > 1 else "unknown")
            line("on a Windows drive", "yes (slow)" if ROOT.startswith("/mnt/") else "no")
    line("processor", f"{platform.machine()}, {os.cpu_count()} threads")
    line("memory", memory())
    line("free disk space", f"{shutil.disk_usage(ROOT).free / 1e9:.0f} GB")
    line("folder path length", len(ROOT))


def memory():
    if not WINDOWS:
        with open("/proc/meminfo") as f:
            kb = {x.split(":")[0]: int(x.split()[1]) for x in f}
        return f"{kb['MemTotal'] / 2**20:.0f} GiB, {kb['MemAvailable'] / 2**20:.0f} free, swap {kb['SwapTotal'] / 2**20:.0f}"
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(n, ctypes.c_uint64) for n in "abcdefg"]
    s = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        return "unknown"
    return f"{s.a / 2**30:.0f} GiB, {s.b / 2**30:.0f} free"


def card():
    if not SMI:
        return line("card", "nvidia-smi not found")
    code, text = run([SMI, "--query-gpu=name,driver_version,compute_cap,memory.total,memory.used", "--format=csv,noheader"])
    rows = re.findall(r"^([\w .()/+-]{3,60}), ([\d.]+), ([\d.]+), (\d+ MiB), (\d+ MiB)", text, re.M)
    for name, driver, arch, total, used in rows:
        line("card", f"{name}, architecture {arch}, {total}, {used} in use")
        line("driver", driver)
    if not rows:
        line("card", "nvidia-smi " + result(code or "no card listed", text))


def steps():
    """The steps of the installers, in order. Stops at the first that fails."""
    if not os.path.exists(VENV):
        line("installation", "not started, or Python could not make .venv")
        return False
    line("Python", (versions(run([VENV, "-V"])[1]) or ["?"])[0])
    for name, code in (("PyTorch", "import torch; print('V', torch.__version__)"),
                       ("PyTorch sees the card", "import torch; torch.zeros(1).cuda(); print('V', torch.version.cuda)"),
                       ("ExLlamaV3", "import exllamav3, importlib.metadata as m; print('V', m.version('exllamav3'))"),
                       ("Triton", "import importlib.metadata as m; import triton; print('V', triton.__version__)")):
        status, text = run([VENV, "-c", code], 300)
        v = re.search(r"^V ([\w.+]{1,40})\s*$", text, re.M)
        line(name, result(status, text) + (", " + v.group(1) if v and status == 0 else ""))
        if status != 0:
            return False
    if not WINDOWS:
        line("compiled kernels", "there" if os.path.exists(os.path.join(ROOT, "band_moe", "libband.so")) else "MISSING")
    status, text = run([VENV, os.path.join("tests", "selftest.py")], 900)
    line("self-test", f"{result(status, text)}, {len(re.findall('^PASS', text, re.M))} checks passed")
    for bad in re.findall(r"^FAIL  ([\w ,:-]{1,70}: [\w.+-]+ \(limit [\w.-]+\))", text, re.M):
        line("  failed", bad)
    for bad in re.findall(r"(?:driver error|run-time compiler:|band kernel error) ?[\w ]{1,40}", text):
        line("  failed", bad)
    return status == 0


def model(folder):
    there = False
    for name in ("band-1.5bit", "band-2bit"):
        path = os.path.join(folder, name)
        if os.path.isdir(path):
            files = [f for f in os.listdir(path) if re.fullmatch(r"layer-\d+\.safetensors", f)]
            line(name, f"{len(files)} of 40 files, {sum(os.path.getsize(os.path.join(path, f)) for f in files) / 1e9:.1f} GB")
            there = True
    if not there:
        line("model", "not downloaded, or in another folder (--model)")
    return there


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default=os.path.join(ROOT, "model"))
ap.add_argument("--experts", choices=("1.5bit", "2bit"), help="only needed when both were downloaded")
ap.add_argument("--speed", action="store_true")
a = ap.parse_args()
print("```\nband-moe report")
system()
card()
good = steps()
if model(a.model) and good and a.speed:
    print("(loading the model, this takes a few minutes)", file=sys.stderr)
    status, text = run([VENV, os.path.join("examples", "bench.py"), os.path.abspath(a.model)] + (["--experts", a.experts] if a.experts else []), 1800)
    found = re.search(r"^writing ([\d.]+) tokens/s, reading (\d+) tokens/s, context (\d+), GPU memory ([\d.]+) GiB in PyTorch", text, re.M)
    line("speed", "writing {} and reading {} tokens/s, context {}, GPU memory {} GiB".format(*found.groups()) if found else result(status or "no result", text))
print("```")
