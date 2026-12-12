"""Create one isolated notebook environment per model route.

Run with Python 3.12: python setup_env.py vibe|moss|nemo [--prep-only]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ROUTES = {
    "moss": (".venv-moss", "requirements-moss.txt", "Trauma MOSS"),
    "vibe": (".venv-vibe", "requirements-vibe.txt", "Trauma VibeVoice"),
    "nemo": (".venv-nemo", "requirements-nemo.txt", "Trauma NeMo + FW"),
}


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def install_notebook_filter() -> None:
    """Strip notebook outputs (embedded audio, transcripts) whenever a notebook is staged."""
    if not (ROOT / ".git").exists():
        return
    command = f'"{Path(sys.executable).as_posix()}" strip_notebook_outputs.py'
    run(["git", "config", "filter.strip-notebook-outputs.clean", command])
    # A required filter with no smudge command makes Git abort every notebook checkout.
    run(["git", "config", "filter.strip-notebook-outputs.smudge", "cat"])
    run(["git", "config", "filter.strip-notebook-outputs.required", "true"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create-only", action="store_true",
                      help="Create the venv without installing any dependencies")
    mode.add_argument("--prep-only", action="store_true",
                      help="Install notebook, FFmpeg, and playback dependencies only; no PyTorch/model")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 to create these environments")
    install_notebook_filter()
    env_name, requirements, display = ROUTES[args.route]
    env_dir = ROOT / env_name
    env_python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Some restricted Windows hosts deny writes to their default TEMP directory.
    local_tmp = ROOT / ".venv-tmp"
    local_tmp.mkdir(exist_ok=True)
    for name in ("TMP", "TEMP", "TMPDIR"):
        os.environ[name] = str(local_tmp)
    if not env_python.exists():
        venv.EnvBuilder(with_pip=True).create(env_dir)
    try:
        run([str(env_python), "-m", "pip", "--version"])
    except subprocess.CalledProcessError:
        run([str(env_python), "-m", "ensurepip", "--upgrade", "--default-pip"])
    if args.create_only:
        print(f"Created {env_dir}; model dependencies and kernel were not installed by this command")
        return
    run([str(env_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    if args.prep_only:
        run([str(env_python), "-m", "pip", "install", "-r", str(ROOT / "requirements-prep.txt")])
        run([str(env_python), "-m", "pip", "check"])
        run([str(env_python), "-m", "ipykernel", "install", "--user",
             "--name", f"trauma-{args.route}", "--display-name", f"{display} prep"])
        print(f"Ready for audio preparation only: select the '{display} prep' kernel")
        return
    # RTX 5090 needs a CUDA 12.8+ PyTorch wheel. Install it before other packages.
    torch_packages = ["torch", "torchvision", "torchaudio"]
    run([str(env_python), "-m", "pip", "install", "--upgrade", *torch_packages,
         "--index-url", "https://download.pytorch.org/whl/cu128"])
    run([str(env_python), "-m", "pip", "install", "-r", str(ROOT / requirements)])
    if args.route == "nemo":
        run([str(env_python), "-m", "pip", "install", "--no-deps", "--force-reinstall",
             "nemo_toolkit @ git+https://github.com/NVIDIA-NeMo/Speech.git@main"])
        # NeMo's resolver may replace torch; restore the matching CUDA build.
        run([str(env_python), "-m", "pip", "install", "--upgrade", *torch_packages,
             "--index-url", "https://download.pytorch.org/whl/cu128"])
    run([str(env_python), "-m", "pip", "check"])
    run([str(env_python), "-m", "ipykernel", "install", "--user",
         "--name", f"trauma-{args.route}", "--display-name", display])
    print(f"Ready: select the '{display}' kernel and run the matching notebook")


if __name__ == "__main__":
    main()
