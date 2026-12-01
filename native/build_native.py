"""Compile the zero-dependency C++20 + OpenMP native core (.dll on Windows, .so on Linux/Colab)."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path


def target_library_path(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parent
    ext = ".dll" if platform.system() == "Windows" else ".so"
    prefix = "" if platform.system() == "Windows" else "lib"
    return base / f"{prefix}e_audit_native{ext}"


def build_native(*, force: bool = False) -> Path:
    native_dir = Path(__file__).resolve().parent
    src = native_dir / "e_audit_native.cpp"
    out = target_library_path(native_dir)
    if out.exists() and not force and out.stat().st_mtime >= src.stat().st_mtime:
        return out

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found on PATH.")

    cmd = [compiler, "-O3", "-std=c++20", "-fopenmp", "-shared"]
    if platform.system() == "Windows":
        cmd += [
            "-static-libgcc",
            "-static-libstdc++",
            "-Wl,-Bstatic",
            "-lstdc++",
            "-lpthread",
            "-Wl,-Bdynamic",
        ]
    else:
        cmd += ["-march=native", "-fPIC"]
    cmd += [str(src), "-o", str(out)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        fallback = [compiler, "-O3", "-std=c++20", "-fopenmp", "-shared"]
        if platform.system() != "Windows":
            fallback += ["-march=native", "-fPIC"]
        fallback += [str(src), "-o", str(out)]
        proc2 = subprocess.run(fallback, capture_output=True, text=True, check=False)
        if proc2.returncode != 0:
            raise RuntimeError(f"Native C++ build failed:\n{proc.stderr}\n{proc2.stderr}")
    return out


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    built = build_native(force=force_flag)
    print(f"Built native library: {built}")
