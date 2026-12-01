"""Compile the zero-dependency C++20 + OpenMP native core (.dll on Windows, .so on Linux/Colab)."""

from __future__ import annotations

import contextlib
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path


def target_library_path(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parent
    ext = ".dll" if platform.system() == "Windows" else ".so"
    prefix = "" if platform.system() == "Windows" else "lib"
    return base / f"{prefix}e_audit_native{ext}"


def _cleanup_stale_old_libs(native_dir: Path, stem: str, ext: str) -> None:
    """Best-effort cleanup of previously rotated Windows DLLs once processes release them."""
    for old_path in native_dir.glob(f".{stem}.*.old{ext}"):
        with contextlib.suppress(OSError):
            old_path.unlink()


def _atomic_replace_with_retry(src_tmp: Path, dst: Path, *, max_attempts: int = 6) -> None:
    """Replace dst with src_tmp, handling Windows loaded-DLL locks via rename-aside + retry."""
    is_windows = platform.system() == "Windows"
    delay = 0.5
    last_err: OSError | None = None
    for attempt in range(max_attempts):
        try:
            os.replace(src_tmp, dst)
            return
        except OSError as exc:
            last_err = exc
            # On Windows, a loaded DLL cannot be overwritten directly, but CAN be renamed aside!
            if is_windows and dst.exists():
                old_name = f".{dst.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.old{dst.suffix}"
                old_bak = dst.parent / old_name
                try:
                    os.rename(dst, old_bak)
                    try:
                        os.replace(src_tmp, dst)
                        with contextlib.suppress(OSError):
                            old_bak.unlink()
                        return
                    except OSError as exc2:
                        last_err = exc2
                        with contextlib.suppress(OSError):
                            os.rename(old_bak, dst)
                except OSError as exc_ren:
                    last_err = exc_ren
            if attempt + 1 < max_attempts:
                time.sleep(delay)
                delay = min(delay * 2.0, 2.0)
    assert last_err is not None
    raise RuntimeError(
        f"Failed to replace native library {dst} after {max_attempts} attempts: {last_err}"
    ) from last_err


def build_native(*, force: bool = False) -> Path:
    native_dir = Path(__file__).resolve().parent
    src = native_dir / "e_audit_native.cpp"
    out = target_library_path(native_dir)
    _cleanup_stale_old_libs(native_dir, out.stem, out.suffix)
    if out.exists() and not force and out.stat().st_mtime >= src.stat().st_mtime:
        return out

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found on PATH.")

    is_windows = platform.system() == "Windows"
    ext = out.suffix
    tmp_out = native_dir / f".{out.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp{ext}"

    warn_flags = ["-Wall", "-Wextra", "-Wpedantic"]
    cmd = [compiler, "-O3", "-std=c++20", "-fopenmp", "-shared", *warn_flags]
    if is_windows:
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
    cmd += [str(src), "-o", str(tmp_out)]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            fallback = [compiler, "-O3", "-std=c++20", "-fopenmp", "-shared", *warn_flags]
            if not is_windows:
                fallback += ["-march=native", "-fPIC"]
            fallback += [str(src), "-o", str(tmp_out)]
            proc2 = subprocess.run(fallback, capture_output=True, text=True, check=False)
            if proc2.returncode != 0:
                raise RuntimeError(f"Native C++ build failed:\n{proc.stderr}\n{proc2.stderr}")
        _atomic_replace_with_retry(tmp_out, out)
    finally:
        with contextlib.suppress(OSError):
            if tmp_out.exists():
                tmp_out.unlink()
    return out


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    built = build_native(force=force_flag)
    print(f"Built native library: {built}")
