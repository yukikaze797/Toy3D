"""
OpenSCAD 编译模块 — 调用 openscad CLI 编译 .scad 代码并生成六视图

供 server.py 中 POST /openscad/compile 使用。
"""

import os
import base64
import tempfile
import subprocess
import logging
from typing import Optional, List, Dict, Any

logger = logging.getLogger("reco-openscad")


def compile_openscad(
    code: str,
    libraries_dir: Optional[str] = None,
    stl_base64: Optional[str] = None,
) -> Dict[str, Any]:
    """
    编译 OpenSCAD 代码，返回 STL base64 及编译日志。

    Args:
        code: OpenSCAD 源代码字符串
        libraries_dir: OpenSCAD 库目录（BOSL/BOSL2 等），如 None 则尝试自动推测
        stl_base64: 可选。原始模型的 STL base64 数据。
            如果 OpenSCAD 代码中有 import("model.stl") 语句，需要传入此参数，
            以便在编译前将原始 STL 写入工作目录。

    Returns:
        dict: {
            "success": bool,
            "stl_base64": str or None,
            "error": str or None,
            "stderr_log": list[str],
            "stdout_log": list[str],
            "exit_code": int,
        }
    """
    # 自动推测库目录
    if libraries_dir is None:
        # 优先使用 CADAM public/libraries（解压后）
        candidates = [
            os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__),
                    "..", "..", "CADAM", "public", "libraries"
                )
            ),
            # 也检查系统 OpenSCAD 库路径
            os.path.expanduser("~/.local/share/OpenSCAD/libraries"),
            os.path.expanduser("~/Documents/OpenSCAD/libraries"),
        ]
        for c in candidates:
            if os.path.isdir(c):
                libraries_dir = c
                break

    with tempfile.TemporaryDirectory() as tmpdir:
        scad_path = os.path.join(tmpdir, "input.scad")
        stl_path = os.path.join(tmpdir, "output.stl")

        # 写入源码
        with open(scad_path, "w", encoding="utf-8") as f:
            f.write(code)

        # 如果传入了原始 STL 数据，写入临时目录
        # 这样如果 OpenSCAD 代码中有 import("model.stl") 语句，可以找到文件
        if stl_base64:
            try:
                stl_bytes = base64.b64decode(stl_base64)
                # 把原始 STL 写为 model.stl（最常见的 import 文件名）
                model_stl_path = os.path.join(tmpdir, "model.stl")
                with open(model_stl_path, "wb") as f:
                    f.write(stl_bytes)
                logger.info(f"📦 Written original STL to {model_stl_path} ({len(stl_bytes)} bytes)")
            except Exception as e:
                logger.warning(f"⚠️ Failed to write original STL: {e}")

        # 构造命令
        cmd = ["openscad", "-q"]
        if libraries_dir and os.path.isdir(libraries_dir):
            # OpenSCAD 通过 -D 或环境变量 OPENSCADPATH 指定库搜索路径
            env = os.environ.copy()
            env["OPENSCADPATH"] = libraries_dir
        else:
            env = os.environ.copy()

        cmd.extend([scad_path, "-o", stl_path])

        logger.info(f"🔨 Compiling OpenSCAD: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
            exit_code = result.returncode
            stderr_lines = result.stderr.strip().split("\n") if result.stderr else []
            stdout_lines = result.stdout.strip().split("\n") if result.stdout else []

            if exit_code == 0 and os.path.isfile(stl_path) and os.path.getsize(stl_path) > 0:
                with open(stl_path, "rb") as f:
                    stl_bytes = f.read()
                stl_base64 = base64.b64encode(stl_bytes).decode("utf-8")

                logger.info(f"✅ OpenSCAD compile SUCCESS: {len(stl_bytes)} bytes STL")
                return {
                    "success": True,
                    "stl_base64": stl_base64,
                    "error": None,
                    "stderr_log": stderr_lines,
                    "stdout_log": stdout_lines,
                    "exit_code": exit_code,
                }
            else:
                error_msg = result.stderr[-500:] if result.stderr else f"Exit code {exit_code}"
                logger.warning(f"⚠️ OpenSCAD compile FAILED: {error_msg}")
                return {
                    "success": False,
                    "stl_base64": None,
                    "error": error_msg,
                    "stderr_log": stderr_lines,
                    "stdout_log": stdout_lines,
                    "exit_code": exit_code,
                }

        except subprocess.TimeoutExpired:
            logger.error("❌ OpenSCAD compile TIMEOUT (120s)")
            return {
                "success": False,
                "stl_base64": None,
                "error": "OpenSCAD compilation timed out (120s)",
                "stderr_log": [],
                "stdout_log": [],
                "exit_code": -1,
            }
        except FileNotFoundError:
            logger.error("❌ openscad CLI not found on system PATH")
            return {
                "success": False,
                "stl_base64": None,
                "error": "openscad CLI not found. Please install OpenSCAD.",
                "stderr_log": [],
                "stdout_log": [],
                "exit_code": -1,
            }
        except Exception as e:
            logger.error(f"❌ OpenSCAD compile exception: {e}")
            return {
                "success": False,
                "stl_base64": None,
                "error": str(e),
                "stderr_log": [],
                "stdout_log": [],
                "exit_code": -1,
            }
