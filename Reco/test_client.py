"""
Reco Backend 测试客户端

一键测试 /health、/analyze、/slice、/render 三个端点。
用法：
    python Toy3D/Reco/test_client.py              # 全部测试
    python Toy3D/Reco/test_client.py --analyze    # 仅分析
    python Toy3D/Reco/test_client.py --render     # 仅渲染
    python Toy3D/Reco/test_client.py --url http://localhost:8000  # 自定义地址
"""

import sys
import os
import json
import time
import base64
import argparse
from pathlib import Path

import requests

# ==================== 配置 ====================

DEFAULT_SERVER_URL = os.environ.get("RECO_URL", "http://localhost:8000")

# 测试用 STL 文件列表 (相对于 d:/Code)
TEST_STL_FILES = [
    ("Body.stl", "复杂几何体 - 多孔洞测试"),
    ("hole_on_slope.STL", "斜面孔检测测试"),
    ("Hole_Cylinder.STL", "圆柱孔洞测试"),
]

# 选择第一个存在的文件进行快速测试
SAMPLES_DIR = Path(__file__).parent.parent.parent / "Test_SAMPLE"


def find_test_stl() -> tuple[Path, str]:
    """查找第一个可用的 STL 测试文件"""
    for filename, desc in TEST_STL_FILES:
        path = SAMPLES_DIR / filename
        if path.exists():
            return path, desc
    # 如果都没有，尝试 Body.stl
    fallback = SAMPLES_DIR / "Body.stl"
    if fallback.exists():
        return fallback, "Body.stl (fallback)"
    raise FileNotFoundError(f"No test STL files found in {SAMPLES_DIR}")


def b64encode_file(filepath: Path) -> str:
    """读取文件并编码为 base64"""
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def print_section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_result(success: bool, message: str):
    icon = "✅" if success else "❌"
    print(f"  {icon} {message}")


# ==================== 测试函数 ====================

def test_health(base_url: str) -> bool:
    """测试健康检查端点"""
    print_section("1. 健康检查 - GET /health")
    try:
        resp = requests.get(f"{base_url}/health", timeout=5)
        data = resp.json()
        print(f"    状态码: {resp.status_code}")
        print(f"    服务: {data.get('service', 'N/A')}")
        print(f"    版本: {data.get('version', 'N/A')}")
        success = resp.status_code == 200 and data.get("status") == "ok"
        print_result(success, "Health check passed" if success else "Health check failed")
        return success
    except requests.ConnectionError:
        print_result(False, f"无法连接服务器: {base_url}")
        print(f"    请先启动: python Toy3D/Reco/server.py")
        return False
    except Exception as e:
        print_result(False, str(e))
        return False


def test_analyze(base_url: str, stl_path: Path, stl_desc: str, 
                 layer_height: float = 1.0) -> bool:
    """测试完整分析端点"""
    print_section(f"2. 完整分析 - POST /analyze")
    print(f"    STL 文件: {stl_path.name} ({stl_desc})")
    print(f"    文件大小: {stl_path.stat().st_size / 1024:.1f} KB")
    print(f"    切片步长: {layer_height}mm")

    try:
        stl_b64 = b64encode_file(stl_path)
        print(f"    Base64 长度: {len(stl_b64)} 字符")
        print("    ⏳ 正在分析（可能需要数十秒）...")

        t_start = time.time()
        resp = requests.post(
            f"{base_url}/analyze",
            json={
                "stl_base64": stl_b64,
                "mesh_id": f"test-{stl_path.stem}",
                "conversation_id": "test-conversation",
                "layer_height": layer_height,
                "detect_holes": True,
                "detect_inclined_holes": False,
            },
            timeout=300,  # 5 分钟超时
        )
        elapsed = time.time() - t_start

        data = resp.json()
        print(f"    状态码: {resp.status_code}")
        print(f"    耗时: {elapsed:.1f}s")
        print(f"    服务端耗时: {data.get('execution_time_ms', 0):.0f}ms")

        if data.get("success"):
            mesh_info = data.get("mesh_info", {})
            holes = data.get("holes", [])
            summary = data.get("summary", {})

            print(f"    📁 项目名: {data.get('project_name', 'N/A')}")
            print(f"    📁 输出目录: {data.get('output_dir', 'N/A')}")
            print(f"    📐 网格信息:")
            bbox = mesh_info.get("bounding_box", {})
            print(f"       包围盒: [{bbox.get('min')} ~ {bbox.get('max')}]")
            print(f"       面数: {mesh_info.get('triangle_count', '?')}")
            print(f"       尺寸: {mesh_info.get('dimensions_mm', '?')} mm")

            print(f"    🔍 孔洞结果:")
            print(f"       总孔数: {data.get('hole_count', 0)}")
            print(f"       X轴孔: {summary.get('x_axis_holes', 0)}")
            print(f"       Y轴孔: {summary.get('y_axis_holes', 0)}")
            print(f"       Z轴孔: {summary.get('z_axis_holes', 0)}")

            # 打印前 10 个孔洞详情
            for hole in holes[:10]:
                center = hole.get("center_mm", [0, 0, 0])
                depth = hole.get("depth_mm", 0)
                axis = hole.get("axis", "?")
                print(f"       [{hole['id']}] {axis}轴 中心=({center[0]:.1f},{center[1]:.1f},{center[2]:.1f}) 深度={depth:.1f}mm")

            if len(holes) > 10:
                print(f"       ... 以及 {len(holes) - 10} 个更多孔洞")

            print_result(True, f"Analysis complete: {len(holes)} holes found")
            return True
        else:
            print(f"    ⚠️ 分析失败: {data.get('error', 'Unknown error')}")
            print_result(False, "Analysis failed")
            return False

    except requests.Timeout:
        print_result(False, "请求超时 (>5分钟)")
        return False
    except Exception as e:
        print_result(False, str(e))
        import traceback
        traceback.print_exc()
        return False


def test_slice(base_url: str, stl_path: Path, step_mm: float = 2.0) -> bool:
    """测试切片端点"""
    print_section(f"3. 三轴切片 - POST /slice")
    print(f"    STL 文件: {stl_path.name}")
    print(f"    步长: {step_mm}mm (较大步长以加快测试)")

    try:
        stl_b64 = b64encode_file(stl_path)
        print("    ⏳ 正在切片...")

        t_start = time.time()
        resp = requests.post(
            f"{base_url}/slice",
            json={
                "stl_base64": stl_b64,
                "mesh_id": f"test-slice-{stl_path.stem}",
                "axis": "z",
                "step_mm": step_mm,
            },
            timeout=120,
        )
        elapsed = time.time() - t_start

        data = resp.json()
        print(f"    状态码: {resp.status_code}")
        print(f"    耗时: {elapsed:.1f}s")

        if data.get("success"):
            slices = data.get("slices", [])
            print(f"    📐 切片总数: {data.get('slice_count', 0)}")

            # 按轴统计
            by_axis = {}
            for s in slices:
                ax = s.get("axis", "?")
                by_axis[ax] = by_axis.get(ax, 0) + 1

            for ax, count in sorted(by_axis.items()):
                print(f"       {ax.upper()}轴: {count} 片")

            # 打印第一个切片的前 100 字符预览
            if slices:
                first_svg = slices[0].get("svg_content", "")
                height = slices[0].get("height_mm", 0)
                print(f"    首个切片 (高度 {height:.2f}mm):")
                print(f"       SVG 长度: {len(first_svg)} 字符")
                preview = first_svg[:100].replace('\n', '\\n')
                print(f"       预览: {preview}...")

            print_result(True, f"Slicing complete: {len(slices)} slices")
            return True
        else:
            print(f"    ⚠️ 切片失败: {data.get('error', 'Unknown error')}")
            print_result(False, "Slicing failed")
            return False

    except requests.Timeout:
        print_result(False, "请求超时 (>2分钟)")
        return False
    except Exception as e:
        print_result(False, str(e))
        return False


def test_render(base_url: str, stl_path: Path) -> bool:
    """测试渲染端点"""
    print_section(f"4. 六视图渲染 - POST /render")
    print(f"    STL 文件: {stl_path.name}")

    try:
        stl_b64 = b64encode_file(stl_path)
        print("    ⏳ 正在渲染...")

        t_start = time.time()
        resp = requests.post(
            f"{base_url}/render",
            json={
                "stl_base64": stl_b64,
                "mesh_id": f"test-render-{stl_path.stem}",
                "directions": ["front", "back", "left", "right", "top", "bottom"],
                "color_hex": "#00A6FF",
            },
            timeout=120,
        )
        elapsed = time.time() - t_start

        data = resp.json()
        print(f"    状态码: {resp.status_code}")
        print(f"    耗时: {elapsed:.1f}s")

        if data.get("success"):
            images = data.get("images", [])
            print(f"    🖼️ 渲染图数: {len(images)}")

            for img in images:
                direction = img.get("direction", "?")
                fmt = img.get("format", "?")
                w, h = img.get("width", 0), img.get("height", 0)
                b64_len = len(img.get("base64", ""))
                print(f"       {direction:8s} {w}x{h} {fmt} ({b64_len} chars base64)")

            # 保存第一张图片到文件
            if images:
                output_dir = Path(__file__).parent / "test_output"
                output_dir.mkdir(exist_ok=True)
                first_img = images[0]
                img_bytes = base64.b64decode(first_img["base64"])
                img_path = output_dir / f"render_{stl_path.stem}_{first_img['direction']}.png"
                with open(img_path, "wb") as f:
                    f.write(img_bytes)
                print(f"    💾 示例图片已保存: {img_path}")

            print_result(True, f"Rendering complete: {len(images)} views")
            return True
        else:
            print(f"    ⚠️ 渲染失败: {data.get('error', 'Unknown error')}")
            print_result(False, "Rendering failed")
            return False

    except requests.Timeout:
        print_result(False, "请求超时 (>2分钟)")
        return False
    except Exception as e:
        print_result(False, str(e))
        return False


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(
        description="Reco Backend 测试客户端",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python test_client.py                         # 全部测试
  python test_client.py --analyze               # 仅测试分析
  python test_client.py --slice --render        # 测试切片和渲染
  python test_client.py --url http://localhost:8000  # 自定义服务器
  python test_client.py --file Body.stl --layer 0.5  # 指定文件和步长
        """,
    )
    parser.add_argument("--url", default=DEFAULT_SERVER_URL, 
                        help=f"Reco 服务器地址 (默认: {DEFAULT_SERVER_URL})")
    parser.add_argument("--file", default=None,
                        help="STL 测试文件名 (相对于 Test_SAMPLE/ 目录)")
    parser.add_argument("--layer", type=float, default=1.0,
                        help="切片层高度 mm (默认: 1.0)")
    parser.add_argument("--step", type=float, default=2.0,
                        help="切片步长 mm (默认: 2.0, 仅 slice 测试)")
    parser.add_argument("--health", action="store_true", default=False,
                        help="仅测试健康检查")
    parser.add_argument("--analyze", action="store_true", default=False,
                        help="仅测试分析")
    parser.add_argument("--slice", action="store_true", default=False,
                        help="仅测试切片")
    parser.add_argument("--render", action="store_true", default=False,
                        help="仅测试渲染")
    args = parser.parse_args()

    # 如果没有指定具体测试，则运行所有
    run_all = not (args.health or args.analyze or args.slice or args.render)
    run_health = run_all or args.health
    run_analyze = run_all or args.analyze
    run_slice = run_all or args.slice
    run_render = run_all or args.render

    # 查找 STL 测试文件
    if args.file:
        stl_path = SAMPLES_DIR / args.file
        stl_desc = args.file
        if not stl_path.exists():
            print(f"❌ 文件不存在: {stl_path}")
            sys.exit(1)
    else:
        stl_path, stl_desc = find_test_stl()

    print("=" * 60)
    print("  Reco Backend 测试")
    print("=" * 60)
    print(f"  服务器: {args.url}")
    print(f"  STL 测试文件: {stl_path.name} ({stl_desc})")
    print(f"  文件大小: {stl_path.stat().st_size / 1024:.1f} KB")

    results = {}

    if run_health:
        results["health"] = test_health(args.url)
        if not results["health"]:
            print("\n⚠️ 服务器未运行，跳过后续测试。")
            print(f"   请启动: python Toy3D/Reco/server.py")
            sys.exit(1)

    if run_analyze:
        results["analyze"] = test_analyze(args.url, stl_path, stl_desc, args.layer)

    if run_slice:
        # 切片测试用较大的步长以加速
        results["slice"] = test_slice(args.url, stl_path, args.step)

    if run_render:
        results["render"] = test_render(args.url, stl_path)

    # 总结
    print_section("测试总结")
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    for name, ok in results.items():
        print(f"  {'✅' if ok else '❌'} {name}")
    print(f"\n  通过: {passed}/{total}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
