"""快速测试脚本 - 直接调用 pipeline 模块"""
import sys, os, json, base64

# 将 utils 目录加入 Python 路径
utils_path = os.path.join(os.path.dirname(__file__), "utils")
if utils_path not in sys.path:
    sys.path.insert(0, utils_path)

# 测试1: 导入 pipeline
print("=== 测试1: 导入 pipeline ===")
from utils.pipeline import run_analysis, run_slice, run_render
print("✅ 导入成功")

# 测试2: 读取 STL 文件并编码
print("\n=== 测试2: 读取文件 ===")
stl_path = r"D:\Code\Test_SAMPLE\Hole_Cylinder.STL"
with open(stl_path, "rb") as f:
    b64 = base64.b64encode(f.read()).decode()
print(f"✅ 文件大小: {os.path.getsize(stl_path)} bytes, Base64: {len(b64)} chars")

# 测试3: 调用 run_slice
print("\n=== 测试3: run_slice(step_mm=3.0) ===")
result = run_slice(stl_base64=b64, mesh_id="test-slice", step_mm=3.0)
print(f"✅ success: {result.get('success')}")
print(f"   slice_count: {result.get('slice_count')}")
if result.get("slices"):
    print(f"   第一个切片: axis={result['slices'][0].get('axis')}, height={result['slices'][0].get('height_mm'):.2f}mm, svg_len={len(result['slices'][0].get('svg_content',''))}")
print(json.dumps({"success": result["success"], "slice_count": result.get("slice_count", 0), "error": result.get("error")}, indent=2))

print("\n=== 测试4: run_analysis(step_mm=3.0) → 含孔洞检测 + 报告文件 ===")
result2 = run_analysis(stl_base64=b64, mesh_id="test-slice-analysis", layer_height=3.0)
print(f"✅ success: {result2.get('success')}")
print(f"   hole_count: {result2.get('hole_count')}")
if result2.get('holes'):
    for h in result2['holes'][:3]:
        print(f"   [{h['id']}] {h['axis']}轴 | 中心: {h['center_mm']} | 深度: {h['depth_mm']}mm")
print(f"📁 报告目录: {os.path.join(os.path.dirname(__file__), 'output', 'test-slice-analysis_analysis')}")
print(json.dumps({"success": result2["success"], "hole_count": result2.get("hole_count", 0), "error": result2.get("error")}, indent=2))

print("\n✅ 全部完成")
