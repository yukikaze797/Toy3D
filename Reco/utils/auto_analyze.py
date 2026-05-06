import os

import numpy as np
from shapely import Point, Polygon, unary_union


from find_holes import (
    analyze_holes_from_slice_data,
    save_analysis_report,
    visualize_holes_from_data
    )
from batch_stack_svg import  batch_process_object
from slice import auto_generate_triple_axis_slices
from stl import mesh
from find_hole_on_slope import identify_holes_on_inclined_surfaces

if __name__ == "__main__":
    stl_path = r"D:\\Code\\Test_SAMPLE\\Body.stl"
    project_name = os.path.splitext(os.path.basename(stl_path))[0]
    mesh_obj = mesh.Mesh.from_file(stl_path)
    triple_result = auto_generate_triple_axis_slices(mesh_obj=mesh_obj,slice_step_mm =0.5)
    analysis_result = analyze_holes_from_slice_data(
        triple_result, 
        project_name=project_name,
        xy_tolerance=0.1,
        area_tolerance=0.1,
        min_depth_mm=0.5
    )
    # save_analysis_report(analysis_result, "/my_analysis")
    output_dir = f"./output/{project_name}_analysis"
    save_analysis_report(analysis_result, project_name= project_name,output_dir=output_dir)
    batch_process_object(base_folder="D:\Code")
    # 可视化（如果需要）
    visualize_holes_from_data(triple_result, analysis_result, mesh_obj)
    
    # 打印摘要
    print(f"分析完成！共发现 {analysis_result['summary']['total_holes']} 个孔洞")