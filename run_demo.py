#!/usr/bin/env python3
"""
Hunyuan3D-2.1 示例脚本
功能：从图像生成 3D 模型并添加纹理

使用方法：
    conda activate hunyuan3d
    python run_demo.py --image assets/demo.png --output outputs/
"""

import os
import sys
import argparse

# 添加模块路径
sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')


def parse_args():
    parser = argparse.ArgumentParser(description='Hunyuan3D-2.1 Demo')
    parser.add_argument('--image', type=str, default='assets/demo.png',
                        help='输入图像路径')
    parser.add_argument('--output', type=str, default='outputs/',
                        help='输出目录')
    parser.add_argument('--max_views', type=int, default=6,
                        help='多视角数量 (默认: 6)')
    parser.add_argument('--resolution', type=int, default=512,
                        help='生成分辨率 (默认: 512)')
    parser.add_argument('--skip_shape', action='store_true',
                        help='跳过形状生成，直接使用已有网格')
    parser.add_argument('--mesh_path', type=str, default=None,
                        help='已有网格路径 (与 --skip_shape 配合使用)')
    parser.add_argument('--skip_texture', action='store_true',
                        help='跳过纹理生成')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 检查输入图像
    if not os.path.exists(args.image):
        print(f"错误: 输入图像不存在: {args.image}")
        return
    
    print(f"输入图像: {args.image}")
    print(f"输出目录: {args.output}")
    print("-" * 50)
    
    mesh_path = args.mesh_path
    
    # ===== 第一步：生成 3D 形状 =====
    if not args.skip_shape:
        print("\n[1/2] 正在生成 3D 形状...")
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        
        # 加载形状生成模型
        shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            'tencent/Hunyuan3D-2.1'
        )
        
        # 生成网格
        mesh_untextured = shape_pipeline(image=args.image)[0]
        
        # 保存无纹理网格
        mesh_path = os.path.join(args.output, 'mesh_untextured.obj')
        mesh_untextured.export(mesh_path)
        print(f"无纹理网格已保存: {mesh_path}")
        
        # 释放显存
        del shape_pipeline
        import torch
        torch.cuda.empty_cache()
    else:
        if mesh_path is None:
            mesh_path = os.path.join(args.output, 'mesh_untextured.obj')
        if not os.path.exists(mesh_path):
            print(f"错误: 网格文件不存在: {mesh_path}")
            return
        print(f"[1/2] 跳过形状生成，使用已有网格: {mesh_path}")
    
    # ===== 第二步：生成纹理 =====
    if not args.skip_texture:
        print("\n[2/2] 正在生成纹理...")
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        
        # 配置纹理生成参数
        paint_config = Hunyuan3DPaintConfig(
            max_num_view=args.max_views,
            resolution=args.resolution
        )
        
        # 加载纹理生成模型
        paint_pipeline = Hunyuan3DPaintPipeline(paint_config)
        
        # 生成纹理
        output_mesh_path = os.path.join(args.output, 'textured_mesh.obj')
        result_path = paint_pipeline(
            mesh_path=mesh_path,
            image_path=args.image,
            output_mesh_path=output_mesh_path
        )
        
        print(f"带纹理网格已保存: {result_path}")
        
        # GLB 格式也会自动保存
        glb_path = result_path.replace('.obj', '.glb')
        if os.path.exists(glb_path):
            print(f"GLB 格式已保存: {glb_path}")
    else:
        print("[2/2] 跳过纹理生成")
    
    print("\n" + "=" * 50)
    print("完成!")
    print(f"输出文件位于: {args.output}")


if __name__ == '__main__':
    main()
