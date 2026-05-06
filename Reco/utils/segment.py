import torch
import cv2
import sys
# 添加SAM2目录到Python路径
sam2_path = r"D:\Code\sam2"  # SAM2代码所在的路径
if sam2_path not in sys.path:
    sys.path.insert(0, sam2_path)
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

# 加载您的图像
image_path = "D:\\Code\\images\\bumpcar_bottom.png"  # 替换为您的图像路径
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print(f"加载图像: {image_path}")
print(f"图像形状: {image_rgb.shape}")

# 加载模型
checkpoint = "D:/Code/sam2/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "D:/Code/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"

# 构建自动分割生成器
sam2 = build_sam2(model_cfg, checkpoint)
mask_generator = SAM2AutomaticMaskGenerator(sam2)

# 执行自动分割
print("开始执行自动分割...")
masks = mask_generator.generate(image_rgb)

# masks现在包含图像中所有检测到的对象的分割掩码
print(f"检测到 {len(masks)} 个对象")

# 可视化结果
def show_anns(anns, image):
    if len(anns) == 0:
        return image.copy()
    
    # 复制原始图像用于叠加
    annotated_image = image.copy().astype(np.float32)
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    
    for ann in sorted_anns:
        m = ann['segmentation']
        # 为每个分割对象随机分配颜色
        color_mask = np.random.random((1, 3)).tolist()[0]
        
        # 将掩码区域涂色
        for i in range(3):
            annotated_image[:, :, i][m] = (
                annotated_image[:, :, i][m] * 0.6 + 255 * color_mask[i] * 0.4
            )
    
    return annotated_image.astype(np.uint8)

# 应用注释到图像
result_image = show_anns(masks, image_rgb)

# 显示原始图像和结果
plt.figure(figsize=(15, 8))

# 显示原始图像
plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title('原始图像')
plt.axis('off')

# 显示带注释的结果
plt.subplot(1, 2, 2)
plt.imshow(result_image)
plt.title(f'SAM2自动分割结果\n检测到 {len(masks)} 个对象')
plt.axis('off')

plt.tight_layout()
plt.show()

# 如果matplotlib显示有问题，也可以保存图像
output_path = "segmentation_result.png"
cv2.imwrite(output_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
print(f"结果已保存到: {output_path}")