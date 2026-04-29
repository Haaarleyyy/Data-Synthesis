import torch
import numpy as np
import cv2
import os
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# --- 1. 加载模型和图片 ---
model = build_sam3_image_model()
processor = Sam3Processor(model)
image_path = "assets/images/tomato2.jpg" # 确保路径正确
image = Image.open(image_path).convert("RGB")
inference_state = processor.set_image(image)

# --- 2. 推理  ---
# 提示词: green tomato (根据你的需求调整)
output = processor.set_text_prompt(state=inference_state, prompt="tomato")
masks = output["masks"]  # 获取所有蒙版数据


# 确保输出目录存在
output_dir = "diffusion_assets"
os.makedirs(output_dir, exist_ok=True)

# 处理蒙版数据
if len(masks) > 0:
    # masks 是一个列表或张量，我们需要将它们“压扁”合并成一张图
    if isinstance(masks, list):
        masks_tensor = torch.stack(masks)
    else:
        masks_tensor = masks

    # 将所有检测到的物体合并 (使用 max)
    combined_mask_tensor = torch.max(masks_tensor, dim=0)[0].squeeze()

    # 转为 numpy 数组
    combined_mask_np = combined_mask_tensor.cpu().numpy()

    # 二值化处理：大于 0 的地方都设为 255 (白色)，其余为 0 (黑色)
    mask_binary = (combined_mask_np > 0).astype(np.uint8) * 255

    # --- 获取原始图像的OpenCV格式 ---
    original_cv2 = cv2.imread(image_path)

    # 确保尺寸一致
    if original_cv2.shape[:2] != mask_binary.shape:
        mask_binary = cv2.resize(mask_binary, (original_cv2.shape[1], original_cv2.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)

    # --- 生成前景图 (Objects Only) ---
    # 创建一个全黑的背景
    foreground = np.zeros_like(original_cv2, dtype=np.uint8)
    # 将蒙版区域的原始图像内容复制到前景图
    foreground[mask_binary == 255] = original_cv2[mask_binary == 255]

    # 将前景图保存为 PNG，以便保留透明度（如果需要，这里是白色背景）
    # 如果想背景完全透明，需要使用RGBA格式并处理alpha通道
    # 这里为了简洁，直接输出白色背景的抠图
    foreground_save_path = os.path.join(output_dir, "foreground_objects_only.png")
    cv2.imwrite(foreground_save_path, foreground)
    print(f"✅ 前景图 (Objects Only) 已保存: {foreground_save_path}")

    # --- 生成背景图 (Objects Removed) ---
    # 创建背景图，初始为原始图像
    background = original_cv2.copy()
    # 将蒙版区域设为白色（或者其他颜色，例如黑色或图像的平均颜色）
    # 这里设置为白色，模拟被移除的效果
    background[mask_binary == 255] = [255, 255, 255]  # BGR: 白色

    background_save_path = os.path.join(output_dir, "background_objects_removed.png")
    cv2.imwrite(background_save_path, background)
    print(f"✅ 背景图 (Objects Removed) 已保存: {background_save_path}")

    # --- (可选) 保存给 Diffusion 用的蒙版 ---
    mask_save_path = os.path.join(output_dir, "final_mask_for_diffusion.png")
    cv2.imwrite(mask_save_path, mask_binary)
    print(f"✅ [Diffusion用] 合并蒙版已保存: {mask_save_path}")

    # --- (可选) 保存“合成在原图上”的效果图 (仅供检查) ---
    colored_overlay = original_cv2.copy()
    colored_overlay[mask_binary == 255] = [0, 0, 255]  # BGR: 红色
    alpha = 0.5
    visual_check = cv2.addWeighted(colored_overlay, alpha, original_cv2, 1 - alpha, 0)
    check_save_path = os.path.join(output_dir, "check_overlay.jpg")
    cv2.imwrite(check_save_path, visual_check)
    print(f"👀 [检查用] 蒙版覆盖效果图已保存: {check_save_path}")

else:
    print("❌ 未检测到任何物体，无法生成蒙版和抠图。")

print("完成！请查看 diffusion_assets 文件夹。")