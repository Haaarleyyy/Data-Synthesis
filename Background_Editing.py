import cv2
import os
import numpy as np

def adjust_with_smooth_mask(image_path, mask_path, output_path, brightness_gain=60, contrast_factor=1.5, blur_strength=15, strict_mask=True):
    """
    基于蒙版调整图像的亮度和对比度，并输出三种结果。
    
    :param brightness_gain: 亮度增益 (对应 beta，默认 60)
    :param contrast_factor: 对比度倍数 (对应 alpha，1.0 为不变，大于 1.0 增加对比度)
    :param strict_mask: bool, 如果为 True，强制保证 Mask 白色区域不发生任何变化
    """
    # 1. 读取图像
    img = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if img is None or mask is None:
        print(f"错误：无法读取 {image_path} 或 {mask_path}")
        return

    # 2. 统一尺寸
    if img.shape[:2] != mask.shape:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

    # 3. 使用老师推荐的方法，准备三种调整后的图
    # 公式：adjusted = cv2.convertScaleAbs(image, alpha=contrast_factor, beta=brightness_gain)
    
    # a. 仅修改亮度 (alpha=1.0 代表对比度不变)
    img_brightened = cv2.convertScaleAbs(img, alpha=1.0, beta=brightness_gain)
    
    # b. 仅修改对比度 (beta=0 代表亮度不变)
    img_contrasted = cv2.convertScaleAbs(img, alpha=contrast_factor, beta=0)
    
    # c. 同时修改亮度和对比度
    img_both = cv2.convertScaleAbs(img, alpha=contrast_factor, beta=brightness_gain)

    # 4. 创建权重图 (Alpha 通道，用于图像融合)
    # 处理 Mask 黑色部分 (0)，所以 mask < 128 时 weight=1.0
    weight = np.where(mask < 128, 1.0, 0.0).astype(np.float32)
    
    # 边缘平滑
    if blur_strength > 0:
        weight = cv2.GaussianBlur(weight, (blur_strength, blur_strength), 0)

    # 强制锁定白色区域
    if strict_mask:
        weight[mask >= 128] = 0.0

    # 5. 线性融合函数
    weight_3 = cv2.merge([weight, weight, weight])
    
    def blend_images(original, adjusted, weight_map):
        result = original.astype(np.float32) * (1.0 - weight_map) + adjusted.astype(np.float32) * weight_map
        return np.clip(result, 0, 255).astype(np.uint8)

    # 分别生成三种融合结果
    result_bright = blend_images(img, img_brightened, weight_3)
    result_contrast = blend_images(img, img_contrasted, weight_3)
    result_both = blend_images(img, img_both, weight_3)

    # 6. 生成保存路径并保存
    # 提取文件路径和后缀名，方便分别命名
    base_name, ext = os.path.splitext(output_path)
    
    path_bright = f"{base_name}_brightness{ext}"
    path_contrast = f"{base_name}_contrast{ext}"
    path_both = f"{base_name}_both{ext}"

    cv2.imwrite(path_bright, result_bright)
    cv2.imwrite(path_contrast, result_contrast)
    cv2.imwrite(path_both, result_both)
    
    print(f"已生成 3 张图片：{os.path.basename(base_name)} 的 亮度/对比度/双重调整 版本")

# --- 执行脚本 ---
if __name__ == "__main__":
    # 只需输入一个文件夹路径，原图 (original*.png) 和蒙版 (mask*.png) 都在这个文件夹里
    input_dir = r"D:\PROJECT\background_edit\IMG_20251129_130202"
    save_root = r"D:\PROJECT\background_edit\output2"
    save_root_old = r"D:\PROJECT\background_edit\output"

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_dir):
        # 查找原图文件 (假设原图文件名包含 original)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')) and 'original' in filename.lower():
            image_path = os.path.join(input_dir, filename)
            
            # 查找对应的蒙版文件 (假设蒙版文件名包含 mask)
            mask_found = False
            for mask_file in os.listdir(input_dir):
                if mask_file.lower().endswith(('.png', '.jpg', '.jpeg')) and 'mask' in mask_file.lower():
                    mask_path = os.path.join(input_dir, mask_file)
                    mask_found = True
                    break
            
            if not mask_found:
                print(f"警告：未找到对应的蒙版文件，跳过 {filename}")
                continue
            
            # 生成保存路径
            os.makedirs(save_root, exist_ok=True)
            os.makedirs(save_root_old, exist_ok=True)
            
            # 第一组参数 (output)
            adjust_with_smooth_mask(
                image_path=image_path, 
                mask_path=mask_path, 
                output_path=os.path.join(save_root_old, filename),
                brightness_gain=30,
                contrast_factor=1.5,
                blur_strength=15,
                strict_mask=True
            )
            
            # 第二组参数 (output2)
            adjust_with_smooth_mask(
                image_path=image_path, 
                mask_path=mask_path, 
                output_path=os.path.join(save_root, filename),
                brightness_gain=-30,
                contrast_factor=-1.5,
                blur_strength=15,
                strict_mask=True
            )
    
    print("所有图片处理完成。")