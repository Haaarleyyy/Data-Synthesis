import torch
import numpy as np
import cv2
import os
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def process_image(image_path, output_fg_path, output_bg_path, model, processor):
    """
    处理单张图片：输出两张图
    1. 前景图：抠出的小番茄（背景透明）
    2. 背景图：小番茄被抠出后，原位置填充为白色
    """
    # 加载图片
    image = Image.open(image_path).convert("RGB")
    inference_state = processor.set_image(image)

    # 推理
    output = processor.set_text_prompt(state=inference_state, prompt="tomato")
    masks = output["masks"]

    # 处理蒙版数据
    if len(masks) > 0:
        # masks 是一个列表或张量，我们需要将它们"压扁"合并成一张图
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

        # 🆕 获取原始图像的 OpenCV 格式（添加错误检查）
        original_cv2 = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if original_cv2 is None:
            print(f"❌ 错误：无法读取图片 {image_path}")
            print(f"   可能原因：")
            print(f"   1. 文件路径不存在")
            print(f"   2. 文件已损坏")
            print(f"   3. 路径包含特殊字符或中文")
            return False

        # 确保尺寸一致
        if original_cv2.shape[:2] != mask_binary.shape:
            mask_binary = cv2.resize(mask_binary, (original_cv2.shape[1], original_cv2.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)

        # ========================================
        # 🆕 输出 1：前景图（小番茄 + 透明背景）
        # ========================================
        # 创建一个全黑的背景 (用于 RGB 通道)
        foreground = np.zeros_like(original_cv2, dtype=np.uint8)
        # 将蒙版区域的原始图像内容复制到前景图
        foreground[mask_binary == 255] = original_cv2[mask_binary == 255]

        # 创建 Alpha 通道：蒙版区域为 255 (不透明),其他区域为 0 (完全透明)
        alpha_channel = mask_binary

        # 将 BGR 转换为 BGRA (添加 Alpha 通道)
        foreground_bgra = cv2.cvtColor(foreground, cv2.COLOR_BGR2BGRA)
        # 设置 Alpha 通道
        foreground_bgra[:, :, 3] = alpha_channel

        # 保存前景图（PNG 格式保留透明度）
        cv2.imwrite(output_fg_path, foreground_bgra)
        print(f"✅ 前景图已保存（透明背景）：{output_fg_path}")

        # ========================================
        # 🆕 输出 2：背景图（小番茄区域填充为白色）
        # ========================================
        result_bg = original_cv2.copy()
        # 将掩码区域（小番茄位置）设置为白色 (BGR: 255, 255, 255)
        result_bg[mask_binary == 255] = [255, 255, 255]

        # 保存背景图
        cv2.imwrite(output_bg_path, result_bg)
        print(f"✅ 背景图已保存（小番茄区域变白）：{output_bg_path}")
        
        return True
    else:
        print(f"❌ 未检测到任何物体，无法生成蒙版和抠图。")
        return False


def main():
    # 加载模型
    print("🔄 正在加载模型...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    print("✅ 模型加载完成\n")

    # 设置输入文件夹路径和输出文件夹路径
    input_folder = r"C:\Users\19311\Desktop\Figure_5"  # 输入文件夹路径
    output_folder = r"C:\Users\19311\Desktop\Figure_5555"  # 输出文件夹路径

    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    
    # 定义支持的图片格式
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    
    # 获取文件夹中所有图片
    image_files = [f for f in os.listdir(input_folder) 
                   if f.lower().endswith(supported_formats)]
    
    if not image_files:
        print(f"❌ 在文件夹 {input_folder} 中未找到任何图片文件")
        return
    
    print(f"📁 找到 {len(image_files)} 张图片待处理\n")
    
    # 统计处理结果
    success_count = 0
    fail_count = 0
    
    # 遍历处理每张图片
    for idx, image_filename in enumerate(image_files, 1):
        image_path = os.path.join(input_folder, image_filename)
        
        # 生成输出文件名（去掉扩展名，添加前缀）
        base_name = os.path.splitext(image_filename)[0]
        output_fg_path = os.path.join(output_folder, f"{base_name}_foreground.png")
        output_bg_path = os.path.join(output_folder, f"{base_name}_background.png")
        
        print(f"\n{'='*60}")
        print(f"📸 处理进度: [{idx}/{len(image_files)}]")
        print(f"🔍 开始处理图片：{image_filename}")
        print(f"{'='*60}")
        
        # 处理图片
        try:
            success = process_image(image_path, output_fg_path, output_bg_path, model, processor)
            if success:
                success_count += 1
                print(f"✅ [{idx}/{len(image_files)}] 处理成功！")
            else:
                fail_count += 1
                print(f"⚠️  [{idx}/{len(image_files)}] 处理失败（未检测到物体）")
        except Exception as e:
            fail_count += 1
            print(f"❌ [{idx}/{len(image_files)}] 处理图片时出错：{str(e)}")
    
    # 输出统计报告
    print(f"\n{'='*60}")
    print(f"📊 处理完成统计报告")
    print(f"{'='*60}")
    print(f"📁 总图片数量: {len(image_files)}")
    print(f"✅ 成功处理: {success_count}")
    print(f"❌ 处理失败: {fail_count}")
    print(f"📂 输出目录: {output_folder}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
