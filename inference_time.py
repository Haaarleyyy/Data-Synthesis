import torch
import numpy as np
import cv2
import os
import time
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def process_foreground(image_path, model, processor, prompt="tomato", save_temp=False, temp_dir=None):
    """
    处理前景图片：使用 SAM3 抠图，背景变为透明

    :param image_path: 输入前景图片路径
    :param model: SAM3 模型
    :param processor: SAM3 处理器
    :param prompt: 文本提示词
    :param save_temp: 是否保存临时前景图
    :param temp_dir: 临时文件保存目录
    :return: 处理后的前景图 (BGRA 格式), 蒙版, sam_time
    """
    print(f"🔍 正在处理前景：{os.path.basename(image_path)}")

    image = Image.open(image_path).convert("RGB")

    start_time = time.time()
    inference_state = processor.set_image(image)

    # 推理
    output = processor.set_text_prompt(state=inference_state, prompt=prompt)
    masks = output["masks"]
    end_time = time.time()

    sam_time = end_time - start_time
    print(f"⏱️  SAM3 推理耗时: {sam_time:.4f} 秒")

    # 处理蒙版数据
    if len(masks) > 0:
        if isinstance(masks, list):
            masks_tensor = torch.stack(masks)
        else:
            masks_tensor = masks

        combined_mask_tensor = torch.max(masks_tensor, dim=0)[0].squeeze()
        combined_mask_np = combined_mask_tensor.cpu().numpy()
        mask_binary = (combined_mask_np > 0).astype(np.uint8) * 255

        original_cv2 = cv2.imread(image_path)

        if original_cv2 is None:
            print(f"❌ 无法读取前景原图：{image_path}")
            return None, None, 0.0

        if original_cv2.shape[:2] != mask_binary.shape:
            mask_binary = cv2.resize(
                mask_binary,
                (original_cv2.shape[1], original_cv2.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        foreground = np.zeros_like(original_cv2, dtype=np.uint8)
        foreground[mask_binary == 255] = original_cv2[mask_binary == 255]

        alpha_channel = mask_binary
        foreground_bgra = cv2.cvtColor(foreground, cv2.COLOR_BGR2BGRA)
        foreground_bgra[:, :, 3] = alpha_channel

        if save_temp and temp_dir is not None:
            os.makedirs(temp_dir, exist_ok=True)
            temp_fg_path = os.path.join(temp_dir, "temp_fg_extracted.png")
            cv2.imwrite(temp_fg_path, foreground_bgra)
            print(f"💾 已保存临时前景图：{temp_fg_path}")

        print("✅ 前景处理完成（内存中）")
        return foreground_bgra, mask_binary, sam_time
    else:
        print("❌ 未检测到任何物体")
        return None, None, sam_time


def adjust_background(image_path, mask_path, brightness_gains=[30, -30], contrast_factors=[1.5, 0.8], save_temp=False, temp_dir=None):
    """
    调整背景图像的亮度和对比度，生成多种变体

    :param image_path: 背景原图路径
    :param mask_path: 蒙版路径 (如果为 None，则对全图进行调整)
    :param brightness_gains: 亮度增益列表
    :param contrast_factors: 对比度系数列表
    :param save_temp: 是否保存临时背景图
    :param temp_dir: 临时文件保存目录
    :return: 生成的背景图片列表，每项为 (image, variant_name), bg_edit_time
    """
    print(f"🎨 正在处理背景：{os.path.basename(image_path)}")

    start_time = time.time()

    img = cv2.imread(image_path)

    if img is None:
        print(f"❌ 错误：无法读取 {image_path}")
        return [], 0.0

    # 处理蒙版：如果提供了 mask_path 则读取，否则创建全黑蒙版（表示全图均为背景区域，全部调整）
    if mask_path is not None:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"❌ 错误：无法读取蒙版 {mask_path}")
            return [], 0.0
    else:
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        print("   ℹ️ 未提供外部蒙版，将对背景全图进行调整")

    # 统一尺寸
    if img.shape[:2] != mask.shape:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    # 保存原始背景和蒙版作为临时文件
    if save_temp and temp_dir is not None:
        os.makedirs(temp_dir, exist_ok=True)
        temp_bg_path = os.path.join(temp_dir, "temp_bg_original.png")
        temp_mask_path = os.path.join(temp_dir, "temp_bg_mask.png")
        cv2.imwrite(temp_bg_path, img)
        cv2.imwrite(temp_mask_path, mask)
        print(f"💾 已保存临时背景原图：{temp_bg_path}")
        print(f"💾 已保存临时背景蒙版：{temp_mask_path}")

    generated_images = []

    # 生成不同的调整组合
    for brightness in brightness_gains:
        for contrast in contrast_factors:
            print(f"  处理组合：亮度={brightness:+d}, 对比度={contrast}")

            img_brightened = cv2.convertScaleAbs(img, alpha=1.0, beta=brightness)
            img_contrasted = cv2.convertScaleAbs(img, alpha=contrast, beta=0)
            img_both = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

            weight = np.where(mask < 128, 1.0, 0.0).astype(np.float32)
            weight = cv2.GaussianBlur(weight, (15, 15), 0)
            weight[mask >= 128] = 0.0
            weight_3 = cv2.merge([weight, weight, weight])

            def blend_images(original, adjusted, weight_map):
                result = original.astype(np.float32) * (1.0 - weight_map) + \
                         adjusted.astype(np.float32) * weight_map
                return np.clip(result, 0, 255).astype(np.uint8)

            result_bright = blend_images(img, img_brightened, weight_3)
            result_contrast = blend_images(img, img_contrasted, weight_3)
            result_both = blend_images(img, img_both, weight_3)

            brightness_suffix = f"brightness_{brightness:+03d}"
            contrast_suffix = f"contrast_{contrast:.2f}"
            both_suffix = f"brightness_{brightness:+03d}_contrast_{contrast:.2f}"

            if save_temp and temp_dir is not None:
                os.makedirs(temp_dir, exist_ok=True)
                bg_bright_path = os.path.join(temp_dir, f"temp_bg_{brightness_suffix}.png")
                bg_contrast_path = os.path.join(temp_dir, f"temp_bg_{contrast_suffix}.png")
                bg_both_path = os.path.join(temp_dir, f"temp_bg_{both_suffix}.png")

                cv2.imwrite(bg_bright_path, result_bright)
                cv2.imwrite(bg_contrast_path, result_contrast)
                cv2.imwrite(bg_both_path, result_both)

                print(f"    💾 已保存背景变体：{os.path.basename(bg_bright_path)}")
                print(f"    💾 已保存背景变体：{os.path.basename(bg_contrast_path)}")
                print(f"    💾 已保存背景变体：{os.path.basename(bg_both_path)}")

                mask_f = (mask.astype(np.float32) / 255.0)[..., None]

                tomato_bright = (result_bright.astype(np.float32) * mask_f).astype(np.uint8)
                tomato_contrast = (result_contrast.astype(np.float32) * mask_f).astype(np.uint8)
                tomato_both = (result_both.astype(np.float32) * mask_f).astype(np.uint8)

                tomato_bright_path = os.path.join(temp_dir, f"temp_bg_tomato_{brightness_suffix}.png")
                tomato_contrast_path = os.path.join(temp_dir, f"temp_bg_tomato_{contrast_suffix}.png")
                tomato_both_path = os.path.join(temp_dir, f"temp_bg_tomato_{both_suffix}.png")

                cv2.imwrite(tomato_bright_path, tomato_bright)
                cv2.imwrite(tomato_contrast_path, tomato_contrast)
                cv2.imwrite(tomato_both_path, tomato_both)

                print(f"    💾 已保存背景抠出的小番茄：{os.path.basename(tomato_bright_path)}")
                print(f"    💾 已保存背景抠出的小番茄：{os.path.basename(tomato_contrast_path)}")
                print(f"    💾 已保存背景抠出的小番茄：{os.path.basename(tomato_both_path)}")

            generated_images.extend([
                (result_bright, brightness_suffix),
                (result_contrast, contrast_suffix),
                (result_both, both_suffix)
            ])

            print(f"    ✓ 生成了 3 张变体（{brightness_suffix} / {contrast_suffix} / {both_suffix}）")

    end_time = time.time()
    bg_edit_time = end_time - start_time
    print(f"⏱️  背景变体生成总耗时: {bg_edit_time:.4f} 秒")
    print(f"✅ 背景处理完成，共生成了 {len(generated_images)} 张变体（内存中）")
    return generated_images, bg_edit_time


def merge_images(foreground_bgra, bg_images, output_dir, mask=None, save_temp=False, temp_dir=None, source_name=""):
    """
    将前景与多个背景合并（使用直接 alpha 融合）

    :param foreground_bgra: 前景图片（BGRA 格式，内存中）
    :param bg_images: 背景图片列表，每项为 (image, variant_name)
    :param output_dir: 输出目录
    :param mask: 可选的蒙版
    :param save_temp: 是否保存临时合并图
    :param temp_dir: 临时文件保存目录
    :param source_name: 源前景图片名称（不含扩展名）
    :return: 生成的合并图片路径列表, merge_time
    """
    print("🔗 正在合并前景和背景...")

    start_time = time.time()

    if foreground_bgra is None:
        print("❌ 错误：前景图片为空")
        return [], 0.0

    if mask is None and foreground_bgra.shape[2] == 4:
        alpha = foreground_bgra[:, :, 3]
        mask = (alpha > 200).astype(np.uint8) * 255
        src_rgb = foreground_bgra[:, :, :3]
    elif mask is not None:
        print("   ℹ️ 使用外部传入的蒙版（SAM3 生成）")
        src_rgb = foreground_bgra[:, :, :3] if foreground_bgra.shape[2] == 4 else foreground_bgra
    else:
        src_rgb = foreground_bgra
        if mask is None:
            print("⚠️ 警告：没有蒙版，无法进行融合，将默认全前景")
            mask = np.ones(src_rgb.shape[:2], dtype=np.uint8) * 255

    os.makedirs(output_dir, exist_ok=True)

    if save_temp and temp_dir is not None:
        os.makedirs(temp_dir, exist_ok=True)
        temp_fg_save_path = os.path.join(temp_dir, "temp_fg_final.png")
        cv2.imwrite(temp_fg_save_path, foreground_bgra)
        print(f"💾 已保存临时前景图：{temp_fg_save_path}")

    merged_paths = []

    for idx, bg_item in enumerate(bg_images):
        bg_img, variant_name = bg_item
        dst = bg_img

        if dst is None:
            print("⚠️ 警告：背景图片为空，跳过")
            continue

        if src_rgb.shape[:2] != dst.shape[:2]:
            src_resized = cv2.resize(src_rgb, (dst.shape[1], dst.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask_resized = cv2.resize(mask, (dst.shape[1], dst.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            src_resized = src_rgb
            mask_resized = mask

        kernel = np.ones((3, 3), np.uint8)
        mask_eroded = cv2.erode(mask_resized, kernel, iterations=1)
        mask_dilated = cv2.dilate(mask_eroded, kernel, iterations=1)

        mask_f = (mask_dilated.astype(np.float32) / 255.0)
        if len(mask_f.shape) == 2:
            mask_f = mask_f[..., None]

        result = src_resized.astype(np.float32) * mask_f + dst.astype(np.float32) * (1.0 - mask_f)
        result = np.clip(result, 0, 255).astype(np.uint8)

        if save_temp and temp_dir is not None:
            temp_merge_path = os.path.join(temp_dir, f"temp_merge_{idx}.png")
            cv2.imwrite(temp_merge_path, result)
            print(f"💾 已保存临时合并图：{temp_merge_path}")

        safe_variant_name = str(variant_name)
        for ch in ['\\', '/', ':', '*', '?', '"', '<', '>', '|']:
            safe_variant_name = safe_variant_name.replace(ch, "_")

        if source_name:
            output_filename = f"{source_name}_{safe_variant_name}.png"
        else:
            output_filename = f"merged_{safe_variant_name}.png"

        output_path = os.path.join(output_dir, output_filename)

        cv2.imwrite(output_path, result)
        merged_paths.append(output_path)
        print(f"  ✅ 直接融合完成：{output_filename}")

    end_time = time.time()
    merge_time = end_time - start_time
    print(f"⏱️  图像合并总耗时: {merge_time:.4f} 秒")
    return merged_paths, merge_time


def main():
    # ==================== 配置区域 ====================
    fg_folder = r"D:\PROJECT\sam3\FG"                      # 前景图片文件夹
    bg_folder = r"D:\PROJECT\sam3\FG"                      # 背景图片文件夹
    output_root = r"D:\PROJECT\sam3\inference_time_test"   # 最终输出文件夹
    prompt = "ripe green cherry tomato"                    # SAM3 文本提示词
    # ================================================

    print("🚀 正在加载 SAM3 模型...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    print("✅ 模型加载完成\n")

    os.makedirs(output_root, exist_ok=True)

    fg_files = [f for f in os.listdir(fg_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # 汇总统计
    all_sam_times = []
    all_bg_edit_times = []
    all_sam_plus_bg_times = []
    all_merge_times = []
    all_total_times = []

    for fg_idx, fg_filename in enumerate(fg_files, 1):
        print(f"\n{'=' * 60}")
        print(f"开始处理第 {fg_idx}/{len(fg_files)} 张图片：{fg_filename}")
        print(f"{'=' * 60}\n")

        fg_path = os.path.join(fg_folder, fg_filename)
        temp_dir = os.path.join(output_root, os.path.splitext(fg_filename)[0], "temp")

        sample_start_time = time.time()

        # 步骤 1: SAM 前景抠图
        foreground, mask, sam_time = process_foreground(
            fg_path,
            model,
            processor,
            prompt,
            save_temp=True,
            temp_dir=temp_dir
        )

        if foreground is None:
            print(f"⚠️ 跳过 {fg_filename}，未能成功抠图\n")
            continue

        print("✅ 前景处理完成（内存中）\n")

        filename_without_ext = os.path.splitext(fg_filename)[0]
        print(f"📝 解析文件名：{fg_filename}")
        print(f"   文件名（不含扩展名）：{filename_without_ext}")

        bg_subfolder = bg_folder
        print(f"🔍 正在 BG 文件夹中查找背景：{bg_subfolder}")

        if not os.path.exists(bg_subfolder):
            print(f"❌ 未找到背景文件夹：{bg_subfolder}，跳过\n")
            continue

        print(f"✅ 找到背景文件夹：{bg_subfolder}\n")

        original_path = None
        print(f"🔍 正在扫描 {bg_subfolder} 中的文件...")

        for file in os.listdir(bg_subfolder):
            file_lower = file.lower()
            file_path = os.path.join(bg_subfolder, file)

            if file_lower == fg_filename.lower() and file_lower.endswith(('.png', '.jpg', '.jpeg')):
                original_path = file_path
                print(f"   ✓ 找到背景原图：{file}")
                break

        if original_path is None:
            print(f"❌ 在 {bg_subfolder} 中未找到与前景同名的背景文件：{fg_filename}\n")
            print(f"   找到的文件列表：{os.listdir(bg_subfolder)}")
            continue

        print("\n✅ 成功找到背景文件！")

        # 步骤 2: 背景编辑
        brightness_gains = [30, -30]
        contrast_factors = [1.5, 0.8]

        print("\n🎨 开始处理背景变体...")

        bg_variants, bg_edit_time = adjust_background(
            original_path,
            mask_path=None,
            brightness_gains=brightness_gains,
            contrast_factors=contrast_factors,
            save_temp=True,
            temp_dir=temp_dir
        )

        if len(bg_variants) == 0:
            print("❌ 背景变体生成失败，跳过\n")
            continue

        print(f"\n✅ 成功生成 {len(bg_variants)} 张背景变体（内存中）\n")

        # 步骤 3: merge / fusion
        merge_output_dir = os.path.join(output_root, os.path.splitext(fg_filename)[0])
        source_name = os.path.splitext(fg_filename)[0]

        merged_results, merge_time = merge_images(
            foreground,
            bg_variants,
            merge_output_dir,
            mask=mask,
            save_temp=True,
            temp_dir=temp_dir,
            source_name=source_name
        )

        sample_end_time = time.time()
        total_sample_time = sample_end_time - sample_start_time

        sam_plus_bg_time = sam_time + bg_edit_time

        # 保存单样本统计
        all_sam_times.append(sam_time)
        all_bg_edit_times.append(bg_edit_time)
        all_sam_plus_bg_times.append(sam_plus_bg_time)
        all_merge_times.append(merge_time)
        all_total_times.append(total_sample_time)

        print(f"\n📌 模块耗时统计：")
        print(f"⏱️  SAM 时间: {sam_time:.4f} 秒")
        print(f"⏱️  背景编辑时间: {bg_edit_time:.4f} 秒")
        print(f"⏱️  SAM + 背景编辑时间: {sam_plus_bg_time:.4f} 秒")
        print(f"⏱️  Merge 时间: {merge_time:.4f} 秒")

        print(f"\n✅ 第 {fg_idx}/{len(fg_files)} 张图片处理完成！")
        print(f"⏱️  单样本总耗时: {total_sample_time:.4f} 秒")
        print(f"📂 最终输出位置：{merge_output_dir}")
        print(f"📊 共生成了 {len(merged_results)} 张合并图片\n")

    print(f"\n{'=' * 60}")
    print("🎉 所有图片处理完成！")
    print(f"📂 请查看输出文件夹：{output_root}")

    if len(all_sam_times) > 0:
        print(f"\n📊 平均耗时统计（所有样本）")
        print(f"平均 SAM 时间: {np.mean(all_sam_times):.4f} 秒")
        print(f"平均 背景编辑时间: {np.mean(all_bg_edit_times):.4f} 秒")
        print(f"平均 SAM + 背景编辑时间: {np.mean(all_sam_plus_bg_times):.4f} 秒")
        print(f"平均 Merge 时间: {np.mean(all_merge_times):.4f} 秒")
        print(f"平均 单样本总耗时: {np.mean(all_total_times):.4f} 秒")

    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()