import os
from PIL import Image

def resize_for_flux(input_path, output_path, target_size=(1024, 1024)):
    """
    将图片调整为指定尺寸，专治 FLUX 报错。
    """
    if not os.path.exists(input_path):
        print(f"❌ 错误：找不到文件 '{input_path}'")
        return

    try:
        # 1. 打开图片并转为 RGB (防止 PNG 透明通道导致的错误)
        with Image.open(input_path) as img:
            img = img.convert("RGB")
            print(f"📄 原始图片: {input_path} | 尺寸: {img.size}")

            # 2. 强制调整尺寸 (使用高质量重采样)
            # FLUX 推荐 1024x1024，或者必须是 16 的倍数 (例如 768x1024)
            new_img = img.resize(target_size, Image.Resampling.LANCZOS)

            # 3. 保存图片
            new_img.save(output_path, quality=95)
            print(f"✅ 成功！已保存至: {output_path} | 新尺寸: {new_img.size}")

    except Exception as e:
        print(f"❌ 处理失败: {e}")

if __name__ == "__main__":
    # ================= 配置区域 =================
    
    # 🔴 1. 把这里改成你报错的那张原图路径
    source_file = r"C:\Users\19311\Desktop\tomato.png"  # 举例: /root/autodl-tmp/FlowEdit/data/test.jpg
    
    # 🟢 2. 输出图片的路径 (不要覆盖原图，新建一个文件名)
    output_file = r"C:\Users\19311\Desktop\tomato111.png"
    
    # 🔵 3. 目标尺寸 (推荐 1024x1024，这是 FLUX 的原生分辨率)
    target_wh = (1024, 1024) 
    
    # ===========================================

    resize_for_flux(source_file, output_file, target_wh)