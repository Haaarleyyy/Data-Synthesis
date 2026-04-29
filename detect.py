import torch
from PIL import Image, ImageDraw, ImageFont # 引入绘图工具
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
# 注意：因为我们需要自定义画框，所以不再需要 plot_results

# 1. 模型初始化
model = build_sam3_image_model()
processor = Sam3Processor(model)

# 2. 加载图片
image_path = "assets/images/tomato1.jpg" 
image = Image.open(image_path).convert("RGB") # 确保是RGB模式以进行绘图
inference_state = processor.set_image(image)

# 3. 推理 (Text Prompt)
output = processor.set_text_prompt(state=inference_state, prompt=" tomato2")

# 获取结果
# output["boxes"] 通常是一个 Tensor，格式可能是 [[x1, y1, x2, y2], ...]
boxes = output["boxes"]
scores = output["scores"]

# 4. 自定义绘图 (替代 plot_results)
draw = ImageDraw.Draw(image)

# 可选：加载一个大一点的字体 (如果报错提示找不到字体，可以把下面这行注释掉，使用默认字体)
try:
    # 尝试加载常用字体，字号设为 20
    font = ImageFont.truetype("arial.ttf", 20)
except IOError:
    font = ImageFont.load_default()

# 遍历所有检测到的框
for i, box in enumerate(boxes):
    # 将 Tensor 转换为列表，并取整 (确保是像素坐标)
    box = box.cpu().detach().numpy().astype(int)
    x1, y1, x2, y2 = box
    
    # 这里可以加一个置信度筛选，比如只画分数大于 0.3 的
    if scores[i] < 0.3:
        continue

    # A. 画方框 (outline='red' 表示红色框, width=3 表示线宽)
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    
    # B. 画标签
    label_text = "turning"  # 强制指定标签为 "green"
    
    # 计算文字背景框的大小 (为了让文字看清楚，先画个实心小矩形做背景)
    text_bbox = draw.textbbox((x1, y1), label_text, font=font)
    draw.rectangle(text_bbox, fill="red") 
    
    # 写字 (fill='white' 表示白字)
    draw.text((x1, y1), label_text, fill="white", font=font)

# 5. 显示或保存结果
image.show()
image.save("result_green_tomato.jpg") # 如果需要保存