import os

# 指定文件夹路径
folder_path = 'd:/PROJECT/sam3/output_final'

# 获取所有以 0 开头的文件夹名称
folders_starting_with_0 = []

for item in os.listdir(folder_path):
    item_path = os.path.join(folder_path, item)
    # 检查是否为文件夹且以 0 开头
    if os.path.isdir(item_path) and item.startswith('0'):
        folders_starting_with_0.append(item)

# 排序并输出结果
folders_starting_with_0.sort()
print(f"找到 {len(folders_starting_with_0)} 个以 0 开头的文件夹:")
print(folders_starting_with_0)
