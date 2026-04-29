import cv2
import numpy as np
import os


# =========================
# paths
# =========================
src_path = r"D:\PROJECT\sam3\0_IMG_20251129_130326_672\temp\temp_fg.png"
mask_path = r"D:\PROJECT\sam3\0_IMG_20251129_130326_672\temp\temp_bg_mask.png"
dst_path = r"D:\PROJECT\sam3\0_IMG_20251129_130326_672\temp\temp_bg_original.png"

out_direct_path = "./direct.png"
out_clone_path = "./clone.png"


def load_mask(mask_path, target_hw=None):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    print(f"[DEBUG] Mask loaded: shape={mask.shape}, dtype={mask.dtype}")
    if target_hw is not None and mask.shape[:2] != target_hw:
        mask = cv2.resize(mask, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.uint8) * 255
    print(f"[DEBUG] Mask after processing: unique values={np.unique(mask)}")
    return mask


def alpha_paste(src, dst, mask):
    """
    最简单的硬融合：直接按 mask 把前景贴到背景上
    """
    mask_f = (mask.astype(np.float32) / 255.0)[..., None]
    out = src.astype(np.float32) * mask_f + dst.astype(np.float32) * (1.0 - mask_f)
    return np.clip(out, 0, 255).astype(np.uint8)


def seamless_clone_same_position(src, dst, mask):
    """
    保持源图像素位置基本不变地做 Poisson 融合。
    前提：src/dst/mask 尺寸一致，且你希望按同一坐标贴过去。
    """
    h, w = dst.shape[:2]
    center = (w // 2, h // 2)
    print(f"[DEBUG] SeamlessClone: src.shape={src.shape}, dst.shape={dst.shape}, mask.shape={mask.shape}, center={center}")
    
    # 检查 mask 是否为单通道
    if len(mask.shape) == 2:
        mask_for_clone = mask
    else:
        mask_for_clone = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    
    out = cv2.seamlessClone(src, dst, mask_for_clone, center, cv2.NORMAL_CLONE)
    return out


def main():
    # 确保输出目录存在
    os.makedirs("./output", exist_ok=True)
    
    src = cv2.imread(src_path, cv2.IMREAD_COLOR)
    dst = cv2.imread(dst_path, cv2.IMREAD_COLOR)

    if src is None:
        raise FileNotFoundError(f"Cannot read source image: {src_path}")
    if dst is None:
        raise FileNotFoundError(f"Cannot read destination image: {dst_path}")

    print(f"[DEBUG] Source image: shape={src.shape}, path={src_path}")
    print(f"[DEBUG] Destination image: shape={dst.shape}, path={dst_path}")
    print(f"[DEBUG] Mask path: {mask_path}")

    # 如果尺寸不同，这里先把 source 和 mask 调到和背景一样大
    if src.shape[:2] != dst.shape[:2]:
        print(f"[DEBUG] Resizing source from {src.shape[:2]} to {dst.shape[:2]}")
        src = cv2.resize(src, (dst.shape[1], dst.shape[0]), interpolation=cv2.INTER_LINEAR)

    mask = load_mask(mask_path, target_hw=dst.shape[:2])

    # 方式 1：直接贴
    print("\n[INFO] Generating direct paste result...")
    direct = alpha_paste(src, dst, mask)
    cv2.imwrite(out_direct_path, direct)
    print(f"[SUCCESS] Saved direct result to: {out_direct_path}")

    # 方式 2：无缝融合
    print("\n[INFO] Generating seamless clone result...")
    clone = seamless_clone_same_position(src, dst, mask)
    cv2.imwrite(out_clone_path, clone)
    print(f"[SUCCESS] Saved clone result to: {out_clone_path}")

    print("\n[INFO] All done! Check the output folder.")


if __name__ == "__main__":
    main()
