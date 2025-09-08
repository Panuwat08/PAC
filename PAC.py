"""
Workshop: ลดมิติใบหน้าด้วย PCA และวิเคราะห์ความใกล้เคียง
ใช้รูปภาพจริงจากโฟลเดอร์ my_faces
============================================================

โปรแกรมนี้ใช้เทคนิค PCA (Principal Component Analysis) ในการลดมิติข้อมูลภาพใบหน้า
และแสดงผลการกระจายของข้อมูลใน 2D space เพื่อดูความใกล้เคียงระหว่างบุคคลต่างๆ

ใช้รูปภาพจริงจากโฟลเดอร์ my_faces
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from PIL import Image
import os
import glob
import warnings
warnings.filterwarnings('ignore')

def load_real_images(image_folder='my_faces'):
    """
    โหลดรูปภาพจริงจากโฟลเดอร์
    """
    print(f"กำลังโหลดรูปภาพจากโฟลเดอร์ {image_folder}...")
    
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_folder, ext)))
        image_files.extend(glob.glob(os.path.join(image_folder, ext.upper())))
    
    if not image_files:
        print(f"ไม่พบรูปภาพในโฟลเดอร์ {image_folder}")
        return None, None, None, None
    
    print(f"พบรูปภาพ {len(image_files)} ไฟล์")
    
    images = []
    original_images = []
    target_names = []
    
    for i, image_path in enumerate(image_files):
        try:
            img = Image.open(image_path)
            if img.mode != 'L':
                img = img.convert('L')
            img_resized = img.resize((47, 62), Image.Resampling.LANCZOS)
            img_array = np.array(img_resized)
            img_vector = img_array.flatten()
            
            images.append(img_vector)
            original_images.append(img_array)
            target_names.append(os.path.basename(image_path))
            
            print(f"โหลดสำเร็จ: {os.path.basename(image_path)} -> ขนาด {img_array.shape}")
        except Exception as e:
            print(f"เกิดข้อผิดพลาดในการโหลด {image_path}: {e}")
            continue
    
    if not images:
        print("ไม่สามารถโหลดรูปภาพได้")
        return None, None, None, None
    
    X = np.array(images)
    y = np.arange(len(images))  
    
    print(f"โหลดรูปภาพสำเร็จ! จำนวน: {X.shape[0]} รูป, pixels: {X.shape[1]}")
    return X, y, target_names, original_images

def preprocess_data(X):
    print("กำลังเตรียมข้อมูล...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("การปรับขนาดข้อมูลเสร็จสิ้น")
    return X_scaled, scaler

def apply_pca(X, n_components=2):
    print(f"กำลังใช้ PCA ลดมิติเป็น {n_components} มิติ...")
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    explained_variance_ratio = pca.explained_variance_ratio_
    print("อธิบายความแปรปรวน:")
    for i, ratio in enumerate(explained_variance_ratio):
        print(f"  Component {i+1}: {ratio:.3f} ({ratio*100:.1f}%)")
    print(f"รวมทั้งหมด: {np.sum(explained_variance_ratio):.3f}")
    return X_pca, pca

def visualize_pca_results(X_pca, y, target_names):
    print("กำลังสร้างกราฟแสดงผล...")
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='tab10',
    s=100, alpha=0.8, edgecolors='black', linewidth=1)
    plt.xlabel("First Principal Component")
    plt.ylabel("Second Principal Component")
    plt.title("ผลของการลดมิติใบหน้าด้วย PCA (my_faces)")
    plt.colorbar(scatter, label="รูปภาพที่แตกต่างกัน")
    
    for i, name in enumerate(target_names):
        plt.scatter([], [], c=plt.cm.tab10(i), label=name, s=100)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('pca_real_images_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("บันทึกกราฟเป็น pca_real_images_analysis.png")

def show_original_images(original_images, target_names):
    print("\n=== รูปภาพต้นฉบับ ===")
    n_images = len(original_images)
    fig, axes = plt.subplots(1, n_images, figsize=(15, 5))
    if n_images == 1:
        axes = [axes]
    for i, (img, name) in enumerate(zip(original_images, target_names)):
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"{name}")
        axes[i].axis('off')
    plt.suptitle("รูปภาพต้นฉบับจาก my_faces")
    plt.tight_layout()
    plt.savefig('original_images.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("บันทึก original_images.png")

def show_pca_components(pca, n_components=4):
    print("\n=== PCA Components (Eigenfaces) ===")
    actual_components = pca.components_.shape[0]
    display_components = min(n_components, actual_components)
    fig, axes = plt.subplots(1, display_components, figsize=(12, 6))
    if display_components == 1:
        axes = [axes]
    for i in range(display_components):
        component = pca.components_[i].reshape(62, 47)
        axes[i].imshow(component, cmap='gray')
        axes[i].set_title(f'PCA Component {i+1}')
        axes[i].axis('off')
    plt.suptitle("PCA Components (Eigenfaces)")
    plt.tight_layout()
    plt.savefig('pca_components_real.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("บันทึก pca_components_real.png")

def analyze_image_similarity(X_pca, target_names):
    print("\n=== การวิเคราะห์ความใกล้เคียง ===")
    from sklearn.metrics.pairwise import euclidean_distances
    distances = euclidean_distances(X_pca)
    min_dist = float('inf')
    closest_pair = None
    for i in range(len(target_names)):
        for j in range(i+1, len(target_names)):
            dist = distances[i, j]
            print(f"{target_names[i]} <-> {target_names[j]}: {dist:.3f}")
            if dist < min_dist:
                min_dist = dist
                closest_pair = (i, j)
    if closest_pair:
        print(f"\nรูปภาพที่ใกล้เคียงที่สุด: {target_names[closest_pair[0]]} <-> {target_names[closest_pair[1]]} (ระยะทาง: {min_dist:.3f})")

def main():
    print("="*70)
    print("Workshop: ลดมิติใบหน้าด้วย PCA และวิเคราะห์ความใกล้เคียง")
    print("ใช้รูปภาพจริงจากโฟลเดอร์ my_faces")
    print("="*70)
    X, y, target_names, original_images = load_real_images('my_faces')
    if X is None:
        return
    show_original_images(original_images, target_names)
    X_scaled, scaler = preprocess_data(X)
    X_pca, pca = apply_pca(X_scaled, n_components=2)
    visualize_pca_results(X_pca, y, target_names)
    show_pca_components(pca, n_components=4)
    analyze_image_similarity(X_pca, target_names)
    print("="*70)
    print("การวิเคราะห์เสร็จสิ้น!")

if __name__ == "__main__":
    main()
