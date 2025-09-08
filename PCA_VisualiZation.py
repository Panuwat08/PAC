# Workshop: ลดมิติในเชิง PCA และการแสดงกราฟนำใกล้เคียง
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os

def load_images_from_folder(folder):
    data = []
    labels = []
    label_names = []
   
    subfolders = [f for f in os.listdir(folder) if os.path.isdir(os.path.join(folder, f))]

    if subfolders:  
        for idx, person in enumerate(subfolders):
            person_folder = os.path.join(folder, person)
            for file in os.listdir(person_folder):
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(person_folder, file)
                    try:
                        img = Image.open(img_path).convert("L").resize((50, 50))
                        data.append(np.array(img).flatten())
                        labels.append(idx)
                    except:
                        pass
            label_names.append(person)
    else:
        
        files = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        for file in files:
            img_path = os.path.join(folder, file)
            try:
                img = Image.open(img_path).convert("L").resize((50, 50))
                data.append(np.array(img).flatten())
                labels.append(0)  # label เดียว
            except:
                pass
        label_names = ["all"]

    return np.array(data), np.array(labels), label_names

# ---------------------------
# 1. โหลด dataset ของคุณเอง
# ---------------------------
X, y, label_names = load_images_from_folder("D:/python/my_faces")
print("Shape ของข้อมูล:", X.shape)



pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
print("Shape หลัง PCA:", X_pca.shape)

# ---------------------------
# 3. แสดงผล scatter plot
# ---------------------------
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="tab10", s=30, alpha=0.7)
plt.xlabel("PCA มิติที่ 1")
plt.ylabel("PCA มิติที่ 2")
plt.title("การแสดงผลการลดมิติด้วย PCA (My Dataset)")
plt.colorbar(scatter, label="Class")
plt.show()
