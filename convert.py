import os
import numpy as np
import trimesh
import h5py
from tqdm import tqdm

NUM_POINTS = 1024

def sample_points(mesh, n_points):
    # более стабильный sampling
    points = mesh.sample(n_points)
    return points

def normalize(points):
    centroid = np.mean(points, axis=0)
    points = points - centroid
    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / scale
    return points

def load_mesh(path):
    # быстрее и стабильнее на Windows
    mesh = trimesh.load(path, force='mesh', process=False)
    return mesh

def process_split(root_dir, split):
    data = []
    labels = []

    classes = sorted(os.listdir(root_dir))
    class_map = {c: i for i, c in enumerate(classes)}

    print(f"\nProcessing {split}...")

    for cls in classes:
        folder = os.path.join(root_dir, cls, split)
        if not os.path.exists(folder):
            continue

        files = os.listdir(folder)

        print(f"  Class: {cls} ({len(files)} files)")

        for file in tqdm(files):
            if not file.endswith('.off'):
                continue

            path = os.path.join(folder, file)

            try:
                mesh = load_mesh(path)
                points = sample_points(mesh, NUM_POINTS)
                points = normalize(points)

                data.append(points)
                labels.append(class_map[cls])

            except Exception as e:
                print(f"Skip {file}: {e}")

    return np.array(data, dtype=np.float32), np.array(labels, dtype=np.int64)

def save_h5(path, data, labels):
    with h5py.File(path, 'w') as f:
        f.create_dataset('data', data=data)
        f.create_dataset('label', data=labels)

def main():
    root = "ModelNet40"   # <-- твоя папка после распаковки
    out_dir = "output"

    os.makedirs(out_dir, exist_ok=True)

    train_data, train_labels = process_split(root, "train")
    test_data, test_labels = process_split(root, "test")

    print("\nSaving HDF5...")

    save_h5(os.path.join(out_dir, "train.h5"), train_data, train_labels)
    save_h5(os.path.join(out_dir, "test.h5"), test_data, test_labels)

    print("\nDONE!")
    print(f"Train: {train_data.shape}")
    print(f"Test:  {test_data.shape}")

if __name__ == "__main__":
    main()