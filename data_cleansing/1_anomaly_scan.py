import os
import csv
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel
from PIL import Image

class AllImages(Dataset):
    def __init__(self, root, transform):
        self.paths = [os.path.join(r, f) for r, _, files in os.walk(root) for f in sorted(files) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        try:
            return self.transform(Image.open(path).convert("RGB")), path, True
        
        except Exception:
            return torch.zeros((3, 288, 352)), path, False

def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m").to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((288, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    data = AllImages(os.path.join(folder, "cctv_images"), transform)
    loader = DataLoader(data, batch_size=64)
    print(f"Scanning {len(data)} images...")

    cameras = {}
    results = []

    with torch.no_grad():
        for step, (imgs, paths, ok) in enumerate(loader):
            embs = F.normalize(model(pixel_values=imgs.to(device)).pooler_output, dim=1).cpu().numpy()

            for i, path in enumerate(paths):
                area = os.path.basename(os.path.dirname(path))

                if not ok[i]:
                    results.append((area, path, 99.0))
                    
                else:
                    cameras.setdefault(area, []).append((path, embs[i]))

            if (step + 1) % 100 == 0:
                print(f"Checked {(step + 1) * 64} / {len(data)} images...")

    for area, items in cameras.items():
        vecs = np.stack([x[1] for x in items])
        center = np.median(vecs, axis=0)
        center /= np.linalg.norm(center) + 1e-8

        dists = 1.0 - (vecs @ center)
        med = np.median(dists)
        mad = np.median(np.abs(dists - med)) + 1e-6
        scores = 0.6745 * (dists - med) / mad

        for (path, _), score in zip(items, scores):
            results.append((area, path, round(float(score), 2)))

    results.sort(key=lambda x: x[2], reverse=True)

    with open(os.path.join(folder, "anomaly_results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["area", "path", "score"])
        writer.writerows(results)

    print("Done! Saved anomaly_results.csv")

if __name__ == '__main__':
    main()