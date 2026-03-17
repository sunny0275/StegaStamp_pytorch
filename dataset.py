import os
import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch


def _collect_images(root, max_images=0):
    """Recursively collect .jpg and .png under root; optionally limit to first max_images."""
    root = os.path.abspath(root)
    exts = ('.jpg', '.jpeg', '.png')
    out = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.lower().endswith(exts):
                out.append(os.path.join(dirpath, f))
                if max_images and len(out) >= max_images:
                    return out
    return out


class StegaData(Dataset):
    def __init__(self, data_path, secret_size=100, size=(400, 400), max_images=0):
        self.data_path = os.path.abspath(data_path)
        self.secret_size = secret_size
        self.size = size
        self.files_list = _collect_images(self.data_path, max_images=max_images)
        self.to_tensor = transforms.ToTensor()

    def __getitem__(self, idx):
        img_cover_path = self.files_list[idx]

        img_cover = Image.open(img_cover_path).convert('RGB')
        img_cover = ImageOps.fit(img_cover, self.size)
        img_cover = self.to_tensor(img_cover)
        # img_cover = np.array(img_cover, dtype=np.float32) / 255.

        secret = np.random.binomial(1, 0.5, self.secret_size)
        secret = torch.from_numpy(secret).float()

        return img_cover, secret

    def __len__(self):
        return len(self.files_list)


if __name__ == '__main__':
    # dataset = StegaData(data_path='F:\\VOCdevkit\\VOC2012\\JPEGImages')
    # print(len(dataset))
    # img_cover, secret = dataset[10]
    # print(type(img_cover), type(secret))
    # print(img_cover.shape, secret.shape)

    dataset = StegaData(data_path=r'E:\dataset\mirflickr', secret_size=100, size=(400, 400))
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, pin_memory=True)
    image_input, secret_input = next(iter(dataloader))
    print(type(image_input), type(secret_input))
    print(image_input.shape, secret_input.shape)
    print(image_input.max())
