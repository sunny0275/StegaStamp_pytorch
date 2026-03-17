import os
import glob
import numpy as np
from PIL import Image, ImageOps

import torch
from torchvision import transforms

BCH_POLYNOMIAL = 137
BCH_BITS = 5


def secret_to_bits(secret_str, use_bch=True):
    """Encode 7-char secret to 100 bits. Fallback to no-ECC if bchlib fails."""
    if len(secret_str) > 7:
        raise ValueError('Can only encode 56bits (7 characters) with ECC')
    data = bytearray(secret_str + ' ' * (7 - len(secret_str)), 'utf-8')
    if use_bch:
        try:
            import bchlib
            bch = bchlib.BCH(BCH_POLYNOMIAL, BCH_BITS)
            ecc = bch.encode(data)
            packet = data + ecc
        except Exception:
            use_bch = False
    if not use_bch:
        packet = data  # 7 bytes only, no ECC
    packet_binary = ''.join(format(x, '08b') for x in packet)
    secret = [int(x) for x in packet_binary]
    secret.extend([0] * (100 - len(secret)))  # pad to 100 bits
    return secret[:100]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=str)
    parser.add_argument('--image', type=str, default=None)
    parser.add_argument('--images_dir', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=r'./images')
    parser.add_argument('--secret', type=str, default='Stega!!')
    parser.add_argument('--secret_size', type=int, default=100)
    parser.add_argument('--cuda', type=bool, default=True)
    args = parser.parse_args()

    if args.image is not None:
        files_list = [args.image]
    elif args.images_dir is not None:
        files_list = glob.glob(args.images_dir + '/*')
    else:
        print('Missing input image')
        return

    encoder = torch.load(args.model, weights_only=False)
    encoder.eval()
    args.cuda = args.cuda and torch.cuda.is_available()
    if args.cuda:
        encoder = encoder.cuda()

    secret_bits = secret_to_bits(args.secret)
    secret = torch.tensor(secret_bits, dtype=torch.float).unsqueeze(0)
    if args.cuda:
        secret = secret.cuda()

    width = 400
    height = 400
    size = (width, height)
    to_tensor = transforms.ToTensor()

    if args.save_dir is not None:
        if not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)

        with torch.no_grad():
            for filename in files_list:
                image = Image.open(filename).convert("RGB")
                image = ImageOps.fit(image, size)
                image = to_tensor(image).unsqueeze(0)
                if args.cuda:
                    image = image.cuda()

                residual = encoder((secret, image))
                encoded = image + residual
                if args.cuda:
                    residual = residual.cpu()
                    encoded = encoded.cpu()
                enc = (encoded.squeeze(0) * 255).numpy()
                encoded = np.clip(enc, 0, 255).astype(np.uint8).transpose((1, 2, 0))

                res = (residual[0] + 0.5).squeeze(0).numpy() * 255
                residual = np.clip(res, 0, 255).astype(np.uint8).transpose((1, 2, 0))

                save_name = os.path.basename(filename).split('.')[0]

                im = Image.fromarray(encoded)
                im.save(args.save_dir + '/' + save_name + '_hidden.png')

                im = Image.fromarray(residual)
                im.save(args.save_dir + '/' + save_name + '_residual.png')


if __name__ == "__main__":
    main()
