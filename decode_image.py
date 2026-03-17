import glob
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms

BCH_POLYNOMIAL = 137
BCH_BITS = 5


def bits_to_secret(secret_bits, use_bch=True):
    """Decode 100 bits to 7-char string. Fallback: first 56 bits as 7 bytes."""
    packet_binary = "".join([str(int(round(bit))) for bit in secret_bits[:96]])
    packet = bytearray(int(packet_binary[i : i + 8], 2) for i in range(0, min(96, len(packet_binary)), 8))
    if use_bch:
        try:
            import bchlib
            bch = bchlib.BCH(BCH_POLYNOMIAL, BCH_BITS)
            ecc_bytes = getattr(bch, 'ecc_bytes', (BCH_BITS * 8) // 8)
            if len(packet) >= 7 + ecc_bytes:
                data, ecc = packet[:-ecc_bytes], packet[-ecc_bytes:]
                bitflips = bch.decode_inplace(data, ecc)
                if bitflips != -1:
                    return data.decode("utf-8", errors="replace").rstrip()
        except Exception:
            pass
    # no BCH or decode failed: first 7 bytes
    if len(packet) >= 7:
        return bytes(packet[:7]).decode("utf-8", errors="replace").rstrip()
    return ""


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=str)
    parser.add_argument('--image', type=str, default=None)
    parser.add_argument('--images_dir', type=str, default=None)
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

    decoder = torch.load(args.model, weights_only=False)
    decoder.eval()
    args.cuda = args.cuda and torch.cuda.is_available()
    if args.cuda:
        decoder = decoder.cuda()

    width = 400
    height = 400
    size = (width, height)
    to_tensor = transforms.ToTensor()

    with torch.no_grad():
        for filename in files_list:
            image = Image.open(filename).convert("RGB")
            image = ImageOps.fit(image, size)
            image = to_tensor(image).unsqueeze(0)
            if args.cuda:
                image = image.cuda()

            secret = decoder(image)
            if args.cuda:
                secret = secret.cpu()
            secret = secret[0].numpy()

            code = bits_to_secret(secret)
            if code:
                # ASCII-safe output for Windows console (cp950)
                out = repr(code).encode('ascii', errors='replace').decode('ascii')
                print(filename, out)
            else:
                print(filename, 'Failed to decode')


if __name__ == "__main__":
    main()
