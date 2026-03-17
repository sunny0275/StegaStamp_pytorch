#!/usr/bin/env python3
"""
Evaluate trained encoder/decoder on existing training sample images.

Metrics:
- Bit accuracy (mean over images)
- Exact secret match rate (7-char secret)

This runs:
  encoded = cover + encoder(secret_bits, cover)
  decoded_bits = decoder(encoded)
and compares decoded_bits vs secret_bits.
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms


def secret_to_bits(secret_str: str, use_bch: bool = True):
    """Same as encode_image.secret_to_bits()."""
    BCH_POLYNOMIAL = 137
    BCH_BITS = 5
    if len(secret_str) > 7:
        raise ValueError("Can only encode 56bits (7 characters) with ECC")
    data = bytearray(secret_str + " " * (7 - len(secret_str)), "utf-8")
    if use_bch:
        try:
            import bchlib

            bch = bchlib.BCH(BCH_POLYNOMIAL, BCH_BITS)
            ecc = bch.encode(data)
            packet = data + ecc
        except Exception:
            use_bch = False
    if not use_bch:
        packet = data
    packet_binary = "".join(format(x, "08b") for x in packet)
    bits = [int(x) for x in packet_binary]
    bits.extend([0] * (100 - len(bits)))
    return np.array(bits[:100], dtype=np.float32)


def bits_to_secret(secret_bits, use_bch=True):
    """Same as decode_image.bits_to_secret()."""
    BCH_POLYNOMIAL = 137
    BCH_BITS = 5
    packet_binary = "".join([str(int(round(bit))) for bit in secret_bits[:96]])
    packet = bytearray(int(packet_binary[i : i + 8], 2) for i in range(0, min(96, len(packet_binary)), 8))
    if use_bch:
        try:
            import bchlib

            bch = bchlib.BCH(BCH_POLYNOMIAL, BCH_BITS)
            ecc_bytes = getattr(bch, "ecc_bytes", (BCH_BITS * 8) // 8)
            if len(packet) >= 7 + ecc_bytes:
                data, ecc = packet[:-ecc_bytes], packet[-ecc_bytes:]
                bitflips = bch.decode_inplace(data, ecc)
                if bitflips != -1:
                    return data.decode("utf-8", errors="replace").rstrip()
        except Exception:
            pass
    if len(packet) >= 7:
        return bytes(packet[:7]).decode("utf-8", errors="replace").rstrip()
    return ""


def load_image_tensor(path: Path, size=(400, 400)):
    img = Image.open(path).convert("RGB")
    img = ImageOps.fit(img, size)
    return transforms.ToTensor()(img)


def main():
    ap = argparse.ArgumentParser(description="Evaluate encoder/decoder on training images")
    ap.add_argument("--images_dir", type=Path, default=Path("../docs/llm-test-samples/images"))
    ap.add_argument("--encoder", type=Path, default=Path("saved_models/encoder.pth"))
    ap.add_argument("--decoder", type=Path, default=Path("saved_models/decoder.pth"))
    ap.add_argument("--secret", type=str, default="DocTest")
    ap.add_argument("--n", type=int, default=50, help="Number of images to test (default 50)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cuda", action="store_true", help="Use GPU if available")
    args = ap.parse_args()

    images_dir = args.images_dir
    if not images_dir.is_dir():
        raise SystemExit(f"images_dir not found: {images_dir}")

    files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not files:
        raise SystemExit(f"No images found under {images_dir}")

    random.seed(args.seed)
    # sample across whole set (first, last, and random middle)
    picks = []
    if len(files) >= 2:
        picks.extend([files[0], files[-1]])
    mid = files[1:-1] if len(files) > 2 else []
    if mid:
        picks.extend(random.sample(mid, k=min(max(0, args.n - len(picks)), len(mid))))
    picks = picks[: min(args.n, len(files))]

    device = torch.device("cuda:0" if (args.cuda and torch.cuda.is_available()) else "cpu")
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    encoder = torch.load(args.encoder, weights_only=False, map_location=device)
    decoder = torch.load(args.decoder, weights_only=False, map_location=device)
    encoder.eval()
    decoder.eval()

    target_bits = secret_to_bits(args.secret)  # (100,)
    target = torch.tensor(target_bits, dtype=torch.float32, device=device).unsqueeze(0)  # (1,100)

    bit_accs = []
    exact = 0
    for p in picks:
        cover = load_image_tensor(p).unsqueeze(0).to(device)  # (1,3,400,400)
        with torch.no_grad():
            residual = encoder((target, cover))
            encoded = (cover + residual).clamp(0, 1)
            pred = decoder(encoded)  # (1,100)

        pred_bits = (pred.detach().cpu().numpy()[0] >= 0.5).astype(np.float32)
        acc = float((pred_bits == target_bits).mean())
        bit_accs.append(acc)

        decoded = bits_to_secret(pred.detach().cpu().numpy()[0])
        if decoded == args.secret:
            exact += 1

    print(f"tested: {len(picks)} / total_images: {len(files)}")
    print(f"bit_accuracy_mean: {sum(bit_accs)/len(bit_accs):.4f}")
    print(f"bit_accuracy_min: {min(bit_accs):.4f}")
    print(f"bit_accuracy_max: {max(bit_accs):.4f}")
    print(f"exact_secret_match: {exact}/{len(picks)} = {exact/len(picks):.2%}")


if __name__ == "__main__":
    main()

