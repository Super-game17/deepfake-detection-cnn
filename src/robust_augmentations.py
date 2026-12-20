"""Moderate crop/codec augmentations and optional synthetic local face blends."""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np


def training_transform():
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.82, 1.0), ratio=(0.9, 1.1)),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.97, 1.03), translate_percent=(-0.025, 0.025), rotate=(-7, 7),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.25),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.35),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=8, p=0.2),
        A.ImageCompression(quality_range=(55, 100), p=0.4),
        A.Downscale(scale_range=(0.6, 1.0),
                    interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}, p=0.15),
        A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.1, 0.8), p=0.1),
        A.GaussNoise(std_range=(0.005, 0.02), p=0.1),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def local_face_blend(image, rng):
    """SBI-inspired augmentation, not an implementation of landmark-based SBI.

    Blend a lightly warped/color-shifted copy inside an irregular soft mask.
    This is used on real *training* faces only; the returned example is fake.
    """
    height, width = image.shape[:2]
    center = (width * rng.uniform(0.43, 0.57), height * rng.uniform(0.43, 0.57))
    matrix = cv2.getRotationMatrix2D(center, rng.uniform(-3, 3), rng.uniform(0.97, 1.03))
    matrix[:, 2] += rng.uniform(-0.025, 0.025, size=2) * (width, height)
    foreground = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    foreground = np.clip(foreground.astype(np.float32) * rng.uniform(0.9, 1.1, (1, 1, 3)) +
                         rng.uniform(-10, 10, (1, 1, 3)), 0, 255)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    radius = rng.uniform(0.88, 1.1, len(angles))
    points = np.stack([center[0] + np.cos(angles) * width * rng.uniform(0.25, 0.36) * radius,
                       center[1] + np.sin(angles) * height * rng.uniform(0.30, 0.40) * radius], axis=1)
    mask = np.zeros((height, width), np.float32)
    cv2.fillPoly(mask, [points.astype(np.int32)], 1.0)
    kernel = int(rng.choice([5, 9, 15, 21]))
    mask = cv2.GaussianBlur(mask, (kernel, kernel), 0) * rng.uniform(0.65, 1.0)
    return np.clip(image * (1 - mask[:, :, None]) + foreground * mask[:, :, None], 0, 255).astype(np.uint8)
