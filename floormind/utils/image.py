"""Image transforms for training and inference."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def get_transforms(resolution: int, augment: bool = True):
    """
    Returns a torchvision transform pipeline for floor plan images.

    Args:
        resolution: Target image size (square).
        augment: If True, apply training augmentation (flip, small rotation, color jitter).
                 If False, only resize and normalize (for val/inference).
    """
    if augment:
        return transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            # Very small rotation — floor plans can be mirrored but not heavily rotated
            transforms.RandomRotation(degrees=2, interpolation=InterpolationMode.BICUBIC),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
