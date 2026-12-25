import math

from torchvision.transforms import functional as F


def add_diet_arguments(parser, training=False):
    diets = ["rgb", "blur", "blur_gray"]
    if training:
        diets.append("curriculum")
    parser.add_argument("--diet", choices=diets, default="rgb")
    parser.add_argument("--blur_sigma", type=float, default=2.0, help="Gaussian sigma in resized pixels")
    if training:
        parser.add_argument("--curriculum_epochs", type=int, help="Epochs to reach clean RGB")


def diet_parameters(diet, sigma, epoch=0, curriculum_epochs=None):
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("--blur_sigma must be finite and positive")
    if diet == "curriculum":
        if curriculum_epochs is None or curriculum_epochs < 2:
            raise ValueError("Set --curriculum_epochs to at least 2")
        remaining = max(0.0, 1.0 - epoch / (curriculum_epochs - 1))
        return sigma * remaining, 1.0 - remaining
    if diet == "rgb":
        return 0.0, 1.0
    return sigma, 0.0 if diet == "blur_gray" else 1.0


def apply_diet(video, sigma, saturation):
    """Transform channels identically across every view in a batch."""
    if sigma == 0 and saturation == 1:
        return video
    shape = video.shape
    frames = video.reshape(-1, *shape[-3:])
    if sigma > 0:
        radius = min(math.ceil(3 * sigma), min(shape[-2:]) - 1)
        kernel = 2 * radius + 1
        frames = F.gaussian_blur(frames, [kernel, kernel], [sigma, sigma])
    if saturation < 1:
        gray = F.rgb_to_grayscale(frames, num_output_channels=3)
        frames = frames.lerp(gray, 1.0 - saturation)
    return frames.reshape(shape)
