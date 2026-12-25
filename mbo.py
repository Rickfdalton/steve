
import torch


def evaluate_mbo(true_masks, pred_masks):

    # Shape: [B, T, K, 1, H, W]

    gt = true_masks.to(pred_masks.device) > 0.5

    # Identify valid pixels, excluding ignored pixels.
    valid = gt.any(dim=2, keepdim=True)

    # Assign each pixel to its highest-scoring slot.
    labels = pred_masks.argmax(dim=2, keepdim=True)

    slot_ids = torch.arange(
        pred_masks.shape[2],
        device=pred_masks.device
    ).view(1, 1, -1, 1, 1, 1)

    pred = (labels == slot_ids) & valid

    # Exclude ground-truth background.
    gt = gt[:, :, 1:]

    # Flatten spatial dimensions.
    gt = gt.flatten(start_dim=3).float()
    pred = pred.flatten(start_dim=3).float()

    # Pairwise intersections and unions.
    intersection = gt @ pred.transpose(-1, -2)

    gt_area = gt.sum(dim=-1)
    pred_area = pred.sum(dim=-1)

    union = (
        gt_area.unsqueeze(-1)
        + pred_area.unsqueeze(-2)
        - intersection
    )

    iou = intersection / union.clamp_min(1)

    # Best prediction for each ground-truth object.
    best_iou = iou.max(dim=-1).values

    # Ignore ground-truth objects absent from a frame.
    present = gt_area > 0

    return best_iou[present].sum().item(), present.sum().item()
