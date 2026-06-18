try:
    from .evaluate import evaluate_predictions_cfg
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "cv2"}:
        raise
    evaluate_predictions_cfg = None

__all__ = ["evaluate_predictions_cfg"]
