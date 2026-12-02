import types
import zipfile
from pathlib import Path
from typing import Optional

import mlflow
from hafnia.experiment import HafniaLogger
from hafnia.log import user_logger

CLI_TOOL = "cyclopts"

CLASS_MAPPINGS = {
    "COCO2OnlyVehicle": {
        "bicycle": "Vehicle",
        "car": "Vehicle",
        "motorcycle": "Vehicle",
        "bus": "Vehicle",
        "truck": "Vehicle",
        # Ignore the remaining classes
    },
    "Midwest2OnlyVehicle": {
        "Vehicle*": "Vehicle",
        # Ignore the remaining classes
    },
    # RFDETRNano is pretrained on COCO-91 (native class names at indices 1=person, 2=bicycle,
    # 3=car, 4=motorcycle, 6=bus, 8=truck; N/A gaps are placeholder classes "NotDefined_XXX").
    # We key by class name so the mapping is robust to the 80- vs 91-index difference.
    "COCO2FourClass": {
        "car": "Vehicle",
        "truck": "Vehicle",
        "bus": "Vehicle",
        "person": "Person",
        "motorcycle": "Motorcycle",
        "bicycle": "Bicycle",
        # Ignore the remaining classes (dropped via method="remove_undefined").
    },
}

_METRIC_KEY_MAP = {
    "train/loss": "Loss/Train",
    "val/loss": "Loss/Test",
    "val/mAP_50_95": "Metrics/Base/AP50_90",
    "val/mAP_50": "Metrics/Base/AP50",
    "val/mAR": "Metrics/Base/AR50_90",
    "val/ema_mAP_50_95": "Metrics/EMA/AP50_90",
    "val/ema_mAP_50": "Metrics/EMA/AP50",
    "val/ema_mAR": "Metrics/EMA/AR50_90",
}


def patch_to_support_experiment_tracker_with_hafnia(detr: types.ModuleType):
    import rfdetr.training as _rfdetr_training
    from pytorch_lightning import Callback

    class _HafniaMLflowCallback(Callback):
        def on_validation_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch
            for ptl_key, hafnia_key in _METRIC_KEY_MAP.items():
                value = trainer.callback_metrics.get(ptl_key)
                if value is not None:
                    try:
                        mlflow.log_metric(hafnia_key, float(value), step=epoch)
                    except Exception as e:
                        user_logger.error(f"Failed to log metric to MLflow: {e}")

    _original_build_trainer = _rfdetr_training.build_trainer

    def _patched_build_trainer(train_config, model_config, **kwargs):
        ptl_trainer = _original_build_trainer(train_config, model_config, **kwargs)
        ptl_trainer.callbacks.append(_HafniaMLflowCallback())
        return ptl_trainer

    _rfdetr_training.build_trainer = _patched_build_trainer
    return detr


DEFAULT_CHECKPOINT_ARCHIVE = "checkpoint_best_ema.zip"  # Same checkpoint as train.py's default inference model


def get_checkpoint_if_available(logger: HafniaLogger) -> Optional[Path]:
    """Return the path to a user-selected checkpoint archive, or ``None`` if none is available.

    On the Hafnia platform a checkpoint selected for an experiment is placed in the checkpoints
    directory (see ``HafniaLogger.path_model_checkpoints``). A checkpoint is a single compressed
    model archive (see ``InitModelConfig.save_model``), so only ``*.zip`` files are considered.
    """
    checkpoints_folder_path = logger.path_model_checkpoints()

    msg_no_checkpoint = "No checkpoint was found. Using pretrained model."
    if not checkpoints_folder_path.exists():
        user_logger.info(msg_no_checkpoint)
        return None

    checkpoint_files = sorted(checkpoints_folder_path.glob("*.zip"))
    if len(checkpoint_files) == 0:
        user_logger.info(msg_no_checkpoint)
        return None

    # On the platform only the selected checkpoint is there. Locally the folder also holds this trainer's own
    # outputs (several checkpoints plus model bundles), so prefer the default one over the first by name.
    checkpoint_file = checkpoint_files[0]
    for candidate in checkpoint_files:
        if candidate.name == DEFAULT_CHECKPOINT_ARCHIVE:
            checkpoint_file = candidate

    if len(checkpoint_files) > 1:
        checkpoint_names = [f.name for f in checkpoint_files]
        user_logger.warning(
            f"Only one checkpoint is expected, but multiple were found: {checkpoint_names}. "
            f"Using '{checkpoint_file.name}'."
        )

    # Selected by mistake: a model bundle is meant for package-openvino, not for training.
    if is_model_bundle_zip(checkpoint_file):
        message = (
            f"The checkpoint '{checkpoint_file.name}' is a model bundle (hafnia-model-bundle), not a trainer "
            f"checkpoint archive, so this trainer cannot resume or fine-tune from it. Select a trainer checkpoint "
            f"(e.g. '{DEFAULT_CHECKPOINT_ARCHIVE}'); model bundles are meant for package-openvino."
        )
        user_logger.error(message)
        raise ValueError(message)
    return checkpoint_file


def is_model_bundle_zip(path_zip: Path) -> bool:
    """True when the zip is a model bundle (has ``model_info.json``) and not a trainer archive."""
    try:
        with zipfile.ZipFile(path_zip) as archive:
            names = {Path(name).name for name in archive.namelist()}
    except zipfile.BadZipFile:
        return False
    return "model_info.json" in names and "model_config.json" not in names
