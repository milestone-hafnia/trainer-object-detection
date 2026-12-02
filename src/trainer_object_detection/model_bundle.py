"""Model bundles (``hafnia-model-bundle``) written at the end of training.

A model bundle is a zip with the model files and a ``model_info.json`` describing the model as a
graph of components (preprocessing, network, postprocessing). It is the artifact that crosses from
this trainer to package-openvino, which converts it to OpenVINO and benchmarks it without knowing
anything about RF-DETR or this trainer's archive format.

Two bundles are written per export:

* ``<name>_bundle.zip`` - the **torch** bundle: the trained weights plus the parameters that rebuild
  the RF-DETR module. The full-precision source, re-exportable later at another opset or resolution.
  Loading it needs ``rfdetr`` installed.
* ``<name>_bundle_onnx.zip`` - the **ONNX** bundle, converted from the torch one. Self-contained:
  it loads with only an inference engine, so it is the one that crosses to package-openvino and the
  one a serving path would use.

The bundles are written to the experiment **checkpoints** folder, because the platform offers the
checkpoints of an experiment as the checkpoint of the next one and not its model folder: a bundle
in the model folder can be downloaded but not selected by a package-openvino experiment. They are
copied to the model folder as well, so they are also collected as model artifacts.

Only detection models are supported (``create_rfdetr_detection_bundle`` has no segmentation head
support), so segmentation tasks are skipped with a log message rather than failing the export.
"""

import shutil
from pathlib import Path
from typing import Dict, Optional, Union

from hafnia.dataset.hafnia_dataset_types import TaskInfo
from hafnia.dataset.primitives import Bbox
from hafnia.log import user_logger
from hafnia_model_bundle.core.convert import TARGET_ONNX
from hafnia_model_bundle.exporters.rfdetr_detection import create_rfdetr_detection_bundle

from trainer_object_detection.wrapped_model import InitModelConfig

BUNDLE_TORCH_SUFFIX = "_bundle.zip"
BUNDLE_ONNX_SUFFIX = "_bundle_onnx.zip"


def export_model_bundle(
    model_name: str,
    task: TaskInfo,
    path_weights: Union[str, Path],
    path_output_dir: Union[str, Path],
    path_copy_dir: Optional[Union[str, Path]] = None,
    bundle_name: Optional[str] = None,
    export_onnx: bool = True,
    overwrite: bool = True,
) -> Dict[str, Path]:
    """Write the torch model bundle of a trained RF-DETR checkpoint, and its ONNX conversion.

    Args:
        model_name: RF-DETR model, as in the trainer's model config (e.g. ``RFDETRNano``).
        task: Task of the trained model. Its class names become the bundle's classes, in the
            order of the network's logit columns.
        path_weights: RF-DETR checkpoint (``.pth``) to bundle. The bundle gets a copy holding only
            the weights and plain settings, so it can be read without unpickling objects.
        path_output_dir: Directory the bundles are written to, normally the experiment checkpoints
            folder: the platform offers an experiment's checkpoints as the checkpoint of the next
            one, not its model folder, so a bundle is selectable only from there.
        path_copy_dir: Directory the written bundles are copied to as well, normally the
            experiment model folder, where they are collected as downloadable artifacts.
        bundle_name: Base name of the bundle files. Defaults to the checkpoint's file name, so a
            bundle stays traceable to the checkpoint it came from.
        export_onnx: Also convert the torch bundle to an ONNX bundle.
        overwrite: Replace bundles already at those paths.

    Returns:
        The written bundles by kind (``"torch"`` and, when converted, ``"onnx"``). Empty when the
        task is not detection, which is not an error - see the module docstring. When the ONNX
        conversion fails, the error is logged and only the torch bundle is returned (and copied):
        check for ``"onnx"`` in the result if it is required.

    Raises:
        Whatever building the model or writing the torch bundle raises. Callers that must not fail a
        training run because of an export should use ``try_export_model_bundle``.
    """
    path_weights = Path(path_weights)
    path_output_dir = Path(path_output_dir)
    bundle_name = bundle_name or path_weights.stem

    # The bundle function supports detection only. Gate on the task's primitive rather than the
    # model name, so new segmentation or keypoint models are skipped too.
    if task.primitive is not Bbox:
        user_logger.info(
            f"Skipping the model bundle of '{model_name}': model bundles support detection (Bbox) only, "
            f"and the task '{task.name}' is '{task.primitive.__name__}'."
        )
        return {}

    path_output_dir.mkdir(parents=True, exist_ok=True)
    path_torch_bundle = path_output_dir / f"{bundle_name}{BUNDLE_TORCH_SUFFIX}"

    # Rebuild the model from the checkpoint rather than reusing the trainer's model object: the
    # model used for the post-training benchmark has been through 'optimize_for_inference'
    # (torch.compile), which the ONNX export cannot trace.
    model = InitModelConfig(name=model_name, task=task, model_weight_path=str(path_weights)).get_trainer()

    bundle = create_rfdetr_detection_bundle(
        model,
        model_name=model_name,
        path_weights=path_weights,
        categories=list(task.get_class_names() or []),
        path_bundle=path_torch_bundle,
        name=model_name,
        variant=model_name,
        overwrite=overwrite,
        provenance={"trainer": "trainer-object-detection", "checkpoint": path_weights.name},
    )
    user_logger.info(f"Wrote the torch model bundle to '{path_torch_bundle}'")
    bundles = {"torch": path_torch_bundle}

    if export_onnx:
        path_onnx_bundle = path_output_dir / f"{bundle_name}{BUNDLE_ONNX_SUFFIX}"
        try:
            bundle.convert(TARGET_ONNX, path_onnx_bundle, overwrite=overwrite)
        except Exception as e:  # The torch bundle is already written: keep it, copy it and report it
            path_onnx_bundle.unlink(missing_ok=True)  # No half-written ONNX bundle left behind
            user_logger.error(f"Failed to write the ONNX model bundle: {type(e).__name__}: {e}")
        else:
            user_logger.info(f"Wrote the ONNX model bundle to '{path_onnx_bundle}'")
            bundles["onnx"] = path_onnx_bundle

    if path_copy_dir is not None:
        path_copy_dir = Path(path_copy_dir)
        path_copy_dir.mkdir(parents=True, exist_ok=True)
        for path_bundle in bundles.values():
            shutil.copy2(path_bundle, path_copy_dir / path_bundle.name)
        user_logger.info(f"Copied the model bundles to '{path_copy_dir}'")

    return bundles


def get_model_bundle_versions() -> Dict[str, str]:
    """Versions of the library that writes the bundles and of the bundle format, for the run's configuration."""
    from importlib.metadata import version

    from hafnia_model_bundle.core.model_bundle import MODEL_INFO_FORMAT_VERSION

    return {
        "model_bundle_library_version": version("hafnia-model-bundle"),
        "model_bundle_format_version": MODEL_INFO_FORMAT_VERSION,
    }


def try_get_model_bundle_versions() -> Dict[str, str]:
    """``get_model_bundle_versions`` that logs a failure instead of raising: it is only run metadata."""
    try:
        return get_model_bundle_versions()
    except Exception as e:  # Run metadata must never fail the training run
        user_logger.warning(f"Could not read the model bundle versions: {type(e).__name__}: {e}")
        return {}


def try_export_model_bundle(*args, **kwargs) -> Dict[str, Path]:
    """``export_model_bundle`` that logs a failure instead of raising.

    Used at the end of training: the bundle is a by-product of an expensive run whose checkpoints,
    metrics and archives are already written, so a failing export must not fail the run.
    """
    try:
        return export_model_bundle(*args, **kwargs)
    except Exception as e:  # The export must never fail the training run
        user_logger.error(f"Failed to write the model bundle: {type(e).__name__}: {e}")
        return {}
