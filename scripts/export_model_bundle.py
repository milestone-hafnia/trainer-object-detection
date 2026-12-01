from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter
from hafnia.experiment import HafniaLogger
from hafnia.experiment.command_builder import auto_save_command_builder_schema
from hafnia.log import user_logger

from trainer_object_detection import utils
from trainer_object_detection.model_bundle import export_model_bundle
from trainer_object_detection.wrapped_model import InitModelConfig

app = App(name="export_model_bundle", help="Export an RF-DETR model archive as a model bundle")

""" Model bundle export examples
# Export the default pretrained model as a torch bundle and its ONNX conversion
python scripts/export_model_bundle.py

# Export a trained checkpoint, torch bundle only
python scripts/export_model_bundle.py --model-path ./local_stuff/checkpoint_best_ema.zip --no-export-onnx
"""


@app.default
def main(
    model_path: Annotated[
        str,
        Parameter(
            help=(
                "Path to the model archive (.zip) to export. Note: this is ignored when a checkpoint "
                "is available (e.g. a checkpoint selected for the experiment on the Hafnia platform) - "
                "the checkpoint is exported instead of this model."
            )
        ),
    ] = "./pretrained_models/RFDETRNano.zip",
    export_onnx: Annotated[
        bool,
        Parameter(help="Also convert the torch bundle to an ONNX bundle, the format that package-openvino reads"),
    ] = True,
    bundle_to_model_folder: Annotated[
        bool,
        Parameter(help="Also copy the model bundles to the model folder, where they are downloadable artifacts"),
    ] = True,
):
    """Export an RF-DETR model archive as a model bundle (``hafnia-model-bundle``).

    Writes the torch bundle (the trained weights plus the parameters that rebuild the RF-DETR
    module) and, unless ``export_onnx`` is disabled, its ONNX conversion to the experiment
    checkpoints folder, which is what the platform offers as the checkpoint of a following
    experiment, so a ``package-openvino`` run can select the bundle there. Unless
    ``bundle_to_model_folder`` is disabled they are copied to the model folder too, where they are
    collected as model artifacts. The ONNX bundle is self-contained and is the one package-openvino
    converts to OpenVINO and benchmarks.

    ``scripts/train.py`` writes the same bundles for the checkpoint it benchmarks; this script
    exports a bundle of an archive on its own, e.g. of a checkpoint selected on the platform.

    Segmentation models are skipped with a log message: model bundles support detection only.
    """
    logger = HafniaLogger(project_name="Export RF-DETR model bundle")

    # Prefer a user-selected checkpoint over the configured model when one is available.
    checkpoint_model_path = utils.get_checkpoint_if_available(logger)
    if checkpoint_model_path is not None:
        user_logger.warning(
            f"Ignoring --model-path '{model_path}': using the checkpoint '{checkpoint_model_path.name}' "
            "found in the checkpoints folder instead."
        )
        model_path = checkpoint_model_path.as_posix()

    model_config = InitModelConfig.load_model(model_path, use_weights=True)
    if model_config.model_weight_path is None:
        raise ValueError(f"Model archive '{model_path}' has no weights to write a model bundle from.")

    logger.log_configuration(
        {
            "model_filename": Path(model_path).name,
            "model": model_config.name,
            "export_onnx": export_onnx,
            "bundle_to_model_folder": bundle_to_model_folder,
        }
    )

    bundles = export_model_bundle(
        model_name=model_config.name,
        task=model_config.task,
        path_weights=model_config.model_weight_path,
        path_output_dir=logger.path_model_checkpoints(),
        path_copy_dir=logger.path_model() if bundle_to_model_folder else None,
        bundle_name=Path(model_path).stem,
        export_onnx=export_onnx,
    )
    if export_onnx and bundles and "onnx" not in bundles:
        # The torch bundle was written and copied, but the user asked for the ONNX one too
        raise RuntimeError("The ONNX model bundle could not be written (see the log above); only the torch bundle was.")

    return logger


if __name__ == "__main__":
    path_launch_schema = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL)
    user_logger.info(f"Launch schema saved to: {path_launch_schema}")

    app()
