from pathlib import Path
from typing import Annotated, Optional, Type

import polars as pl
import torch
from cyclopts import App, Parameter
from hafnia import utils as hafnia_utils
from hafnia.dataset.benchmark.benchmark import metric_calculations, run_inference_on_dataset
from hafnia.dataset.dataset_names import SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.hafnia_dataset_types import TaskInfo
from hafnia.dataset.primitives import Primitive
from hafnia.experiment import HafniaLogger
from hafnia.experiment.command_builder import auto_save_command_builder_schema
from hafnia.log import user_logger
from rfdetr import detr

import trainer_object_detection.wrapped_model
from trainer_object_detection import utils
from trainer_object_detection.model_bundle import try_export_model_bundle, try_get_model_bundle_versions
from trainer_object_detection.wrapped_model import InferenceConfig, InitModelConfig, WrappedModel

detr = utils.patch_to_support_experiment_tracker_with_hafnia(detr)

app = App(name="train", help="PyTorch Training")

MODEL_NAME_OPTIONS = [f"pretrained_models/{d.name}.zip" for d in trainer_object_detection.wrapped_model.MODEL_OPTIONS]

DEFAULT_INFERENCE_MODEL = "checkpoint_best_ema"
INFERENCE_MODEL_OPTIONS = [DEFAULT_INFERENCE_MODEL, "checkpoint_best_regular", "checkpoint_best_total"]


@app.default
def main(
    project_name: Annotated[str, Parameter(help="Project name for the experiment")] = "Trainer RF-DETR",
    model_path: Annotated[
        str,
        Parameter(
            help=(
                "Path to a compressed (zip) pretrained model used as the training starting point. "
                f"Options: {MODEL_NAME_OPTIONS}. Note: this is ignored when a checkpoint is available "
                "(e.g. a checkpoint selected for the experiment on the Hafnia platform) - training "
                "resumes from the checkpoint instead (and '--pretrained' is forced to True)."
            )
        ),
    ] = "./pretrained_models/RFDETRNano.zip",
    pretrained: Annotated[bool, Parameter(help="Initialize the model from pretrained weights")] = True,
    epochs: Annotated[int, Parameter(help="Number of epochs to train")] = 10,
    batch_size: Annotated[int, Parameter(help="Batch size for training")] = 8,
    num_workers: Annotated[
        int,
        Parameter(help="Number of dataloader worker processes used during training (0 loads data in the main process)"),
    ] = 2,
    grad_accumulation_steps: Annotated[
        int,
        Parameter(
            help="Number of gradient accumulation steps (effective batch size = batch_size * grad_accumulation_steps)"
        ),
    ] = 1,
    learning_rate: Annotated[float, Parameter(help="Learning rate for the optimizer")] = 0.001,
    resolution: Annotated[
        Optional[int],
        Parameter(help="Input resolution (square side in pixels). Defaults to each model's built-in value."),
    ] = None,
    task_name: Annotated[
        Optional[str],
        Parameter(
            help=(
                "Dataset task name used for training. Only required when the dataset has multiple tasks "
                "matching the model primitive."
            )
        ),
    ] = None,
    samples: Annotated[
        Optional[int],
        Parameter(help="Number of samples to use for training (omit to use all samples). Use for testing purposes."),
    ] = None,
    stop_early: Annotated[
        bool,
        Parameter(
            help=(
                "Exit before training starts. Can be used to avoid long training times when smoke-testing the pipeline."
            )
        ),
    ] = False,
    inference_model_name: Annotated[
        str,
        Parameter(
            help=(
                f"Checkpoint used for the post-training benchmark on the test split. Options: {INFERENCE_MODEL_OPTIONS}"
            )
        ),
    ] = DEFAULT_INFERENCE_MODEL,
    inference_config: Annotated[
        Optional[InferenceConfig], Parameter(help="Inference configuration used for the post-training benchmark")
    ] = None,
    export_bundle: Annotated[
        bool,
        Parameter(
            help=(
                "Write a model bundle (hafnia-model-bundle) of the selected checkpoint to the checkpoints "
                "folder, as a torch bundle and its ONNX conversion, so a package-openvino experiment can "
                "select it. Detection models only."
            )
        ),
    ] = True,
    bundle_to_model_folder: Annotated[
        bool,
        Parameter(help="Also copy the model bundles to the model folder, where they are downloadable artifacts"),
    ] = True,
):
    """Train an RF-DETR object detection model on a Hafnia dataset.

    Loads the dataset (the hidden dataset when running on the Hafnia platform, otherwise the
    small public sample dataset is used when executing locally), initializes an RF-DETR model from
    the compressed model archive pointed to by ``model_path`` (optionally with pretrained weights), converts the
    train/val splits to COCO format and runs RF-DETR training.

    After training, every ``checkpoint_*.pth`` produced by RF-DETR is repackaged as a
    standalone compressed Hafnia model archive (weights + serialized model config bundled into a
    single ``.zip``) under the experiment model and checkpoints folders. The checkpoint selected
    by ``inference_model_name`` is then
    loaded as a ``WrappedModel``, optimized for inference (e.g. ``torch.compile`` when enabled
    via ``inference_config``) and run on the held-out test split. Predictions are written to
    the experiment artifacts folder. When the test split has ground-truth annotations, detection
    metrics are computed via ``metric_calculations`` and logged through ``HafniaLogger``; if no
    ground truth is present the metric step is skipped with a warning.

    Unless ``export_bundle`` is disabled, a model bundle of that same checkpoint is also written to
    the checkpoints folder, as a torch bundle and its ONNX conversion (see
    ``trainer_object_detection.model_bundle``), and copied to the model folder unless
    ``bundle_to_model_folder`` is disabled. The checkpoints folder is what the platform offers as the
    checkpoint of a following experiment, so that is where a ``package-openvino`` run can select the
    bundle from. The export is non-fatal and detection only.
    """
    inference_config = inference_config or InferenceConfig()
    # Check cuda availability
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        print("CUDA is available. Training on GPU.")
    else:
        print("CUDA is not available. Training on CPU.")

    logger = HafniaLogger(project_name=project_name)

    if hafnia_utils.is_hafnia_cloud_job():  # For hafnia cloud execution
        path_dataset = hafnia_utils.get_dataset_path_in_hafnia_cloud()  # The path to hidden dataset
        dataset = HafniaDataset.from_path(path_dataset)
    else:
        dataset = HafniaDataset.from_name("midwest-vehicle-detection", version="1.0.0")

    if samples is not None:
        dataset = dataset.select_samples(n_samples=samples)

    checkpoint_model_path = utils.get_checkpoint_if_available(logger)
    if checkpoint_model_path is not None:
        user_logger.info(f"Using checkpoint '{checkpoint_model_path.name}' as pretrained model")
        model_path = checkpoint_model_path.as_posix()
        # Resuming from a checkpoint always uses its weights, regardless of the '--pretrained' flag.
        pretrained = True

    model_config = InitModelConfig.load_model(model_path, use_weights=pretrained)
    model_primitive = model_config.task.primitive

    model_trainer = model_config.get_trainer()
    configuration = {
        "model": model_path,
        "pretrained": pretrained,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "grad_accumulation_steps": grad_accumulation_steps,
        "learning_rate": learning_rate,
        "resolution": resolution,
        "dataset": dataset.info.dataset_name,
        "has_cuda": has_cuda,
    }

    if has_cuda:
        configuration["device"] = "cuda"
        configuration["num_gpus"] = torch.cuda.device_count()
        configuration["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]

    logger.log_configuration(configuration)

    task_info = get_dataset_task_from_model_primitive(dataset, model_primitive, task_name)

    dataset_test = dataset.create_split_dataset(split_name=SplitName.TEST)
    dataset_train_val = dataset.create_split_dataset(split_name=[SplitName.TRAIN, SplitName.VAL])
    dataset_train_val = remove_images_with_no_bboxes(dataset_train_val, model_primitive=model_primitive)

    # Convert dataset to COCO format for training
    dataset_name = dataset_train_val.info.dataset_name
    dataset_path = Path(".data") / f"format_coco_roboflow_{dataset_name}"
    dataset_train_val.to_coco_format(dataset_path, task_name=task_info.name, storage_mode="symlink")
    path_experiment = logger._local_experiment_path
    path_experiment.mkdir(parents=True, exist_ok=True)

    if stop_early:
        user_logger.info("Early stopping before training was activated with '--stop_early' flag.")
        return None

    model_trainer.train(
        dataset_dir=dataset_path.as_posix(),
        epochs=epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        lr=learning_rate,
        grad_accum_steps=grad_accumulation_steps,
        output_dir=path_experiment.as_posix(),
        resolution=resolution,
    )

    model_folder_path = logger.path_model()
    # Repackage each final checkpoint as a single compressed model archive in the model folder
    # (e.g. "checkpoint_best_regular.zip" and "checkpoint_best_total.zip").
    final_models = list(path_experiment.glob("checkpoint_*.pth"))
    model_path = {}
    for checkpoint_path in final_models:
        model_name = checkpoint_path.stem  # e.g. "checkpoint_best_regular"
        model_checkpoint_path = model_folder_path / f"{model_name}.zip"
        model_config = InitModelConfig(name=model_config.name, task=task_info, model_weight_path=str(checkpoint_path))
        model_config.save_model(model_checkpoint_path)
        model_path[model_name] = model_checkpoint_path

    checkpoints_folder_path = logger.path_model_checkpoints()
    checkpoint_model_paths = final_models  # For now we simply add final models as checkpoints
    for ckpt_path in checkpoint_model_paths:
        model_config = InitModelConfig(name=model_config.name, task=task_info, model_weight_path=str(ckpt_path))
        model_config.save_model(checkpoints_folder_path / f"{ckpt_path.stem}.zip")

    # Model bundle of the checkpoint used for the benchmark below. Written before the benchmark so it is
    # produced for datasets without ground truth too, and non-fatally so an export cannot fail a finished run.
    bundle_exported = False
    bundles = {}
    if export_bundle:
        path_bundle_checkpoint = path_experiment / f"{inference_model_name}.pth"
        if path_bundle_checkpoint.exists():
            bundles = try_export_model_bundle(
                model_name=model_config.name,
                task=task_info,
                path_weights=path_bundle_checkpoint,
                path_output_dir=checkpoints_folder_path,
                path_copy_dir=model_folder_path if bundle_to_model_folder else None,
            )
            bundle_exported = len(bundles) > 0
        else:
            user_logger.warning(
                f"No checkpoint '{path_bundle_checkpoint.name}' to write a model bundle from. "
                f"Available: {[p.name for p in final_models]}"
            )
        # Queryable record of whether a bundle was written (the run stays green when the export fails).
        logger.log_configuration(
            {
                "bundle_exported": int(bundle_exported),
                "bundle_onnx_exported": int("onnx" in bundles),
                **try_get_model_bundle_versions(),
            },
        )

    #### 'TEST' split inference/benchmarking ####
    inference_model = WrappedModel.load_model(model_path[inference_model_name], inference_config=inference_config)
    inference_model.optimize_for_inference()

    dataset_with_predictions = run_inference_on_dataset(dataset=dataset_test, model=inference_model)

    no_gt_data = dataset_test.samples.select(pl.col(task_info.primitive.column_name()).list.len()).sum().item() == 0
    if no_gt_data:  # Skip metric calculation for test sets without ground-truth annotations
        user_logger.warning("No ground-truth annotations found in the test set. Skipping metric calculation.")
        return logger

    metrics = metric_calculations(prediction_dataset=dataset_with_predictions)
    for metric_name, metric_value in metrics.items():
        logger.log_metric(metric_name, metric_value, step=0)

    return logger


def remove_images_with_no_bboxes(dataset: HafniaDataset, model_primitive: Type[Primitive]) -> HafniaDataset:
    if not dataset.has_primitive(model_primitive):
        raise ValueError("Dataset does not contain bounding box information.")

    filter_column_name = model_primitive.column_name()
    samples_with_bboxes = dataset.samples.filter(pl.col(filter_column_name).list.len() > 0)
    dataset = dataset.update_samples(samples_with_bboxes)
    return dataset


def get_dataset_task_from_model_primitive(
    dataset: HafniaDataset,
    model_primitive: Type[Primitive],
    task_name: Optional[str] = None,
) -> TaskInfo:
    """Select the dataset task that matches the model primitive type."""

    # Get dataset tasks matching the model primitive
    matching_tasks = dataset.info.get_tasks_by_primitive(model_primitive)
    if len(matching_tasks) == 1:
        matching_task = matching_tasks[0]
        return matching_task

    if len(matching_tasks) == 0:
        available_primitives = [str(t.primitive.__name__) for t in dataset.info.tasks]
        raise ValueError(
            f"The selected model requires the dataset to have '{model_primitive}' annotations. "
            f"However, the dataset only contains the following primitives: {available_primitives}"
        )

    if task_name is None:
        matching_task_names = [t.name for t in matching_tasks]
        raise ValueError(
            f"The dataset contains multiple tasks with the required primitive '{model_primitive}'. "
            f"Please specify which task to use with the '--task_name' flag. "
            f"Matching tasks: {matching_task_names}"
        )

    model_task_info = dataset.info.get_task_by_name(task_name)

    if model_task_info.primitive != model_primitive:
        raise ValueError(f"The specified task '{task_name}' does not have the required primitive '{model_primitive}'.")

    return model_task_info


if __name__ == "__main__":
    # Creates launch schema file for the CLI function 'main'
    path_launch_schema = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL, order=0)
    user_logger.info(f"Launch schema saved to: {path_launch_schema}")

    app()
