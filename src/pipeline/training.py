import os
import shutil

from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_transformer import DraftTransformer
from src.ML_training.trainer import TrainerClass
from src.ML_training.utils import preprocess_and_save
from src.utils.champions_helper import get_num_champions
from src.utils.constants import MLP_CHECKPOINTS, TRANSFORMER_CHECKPOINTS
from src.utils.logger_config import get_logger

logger = get_logger("training", "training.log")


def _export_best_backend_model(ckpt_dir: str, model_choice: str) -> None:
    """Copy the latest/best checkpoint to app/backend/models/{model_choice}_model.pth."""
    if not os.path.isdir(ckpt_dir):
        return
    pth_files = [
        os.path.join(ckpt_dir, f)
        for f in os.listdir(ckpt_dir)
        if f.endswith(".pth")
    ]
    if not pth_files:
        return
    best_ckpt = max(pth_files, key=os.path.getmtime)
    backend_dir = "./app/backend/models"
    os.makedirs(backend_dir, exist_ok=True)
    target = os.path.join(backend_dir, f"{model_choice}_model.pth")
    shutil.copy2(best_ckpt, target)
    logger.info(f"Exported best {model_choice} checkpoint ({best_ckpt}) -> {target}")


def run_training(
    matches_states,
    rebuild: bool = True,
    model_choice: str = "v3",
    load_from_checkpoint: bool = False,
    use_unified: bool = True,
):
    """Prepare models and run training pipelines.

    When `use_unified=True` (default) and `data/v3/{matches_v3,priors_v3}.pt` exist,
    routes every model (`v3`, `graphnet`, `transformer`, `mlp`, or any registered model)
    through the single `UnifiedTrainer`. Set `use_unified=False` for legacy pipelines.
    """
    v3_ready = os.path.exists("data/v3/matches_v3.pt") and os.path.exists(
        "data/v3/priors_v3.pt"
    )
    if use_unified and v3_ready:
        from src.training.registry import list_models
        from src.training.trainer import UnifiedTrainer

        if model_choice in list_models():
            logger.info("Routing '%s' through UnifiedTrainer", model_choice)
            trainer = UnifiedTrainer(model_choice, export_backend=True)
            trainer.train()
            return

    if model_choice == "graphnet":
        from src.ML_training.train_graph_net import train_graph_net

        train_graph_net(rebuild_cache=rebuild)
        return

    preprocess_and_save(matches_states, rebuild=rebuild)
    num_champions = get_num_champions()
    logger.info(f"Training {model_choice} with num_champions={num_champions}")

    if model_choice == "mlp":
        mlp_model = DraftMLPModel(
            num_champions=num_champions,
            num_roles=5,
            mode="learnable",
            embed_size=128,
            hidden_dim=512,
            num_res_blocks=4,
            dropout=0.4,
        )

        mlp_trainer = TrainerClass(
            model=mlp_model,
            batch_size=512,
            num_epochs=25,
            base_lr=3e-4,
            weight_decay=2.5e-2,
            loss_weights_init=[-0.7, 0.0, 0.4],
            experiment_name="draft_MLP_v10",
            patience=6,
            save_dir=MLP_CHECKPOINTS,
            load_from_checkpoint=load_from_checkpoint,
        )

        mlp_trainer.train()
        _export_best_backend_model(MLP_CHECKPOINTS, "mlp")
        return

    # default: transformer
    transformer_model = DraftTransformer(
        num_champions=num_champions,
        num_roles=5,
        dim_feedforward=768,
        nhead=8,
        d_model=256,
        num_layers=4,
        dropout=0.25,
    )

    transformer_trainer = TrainerClass(
        model=transformer_model,
        batch_size=512,
        num_epochs=25,
        base_lr=3e-4,
        weight_decay=1.5e-2,
        loss_weights_init=[-0.7, 0.0, 0.4],
        grads_for_weights=True,
        experiment_name="draft_transformer_v3",
        patience=6,
        save_dir=TRANSFORMER_CHECKPOINTS,
        load_from_checkpoint=load_from_checkpoint,
    )

    transformer_trainer.train()
    _export_best_backend_model(TRANSFORMER_CHECKPOINTS, "transformer")
