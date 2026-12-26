import os
import shutil

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from app.backend.service import load_state_dict, postprocess_output, preprocess_input
from src.training.registry import get_model_spec
from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_transformer import DraftTransformer
from src.ML_training.trainer import TrainerClass
from src.ML_training.utils import MultiTaskLossWrapper, expand_mask
from src.utils.champions_helper import get_num_champions


def test_models_backward_and_multitask_loss_cpu():
    """Verify DraftMLPModel, DraftTransformer, and MultiTaskLossWrapper train step on CPU."""
    num_champs = get_num_champions()
    batch = 4
    X = torch.randn(batch, 10)
    bp = torch.randint(0, num_champs + 1, (batch, 5))
    rp = torch.randint(0, num_champs + 1, (batch, 5))
    bb = torch.randint(0, num_champs + 1, (batch, 5))
    rb = torch.randint(0, num_champs + 1, (batch, 5))
    champ_mask = expand_mask(torch.ones(batch, num_champs, dtype=torch.long))
    b_role_mask = torch.ones(batch, 5, dtype=torch.long)
    r_role_mask = torch.ones(batch, 5, dtype=torch.long)
    step = torch.tensor([2, 7, 13, 18], dtype=torch.long)
    side = torch.tensor([[1], [0], [1], [0]], dtype=torch.long)
    phase = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    y_champ = torch.randint(0, num_champs, (batch,))
    y_role = torch.randint(0, 5, (batch,))
    y_wr = torch.tensor([1.0, 0.0, 1.0, 0.0])

    loss_c_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    loss_r_fn = torch.nn.CrossEntropyLoss()
    loss_w_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    mtl = MultiTaskLossWrapper([-0.8, 0.0, 0.5], requires_grad=True)

    for model in (
        DraftMLPModel(num_champions=num_champs, num_roles=5, mode="learnable"),
        DraftTransformer(num_champions=num_champs, num_roles=5),
    ):
        champ_logits, role_logits, wr_logits = model(
            X, bp, rp, bb, rb, champ_mask, b_role_mask, r_role_mask, step, side, phase
        )
        loss_c = loss_c_fn(champ_logits, y_champ)
        mask = (phase == 1) & (step >= 6)
        loss_r = loss_r_fn(role_logits[mask], y_role[mask])
        raw_wr = loss_w_fn(wr_logits[mask].squeeze(-1), y_wr[mask])
        weights = (step[mask].float() / 19.0).clamp(min=0.25)
        loss_w = (raw_wr * weights).mean()
        total_loss = mtl(loss_c, loss_r, loss_w)
        total_loss.backward()
        assert torch.isfinite(total_loss).item()


def test_group_shuffle_split_prevents_match_leakage():
    """Verify all 20 steps of the same match_id stay in either train or val."""
    match_ids = [f"EUW1_{m}" for m in range(10) for _ in range(20)]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    idx_train, idx_val = next(
        splitter.split(np.arange(len(match_ids)), groups=match_ids)
    )
    train_matches = {match_ids[i] for i in idx_train}
    val_matches = {match_ids[i] for i in idx_val}
    assert train_matches.isdisjoint(val_matches)


def _build_synthetic_game_states(num_matches: int, num_champs: int, embed_dim: int = 8):
    """Create a realistic synthetic game_states.pt dictionary in memory."""
    rows_per_match = 20
    n = num_matches * rows_per_match
    pad_idx = num_champs

    bp = torch.full((n, 5), pad_idx, dtype=torch.long)
    rp = torch.full((n, 5), pad_idx, dtype=torch.long)
    bb = torch.full((n, 5), pad_idx, dtype=torch.long)
    rb = torch.full((n, 5), pad_idx, dtype=torch.long)
    champ_avail = expand_mask(torch.ones((n, num_champs), dtype=torch.long))
    b_roles = torch.ones((n, 5), dtype=torch.long)
    r_roles = torch.ones((n, 5), dtype=torch.long)

    step = torch.zeros(n, dtype=torch.long)
    side = torch.zeros((n, 1), dtype=torch.long)
    phase = torch.zeros(n, dtype=torch.long)
    t_pick = torch.zeros(n, dtype=torch.long)
    t_ban = torch.zeros(n, dtype=torch.long)
    t_role = torch.zeros(n, dtype=torch.long)
    t_wr = torch.zeros(n, dtype=torch.float32)
    is_val = torch.zeros(n, dtype=torch.bool)
    match_ids = []

    # Exact 20-step order: (phase: 0=ban/1=pick, side: 1=blue/0=red)
    sequence = (
        [(0, 1), (0, 0), (0, 1), (0, 0), (0, 1), (0, 0)]
        + [(1, 1), (1, 0), (1, 0), (1, 1), (1, 1), (1, 0)]
        + [(0, 0), (0, 1), (0, 0), (0, 1)]
        + [(1, 0), (1, 1), (1, 1), (1, 0)]
    )

    rng = np.random.default_rng(42)
    for m in range(num_matches):
        blue_win = float(m % 2)
        chosen = rng.choice(num_champs, size=20, replace=False)
        cur_bp = [pad_idx] * 5
        cur_rp = [pad_idx] * 5
        cur_bb = [pad_idx] * 5
        cur_rb = [pad_idx] * 5
        cur_b_roles = [1, 1, 1, 1, 1]
        cur_r_roles = [1, 1, 1, 1, 1]
        avail = np.ones(num_champs, dtype=np.int64)
        b_pick_idx = r_pick_idx = b_ban_idx = r_ban_idx = 0

        for s, (ph, sd) in enumerate(sequence):
            row = m * rows_per_match + s
            match_ids.append(f"SYNTH_{m}")
            is_val[row] = m >= int(num_matches * 0.8)
            bp[row] = torch.tensor(cur_bp)
            rp[row] = torch.tensor(cur_rp)
            bb[row] = torch.tensor(cur_bb)
            rb[row] = torch.tensor(cur_rb)
            champ_avail[row, :num_champs] = torch.tensor(avail)
            b_roles[row] = torch.tensor(cur_b_roles)
            r_roles[row] = torch.tensor(cur_r_roles)
            step[row] = s
            side[row, 0] = sd
            phase[row] = ph
            t_wr[row] = blue_win

            champ = int(chosen[s])
            avail[champ] = 0
            if ph == 0:
                t_ban[row] = champ
                t_pick[row] = 0
                t_role[row] = 0
                if sd == 1:
                    cur_bb[b_ban_idx] = champ
                    b_ban_idx += 1
                else:
                    cur_rb[r_ban_idx] = champ
                    r_ban_idx += 1
            else:
                t_pick[row] = champ
                t_ban[row] = 0
                if sd == 1:
                    role = b_pick_idx
                    t_role[row] = role
                    cur_b_roles[role] = 0
                    cur_bp[b_pick_idx] = champ
                    b_pick_idx += 1
                else:
                    role = r_pick_idx
                    t_role[row] = role
                    cur_r_roles[role] = 0
                    cur_rp[r_pick_idx] = champ
                    r_pick_idx += 1

    return {
        "blue_picks_emb": torch.zeros((n, 5 * embed_dim), dtype=torch.float32),
        "red_picks_emb": torch.zeros((n, 5 * embed_dim), dtype=torch.float32),
        "blue_bans_emb": torch.zeros((n, 5 * embed_dim), dtype=torch.float32),
        "red_bans_emb": torch.zeros((n, 5 * embed_dim), dtype=torch.float32),
        "blue_picks": bp,
        "red_picks": rp,
        "blue_bans": bb,
        "red_bans": rb,
        "champ_availability": champ_avail,
        "blue_roles_available": b_roles,
        "red_roles_available": r_roles,
        "step": step,
        "blue_syn": torch.randn((n, 1), dtype=torch.float32),
        "red_syn": torch.randn((n, 1), dtype=torch.float32),
        "counter": torch.randn((n, 1), dtype=torch.float32),
        "side": side,
        "phase": phase,
        "t_pick": t_pick,
        "t_ban": t_ban,
        "t_role": t_role,
        "t_wr": t_wr,
        "match_ids": match_ids,
        "is_val": is_val,
    }


def test_end_to_end_synthetic_training_and_reload(tmp_path):
    """Run real TrainerClass train+val+checkpoint save+reload on synthetic matches."""
    num_champs = get_num_champions()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_file = "game_states.pt"
    torch.save(_build_synthetic_game_states(20, num_champs), data_dir / data_file)

    exp_name = "pytest_smoke_run"
    try:
        for model_cls, kwargs, subdir in (
            (
                DraftMLPModel,
                {"num_champions": num_champs, "num_roles": 5, "mode": "learnable", "hidden_dim": 64, "num_res_blocks": 1, "embed_size": 16},
                "mlp_ckpt",
            ),
            (
                DraftTransformer,
                {"num_champions": num_champs, "num_roles": 5, "d_model": 32, "nhead": 4, "dim_feedforward": 64, "num_layers": 1},
                "tr_ckpt",
            ),
        ):
            save_dir = tmp_path / subdir
            model = model_cls(**kwargs)
            trainer = TrainerClass(
                model=model,
                data_folder=str(data_dir) + "/",
                data_file=data_file,
                num_epochs=2,
                batch_size=32,
                base_lr=1e-3,
                warmup_steps=[2, 5],
                grads_for_weights=True,
                experiment_name=exp_name,
                patience=2,
                save_dir=str(save_dir),
                load_from_checkpoint=False,
            )
            trainer.train()

            pth_files = [f for f in os.listdir(save_dir) if f.endswith(".pth")]
            assert len(pth_files) == 1

            # Reload checkpoint into a fresh model and run inference via DraftEngine/registry
            fresh_model = model_cls(**kwargs)
            loaded = load_state_dict(
                fresh_model, str(save_dir / pth_files[0]), device="cpu"
            )
            assert loaded is True
            fresh_model.eval()

            class DummyState:
                current_blue_picks = ["59", "61"]
                current_blue_bans = ["134", "141", "64"]
                current_red_picks = ["112"]
                current_red_bans = ["78", "236", "526"]
                blue_roles_available = [1, 0, 0, 1, 1]
                red_roles_available = [1, 1, 0, 1, 1]
                step = 9
                next_phase = 1
                next_side = 1

            tensors, id2idx = preprocess_input(DummyState(), device="cpu")
            spec_key = "mlp" if isinstance(fresh_model, DraftMLPModel) else "transformer"
            c_logits, r_logits, w_logits = get_model_spec(spec_key).api_predict(fresh_model, tensors)
            res = postprocess_output(
                c_logits, r_logits, w_logits, id2idx, weights_loaded=True, next_side=1
            )
            assert len(res["top_champions"]) == 10
            assert 0.0 <= res["blue_winrate"] <= 1.0
    finally:
        runs_dir = os.path.join("runs", exp_name)
        if os.path.exists(runs_dir):
            shutil.rmtree(runs_dir)
