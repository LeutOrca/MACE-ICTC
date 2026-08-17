import torch

from mace_ictc.cli.train import _override_args_from_checkpoint, build_arg_parser


def test_checkpoint_override_uses_equivariant_channel_width_not_embedding_dim(tmp_path):
    checkpoint = tmp_path / "checkpoint.pth"
    torch.save(
        {
            "model_hyperparameters": {
                "embedding_dim": 16,
                "irreps_output_conv_channels": 128,
                "max_radius": 3.0,
                "num_interaction": 2,
                "save_contraction_order": 3,
            }
        },
        checkpoint,
    )
    args = build_arg_parser().parse_args(
        ["--data-dir", str(tmp_path), "--resume-checkpoint", str(checkpoint)]
    )
    _override_args_from_checkpoint(args)
    assert args.channels == 128
    assert args.max_radius == 3.0
