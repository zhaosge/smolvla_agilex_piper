from copy import deepcopy
from pathlib import Path
import gc

try:
    import accelerate.utils.memory as _accelerate_memory

    if not hasattr(_accelerate_memory, "clear_device_cache"):
        def _clear_device_cache(garbage_collection=False):
            if garbage_collection:
                gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _accelerate_memory.clear_device_cache = _clear_device_cache
except Exception:
    pass

from config_sem_robotwin import (
    build_dataset,
    build_optimizer,
    build_processor,
    build_transforms,
    config as _base_config,
)


def _resolve_dual_piper_urdf():
    local_root = Path(__file__).resolve().parent
    candidates = [
        local_root / "assets" / "piper_description" / "urdf" / "dual_piper.urdf",
        Path("/home/ccc/piper_ros/src/piper_description/urdf/dual_piper.urdf"),
        Path(
            "/home/ccc/piper_ros/install/piper_description/share/"
            "piper_description/urdf/dual_piper.urdf"
        ),
        Path(
            "/home/ccc/piper_ros/src/install/dual_piper/share/"
            "dual_piper/urdf/dual_piper.urdf"
        ),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "./urdf/piper_description_dualarm.urdf"


config = deepcopy(_base_config)
config.update(
    urdf=_resolve_dual_piper_urdf(),
    img_channel_flip=True,
    scale_shift=[
        [1.478021398, 0.10237011399999996],
        [1.453678296, 1.4043815520000003],
        [1.553963852, -1.5014923],
        [1.86969153, -0.0010728060000000372],
        [1.3381379620000002, -0.012585846000000012],
        [3.086157592, -0.06803160000000008],
        [0.03857, 0.036329999999999994],
        [1.478021398, 0.10237011399999996],
        [1.453678296, 1.4043815520000003],
        [1.553963852, -1.5014923],
        [1.86969153, -0.0010728060000000372],
        [1.3381379620000002, -0.012585846000000012],
        [3.086157592, -0.06803160000000008],
        [0.03857, 0.036329999999999994],
    ],
    T_base2world=[
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1.0],
    ],
    kinematics_config=dict(
        left_arm_joint_id=list(range(6)),
        right_arm_joint_id=list(range(8, 14)),
        left_arm_link_keys=[
            "fl_link1",
            "fl_link2",
            "fl_link3",
            "fl_link4",
            "fl_link5",
            "fl_link6",
        ],
        right_arm_link_keys=[
            "fr_link1",
            "fr_link2",
            "fr_link3",
            "fr_link4",
            "fr_link5",
            "fr_link6",
        ],
        left_finger_keys=["fl_link7", "fl_link8"],
        right_finger_keys=["fr_link7", "fr_link8"],
    ),
    task_names=["stack_bowls_three"],
)


def build_model(config):
    import numpy as np
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from diffusers.schedulers.scheduling_dpmsolver_multistep import (
        DPMSolverMultistepScheduler,
    )
    from torch import nn

    from robo_orchard_lab.models.bip3d.bert import BertModel
    from robo_orchard_lab.models.bip3d.feature_enhancer import (
        TextImageDeformable2DEnhancer,
    )
    from robo_orchard_lab.models.bip3d.spatial_enhancer import (
        BatchDepthProbGTGenerator,
        DepthFusionSpatialEnhancer,
    )
    from robo_orchard_lab.models.bip3d.structure import BIP3D, BIP3DConfig
    from robo_orchard_lab.models.layers.data_preprocessors import (
        BaseDataPreprocessor,
    )
    from robo_orchard_lab.models.layers.transformer_layers import FFN
    from robo_orchard_lab.models.modules.channel_mapper import ChannelMapper
    from robo_orchard_lab.models.modules.resnet import ResNet
    from robo_orchard_lab.models.modules.swin_transformer import (
        SwinTransformer,
    )
    from robo_orchard_lab.models.sem_modules import (
        AdaRMSNorm,
        JointGraphAttention,
        RotaryAttention,
        SEMActionDecoder,
        SEMRobotStateEncoder,
        UpsampleHead,
    )

    embed_dims = config["embed_dims"]
    decoder_norm = nn.RMSNorm
    multi_task = config["multi_task"]

    state_loss_weights = [1, 1, 1, 1, 0.1, 0.1, 0.1, 0.1]
    state_dims = len(state_loss_weights)
    ee_state_loss_weights = np.array([[1, 2, 2, 2, 0.2, 0.2, 0.2, 0.2]])
    joint_state_loss_weights = np.array([state_loss_weights] * 6)
    state_loss_weights = np.concatenate(
        [
            joint_state_loss_weights,
            ee_state_loss_weights,
            joint_state_loss_weights,
            ee_state_loss_weights,
        ],
        axis=0,
    )
    state_loss_weights = state_loss_weights.tolist()

    num_chunk = config["pred_steps"] // config["chunk_size"]
    upsample_sizes = []
    head_dims = []
    dim = embed_dims
    while num_chunk < config["pred_steps"]:
        num_chunk *= 2
        dim //= 2
        upsample_sizes.append(min(num_chunk, config["pred_steps"]))
        if num_chunk >= config["pred_steps"]:
            head_dims.append(state_dims)
        else:
            head_dims.append(dim)

    if multi_task:
        num_feature_levels = 4
        depth_gt_stride = (8, 16, 32, 64)
    else:
        num_feature_levels = 3
        depth_gt_stride = (8, 16, 32)

    model = BIP3D(
        cfg=BIP3DConfig(
            data_preprocessor=dict(
                type=BaseDataPreprocessor,
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                channel_flip=False,
                # Old piper depth checkpoints expect 4 camera depth maps as
                # the channel dimension, not a per-camera singleton channel.
                unsqueeze_depth_channel=False,
                batch_transforms=[
                    dict(
                        type=BatchDepthProbGTGenerator,
                        min_depth=config["min_depth"],
                        max_depth=config["max_depth"],
                        num_depth=config["num_depth"],
                        origin_stride=2,
                        valid_threshold=0.5,
                        stride=depth_gt_stride,
                    ),
                ],
            ),
            embed_dims=embed_dims,
            backbone=dict(
                type=SwinTransformer,
                embed_dims=96,
                depths=[2, 2, 6, 2],
                num_heads=[3, 6, 12, 24],
                window_size=7,
                mlp_ratio=4,
                qkv_bias=True,
                qk_scale=None,
                drop_rate=0.0,
                attn_drop_rate=0.0,
                out_indices=(1, 2, 3),
                with_cp=True,
                convert_weights=False,
            ),
            neck=dict(
                type=ChannelMapper,
                in_channels=[192, 384, 768],
                kernel_size=1,
                out_channels=embed_dims,
                act_cfg=None,
                bias=True,
                norm_cfg=dict(type=nn.GroupNorm, num_groups=32),
                num_outs=num_feature_levels,
            ),
            backbone_3d=(
                dict(
                    type=ResNet,
                    depth=34,
                    in_channels=4,
                    base_channels=32,
                    num_stages=4,
                    out_indices=(1, 2, 3),
                    bn_eval=True,
                    with_cp=True,
                    style="pytorch",
                )
                if config.get("with_depth")
                else None
            ),
            neck_3d=(
                dict(
                    type=ChannelMapper,
                    in_channels=[64, 128, 256],
                    kernel_size=1,
                    out_channels=32,
                    act_cfg=None,
                    bias=True,
                    norm_cfg=dict(type=nn.GroupNorm, num_groups=4),
                    num_outs=num_feature_levels,
                )
                if config.get("with_depth")
                else None
            ),
            text_encoder=(
                dict(
                    type=BertModel,
                    special_tokens_list=["[CLS]", "[SEP]"],
                    name=config["bert_checkpoint"],
                    pad_to_max=False,
                    use_sub_sentence_represent=True,
                    add_pooling_layer=False,
                    max_tokens=768,
                    use_checkpoint=True,
                    return_tokenized=True,
                )
                if multi_task
                else None
            ),
            feature_enhancer=(
                dict(
                    type=TextImageDeformable2DEnhancer,
                    embed_dims=embed_dims,
                    num_layers=6,
                    text_img_attn_block=dict(
                        v_dim=embed_dims,
                        l_dim=embed_dims,
                        embed_dim=1024,
                        num_heads=4,
                        init_values=1e-4,
                    ),
                    img_attn_block=dict(
                        self_attn_cfg=dict(
                            embed_dims=embed_dims,
                            num_levels=num_feature_levels,
                            im2col_step=1,
                        ),
                        ffn_cfg=dict(
                            embed_dims=embed_dims,
                            feedforward_channels=2048,
                            ffn_drop=0.0,
                        ),
                    ),
                    text_attn_block=dict(
                        self_attn_cfg=dict(
                            num_heads=4,
                            embed_dims=embed_dims,
                        ),
                        ffn_cfg=dict(
                            embed_dims=embed_dims,
                            feedforward_channels=1024,
                            ffn_drop=0.0,
                        ),
                    ),
                    num_feature_levels=4,
                    positional_encoding=dict(
                        num_feats=embed_dims // 2,
                        normalize=True,
                        offset=0.0,
                        temperature=20,
                    ),
                )
                if multi_task
                else None
            ),
            spatial_enhancer=dict(
                type=DepthFusionSpatialEnhancer,
                embed_dims=embed_dims,
                feature_3d_dim=32,
                num_depth_layers=2,
                min_depth=config.get("min_depth", 0.25),
                max_depth=config.get("max_depth", 10),
                num_depth=config.get("num_depth", 64),
                with_feature_3d=config.get("with_depth"),
                loss_depth_weight=1.0 if config.get("with_depth_loss") else -1,
            ),
            decoder=dict(
                type=SEMActionDecoder,
                img_cross_attn=dict(
                    type=RotaryAttention,
                    embed_dims=embed_dims,
                    num_heads=8,
                    max_position_embeddings=32,
                ),
                norm_layer=dict(
                    type=decoder_norm,
                    normalized_shape=embed_dims,
                ),
                ffn=dict(
                    type=FFN,
                    embed_dims=embed_dims,
                    feedforward_channels=2048,
                    act_cfg=dict(type=nn.SiLU, inplace=True),
                ),
                head=dict(
                    type=UpsampleHead,
                    upsample_sizes=upsample_sizes,
                    input_dim=embed_dims,
                    dims=head_dims,
                    norm=dict(type=decoder_norm, normalized_shape=embed_dims),
                    act=dict(type=nn.SiLU, inplace=True),
                    norm_act_idx=[0, 1, 2],
                ),
                training_noise_scheduler=dict(
                    type=DDPMScheduler,
                    num_train_timesteps=1000,
                    beta_schedule="squaredcos_cap_v2",
                    prediction_type="sample",
                    clip_sample=False,
                ),
                test_noise_scheduler=dict(
                    type=DPMSolverMultistepScheduler,
                    num_train_timesteps=1000,
                    beta_schedule="squaredcos_cap_v2",
                    prediction_type="sample",
                ),
                num_inference_timesteps=10,
                joint_self_attn=dict(
                    type=JointGraphAttention,
                    embed_dims=embed_dims,
                    num_heads=8,
                ),
                temp_cross_attn=dict(
                    type=RotaryAttention,
                    embed_dims=embed_dims,
                    num_heads=8,
                    max_position_embeddings=32,
                ),
                text_cross_attn=dict(
                    type=RotaryAttention,
                    embed_dims=embed_dims,
                    num_heads=8,
                    max_position_embeddings=256,
                ),
                pred_steps=config["pred_steps"],
                timestep_norm_layer=dict(
                    type=AdaRMSNorm,
                    normalized_shape=embed_dims,
                    condition_dims=256,
                    zero=True,
                ),
                operation_order=[
                    "t_norm",
                    "joint_self_attn",
                    "gate_msa",
                    "norm",
                    "temp_cross_attn",
                    "norm",
                    "img_cross_attn",
                    "norm",
                    *(
                        [None, None]
                        if not multi_task
                        else ["text_cross_attn", "norm"]
                    ),
                    "scale_shift",
                    "ffn",
                    "gate_mlp",
                ]
                * 6,
                feature_level=[1, 2],
                act_cfg=dict(type=nn.SiLU, inplace=True),
                robot_encoder=dict(
                    type=SEMRobotStateEncoder,
                    embed_dims=embed_dims,
                    chunk_size=min(8, config["hist_steps"]),
                    joint_self_attn=dict(
                        type=JointGraphAttention,
                        embed_dims=embed_dims,
                        num_heads=8,
                    ),
                    norm_layer=dict(
                        type=decoder_norm,
                        normalized_shape=embed_dims,
                    ),
                    ffn=dict(
                        type=FFN,
                        embed_dims=embed_dims,
                        feedforward_channels=2048,
                        act_cfg=dict(type=nn.SiLU, inplace=True),
                    ),
                    temp_self_attn=dict(
                        type=RotaryAttention,
                        embed_dims=embed_dims,
                        num_heads=8,
                        max_position_embeddings=32,
                    ),
                    act_cfg=dict(type=nn.SiLU, inplace=True),
                    operation_order=[
                        "norm",
                        "joint_self_attn",
                        None,
                        None,
                        "norm",
                        "ffn",
                    ]
                    * 4
                    + ["norm"],
                    state_dims=state_dims,
                ),
                state_loss_weights=state_loss_weights,
                fk_loss_weight=state_loss_weights,
                state_dims=state_dims,
            ),
        )
    )
    return model
