from utils.config import Config


class CPS3DConfig(Config):
    dataset = "CPS3D-Seg"
    num_classes = 2
    dataset_task = "cloud_segmentation"
    input_threads = 4

    architecture = [
        "adapt_simple",
        "adapt_resnetb",
        "adapt_resnetb_strided",
        "adapt_resnetb",
        "adapt_resnetb",
        "adapt_resnetb_strided",
        "adapt_resnetb",
        "adapt_resnetb",
        "adapt_resnetb_strided",
        "adapt_resnetb",
        "adapt_resnetb",
        "adapt_resnetb_strided",
        "adapt_resnetb",
        "adapt_resnetb",
        "nearest_upsample",
        "unary",
        "nearest_upsample",
        "unary",
        "nearest_upsample",
        "unary",
        "nearest_upsample",
        "unary",
    ]

    adaptive_feature = "xyz"
    first_adaptive_feature = "xyz_joint"
    in_radius = 0.15
    first_subsampling_dl = 0.0025
    conv_radius = 2.5
    first_features_dim = 128
    in_features_dim = 2
    modulated = False
    use_batch_norm = True
    batch_norm_momentum = 0.02

    max_epoch = 200
    learning_rate = 1e-2
    momentum = 0.98
    lr_decays = {i: 0.1 ** (1 / 50) for i in range(1, max_epoch)}
    grad_clip_norm = 100.0
    batch_num = 6
    epoch_steps = 500
    validation_size = 200
    checkpoint_gap = 10

    augment_scale_anisotropic = True
    augment_symmetries = [True, False, False]
    augment_rotation = "vertical"
    augment_scale_min = 0.8
    augment_scale_max = 1.2
    augment_noise = 0.001
    augment_color = 1.0
    segloss_balance = "none"
    class_w = []
    saving = True
    saving_path = None
    saving_ply = False

    def __init__(self, weighted=False):
        super().__init__()
        self.class_w = [0.050259049, 1.949740951] if weighted else []
