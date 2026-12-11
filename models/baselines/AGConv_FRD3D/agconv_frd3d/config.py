from utils.config import Config


CLASS_NAMES = ["Background", "Scratch", "Pit", "Bump", "Stain"]
MILD_CLASS_WEIGHTS = [
    1.0,
    5.142996567,
    7.139581251,
    4.142021918,
    8.0,
]


class FRD3DConfig(Config):
    dataset = "FRD3D"
    num_classes = 5
    dataset_task = "cloud_segmentation"
    input_threads = 0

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
    in_radius = 0.90
    first_subsampling_dl = 0.01
    conv_radius = 2.5
    first_features_dim = 128
    in_features_dim = 2  # [constant 1, train-P1/P99 normalized luminance]
    modulated = False
    use_batch_norm = True
    batch_norm_momentum = 0.02

    max_epoch = 200
    learning_rate = 1e-2
    momentum = 0.98
    weight_decay = 1e-3
    lr_decays = {i: 0.1 ** (1 / 50) for i in range(1, max_epoch)}
    grad_clip_norm = 100.0
    # Benchmark on this FRD3D workstation/data found three local spheres per
    # logical batch to give the highest sphere throughput.  Keep the official
    # 3,000-sphere epoch budget: 3 * 1,000 == the former 6 * 500.
    batch_num = 3
    epoch_steps = 1000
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

    def __init__(self, weighted=True):
        super().__init__()
        self.class_w = list(MILD_CLASS_WEIGHTS) if weighted else []
