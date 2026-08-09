# Basketball_51 — TSN training config
# Video-level action recognition — no spatial or temporal localization
# 8 classes: 2pt made/miss, 3pt made/miss, FT made/miss, misc made/miss
# Inherits from Kinetics-400 template, overrides for 8 classes

_base_ = [
    '../../_base_/models/tsn_r50.py',
    '../../_base_/schedules/sgd_100e.py',
    '../../_base_/default_runtime.py'
]


# ======================================================
# Device
# ======================================================
device = 'cuda'


# ======================================================
# Model settings
# ======================================================
model = dict(
    cls_head=dict(
        type='TSNHead',
        num_classes=8,           # Basketball_51: 8 action classes
        in_channels=2048,
        spatial_type='avg',
        consensus=dict(type='AvgConsensus', dim=1),
        dropout_ratio=0.4,
        init_std=0.01,
        average_clips='prob'))

# ======================================================
# Dataset settings
# ======================================================
dataset_type = 'VideoDataset'
data_root = 'data/basketball51/videos_train/'
data_root_val = 'data/basketball51/videos_val/'
ann_file_train = 'data/basketball51/basketball51_train.txt'
ann_file_val = 'data/basketball51/basketball51_val.txt'

file_client_args = dict(io_backend='disk')

# ======================================================
# Pipeline settings
# ======================================================
train_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(type='SampleFrames', clip_len=1, frame_interval=1, num_clips=3),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(
        type='MultiScaleCrop',
        input_size=224,
        scales=(1, 0.875, 0.75, 0.66),
        random_crop=False,
        max_wh_scale_gap=1),
    dict(type='Resize', scale=(224, 224), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')
]
val_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(
        type='SampleFrames',
        clip_len=1,
        frame_interval=1,
        num_clips=3,
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')
]
test_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(
        type='SampleFrames',
        clip_len=1,
        frame_interval=1,
        num_clips=25,
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='TenCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')
]

# ======================================================
# Dataloader settings
# ======================================================
train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_train,
        data_prefix=dict(video=data_root),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=32,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        data_prefix=dict(video=data_root_val),
        pipeline=val_pipeline,
        test_mode=True))
test_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        data_prefix=dict(video=data_root_val),
        pipeline=test_pipeline,
        test_mode=True))

# ======================================================
# Training settings
# ======================================================
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=50,               # Smaller dataset → fewer epochs
    val_begin=1,
    val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ======================================================
# Learning rate schedule
# ======================================================
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[20, 40],     # LR drops at 20 and 40 epochs
        gamma=0.1)]

# ======================================================
# Optimizer
# ======================================================
optim_wrapper = dict(
    optimizer=dict(
        type='SGD',
        lr=0.005,                # Lower LR for fine-tuning
        momentum=0.9,
        weight_decay=0.0001),
    clip_grad=dict(max_norm=40, norm_type=2))

# ======================================================
# Evaluation
# ======================================================
val_evaluator = dict(
    type='AccMetric',
    metric_list=('top_k_accuracy', 'mean_class_accuracy'),
    metric_options=dict(top_k_accuracy=dict(topk=2)))
test_evaluator = val_evaluator

# ======================================================
# Checkpointing
# ======================================================
default_hooks = dict(checkpoint=dict(interval=3, max_keep_ckpts=3))

# ======================================================
# Auto-scaling LR (disabled for small dataset)
# ======================================================
auto_scale_lr = dict(enable=False, base_batch_size=256)

# ======================================================
# Pre-trained weights
# ======================================================
load_from = 'https://download.openmmlab.com/mmaction/v1.0/recognition/tsn/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb_20220906-cd10898e.pth'
