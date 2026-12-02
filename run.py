"""Run reconstruction and render-time appearance adaptation."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['A', 'B'], required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--save-cache', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['view-aligned', 'cartesian', 'streaming'], default='view-aligned')
    parser.add_argument('--raa-steps', type=int, default=0)
    parser.add_argument('--rho-reg', type=float, default=0.0)
    parser.add_argument('--beta-reg', type=float, default=0.0)
    parser.add_argument('--raa-adam-beta1', type=float)
    parser.add_argument('--visible-only', action='store_true')
    parser.add_argument('--slab-prefilter', action='store_true')
    parser.add_argument('--limit', type=int, default=-1)
    parser.add_argument('--window-size', type=int, default=10)
    parser.add_argument('--windows', type=int, default=-1)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--train-steps', type=int, default=0)
    parser.add_argument('--train-mode', choices=['single', 'mvc', 'mvc-v2'], default='mvc-v2')
    parser.add_argument('--target-sampling', choices=['sampled', 'raw_interval_random', 'gap_aware_hole'])
    args, overrides = parser.parse_known_args()
    if args.checkpoint is None and args.cache is None:
        parser.error('Provide --checkpoint or --cache')
    if args.cache and args.mode != 'view-aligned':
        parser.error('Cache replay uses --mode view-aligned')
    if args.train_steps and (args.cache or args.mode != 'view-aligned'):
        parser.error('Training requires a checkpoint and the view-aligned mode')
    if args.target_sampling and not args.train_steps:
        parser.error('--target-sampling requires --train-steps')
    if args.target_sampling == 'gap_aware_hole' and args.train_mode != 'mvc-v2':
        parser.error('gap_aware_hole requires --train-mode mvc-v2')
    root = Path(__file__).resolve().parent
    paths = [args.data_root, args.checkpoint, args.cache]
    for p in paths:
        if p is not None and not p.exists():
            parser.error(f'Path does not exist: {p}')
    args.output = args.output.resolve()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error('Output must be a new or empty directory; use a separate directory for each run')
    values = {
        'mode': 'test',
        'model.decoder.voxel_channels': 129, 'model.disable_amp': True,
        'checkpointing.load': str(args.checkpoint.resolve()) if args.checkpoint else None,
        'checkpointing.save_top_k': 0,
        'dataset.ultrasound.root': str(args.data_root.resolve()),
        'dataset.ultrasound.data_list_file': None, 'dataset.ultrasound.norm_key': 'max',
        'dataset.ultrasound.patch_dir': 'blocks_sdw_intersection_gpu',
        'dataset.ultrasound.global_volume_test': False,
        'dataset.ultrasound.view_aligned_volume_test': False,
        'dataset.ultrasound.view_aligned_novel_view_test': args.mode == 'view-aligned',
        'dataset.ultrasound.cartesian_novel_volume_test': args.mode == 'cartesian',
        'dataset.ultrasound.streaming_local_update_test': args.mode == 'streaming',
        'dataset.ultrasound.evaluation_target_limit': args.limit,
        'dataset.ultrasound.max_views': -1,
        'data_loader.test.num_workers': 0, 'data_loader.test.batch_size': 1,
        'trainer.devices': 1, 'trainer.num_nodes': 1, 'trainer.num_sanity_val_steps': 0,
        'test.output_path': str(args.output / 'images'),
        'test.compute_scores': True, 'test.save_image': True,
        'test.save_compare': False, 'test.save_video': False, 'test.align_pose': False,
        'test.post_optimization_enable': False,
        'test.post_optimization_mode': 'test_time_harmonics_beta' if args.raa_steps else 'harmonics',
        'test.test_time_steps': args.raa_steps, 'test.test_time_view_id': -1,
        'test.test_time_adam_beta1': args.raa_adam_beta1 if args.raa_adam_beta1 is not None else (0.7 if args.dataset == 'A' and args.mode != 'streaming' else 0.9),
        'test.post_optimization_lr_harmonics': .001, 'test.post_optimization_lr_beta': .001,
        'test.post_optimization_harmonics_reg_weight': args.rho_reg,
        'test.post_optimization_beta_reg_weight': args.beta_reg,
        'test.test_time_visible_only': args.visible_only,
        'test.test_time_keep_gpu_cache': args.visible_only or args.slab_prefilter,
        'test.test_time_slab_prefilter': args.slab_prefilter,
        'test.fused_gaussian_cache_load_path': str(args.cache.resolve()) if args.cache else '',
        'test.fused_gaussian_cache_save_path': str(args.save_cache.resolve()) if args.save_cache else '',
        'wandb.mode': 'disabled', 'wandb.name': 'ultravoxelgs',
        'hydra.run.dir': str(args.output / 'hydra'),
    }
    size = [160, 88] if args.dataset == 'A' else [256, 256]
    for key in ['target_res', 'original_image_shape', 'input_image_shape']:
        values['dataset.ultrasound.' + key] = size
    # Match the fusion geometry; the rasterizer defaults are Dataset A's FoV.
    bbox_path = args.data_root / 'voxel_bbox_sdw_gpu.json'
    bbox = json.loads(bbox_path.read_text()) if bbox_path.exists() else {}
    voxel_size = float(bbox.get('voxel_size', .00075 if args.dataset == 'A' else .001))
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('voxel_size must be a finite positive value in meters')
    values['model.decoder.kernel_voxel_size'] = voxel_size
    fx = bbox.get('fov_x', [-.02, .02] if args.dataset == 'A' else [-.0512, .0512])
    fz = bbox.get('fov_z', [0., .077] if args.dataset == 'A' else [0., .1792])
    if abs(float(fz[0])) > 1e-9 or abs(float(fx[0]) + float(fx[1])) > 1e-9:
        raise ValueError('Rasterizer requires a centered lateral FoV and depth starting at zero')
    values['model.decoder.kernel_fov'] = [fx[1] - fx[0], fz[1] - fz[0], fz[1] - fz[0]]
    if args.dataset == 'A':
        values.update({'dataset.ultrasound.view_aligned_novel_view_modulo': 10,
                       'dataset.ultrasound.view_aligned_novel_view_remainder': 3,
                       'model.encoder.predict_center': True, 'model.encoder.predict_scale': True,
                       'model.encoder.center_offset_bound': False, 'model.encoder.scale_delta_bound': False})
    else:
        values['model.encoder.gaussian_adapter.unified_scale_fixed'] = True
    if args.mode == 'streaming':
        values.update({
            'dataset.ultrasound.streaming_window_size': args.window_size,
            'dataset.ultrasound.streaming_max_windows': args.windows,
            'dataset.ultrasound.streaming_block_chunk_size': 256,
            'dataset.ultrasound.streaming_eval_targets_per_window': 1,
            'dataset.ultrasound.streaming_eval_all_final': False,
            'dataset.ultrasound.streaming_source_image_order': 'pose',
            'dataset.ultrasound.streaming_source_resize': 'pil_default',
            'dataset.ultrasound.streaming_fusion_res': [88,160] if args.dataset == 'A' else size,
            'dataset.ultrasound.streaming_projection_mode': 'legacy_f64_world_f32',
            'dataset.ultrasound.streaming_quantize_uint8': True,
        })
    def hydra_value(value):
        if isinstance(value, str): return json.dumps(value)
        return json.dumps(value, separators=(',', ':'))
    experiment = 'ultrasound_single_test'
    if args.train_steps:
        experiment = 'ultrasound_single'
        values.update({'mode':'train', 'trainer.max_steps':args.train_steps,
            'checkpointing.load_weights_only':True,
            'trainer.val_check_interval':max(100, args.train_steps+1),
            'data_loader.train.num_workers':0,'data_loader.train.persistent_workers':False,
            'data_loader.train.batch_size':1,'data_loader.val.num_workers':0,
            'data_loader.val.persistent_workers':False,'dataset.ultrasound.num_views':2,
            'dataset.ultrasound.view_aligned_novel_view_test':False,
            'dataset.ultrasound.multi_view_consistency':args.train_mode=='mvc',
            'dataset.ultrasound.multi_view_consistency_v2':args.train_mode=='mvc-v2',
            'dataset.ultrasound.consistency_target_sampling':args.target_sampling or (
                'gap_aware_hole' if args.dataset=='B' and args.train_mode=='mvc-v2' else 'sampled'),
            'dataset.ultrasound.preload_all_datasets_on_worker_start':False,
            'train.print_log_every_n_steps':1})
    command = [sys.executable, '-m', 'src.main', '+experiment='+experiment]
    command += [f'++{key}={hydra_value(value)}' for key, value in values.items()]
    command += overrides
    if args.dry_run:
        print(json.dumps(command, indent=2)); return
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'command.json').write_text(json.dumps(command, indent=2), encoding='utf-8')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               MVC_RESPECT_VISIBLE_DEVICES='1', WANDB_MODE='disabled', NOPO_SPLAT_IGNORE_SLURM='1',
               DISABLE_ADDMM_CUDA_LT='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    result = subprocess.run(command, cwd=root, env=env)
    (args.output / 'exit_status.json').write_text(json.dumps({'returncode': result.returncode}), encoding='utf-8')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
