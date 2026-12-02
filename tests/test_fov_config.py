"""Exercise the public CLI's physical FoV and training overrides."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def command(dataset, bbox=None, extra=()):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / 'weights.ckpt'
        checkpoint.touch()
        if bbox is not None:
            (root / 'voxel_bbox_sdw_gpu.json').write_text(json.dumps(bbox))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / 'run.py'),
             '--dataset', dataset, '--data-root', str(root),
             '--checkpoint', str(checkpoint), '--output', str(root / 'out'),
             '--dry-run', *extra], capture_output=True, text=True,
        )
        return result


def overrides(result):
    assert result.returncode == 0, result.stderr
    return {item.split('=', 1)[0]: json.loads(item.split('=', 1)[1])
            for item in json.loads(result.stdout) if item.startswith('++')}


def test_dataset_fov_defaults_and_gap_training():
    for dataset, expected in [('A', [.04, .077, .077]), ('B', [.1024, .1792, .1792])]:
        values = overrides(command(dataset, extra=['--train-steps', '3']))
        assert values['++model.decoder.kernel_fov'] == expected
        assert values['++model.decoder.kernel_voxel_size'] == (.00075 if dataset == 'A' else .001)
        assert values['++dataset.ultrasound.consistency_target_sampling'] == (
            'gap_aware_hole' if dataset == 'B' else 'sampled')
        assert values['++checkpointing.save_top_k'] == 0
        assert values['++checkpointing.load_weights_only'] is True


def test_prepared_geometry_applies_to_all_modes():
    for mode in ['view-aligned', 'cartesian', 'streaming']:
        values = overrides(command('B', {'fov_x': [-.03, .03], 'fov_z': [0., .12]},
                                   ['--mode', mode]))
        assert values['++model.decoder.kernel_fov'] == [.06, .12, .12]


def test_unsupported_geometry_is_rejected():
    for bbox in [{'fov_x': [0., .04]}, {'fov_z': [.01, .12]}]:
        result = command('B', bbox)
        assert result.returncode != 0
        assert 'Rasterizer requires' in result.stderr


def test_explicit_fov_override_is_retained():
    values = overrides(command('B', extra=['++model.decoder.kernel_fov=[0.06,0.1,0.1]']))
    assert values['++model.decoder.kernel_fov'] == [.06, .1, .1]


def test_prepared_voxel_size_applies_to_training_and_all_modes():
    for dataset in ['A', 'B']:
        for extra in [['--mode', mode] for mode in ['view-aligned', 'cartesian', 'streaming']] + [['--train-steps', '3']]:
            values = overrides(command(dataset, {'voxel_size': .0005}, extra))
            assert values['++model.decoder.kernel_voxel_size'] == .0005


def test_invalid_prepared_voxel_size_is_rejected():
    for size in [0, -.001, float('nan'), float('inf')]:
        result = command('B', {'voxel_size': size})
        assert result.returncode != 0
        assert 'voxel_size must be a finite positive value' in result.stderr


def test_explicit_voxel_size_override_is_retained():
    values = overrides(command('B', {'voxel_size': .0005},
                               ['++model.decoder.kernel_voxel_size=0.00075']))
    assert values['++model.decoder.kernel_voxel_size'] == .00075
