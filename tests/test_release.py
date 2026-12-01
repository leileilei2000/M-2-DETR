"""CPU integration checks using generated image pairs and real model components."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from PIL import Image, ImageDraw
import yaml

from engine.core import YAMLConfig
from engine.core.yaml_utils import load_config
from engine.data.dataset import CocoDetection
from tools.check_dataset import check_split
from tools.infer import run as infer_pair

ROOT = Path(__file__).resolve().parents[1]


class ReleaseIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        cls.temporary = tempfile.TemporaryDirectory(prefix='deim-rgbt-test-')
        cls.work = Path(cls.temporary.name)
        for stream in ('data_ir', 'data_rgb'):
            folder = cls.work / stream / 'train'
            folder.mkdir(parents=True)
            for identifier in (1, 2):
                image = Image.new('RGB', (160, 120), (identifier * 35, 60, 90))
                ImageDraw.Draw(image).rectangle([0, 10, 65, 70], fill=(240, 30, 10))
                image.save(folder / f'{identifier}.png')
        cls.annotation = cls.work / 'instances.json'
        cls.annotation.write_text(json.dumps({
            'info': {},
            'images': [dict(id=i, file_name=f'{i}.png', width=160, height=120) for i in (1, 2)],
            'annotations': [dict(id=1, image_id=1, category_id=1, bbox=[20, 30, 40, 50],
                                 area=2000, iscrowd=0)],
            'categories': [dict(id=1, name='object')],
        }))
        cls.settings = dict(img_folder=str(cls.work / 'data_ir/train'),
                            ann_file=str(cls.annotation))
        cls.cfg = YAMLConfig(str(ROOT / 'configs/deim_dfine/deim_LLVIP.yml'),
                             HGNetv2={'pretrained': False}, eval_spatial_size=[128, 128])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_config_isolation_and_cycles(self):
        first = load_config(ROOT / 'configs/deim_dfine/deim_LLVIP.yml')
        second = load_config(ROOT / 'configs/deim_dfine/deim_M3FD.yml')
        self.assertEqual(first['num_classes'], 1)
        self.assertEqual(second['num_classes'], 6)
        self.assertEqual(first['train_dataloader']['collate_fn']['stop_epoch'], 40)
        self.assertEqual(second['train_dataloader']['collate_fn']['stop_epoch'], 190)
        cycle = self.work / 'cycle.yml'
        cycle.write_text('__include__: [cycle.yml]\n')
        with self.assertRaisesRegex(ValueError, 'Circular'):
            load_config(cycle)

    def test_all_presets_have_disjoint_optimizer_groups(self):
        model = self.cfg.model
        expected = {id(value) for value in model.parameters() if value.requires_grad}
        for path in sorted((ROOT / 'configs/deim_dfine').glob('*.yml')):
            with self.subTest(config=path.name):
                config = load_config(path)
                groups = YAMLConfig.get_optim_params(config['optimizer'], model)
                selected = [id(value) for group in groups for value in group['params']]
                self.assertEqual(len(selected), len(set(selected)))
                self.assertEqual(set(selected), expected)

    def test_dataset_validation_and_missing_pairs(self):
        report = check_split(self.settings, num_classes=1, remap=True)
        self.assertEqual(report['image_pairs_checked'], 2)
        dataset = CocoDetection(**self.settings, transforms=None, remap_mscoco_category=True)
        infrared, visible, target = dataset[0]
        self.assertEqual(infrared.size, visible.size)
        self.assertEqual(target['labels'].tolist(), [0])
        self.assertEqual(target['orig_size'].tolist(), [160, 120])
        explicit = CocoDetection(**self.settings, transforms=None, remap_mscoco_category=True,
                                 rgb_img_folder=str(self.work / 'data_rgb/train'))
        self.assertEqual(explicit[1][2]['boxes'].shape, (0, 4))
        bad = dict(self.settings, rgb_img_folder=str(self.work / 'missing'))
        with self.assertRaises(ValueError):
            check_split(bad, num_classes=1, remap=True)

    def test_paired_geometric_transforms(self):
        from engine.data.transforms import Compose
        transform = Compose([
            dict(type='RandomHorizontalFlip', p=1.0),
            dict(type='Resize', size=[128, 128]),
            dict(type='SanitizeBoundingBoxX', min_size=1),
            dict(type='ConvertPILImage', dtype='float32', scale=True),
            dict(type='ConvertBoxes', fmt='cxcywh', normalize=True),
        ])
        dataset = CocoDetection(**self.settings, transforms=transform, remap_mscoco_category=True)
        infrared, visible, target = dataset[0]
        self.assertEqual(tuple(infrared.shape), (3, 128, 128))
        torch.testing.assert_close(infrared, visible)
        expected = torch.tensor([[0.75, 55 / 120, 0.25, 50 / 120]])
        torch.testing.assert_close(target['boxes'], expected)

    def test_real_loss_backward_and_checkpoint_inference(self):
        cfg = self.cfg
        model = cfg.model.train()
        infrared = torch.rand(2, 3, 128, 128)
        visible = torch.rand(2, 3, 128, 128)
        targets = [dict(labels=torch.tensor([0]), boxes=torch.tensor([[.5, .5, .25, .3]])),
                   dict(labels=torch.empty(0, dtype=torch.long), boxes=torch.empty(0, 4))]
        outputs = model(infrared, visible, targets=targets)
        losses = cfg.criterion(outputs, targets, epoch=0, step=0, global_step=0, epoch_step=1)
        self.assertTrue(losses)
        total = sum(losses.values())
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        self.assertTrue(any(value.grad is not None for value in model.backbone.parameters()))
        self.assertTrue(all(torch.isfinite(value.grad).all().item()
                            for value in model.parameters() if value.grad is not None))
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            output = model(infrared[:1], visible[:1])
            predictions = cfg.postprocessor(output, torch.tensor([[160, 120]]))
        self.assertEqual(tuple(predictions[0]['boxes'].shape), (300, 4))
        with torch.no_grad():
            deployed = copy.deepcopy(model).deploy()
            features = model.encoder(*model.backbone(infrared[:1], visible[:1]))
            deployed_features = deployed.encoder(*deployed.backbone(infrared[:1], visible[:1]))
            for before, after in zip(features, deployed_features):
                torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)
            # Fused convolutions can reorder nearly tied proposal scores in
            # an untrained model. Compare decoder conversion with identical
            # features so the assertion measures conversion, not top-k ties.
            deployed_output = deployed.decoder(features)
            torch.testing.assert_close(output['pred_boxes'], deployed_output['pred_boxes'])
            torch.testing.assert_close(output['pred_logits'], deployed_output['pred_logits'])

        checkpoint = self.work / 'checkpoint.pth'
        torch.save({'model': model.state_dict(), 'ema': {'module': model.state_dict()}}, checkpoint)
        config = self.work / 'inference.yml'
        config.write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        output_dir = self.work / 'inference'
        predictions = infer_pair(argparse.Namespace(
            config=str(config), checkpoint=str(checkpoint), device='cpu', threshold=0.0,
            ir=str(self.work / 'data_ir/train/1.png'), rgb=str(self.work / 'data_rgb/train/1.png'),
            output_dir=str(output_dir),
        ))
        self.assertEqual(len(predictions), 300)
        self.assertTrue((output_dir / 'predictions.json').is_file())
        self.assertTrue((output_dir / 'ir_detections.png').is_file())
        self.assertTrue((output_dir / 'rgb_detections.png').is_file())

    def test_pretrained_local_cache_and_download_failure(self):
        from unittest.mock import patch
        from engine.backbone.hgnetv2 import HGNetv2
        cache = self.work / 'weights'
        cache.mkdir(exist_ok=True)
        reference = HGNetv2(name='B0', pretrained=False)
        torch.save(reference.state_dict(), cache / 'PPHGNetV2_B0_stage1.pth')
        with patch('torch.hub.load_state_dict_from_url', side_effect=AssertionError('No network expected')):
            loaded = HGNetv2(name='B0', pretrained=True, local_model_dir=str(cache))
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(value, loaded.state_dict()[name])
        with patch('torch.hub.load_state_dict_from_url', side_effect=OSError('offline')):
            with self.assertRaisesRegex(RuntimeError, 'Cannot load HGNetv2'):
                HGNetv2(name='B0', pretrained=True, local_model_dir=str(self.work / 'absent'))

    def test_training_evaluation_and_inference_commands(self):
        config = copy.deepcopy(self.cfg.yaml_cfg)
        training = self.work / 'cli-training'
        config.update(epoches=2, warmup_iter=1, flat_epoch=0, no_aug_epoch=0,
                      use_ema=False, use_amp=False, sync_bn=False, print_freq=1,
                      output_dir=str(training))
        for split in ['train', 'val']:
            loader = config[f'{split}_dataloader']
            loader.update(total_batch_size=2, num_workers=0)
            loader['dataset'].update(self.settings)
            for transform in loader['dataset']['transforms']['ops']:
                if transform['type'] == 'Resize':
                    transform['size'] = [128, 128]
            if split == 'train':
                loader['collate_fn'].update(base_size=128, base_size_repeat=None,
                                           mixup_prob=0, stop_epoch=1)
        path = self.work / 'cli.yml'
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', MPLBACKEND='Agg', MPLCONFIGDIR=str(self.work / 'mpl'),
                   PYTHONDONTWRITEBYTECODE='1')
        commands = [
            ['tools/check_dataset.py', '-c', str(path)],
            ['train.py', '-c', str(path), '--device', 'cpu', '--seed', '0'],
            ['train.py', '-c', str(path), '--device', 'cpu', '--test-only',
             '-r', str(training / 'last.pth'), '--output-dir', str(self.work / 'cli-evaluation')],
            ['tools/infer.py', '-c', str(path), '-r', str(training / 'last.pth'),
             '--ir', str(self.work / 'data_ir/train/1.png'),
             '--rgb', str(self.work / 'data_rgb/train/1.png'),
             '--output-dir', str(self.work / 'cli-inference')],
        ]
        for command in commands:
            with self.subTest(command=command[0]):
                result = subprocess.run([sys.executable] + command, cwd=ROOT, env=env,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
        snapshot = load_config(training / 'effective_config.yml')
        self.assertEqual(snapshot['train_dataloader']['total_batch_size'], 2)
        self.assertNotIn('__include__', snapshot)
        checkpoint = torch.load(training / 'last.pth', map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['last_epoch'], 1)
        self.assertTrue((self.work / 'cli-inference/predictions.json').is_file())


if __name__ == '__main__':
    unittest.main()
