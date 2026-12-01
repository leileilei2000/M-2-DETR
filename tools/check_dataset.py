"""Check paired image files and COCO labels before starting training."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_split(settings, num_classes, remap, limit=0):
    from PIL import Image
    from engine.data.dataset import mscoco_category2label

    infrared_root = Path(settings['img_folder'])
    rgb_root = settings.get('rgb_img_folder')
    if rgb_root is None:
        if 'data_ir' not in str(infrared_root):
            raise ValueError('Set rgb_img_folder or use data_ir/data_rgb directories.')
        rgb_root = str(infrared_root).replace('data_ir', 'data_rgb')
    rgb_root = Path(rgb_root)
    document = json.loads(Path(settings['ann_file']).read_text(encoding='utf-8'))
    errors = []
    for key in ('images', 'annotations', 'categories'):
        if not isinstance(document.get(key), list):
            raise ValueError(f'COCO annotations require a {key} list')
    categories = [item['id'] for item in document['categories']]
    if not categories or len(categories) != len(set(categories)):
        errors.append('Category IDs must be nonempty and unique.')
    for category in categories:
        label = mscoco_category2label.get(category, -1) if remap else category
        if not isinstance(label, int) or not 0 <= label < num_classes:
            errors.append(f'Category {category} maps outside [0, {num_classes - 1}].')
    images = {item['id']: item for item in document['images']}
    if not images:
        errors.append('No images found.')
    if len(images) != len(document['images']):
        errors.append('Image IDs must be unique.')
    annotation_ids = set()
    for annotation in document['annotations']:
        identifier = annotation.get('id')
        if identifier is None or identifier in annotation_ids:
            errors.append('Annotation IDs must be present and unique.')
        annotation_ids.add(identifier)
        if annotation.get('image_id') not in images:
            errors.append(f'Annotation {identifier} refers to a missing image.')
        if annotation.get('category_id') not in categories:
            errors.append(f'Annotation {identifier} refers to an unknown category.')
        box = annotation.get('bbox', [])
        if (not isinstance(box, list) or len(box) != 4 or
                not all(isinstance(value, (int, float)) and math.isfinite(value) for value in box) or
                box[2] <= 0 or box[3] <= 0):
            errors.append(f'Annotation {identifier} needs a finite, positive COCO xywh box.')
        area = annotation.get('area')
        if not isinstance(area, (int, float)) or not math.isfinite(area) or area < 0:
            errors.append(f'Annotation {identifier} needs a nonnegative area.')
    checked = 0
    for info in list(images.values())[:limit or None]:
        relative = Path(info['file_name'])
        if relative.is_absolute() or '..' in relative.parts:
            errors.append(f'Image {info["id"]} needs a relative file_name without parent traversal.')
            continue
        paths = [infrared_root / relative, rgb_root / relative]
        try:
            with Image.open(paths[0]) as infrared, Image.open(paths[1]) as visible:
                infrared.load()
                visible.load()
                size = infrared.size
                if size != visible.size:
                    errors.append(f'Image {info["id"]}: IR/RGB dimensions differ.')
                if size != (info.get('width'), info.get('height')):
                    errors.append(f'Image {info["id"]}: annotation dimensions differ from the image.')
        except (OSError, ValueError) as exc:
            errors.append(f'Image {info["id"]}: {exc}')
        checked += 1
    if errors:
        raise ValueError('\n'.join(errors[:30]) + (f'\n... {len(errors)} errors total' if len(errors) > 30 else ''))
    return dict(images=len(images), annotations=len(document['annotations']),
                categories=len(categories), image_pairs_checked=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--split', choices=['train', 'val', 'both'], default='both')
    parser.add_argument('--limit', type=int, default=0, help='Maximum pairs per split; 0 checks all')
    parser.add_argument('-u', '--update', nargs='+')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    from engine.core.yaml_utils import load_config, merge_dict, parse_cli
    config = merge_dict(load_config(args.config), parse_cli(args.update))
    splits = ['train', 'val'] if args.split == 'both' else [args.split]
    try:
        for split in splits:
            report = check_split(config[f'{split}_dataloader']['dataset'], config['num_classes'],
                                 config.get('remap_mscoco_category', False), args.limit)
            print(f'{split}: {json.dumps(report)}')
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'Dataset validation failed: {exc}\n')


if __name__ == '__main__':
    main()
