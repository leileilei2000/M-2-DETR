"""Run detection on an aligned infrared/RGB image pair."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-r', '--checkpoint', required=True)
    parser.add_argument('--ir', required=True, help='Infrared image, first model input')
    parser.add_argument('--rgb', required=True, help='Aligned RGB image, second model input')
    parser.add_argument('-d', '--device', default='cpu')
    parser.add_argument('--threshold', type=float, default=0.4)
    parser.add_argument('--output-dir', default='outputs/inference')
    return parser


def run(args):
    import torch
    from PIL import Image, ImageDraw
    from torchvision.transforms import functional as TF
    from engine.core import YAMLConfig
    from engine.solver._solver import remove_module_prefix

    if not 0 <= args.threshold <= 1:
        raise ValueError('--threshold must lie between 0 and 1')
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg.setdefault('HGNetv2', {})['pretrained'] = False
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if 'ema' in checkpoint and checkpoint['ema'] is not None:
        state = checkpoint['ema']['module']
    elif 'model' in checkpoint:
        state = checkpoint['model']
    else:
        state = checkpoint
    model = cfg.model
    model.load_state_dict(remove_module_prefix(state), strict=True)
    model = model.to(args.device).eval()
    postprocessor = cfg.postprocessor.to(args.device)

    with Image.open(args.ir) as image:
        infrared = image.convert('RGB')
    with Image.open(args.rgb) as image:
        visible = image.convert('RGB')
    if infrared.size != visible.size:
        raise ValueError(f'IR/RGB image sizes differ: {infrared.size} and {visible.size}')
    size = cfg.yaml_cfg.get('eval_spatial_size', [640, 640])
    def preprocess(image):
        return TF.to_tensor(TF.resize(image, size)).unsqueeze(0).to(args.device)

    original_size = torch.tensor([infrared.size], device=args.device)
    with torch.inference_mode():
        prediction = postprocessor(model(preprocess(infrared), preprocess(visible)), original_size)[0]
    keep = prediction['scores'] >= args.threshold
    boxes = prediction['boxes'][keep].cpu().tolist()
    labels = prediction['labels'][keep].cpu().tolist()
    scores = prediction['scores'][keep].cpu().tolist()
    detections = [dict(label=label, score=score, box_xyxy=box)
                  for label, score, box in zip(labels, scores, boxes)]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'predictions.json').write_text(json.dumps({
        'image_size_wh': list(infrared.size), 'detections': detections,
    }, indent=2), encoding='utf-8')
    for name, image in [('ir', infrared), ('rgb', visible)]:
        canvas = ImageDraw.Draw(image)
        for detection in detections:
            box = detection['box_xyxy']
            canvas.rectangle(box, outline='red', width=2)
            canvas.text((box[0], box[1]),
                        f"{detection['label']}: {detection['score']:.3f}", fill='red')
        image.save(output / f'{name}_detections.png')
    print(f'Saved {len(detections)} detections to {output}')
    return detections


if __name__ == '__main__':
    run(build_parser().parse_args())
