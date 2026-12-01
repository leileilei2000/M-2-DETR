"""Train or evaluate the paired infrared/RGB detector.

Derived from the DEIM training entry point.
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
Modified for this release; see docs/CHANGES.md.
"""
import argparse
import copy
import datetime
from pathlib import Path
import shlex
import sys


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('-c', '--config', required=True)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument('-r', '--resume', help='Resume a full training checkpoint')
    checkpoint.add_argument('-t', '--tuning', help='Initialize from a model checkpoint')
    parser.add_argument('-d', '--device', help='For example cpu or cuda:0')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--use-amp', action='store_true', default=None)
    parser.add_argument('--output-dir')
    parser.add_argument('--summary-dir')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('-u', '--update', nargs='+', help='Nested YAML overrides, e.g. epoches=10')
    parser.add_argument('--print-method', choices=['builtin', 'rich'], default='builtin')
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', '--local_rank', type=int)
    return parser


def save_effective_config(cfg):
    import yaml
    from engine.misc import dist_utils

    if not cfg.output_dir or not dist_utils.is_main_process():
        return
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    snapshot = copy.deepcopy(cfg.yaml_cfg)
    snapshot.pop('__include__', None)
    header = (
        '# Fully merged configuration, including command-line overrides.\n'
        f'# Time: {datetime.datetime.now().astimezone().isoformat()}\n'
        f'# Command: {shlex.join(sys.argv)}\n'
        f'# World size: {dist_utils.get_world_size()}\n'
    )
    (output / 'effective_config.yml').write_text(
        header + yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding='utf-8'
    )


def main(args):
    from engine.core import YAMLConfig, yaml_utils
    from engine.misc import dist_utils
    from engine.solver import TASKS

    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    try:
        updates = yaml_utils.parse_cli(args.update)
        updates.update({key: value for key, value in vars(args).items()
                        if key not in ('update', 'config') and value is not None})
        cfg = YAMLConfig(args.config, **updates)
        if cfg.resume or cfg.tuning:
            cfg.yaml_cfg.setdefault('HGNetv2', {})['pretrained'] = False
        save_effective_config(cfg)
        solver = TASKS[cfg.yaml_cfg['task']](cfg)
        if args.test_only:
            solver.val()
        else:
            solver.fit()
    finally:
        dist_utils.cleanup()


if __name__ == '__main__':
    parser = build_parser()
    arguments = parser.parse_args()
    if arguments.test_only and not (arguments.resume or arguments.tuning):
        parser.error('--test-only requires --resume or --tuning')
    main(arguments)
