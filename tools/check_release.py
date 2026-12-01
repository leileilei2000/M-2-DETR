"""Validate the source distribution without loading PyTorch or a dataset."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {
    '.gitignore', 'README.md', 'README.zh-CN.md', 'LICENSE', 'NOTICE',
    'CONTRIBUTING.md', 'requirements.txt', 'requirements-tested.txt', 'train.py',
    'CITATION.bib', 'CITATION.cff',
}
SOURCE_DIRS = {'engine', 'configs', 'tools', 'tests', 'docs', 'third_party', '.github'}
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', '.ruff_cache', '.venv', 'venv'}
EXTENSIONS = {'.py', '.yml', '.yaml', '.md', '.txt', '.bib', '.cff'}


def source_files(root=ROOT):
    """Use a source allowlist, pruning datasets, weights and logs before walking."""
    root = Path(root)
    selected = []
    for parent, directories, filenames in os.walk(root, followlinks=False):
        parent = Path(parent)
        directories[:] = sorted(name for name in directories
                                 if name not in SKIP_DIRS and
                                 (parent != root or name in SOURCE_DIRS))
        for name in sorted(filenames):
            path = parent / name
            relative = path.relative_to(root)
            allowed = (name in ROOT_FILES if parent == root else
                       path.suffix in EXTENSIONS or relative.parts[0] == 'third_party')
            if allowed:
                if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f'Symlinks are not allowed in the source release: {relative}')
                if path.stat().st_size > 2 * 1024 * 1024:
                    raise ValueError(f'Unexpected large source file: {relative}')
                selected.append(path)
    return sorted(selected)


def validate(root=ROOT):
    root = Path(root)
    files = source_files(root)
    included = {p.relative_to(root).as_posix() for p in files}
    required = ROOT_FILES | {'third_party/torchvision-LICENSE', 'tools/infer.py',
                             'tools/check_dataset.py', 'tests/test_release.py',
                             'docs/DATASETS.md', 'docs/CHANGES.md', 'docs/VALIDATION.md'}
    missing = required - included
    if missing:
        raise ValueError(f'Missing release files: {sorted(missing)}')
    sensitive = [
        re.compile('/' + '(?:home|Users)/[^/\\s]+/'),
        re.compile(r'AKIA[0-9A-Z]{16}'),
        re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),
        re.compile(r'hf_[A-Za-z0-9]{30,}'),
        re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    ]
    counts = {'files': len(files), 'python': 0, 'yaml': 0, 'bytes': 0}
    for path in files:
        relative = path.relative_to(root).as_posix()
        content = path.read_text(encoding='utf-8')
        counts['bytes'] += path.stat().st_size
        if any(pattern.search(content) for pattern in sensitive):
            raise ValueError(f'Possible private path or credential in {relative}; inspect locally.')
        if path.suffix == '.py':
            compile(content, relative, 'exec')
            ast.parse(content)
            counts['python'] += 1
        elif path.suffix in {'.yml', '.yaml', '.cff'}:
            document = yaml.safe_load(content)
            if not isinstance(document, dict):
                raise ValueError(f'Expected a YAML mapping: {relative}')
            for include in document.get('__include__', []):
                target = (path.parent / include).resolve()
                if not target.is_relative_to(root.resolve()) or not target.is_file():
                    raise ValueError(f'Missing or external config include in {relative}: {include}')
            counts['yaml'] += 1
        if path.suffix == '.md':
            for target in re.findall(r'\]\(([^)]+)\)', content):
                target = target.split('#', 1)[0]
                if not target or ':' in target or target.startswith('//'):
                    continue
                if not (path.parent / target).exists():
                    raise ValueError(f'Broken documentation link in {relative}: {target}')
    return files, counts


def manifest(files, root=ROOT):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    _, report = validate()
    print('Source release checks passed:', report)
