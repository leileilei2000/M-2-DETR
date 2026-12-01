"""Create a reproducible source-only ZIP with a SHA-256 file manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from check_release import ROOT, manifest, validate


def package(output):
    files, report = validate()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing archive: {output}')
    prefix = 'DEIM-RGBT/'
    entries = {prefix + path.relative_to(ROOT).as_posix(): path.read_bytes() for path in files}
    entries[prefix + 'release-manifest.json'] = (
        json.dumps(manifest(files), indent=2, sort_keys=True) + '\n'
    ).encode('utf-8')
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in sorted(entries.items()):
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + '.sha256').write_text(f'{digest}  {output.name}\n')
    print(f'Packaged {report["files"]} files plus a manifest: {output.name} ({output.stat().st_size} bytes)')
    print(f'SHA-256: {digest}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'DEIM-RGBT-source.zip')
    package(parser.parse_args().output)
