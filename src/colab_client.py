"""Colab MVP using the official CLI, with explicit session identity."""
import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

from remote import inside, sha


def cli(*args):
    sibling = Path(sys.executable).with_name('colab')
    executable = str(sibling) if sibling.is_file() else 'colab'
    return subprocess.run([executable, *map(str, args)], check=True)


def main(argv, core):
    parser = argparse.ArgumentParser(prog='kdeploy colab')
    commands = parser.add_subparsers(dest='action', required=True)
    deploy = commands.add_parser('deploy')
    deploy.add_argument('settings', type=Path)
    hardware = deploy.add_mutually_exclusive_group()
    hardware.add_argument('--gpu', choices=['T4', 'L4', 'G4', 'A100', 'H100'])
    hardware.add_argument('--cpu', action='store_true')
    deploy.add_argument('--command')
    deploy.add_argument('--setup')
    deploy.add_argument('--dry-run', action='store_true')
    for action in ('status', 'logs', 'download', 'cancel'):
        command = commands.add_parser(action)
        command.add_argument('run')
    commands.add_parser('usage')
    args = parser.parse_args(argv)
    if args.action == 'usage':
        cli('usage')
        return 0
    state = core.STATE / 'colab'
    if args.action != 'deploy':
        import re
        if not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}', args.run):
            raise ValueError('invalid run ID')
        directory = state / args.run
        record = json.loads((directory / 'run.json').read_text())
        session = record['session']
        if args.action == 'status':
            print(json.dumps(record, indent=2))
            if record['state'] in ('provisioning', 'running', 'needs_cleanup'):
                cli('status', '-s', session)
        elif args.action == 'logs':
            log = directory / 'output' / 'run.log'
            if log.exists():
                print(log.read_text(), end='')
            else:
                cli('log', '-s', session)
        elif args.action == 'cancel':
            cli('stop', '-s', session)
            record['state'] = 'cancelled'
            core.write(directory / 'run.json', record)
        else:
            verify(directory, record)
            print(directory / 'output')
        return 0
    settings = args.settings.expanduser().resolve(strict=True)
    _, project = core.project_for(settings)
    project = dict(project)
    if project.get('datasets') or project.get('kernels'):
        raise ValueError('Colab does not support Kaggle dataset/kernel attachments; use project setup')
    secrets = core.read_secrets(Path(project['root']))
    if args.command is not None:
        project['command'] = args.command
    if args.setup is not None:
        project['setup'] = args.setup
    root = Path(project['root'])
    outputs = project['outputs']
    if not isinstance(outputs, list) or not outputs or len(set(outputs)) != len(outputs):
        raise ValueError('invalid output directories')
    for output in outputs:
        inside(root, output)
        if output == '.' or Path(output).parts[0] in ('.git', '.kdeploy') or any(
            other != output and Path(output).is_relative_to(other) for other in outputs
        ):
            raise ValueError('output directories must be separate, non-root paths')
    payload = core.snapshot(root, settings, project.get('exclude', []))
    identifier = datetime.now(UTC).strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8]
    directory = state / identifier
    directory.mkdir(parents=True, mode=0o700)
    session = 'kdeploy-' + identifier
    work = '/content/' + session
    record = {
        'id': identifier, 'provider': 'colab', 'session': session,
        'state': 'prepared', 'settings': str(settings),
        'settings_relative': str(settings.relative_to(root)) if settings.is_relative_to(root)
        else '.kdeploy-settings.yaml',
        'settings_sha256': sha(settings),
        'source_sha256': hashlib.sha256(payload).hexdigest(),
        'git_commit': core.git(root, 'rev-parse', 'HEAD').decode().strip(),
        'configuration': project,
    }
    core.write(directory / 'run.json', record)
    launcher = directory / 'launch.py'
    secret_path = '/content/.' + session + '-secrets.json'
    prelude = ''
    if secrets is not None:
        prelude = f'\nsecret_file = Path({secret_path!r})\ntry:\n    os.environ.update(json.loads(secret_file.read_text()))\nfinally:\n    secret_file.unlink(missing_ok=True)\n'
        # Preserve the Kaggle launcher's secret precedence over project env.
        project['env'] = {key: value for key, value in project['env'].items() if key not in secrets}
    launcher.write_text(Path(__file__).with_name('remote.py').read_text() + prelude +
                        f'\nrun({base64.b64encode(payload).decode()!r}, {record!r}, {project!r}, '
                        f'work=Path({work!r}))\n')
    print(identifier, directory, flush=True)
    if args.dry_run:
        return 0
    gpu = [] if args.cpu else ['--gpu', args.gpu or 'T4']
    record['state'] = 'provisioning'
    core.write(directory / 'run.json', record)
    allocated = False
    try:
        cli('new', '-s', session, *gpu)
        allocated = True
        record['state'] = 'running'
        core.write(directory / 'run.json', record)
        try:
            if secrets is not None:
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / 'secrets.json'
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, 'w') as stream:
                        json.dump(secrets, stream)
                    cli('upload', '-s', session, path, secret_path)
            cli('exec', '-s', session, '-f', launcher)
        finally:
            # Export finalized outputs even when the project command fails.
            cli('ssh', '-s', session, '--', 'tar', '-C', work, '-cf',
                work + '/output.tar', 'kdeploy-output')
            cli('download', '-s', session, work + '/output.tar', directory / 'output.tar')
            import tarfile
            with tarfile.open(directory / 'output.tar') as archive:
                archive.extractall(directory, filter='data')
            (directory / 'kdeploy-output').rename(directory / 'output')
            verify(directory, record)
        result = json.loads((directory / 'output' / 'run.json').read_text())
        if result.get('returncode') != 0:
            raise RuntimeError('remote project command failed; inspect saved logs')
        record['state'] = 'complete'
    except BaseException:
        record['state'] = 'failed'
        raise
    finally:
        if allocated:
            try:
                if secrets is not None:
                    try:
                        cli('rm', '-s', session, secret_path)
                    except (OSError, subprocess.CalledProcessError):
                        pass  # The launcher normally deletes this file; stop releases the VM.
                cli('stop', '-s', session)
            except BaseException:
                record['state'] = 'needs_cleanup'
                raise
            finally:
                core.write(directory / 'run.json', record)
        else:
            record['state'] = 'needs_cleanup'
            core.write(directory / 'run.json', record)
    return 0


def verify(directory, record):
    output = directory / 'output'
    remote = json.loads((output / 'run.json').read_text())
    if any(remote[key] != record[key] for key in ('id', 'source_sha256')):
        raise ValueError('output identity mismatch')
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, expected in manifest.items():
        if sha(inside(output / 'files', name)) != expected:
            raise ValueError(f'output hash mismatch: {name}')
