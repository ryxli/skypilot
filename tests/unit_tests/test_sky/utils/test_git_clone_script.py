"""Tests for the remote git_clone.sh script."""
import os
import pathlib
import shutil
import subprocess

import pytest

from sky.utils import command_runner

_SCRIPT = pathlib.Path(command_runner.__file__).with_name('git_clone.sh')
_URL = 'https://github.com/org/repo.git'


def _git(*args: str, cwd: pathlib.Path) -> str:
    return subprocess.run(
        ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True).stdout.strip()


@pytest.mark.parametrize('ref_type', ['commit', 'branch'])
def test_existing_checkout_fetches_with_the_new_token(tmp_path, ref_type):
    remote = tmp_path / 'remote'
    remote.mkdir()
    _git('init', '-q', '-b', 'main', cwd=remote)
    _git('commit', '-q', '--allow-empty', '-m', 'first', cwd=remote)
    checkout = tmp_path / 'checkout'
    wrapper = tmp_path / 'bin' / 'git'
    wrapper.parent.mkdir()

    def clone(valid_token: str) -> None:
        # Only the URL with the valid token reaches the remote. Not in the Git
        # config, which would also rewrite what `git remote get-url` returns.
        wrapper.write_text(
            '#!/bin/sh\n'
            f'git={shutil.which("git")}\n'
            'case "$1" in clone|fetch)\n'
            f'  exec "$git" -c "url.{tmp_path}/expired.insteadOf=https://" '
            f'-c "url.{remote}.insteadOf='
            f'https://{valid_token}@github.com/org/repo.git" "$@";;\n'
            'esac\n'
            'exec "$git" "$@"\n')
        wrapper.chmod(0o755)
        ref = ({
            'GIT_COMMIT_HASH': _git('rev-parse', 'HEAD', cwd=remote)
        } if ref_type == 'commit' else {
            'GIT_BRANCH': 'main'
        })
        subprocess.run(
            ['bash', str(_SCRIPT), str(checkout)],
            check=True,
            env={
                'PATH': f'{wrapper.parent}:{os.environ["PATH"]}',
                'HOME': str(tmp_path),
                'GIT_CONFIG_NOSYSTEM': '1',
                'GIT_URL': _URL,
                'GIT_TOKEN': valid_token,
                **ref,
            })

    clone('first-token')
    _git('commit', '-q', '--allow-empty', '-m', 'second', cwd=remote)
    clone('second-token')

    assert (_git('rev-parse', 'HEAD', cwd=checkout) == _git('rev-parse',
                                                            'HEAD',
                                                            cwd=remote))
