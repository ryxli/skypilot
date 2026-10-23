"""Tests for the Slurm task executor."""
# pylint: disable=protected-access
import errno
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

import pytest

from sky.skylet import constants
from sky.skylet.executor import slurm

# Step/task-scoped variables Slurm sets for the executor's own job step. A
# nested srun in the user script reads several of these as input defaults, so
# they must not leak into the user script's environment.
_STEP_SCOPED_VARS = {
    'SLURM_CPU_BIND': 'quiet,mask_cpu:0x3',
    'SLURM_CPU_BIND_LIST': '0x3',
    'SLURM_CPU_BIND_TYPE': 'mask_cpu:',
    'SLURM_CPU_BIND_VERBOSE': 'quiet',
    'SLURM_CPUS_PER_TASK': '1',
    'SLURM_TRES_PER_TASK': 'cpu=1',
    'SLURM_CPUS_ON_NODE': '2',
    'SLURM_NTASKS': '2',
    'SLURM_NPROCS': '2',
    'SLURM_NTASKS_PER_NODE': '1',
    'SLURM_TASKS_PER_NODE': '1(x2)',
    'SLURM_STEP_ID': '12',
    'SLURM_STEPID': '12',
    'SLURM_STEP_NUM_TASKS': '2',
    'SLURM_STEP_NODELIST': 'node[1-2]',
    'SLURM_SRUN_COMM_HOST': '10.0.0.1',
    'SLURM_SRUN_COMM_PORT': '33809',
    'SLURM_LAUNCH_NODE_IPADDR': '10.0.0.1',
    'SLURM_TASK_PID': '4242',
    'SLURM_PROCID': '0',
    'SLURM_LOCALID': '0',
    'SLURM_NODEID': '0',
    'SLURM_GTIDS': '0',
}

# Job-scoped variables that user scripts legitimately rely on (e.g.
# `srun --overlap --jobid=$SLURM_JOB_ID`) and must survive the unset.
_JOB_SCOPED_VARS = {
    'SLURM_JOB_ID': '18',
    'SLURM_JOBID': '18',
    'SLURM_JOB_NODELIST': 'node[1-2]',
    'SLURM_NODELIST': 'node[1-2]',
    'SLURM_JOB_NUM_NODES': '2',
    'SLURM_NNODES': '2',
    'SLURM_JOB_CPUS_PER_NODE': '48(x2)',
    'SLURM_GPUS_ON_NODE': '4',
    'SLURM_GPUS_PER_NODE': '4',
    'SLURM_MEM_PER_NODE': '409600',
    'SLURM_JOB_PARTITION': 'all',
    'SLURM_CONF': '/etc/slurm/slurm.conf',
}


def test_unset_step_scoped_slurm_env():
    """Run the unset snippet in bash and check what survives."""
    probe = '\n'.join(f'echo "{name}=${{{name}:-UNSET}}"'
                      for name in list(_STEP_SCOPED_VARS) +
                      list(_JOB_SCOPED_VARS))
    script = slurm.UNSET_STEP_SCOPED_SLURM_ENV + '\n' + probe
    env = {**_STEP_SCOPED_VARS, **_JOB_SCOPED_VARS, 'PATH': '/usr/bin:/bin'}
    out = subprocess.run(['/bin/bash', '-c', script],
                         env=env,
                         capture_output=True,
                         text=True,
                         check=True).stdout
    result = dict(
        line.split('=', maxsplit=1) for line in out.strip().splitlines())
    for name in _STEP_SCOPED_VARS:
        assert result[name] == 'UNSET', f'{name} leaked into user script env'
    for name, value in _JOB_SCOPED_VARS.items():
        assert result[name] == value, f'{name} was wrongly unset'


def test_executor_forwards_sigterm_and_returns_script_exit_code(tmp_path):
    marker = tmp_path / 'terminated'
    ready = tmp_path / 'ready'
    script = (
        f"trap 'sleep 0.2; touch {shlex.quote(str(marker))}; exit 42' TERM\n"
        f'echo $$ > {shlex.quote(str(ready))}\n'
        'while true; do sleep 0.1; done\n')
    env = dict(os.environ,
               SLURM_PROCID='0',
               SLURM_NNODES='1',
               SLURM_JOB_NODELIST='localhost')
    command = [
        sys.executable, '-c', 'from sky.skylet.executor import slurm; '
        'slurm._get_ip_address = lambda: "127.0.0.1"; slurm.main()', '--script',
        script, '--log-dir',
        str(tmp_path / 'logs'), '--cluster-num-nodes', '1', '--cluster-ips',
        '127.0.0.1'
    ]
    with subprocess.Popen(command,
                          env=env,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          text=True) as proc:
        try:
            deadline = time.monotonic() + 30
            while not ready.exists() and proc.poll() is None:
                assert time.monotonic() < deadline, 'script did not start'
                time.sleep(0.05)
            assert ready.exists(), proc.communicate(timeout=5)
            proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=15)
            assert marker.exists(), (stdout, stderr)
            assert proc.returncode == 42, (stdout, stderr)
        finally:
            if proc.poll() is None:
                proc.kill()
            if ready.exists():
                try:
                    os.killpg(int(ready.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_executor_reports_failed_task_with_inherited_log_pipes(tmp_path):
    release = tmp_path / 'release'
    script = (
        f'(while [ ! -f {shlex.quote(str(release))} ]; do sleep 0.1; done) &\n'
        'printf "last stdout"; printf "last stderr" >&2; exit 17')
    try:
        result = subprocess.run([
            sys.executable, '-c', 'from sky.skylet.executor import slurm; '
            'slurm._get_ip_address = lambda: "127.0.0.1"; slurm.main()',
            '--script', script, '--log-dir',
            str(tmp_path), '--cluster-num-nodes', '2', '--cluster-ips',
            '127.0.0.1,127.0.0.2'
        ],
                                env=dict(os.environ,
                                         SLURM_PROCID='0',
                                         SLURM_NNODES='2',
                                         SLURM_JOB_NODELIST='localhost'),
                                capture_output=True,
                                text=True,
                                timeout=15,
                                check=False)
        assert result.returncode == 17, result.stderr
        log = (tmp_path / '0-head.log').read_text()
        assert 'last stdout' in log and 'last stderr' in log
    finally:
        release.touch()


def _fail_reads_under(monkeypatch, run_done_dir, exc_factory, num_failures):
    """Makes the first num_failures reads under run_done_dir raise.

    Returns a one-element list holding how many injected failures are left, so
    callers can assert the injection actually fired.
    """
    real_listdir = os.listdir
    remaining = [num_failures]

    def fake_listdir(path):
        if str(path).startswith(str(run_done_dir)) and remaining[0] > 0:
            remaining[0] -= 1
            raise exc_factory()
        return real_listdir(path)

    monkeypatch.setattr(os, 'listdir', fake_listdir)
    return remaining


def test_wait_for_all_ranks_returns_once_every_rank_is_done(tmp_path):
    run_done_dir = tmp_path / 'run_done'
    run_done_dir.mkdir()
    for peer in range(4):
        (run_done_dir / str(peer)).touch()

    slurm._wait_for_all_ranks(str(run_done_dir), rank=0, num_nodes=4)


@pytest.mark.parametrize('is_setup', [False, True], ids=['run', 'setup'])
def test_setup_done_signal_uses_directory_listing_despite_stale_lookup(
        tmp_path, monkeypatch, is_setup):
    """Both setup and run see a shared done file despite stale path lookups."""
    signal_dir = tmp_path / 'signals'
    signal_dir.mkdir()
    done_file = signal_dir / 'setup.done'
    log_dir = tmp_path / 'logs'
    log_dir.mkdir()

    monkeypatch.setenv('SLURM_PROCID', '0')
    monkeypatch.setenv('SLURM_NNODES', '1')
    monkeypatch.setattr(slurm, '_get_ip_address', lambda: '10.0.0.1')
    monkeypatch.setattr(slurm, '_get_job_node_ips', lambda: '10.0.0.1')
    monkeypatch.setattr(slurm, 'run_bash_command_with_log', lambda *a, **kw: 0)
    monkeypatch.setattr(os.path, 'exists', lambda path: False)
    monkeypatch.setattr(os.path, 'isdir', lambda path: False)
    monkeypatch.setattr(
        os, 'listdir', lambda path: [done_file.name]
        if str(path) == str(signal_dir) else [])
    args = [
        'slurm.py', '--script', 'true', '--log-dir',
        str(log_dir), '--cluster-num-nodes', '1', '--cluster-ips', '10.0.0.1',
        '--setup-done-signal-file',
        str(done_file)
    ]
    if is_setup:
        args.append('--is-setup')
    monkeypatch.setattr(sys, 'argv', args)

    with pytest.raises(SystemExit) as exit_info:
        slurm.main()

    assert exit_info.value.code == 0


def test_wait_for_all_ranks_ignores_non_rank_done_names(tmp_path):
    """Metadata files must not let the barrier mistake a missing rank as done."""
    run_done_dir = tmp_path / 'run_done'
    run_done_dir.mkdir()
    (run_done_dir / '0').touch()
    (run_done_dir / 'metadata.json').touch()
    late = threading.Timer(1.0, (run_done_dir / '1').touch)
    late.start()
    try:
        slurm._wait_for_all_ranks(str(run_done_dir), rank=0, num_nodes=2)
    finally:
        late.cancel()

    assert (run_done_dir / '1').exists()


def test_wait_for_all_ranks_waits_for_a_late_rank(tmp_path):
    run_done_dir = tmp_path / 'run_done'
    run_done_dir.mkdir()
    (run_done_dir / '0').touch()
    (run_done_dir / '1').touch()

    # Rank 2 finishes well after the others, which is normal: the barrier has
    # no business bounding how long a peer's workload takes.
    late = threading.Timer(1.0, (run_done_dir / '2').touch)
    late.start()
    try:
        slurm._wait_for_all_ranks(str(run_done_dir), rank=1, num_nodes=3)
    finally:
        late.cancel()

    assert (run_done_dir / '2').exists()


def test_wait_for_all_ranks_survives_a_transient_error(tmp_path, monkeypatch,
                                                       capsys):
    run_done_dir = tmp_path / 'run_done'
    run_done_dir.mkdir()
    for peer in range(2):
        (run_done_dir / str(peer)).touch()
    remaining = _fail_reads_under(
        monkeypatch,
        run_done_dir,
        lambda: OSError(errno.ESTALE, 'Stale file handle'),
        num_failures=1)
    # Even with no error budget at all, one bad read followed by a good one
    # must not end the wait: the error clock only runs while reads keep
    # failing.
    monkeypatch.setattr(slurm, 'BARRIER_ERROR_TIMEOUT_SECONDS', 0)

    slurm._wait_for_all_ranks(str(run_done_dir), rank=0, num_nodes=2)

    assert remaining == [0], 'the injected error never fired'
    assert 'Gave up waiting' not in capsys.readouterr().err


def test_wait_for_all_ranks_gives_up_if_the_directory_is_removed(
        tmp_path, monkeypatch, capsys):
    # A rank that removed the directory on its way out is exactly the race
    # this barrier must not have, so nothing here removes it. If something
    # else does, the wait has to end rather than hang forever.
    run_done_dir = tmp_path / 'run_done'
    monkeypatch.setattr(slurm, 'BARRIER_ERROR_TIMEOUT_SECONDS', 0)

    slurm._wait_for_all_ranks(str(run_done_dir), rank=0, num_nodes=2)

    assert 'Gave up waiting for rank(s) [1]' in capsys.readouterr().err


def test_wait_for_all_ranks_gives_up_without_raising(tmp_path, monkeypatch,
                                                     capsys):
    run_done_dir = tmp_path / 'run_done'
    run_done_dir.mkdir()
    (run_done_dir / '1').touch()
    remaining = _fail_reads_under(
        monkeypatch,
        run_done_dir,
        lambda: OSError(errno.ESTALE, 'Stale file handle'),
        num_failures=1000)
    monkeypatch.setattr(slurm, 'BARRIER_ERROR_TIMEOUT_SECONDS', 0)

    # A barrier that cannot read the shared filesystem must not turn a
    # successful user script into a failed job.
    slurm._wait_for_all_ranks(str(run_done_dir), rank=0, num_nodes=2)

    assert remaining[0] < 1000, 'the injected error never fired'
    assert 'Gave up waiting for rank(s) [1]' in capsys.readouterr().err


def test_barrier_leaves_the_done_directory_in_place(tmp_path, monkeypatch):
    """Rank 0 must not remove the barrier directory as it leaves.

    Removing it there is the write side of the race this barrier is built to
    avoid: the ranks still polling lose the directory before they have seen
    everyone report in. Drive main() so that a cleanup call reintroduced next
    to the barrier is caught here.
    """
    cluster_home = tmp_path / 'cluster_home'
    cluster_home.mkdir()
    (cluster_home / constants.SLURM_PROCTRACK_TYPE_FILE).write_text('cgroup')
    log_dir = tmp_path / 'logs'
    log_dir.mkdir()
    run_done_dir = cluster_home / '.sky_run_done_42_7'

    monkeypatch.setenv('SLURM_PROCID', '0')
    monkeypatch.setenv('SLURM_NNODES', '2')
    monkeypatch.setenv('SLURM_JOB_ID', '42')
    monkeypatch.setenv('SLURM_STEP_ID', '7')
    monkeypatch.setattr(slurm, '_get_ip_address', lambda: '10.0.0.1')
    monkeypatch.setattr(slurm, '_get_job_node_ips',
                        lambda: '10.0.0.1\n10.0.0.2')
    monkeypatch.setattr(slurm, 'run_bash_command_with_log', lambda *a, **kw: 0)
    monkeypatch.setattr(sys, 'argv', [
        'slurm.py', '--script', 'true', '--log-dir',
        str(log_dir), '--cluster-num-nodes', '2', '--cluster-ips',
        '10.0.0.1,10.0.0.2', '--cluster-home-dir',
        str(cluster_home)
    ])

    # Stand in for rank 1, which reports in once rank 0 has created the
    # directory.
    def peer_reports_in():
        deadline = time.monotonic() + 30
        while not run_done_dir.is_dir() and time.monotonic() < deadline:
            time.sleep(0.01)
        (run_done_dir / '1').touch()

    peer = threading.Thread(target=peer_reports_in, daemon=True)
    peer.start()
    try:
        with pytest.raises(SystemExit) as exit_info:
            slurm.main()
    finally:
        peer.join(timeout=30)

    assert exit_info.value.code == 0
    assert run_done_dir.is_dir(), 'the barrier directory was removed'
    assert sorted(p.name for p in run_done_dir.iterdir()) == ['0', '1']


def test_failed_task_skips_barrier(tmp_path, monkeypatch):
    cluster_home = tmp_path / 'cluster_home'
    cluster_home.mkdir()
    (cluster_home / constants.SLURM_PROCTRACK_TYPE_FILE).write_text('cgroup')
    log_dir = tmp_path / 'logs'
    log_dir.mkdir()

    monkeypatch.setenv('SLURM_PROCID', '1')
    monkeypatch.setenv('SLURM_NNODES', '3')
    monkeypatch.setenv('SLURM_JOB_ID', '42')
    monkeypatch.setenv('SLURM_STEP_ID', '7')
    monkeypatch.setattr(slurm, '_get_ip_address', lambda: '10.0.0.2')
    monkeypatch.setattr(slurm, '_get_job_node_ips',
                        lambda: '10.0.0.1\n10.0.0.2\n10.0.0.3')
    monkeypatch.setattr(slurm, 'run_bash_command_with_log', lambda *a, **kw: 1)

    def fail_if_called(*args, **kwargs):
        raise AssertionError('failed task entered the completion barrier')

    monkeypatch.setattr(slurm, '_wait_for_all_ranks', fail_if_called)
    monkeypatch.setattr(sys, 'argv', [
        'slurm.py', '--script', 'exit 1', '--log-dir',
        str(log_dir), '--cluster-num-nodes', '3', '--cluster-ips',
        '10.0.0.1,10.0.0.2,10.0.0.3', '--cluster-home-dir',
        str(cluster_home)
    ])

    with pytest.raises(SystemExit) as exit_info:
        slurm.main()

    assert exit_info.value.code == 1
