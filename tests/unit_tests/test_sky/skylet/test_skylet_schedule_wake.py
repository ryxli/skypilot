"""Slurm job drivers are started by skylet, not by the submitting srun step."""
import os
import select
import shlex
from unittest import mock

import pytest

from sky.skylet import constants
from sky.skylet import job_lib
from sky.skylet import skylet


@pytest.fixture
def runtime_dir(tmp_path, monkeypatch):
    (tmp_path / '.sky').mkdir()
    monkeypatch.setenv(constants.SKY_RUNTIME_DIR_ENV_VAR_KEY, str(tmp_path))
    return tmp_path


@pytest.fixture
def scheduler(monkeypatch):
    fake = mock.Mock()
    monkeypatch.setattr(job_lib, 'scheduler', fake)
    wait = mock.Mock()
    monkeypatch.setattr(job_lib, 'wait_for_job_completion', wait)
    return fake, wait


@pytest.mark.usefixtures('runtime_dir')
def test_listening_skylet_starts_the_job(scheduler):
    """The submitting step only queues: a driver started there dies with it."""
    fake, wait = scheduler
    schedule_fifo = skylet._open_schedule_fifo()  # pylint: disable=protected-access
    try:
        job_lib.queue_job_on_skylet(7, 'run')

        fake.queue.assert_called_once_with(7, 'run', schedule=False)
        fake.schedule_step.assert_not_called()
        wait.assert_not_called()
        readable, _, _ = select.select([schedule_fifo], [], [], 0)
        assert readable == [schedule_fifo]
    finally:
        os.close(schedule_fifo)


@pytest.mark.usefixtures('runtime_dir')
def test_without_skylet_the_step_starts_and_holds_the_job(scheduler):
    """A skylet without the FIFO (older, or not running) keeps the old path."""
    fake, wait = scheduler

    job_lib.queue_job_on_skylet(7, 'run')

    fake.schedule_step.assert_called_once_with()
    wait.assert_called_once_with(7)


def test_wake_without_reader_is_refused(runtime_dir):
    fifo_path = runtime_dir / constants.SKYLET_SCHEDULE_FIFO
    os.mkfifo(fifo_path)

    assert job_lib.wake_skylet_scheduler() is False


def test_restarted_skylet_replaces_a_stale_fifo(runtime_dir):
    stale = runtime_dir / constants.SKYLET_SCHEDULE_FIFO
    stale.write_text('not a fifo')
    schedule_fifo = skylet._open_schedule_fifo()  # pylint: disable=protected-access
    try:
        assert job_lib.wake_skylet_scheduler() is True
    finally:
        os.close(schedule_fifo)


class _StopLoop(Exception):
    pass


@pytest.mark.usefixtures('runtime_dir')
def test_skylet_starts_queued_jobs_on_start(monkeypatch, scheduler):
    """A wake-up sent while skylet restarted is lost with the old FIFO."""
    fake, _ = scheduler
    monkeypatch.setattr(skylet, 'EVENTS', [])
    order = []
    fake.schedule_step.side_effect = lambda: order.append('schedule')

    def stop_select(*_):
        order.append('select')
        raise _StopLoop

    monkeypatch.setattr(skylet.select, 'select', stop_select)

    schedule_fifo = skylet._open_schedule_fifo()  # pylint: disable=protected-access
    try:
        with pytest.raises(_StopLoop):
            skylet.run_event_loop(schedule_fifo)
    finally:
        os.close(schedule_fifo)

    assert order == ['schedule', 'select']


def test_skylet_without_fifo_leaves_jobs_to_submitters(runtime_dir,
                                                       monkeypatch):
    """A FIFO that cannot be made must not stop skylet from starting."""

    def refuse(*_):
        raise PermissionError('no FIFOs here')

    monkeypatch.setattr(skylet.os, 'mkfifo', refuse)

    assert skylet._open_schedule_fifo() is None  # pylint: disable=protected-access
    assert not (runtime_dir / constants.SKYLET_SCHEDULE_FIFO).exists()
    assert job_lib.wake_skylet_scheduler() is False


def test_generated_submit_code_compiles():
    """The codegen joins statements with ';', so it must stay expressions."""
    code = job_lib.JobLibCodeGen.queue_job_on_skylet(3, "echo 'hi'")
    source = shlex.split(code.split(' -u -c ', 1)[1])[0]

    compile(source, '<queue_job_on_skylet>', 'exec')
