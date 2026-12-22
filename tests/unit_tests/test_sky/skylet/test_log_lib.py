"""Unit tests for skylet log_lib."""

import errno
from io import StringIO
import os
import shlex
import subprocess
import tempfile
import unittest
from unittest import mock

import pytest

from sky.skylet import log_lib


@pytest.mark.parametrize('error', [errno.ENOSPC, errno.EDQUOT])
def test_slurm_log_resumes_after_partial_write(tmp_path, error):
    path = tmp_path / 'task.log'
    with log_lib.SlurmLog(str(path)) as log:
        with mock.patch.object(
                os,
                'write',
                side_effect=[2,
                             OSError(error, 'full'),
                             OSError(error, 'full')]) as output:
            log.write('progress\n')
            log.write('more\n')
            assert bytes(output.call_args_list[1].args[1]) == b'ogress\n'
        log.write('resumed\n')
    assert 'lost output from 2 writes' in path.read_text()
    assert path.read_text().endswith('resumed\n')


@pytest.mark.parametrize('error', [errno.ENOSPC, errno.EDQUOT])
def test_slurm_log_deferred_write_failure(tmp_path, error):
    close = os.close

    def deferred_error(fd: int) -> None:
        close(fd)
        raise OSError(error, 'full')

    with mock.patch.object(os, 'close', side_effect=deferred_error) as calls:
        with log_lib.SlurmLog(str(tmp_path / 'task.log')) as log:
            log.write('progress\n')
        log.close()
        calls.assert_called_once()


def test_slurm_log_does_not_hide_unrelated_errors(tmp_path):
    with log_lib.SlurmLog(str(tmp_path)) as log:
        with pytest.raises(IsADirectoryError):
            log.write('progress')


class TestLogBuffer(unittest.TestCase):
    """Test cases for LogBuffer class."""

    def test_initialization(self):
        """Test buffer initializes with correct defaults."""
        buffer = log_lib.LogBuffer()

        self.assertEqual(buffer.max_chars, log_lib.DEFAULT_LOG_CHUNK_SIZE)
        self.assertIsInstance(buffer._buffer, StringIO)
        self.assertEqual(buffer._buffer.getvalue(), '')

    def test_custom_parameters(self):
        """Test buffer initializes with custom parameters."""
        buffer = log_lib.LogBuffer(max_chars=1024)
        self.assertEqual(buffer.max_chars, 1024)

    def test_write_basic(self):
        """Test adding a single line to buffer."""
        buffer = log_lib.LogBuffer(max_chars=100)

        string = "Hello world\n"
        should_flush = buffer.write(string)

        self.assertFalse(should_flush)
        self.assertEqual(buffer._buffer.tell(), len(string))
        self.assertEqual(buffer._buffer.getvalue(), string)

    def test_write_triggers_size_flush(self):
        """Test that buffer flushes when size limit is reached."""
        buffer = log_lib.LogBuffer(max_chars=10)

        # Add a line that exceeds the size limit
        string = "This is a very long line that exceeds the buffer size\n"
        should_flush = buffer.write(string)

        self.assertTrue(should_flush)
        self.assertEqual(buffer._buffer.tell(), len(string))

    def test_flush_basic(self):
        """Test getting chunk from buffer."""
        buffer = log_lib.LogBuffer()

        buffer.write("Line 1\n")
        buffer.write("Line 2\n")
        buffer.write("Line 3\n")

        chunk = buffer.flush()

        self.assertEqual(chunk, "Line 1\nLine 2\nLine 3\n")
        self.assertEqual(buffer._buffer.tell(), 0)

    def test_flush_empty(self):
        """Test getting chunk from empty buffer."""
        buffer = log_lib.LogBuffer()

        chunk = buffer.flush()

        self.assertEqual(chunk, "")

    def test_unicode_characters(self):
        """Test buffer handles unicode characters correctly."""
        buffer = log_lib.LogBuffer()

        unicode_line = "Hello 🌍\n"
        buffer.write(unicode_line)

        # _buffer.tell() counts the number of characters,
        # not the number of bytes:
        # >>> len(unicode_line)
        # 8
        # >>> len(unicode_line.encode('utf-8'))
        # 11
        #
        # This is fine because our default chunk size is well below the
        # default grpc.max_receive_message_length which is 4MB.
        self.assertEqual(buffer._buffer.tell(), len(unicode_line))

        chunk = buffer.flush()
        self.assertEqual(chunk, unicode_line)

    def test_reset_after_flush(self):
        """Test that buffer is properly reset after getting chunk."""
        buffer = log_lib.LogBuffer()

        buffer.write("Line 1\n")
        buffer.write("Line 2\n")

        # Get chunk should reset everything
        chunk = buffer.flush()

        self.assertEqual(chunk, "Line 1\nLine 2\n")
        self.assertEqual(buffer._buffer.tell(), 0)


class TestRunWithLogTimeout(unittest.TestCase):
    """Test cases for run_with_log timeout functionality."""

    def test_process_stream_timeout_exceeded(self):
        """Test that timeout works with process_stream=True."""
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            log_path = f.name

        # Command that sleeps longer than timeout
        cmd = ['sleep', '10']
        with self.assertRaises(subprocess.TimeoutExpired):
            log_lib.run_with_log(
                cmd,
                log_path,
                process_stream=True,
                timeout=1,
            )

    def test_process_stream_timeout_not_exceeded(self):
        """Test normal completion with process_stream=True and timeout set."""
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            log_path = f.name

        # Command that completes quickly
        cmd = ['echo', 'hello']
        returncode = log_lib.run_with_log(
            cmd,
            log_path,
            process_stream=True,
            timeout=10,
        )
        self.assertEqual(returncode, 0)

    def test_no_stream_timeout_exceeded(self):
        """Test that timeout works with process_stream=False."""
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            log_path = f.name

        # Command that sleeps longer than timeout
        cmd = ['sleep', '10']
        with self.assertRaises(subprocess.TimeoutExpired):
            log_lib.run_with_log(
                cmd,
                log_path,
                process_stream=False,
                timeout=1,
            )

    def test_no_stream_timeout_not_exceeded(self):
        """Test normal completion with process_stream=False and timeout set."""
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            log_path = f.name

        # Command that completes quickly
        cmd = ['echo', 'hello']
        returncode = log_lib.run_with_log(
            cmd,
            log_path,
            process_stream=False,
            timeout=10,
        )
        self.assertEqual(returncode, 0)


@pytest.mark.parametrize('exit_code', [0, 3])
def test_command_returns_while_a_left_behind_process_holds_its_output(
        tmp_path, exit_code):
    # Like a DataLoader worker that outlives its torchrun rank on a K8s node.
    release = tmp_path / 'release'
    command = (
        f'(while [ ! -f {shlex.quote(str(release))} ]; do sleep 0.1; done) &\n'
        f'echo last line; exit {exit_code}')
    try:
        returncode = log_lib.run_bash_command_with_log(
            command, str(tmp_path / 'run.log'))
        assert returncode == exit_code
        assert 'last line' in (tmp_path / 'run.log').read_text()
    finally:
        release.touch()


if __name__ == '__main__':
    unittest.main()
