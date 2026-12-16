"""Live subprocess output for terminals AND notebooks, including idle heartbeat."""
from pathlib import Path
import os
import queue
import signal
import subprocess
import threading
import time


def run_live(command, log_path, label='run', heartbeat=30, process_group=False):
    if process_group and os.name != 'posix':
        raise RuntimeError('Process-group cancellation requires a Linux/POSIX runtime')
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    started = time.monotonic()
    with Path(log_path).open('a', encoding='utf-8') as log:
        def emit(line):
            text = f'[{label}] {line.rstrip()}'
            print(text, flush=True)
            log.write(text + '\n')
            log.flush()
        emit('starting')
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env, bufsize=1,
                              start_new_session=process_group) as process:
            messages = queue.Queue()
            def read():
                try:
                    for line in process.stdout:
                        messages.put(line)
                finally:
                    messages.put(None)
            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            try:
                while True:
                    try:
                        line = messages.get(timeout=heartbeat)
                    except queue.Empty:
                        emit(f'process active; elapsed {(time.monotonic() - started) / 60:.1f} min; waiting for next progress update')
                        continue
                    if line is None:
                        break
                    emit(line)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                if process.poll() is None:
                    if process_group:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    else:
                        process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if process_group:
                    # Also stop any training/search descendants whose parent already exited.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                raise
    return time.monotonic() - started
