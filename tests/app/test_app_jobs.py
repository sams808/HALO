"""Background work: a job runs off the GUI thread, reports progress, delivers its result on the GUI thread, a failure
is logged and shown once, Cancel stops it within half a second, and there is one job per key."""
import threading
import time

import pytest
from PySide6.QtCore import QThread, Qt
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget


def _gui(qapp) -> bool:
    return QThread.currentThread() is qapp.thread() and threading.current_thread() is threading.main_thread()


def test_cancel_token():
    from halosaxs.app.cancel import CancelToken, Cancelled, cancellable
    token = CancelToken()
    seen = []
    cb = cancellable(lambda i, n, msg="": seen.append((i, n, msg)), token)
    cb(0, 3, "a")
    cb(1, 3)
    assert seen == [(0, 3, "a"), (1, 3, "")] and not token.cancelled
    token.cancel()
    assert token.cancelled
    with pytest.raises(Cancelled):
        cb(2, 3, "c")
    with pytest.raises(Cancelled):
        token.check()
    assert len(seen) == 2 and not issubclass(Cancelled, Exception)      # `except Exception` lets it through
    cancellable(None, CancelToken())(0, 1)                               # no progress callback: only the check


def test_job_runs_reports_progress_and_delivers_on_the_gui_thread(qapp, wait_for, error_dialogs, monkeypatch):
    from halosaxs.app.jobs import JobManager
    from halosaxs.app.widgets import Worker
    monkeypatch.setattr(Worker, "PROGRESS_EVERY_S", 0.0)      # every step is reported (no throttle in this test)
    host = QWidget()
    mgr = JobManager(host)
    where = {}
    steps, results, ends = [], [], []

    def fn(progress):
        where["fn_is_gui"] = QThread.currentThread() is qapp.thread()
        where["fn_thread"] = threading.current_thread()
        for i in range(5):
            progress(i, 5, f"step {i}")
            time.sleep(0.01)
        return {"answer": 42}

    job = mgr.submit("sum", fn, on_done=lambda r: results.append((r, _gui(qapp))),
                     on_end=lambda state: ends.append((state, _gui(qapp))), label="adding up")
    job.progressed.connect(lambda i, n, msg: steps.append((i, n, msg, _gui(qapp))))
    assert job.is_running() and mgr.running() == ["sum"] and not mgr.idle() and mgr.job("sum") is job
    assert mgr.wait_idle(10000)
    assert where["fn_is_gui"] is False and where["fn_thread"] is not threading.main_thread()
    assert results == [({"answer": 42}, True)] and ends == [("done", True)]
    assert job.state == "done" and job.message == "done" and job.result is None      # dropped once delivered
    assert [s[:3] for s in steps] == [(i, 5, f"step {i}") for i in range(5)]
    assert all(s[3] for s in steps)                           # every progress signal arrived on the GUI thread
    assert mgr.idle() and not job.worker.isRunning() and error_dialogs == []
    host.deleteLater()


def test_progress_is_throttled_but_the_last_step_arrives(qapp):
    from halosaxs.app.jobs import JobManager
    host = QWidget()
    mgr = JobManager(host)
    steps = []
    job = mgr.submit("fast", lambda progress: [progress(i, 5000, "") for i in range(5000)] and None)
    job.progressed.connect(lambda i, n, msg: steps.append(i))
    assert mgr.wait_idle(10000)
    assert steps[0] == 0 and steps[-1] == 4999 and len(steps) < 500
    host.deleteLater()


def test_a_failure_is_propagated_once(qapp, wait_for, error_dialogs, caplog):
    from halosaxs.app.jobs import JobManager
    host = QWidget()
    mgr = JobManager(host)
    failed, done, ends = [], [], []

    def fn(progress):
        progress(0, 1, "about to fail")
        raise ValueError("the reference curve is missing")

    job = mgr.submit("bad", fn, on_done=done.append, on_failed=lambda trace: failed.append((trace, _gui(qapp))),
                     on_end=ends.append, label="fitting")
    assert mgr.wait_idle(10000)
    assert wait_for(lambda: len(error_dialogs) == 1, 5)       # the worker's own report, queued to the GUI thread
    assert job.state == "failed" and done == [] and ends == ["failed"]
    assert len(failed) == 1 and failed[0][1] is True
    assert "ValueError: the reference curve is missing" in failed[0][0] and "Traceback" in failed[0][0]
    assert job.error == failed[0][0]
    title, text, details = error_dialogs[0]
    assert title == "HALO: fitting failed" and text == "ValueError: the reference curve is missing" and "Traceback" in details
    assert any("job fitting failed" in r.getMessage() for r in caplog.records)
    # report=False: logged, the callback runs, no dialog
    mgr.submit("quiet", fn, on_failed=lambda trace: failed.append(trace), label="quiet", report=False)
    assert mgr.wait_idle(10000)
    qapp.processEvents()
    assert len(failed) == 2 and len(error_dialogs) == 1
    host.deleteLater()


def test_cancel_a_long_job_from_the_task_bar(qapp, wait_for, error_dialogs):
    from halosaxs.app.jobs import JobManager
    from halosaxs.app.widgets import TaskBar
    host = QWidget()
    lay = QVBoxLayout(host)
    bar = TaskBar(host)
    start = QPushButton("Start")
    lay.addWidget(bar)
    lay.addWidget(start)
    host.show()
    mgr = JobManager(host)
    at5 = threading.Event()
    ends, reached = [], []

    def fn(progress):
        for i in range(100):
            progress(i, 100, f"step {i}")
            reached.append(i)
            if i == 5:
                at5.set()
            time.sleep(0.05)
        return "finished"

    start.setEnabled(False)
    job = mgr.submit("fake", fn, on_done=lambda r: ends.append(("done", r)), label="a fake job", taskbar=bar,
                     on_end=lambda state: (ends.append(state), start.setEnabled(True)))
    assert bar.isVisible() and bar.cancel_btn.isVisible() and not mgr.idle() and bar.text() == "a fake job …"
    assert bar.esc_action is not None and bar.esc_action.isEnabled()
    assert wait_for(at5.is_set, 10)
    assert wait_for(lambda: bar.bar.maximum() == 100 and bar.text().startswith("step "), 5)      # progress shown
    t0 = time.monotonic()
    bar.esc_action.trigger()                                  # Esc: the TaskBar's Cancel
    assert wait_for(lambda: not job.is_running(), 2)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, elapsed
    assert job.state == "cancelled" and ends == ["cancelled"] and start.isEnabled()
    assert bar.text() == "cancelled" and not bar.cancel_btn.isVisible() and mgr.idle()
    assert not bar.esc_action.isEnabled() and max(reached) < 99 and error_dialogs == []      # a cancel is no error
    host.close()
    host.deleteLater()


def test_task_bar_shows_a_failure(qapp, wait_for, error_dialogs):
    from halosaxs.app.jobs import JobManager
    from halosaxs.app.widgets import TaskBar
    host = QWidget()
    lay = QVBoxLayout(host)
    bar = TaskBar(host)
    lay.addWidget(bar)
    host.show()
    mgr = JobManager(host)

    def fn(progress):
        raise OSError("disk unplugged")
    mgr.submit("io", fn, label="writing", taskbar=bar)
    assert mgr.wait_idle(10000)
    assert bar.text() == "failed: OSError: disk unplugged" and bar.isVisible() and not bar.cancel_btn.isVisible()
    wait_for(lambda: len(error_dialogs) == 1, 5)
    # the next job takes the strip over, and a finished job hides it
    mgr.submit("ok", lambda progress: 1, label="again", taskbar=bar)
    assert mgr.wait_idle(10000)
    assert not bar.isVisible()
    host.close()
    host.deleteLater()


def test_one_job_per_key(qapp):
    from halosaxs.app.jobs import JobManager
    host = QWidget()
    mgr = JobManager(host)
    gate = threading.Event()
    calls, got = [], []

    def fn(progress):
        calls.append(1)
        gate.wait(10)
        return "once"
    a = mgr.submit("same", fn, on_done=lambda r: got.append(("a", r)))
    b = mgr.submit("same", fn, on_done=lambda r: got.append(("b", r)))      # attaches to the running job
    assert a is b
    gate.set()
    assert mgr.wait_idle(10000)
    assert calls == [1] and got == [("a", "once"), ("b", "once")]
    c = mgr.submit("same", lambda progress: "again", on_done=lambda r: got.append(("c", r)))      # ended: a new job
    assert c is not a and mgr.wait_idle(10000) and got[-1] == ("c", "again")
    assert mgr.cancel("same") is False and mgr.cancel_all() == 0
    host.deleteLater()


def test_a_callback_that_raises_reaches_the_excepthook(qapp, excepthook_collector):
    from halosaxs.app.jobs import JobManager
    host = QWidget()
    mgr = JobManager(host)
    ends = []
    mgr.submit("cb", lambda progress: 1, on_done=lambda r: 1 / 0, on_end=ends.append)
    assert mgr.wait_idle(10000)
    assert ends == ["done"]                                   # the other callbacks still ran
    assert len(excepthook_collector) == 1 and excepthook_collector[0][0] is ZeroDivisionError
    excepthook_collector.clear()                              # expected here: do not fail the test at teardown
    host.deleteLater()


def test_jobs_of_finds_the_window_manager(qapp, window):
    from halosaxs.app import jobs
    assert jobs.of(window.curves) is window.jobs and jobs.of(window) is window.jobs
    alone = QWidget()
    m = jobs.of(alone)
    assert m is not window.jobs and jobs.of(alone) is m and m.parent() is alone
    assert jobs.all_managers(window)[0] is window.jobs
    alone.deleteLater()


def test_worker_alone_with_queued_slots(qapp, wait_for):
    """The Worker without a manager: its signals connected to slots of a GUI-thread object arrive on the GUI thread."""
    from PySide6.QtCore import QObject, Slot
    from halosaxs.app.widgets import Worker

    class Sink(QObject):
        def __init__(self):
            super().__init__()
            self.got = []

        @Slot(object)
        def done(self, result):
            self.got.append((result, QThread.currentThread() is qapp.thread()))

    sink = Sink()
    w = Worker(lambda progress: sum(range(10)), "sum", sink, report=False)
    w.done.connect(sink.done, Qt.QueuedConnection)
    w.start()
    assert wait_for(lambda: bool(sink.got), 10)
    assert sink.got == [(45, True)] and w.state == "done" and w.label == "sum"
    assert w.wait(5000)
    sink.deleteLater()
