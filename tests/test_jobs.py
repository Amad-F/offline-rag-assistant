import threading

from app.jobs import Reindexer


def test_runs_once_and_reports_idle():
    calls = []
    job = Reindexer(lambda progress: calls.append(1))
    job.request()
    assert calls == [1]
    assert job.status["status"] == "idle"


def test_request_during_a_run_triggers_one_more_pass():
    started, release = threading.Event(), threading.Event()
    passes = []

    def work(progress):
        passes.append(len(passes) + 1)
        if len(passes) == 1:
            started.set()
            release.wait(timeout=5)

    job = Reindexer(work)
    first = threading.Thread(target=job.request)
    first.start()
    started.wait(timeout=5)

    # two uploads arrive while the first pass is still going: they return straight away
    job.request()
    job.request()
    release.set()
    first.join(timeout=5)

    assert passes == [1, 2]
    assert job.status["status"] == "idle"


def test_errors_are_reported_and_the_next_request_still_runs():
    attempts = []

    def work(progress):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("disk full")

    job = Reindexer(work)
    job.request()
    assert job.status == {"status": "error", "progress": 0, "message": "disk full"}

    job.request()
    assert len(attempts) == 2
    assert job.status["status"] == "idle"
