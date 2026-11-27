"""electron_count_tolerance: an opt-in failure for an SCF whose grid-integrated electron count is off an integer."""

from __future__ import annotations

import json

import pytest

from autodft.engine.state_machine import ELECTRON_COUNT, _judge
from autodft.models import ComputationJob, ComputationTask, SlurmStatus, TaskStatus, TaskType
from autodft.qm.base import QMResult
from autodft.qm.orca.parser import OrcaParser
from autodft.qm.orca.retry import FailureInfo, apply_retry_strategies, build_strategies


class _Engine:
    def __init__(self, n):
        self.n = n

    def check_output(self, job_path, task_type, imag_freq_tolerance=None):
        return QMResult(success=True, checks={"Termination": True}, energy=-3781.37, electron_count=self.n)


@pytest.fixture()
def singlepoint(session, sample_state, sample_header, sample_geometry, tmp_path):
    task = ComputationTask(task_type=TaskType.singlepoint, status=TaskStatus.pending, state_id=sample_state.id,
                           header_id=sample_header.id, input_geometry_id=sample_geometry.id)
    session.add(task)
    session.commit()
    job = ComputationJob(task_id=task.id, attempt=1, slurm_jobid=1, slurm_status=SlurmStatus.COMPLETED,
                         job_path=str(tmp_path))
    session.add(job)
    session.commit()
    return task, job


def _opt_in(session, state, tolerance):
    state.metadata_json = json.dumps({"electron_count_tolerance": tolerance})
    session.add(state)
    session.commit()


@pytest.mark.parametrize("n, passes", [(306.0004, True), (305.9996, True), (306.0020, False), (306.0346, False)])
def test_an_opted_in_state_fails_a_collapsed_scf(session, sample_state, singlepoint, tmp_path, n, passes):
    task, job = singlepoint
    _opt_in(session, sample_state, 0.001)
    verdict = _judge(session, job, task, tmp_path, _Engine(n), 3)
    assert verdict.success is passes
    assert verdict.fail_reason == (None if passes else str([ELECTRON_COUNT]))


def test_without_the_option_the_count_is_not_judged(session, singlepoint, tmp_path):
    task, job = singlepoint
    assert _judge(session, job, task, tmp_path, _Engine(306.2856), 3).success is True


def test_an_output_without_a_count_passes(session, sample_state, singlepoint, tmp_path):
    task, job = singlepoint
    _opt_in(session, sample_state, 0.001)
    assert _judge(session, job, task, tmp_path, _Engine(None), 3).success is True


def test_the_parser_reads_the_last_scfs_count():
    content = "N(Total)           :      306.120000000000 electrons\nN(Total)           :      306.034617390300 electrons\n"
    assert OrcaParser.extract_electron_count(content) == pytest.approx(306.0346174)
    assert OrcaParser.extract_electron_count("no SCF here") is None


_INPUT = "!wB97X-D3 def2-QZVPD\n%maxcore 4000\n%scf\n  Convergence Tight\nend\n\n*xyzfile 0 1 input.xyz\n"


def test_a_collapsed_scf_is_retried_with_a_raised_overlap_threshold():
    failure = FailureInfo(fail_reason=str([ELECTRON_COUNT]), previous_job_path="", attempt=2)
    inp, sub = apply_retry_strategies("singlepoint", failure, _INPUT, "#SBATCH --mem=64800\n", build_strategies())
    assert inp.index("%scf\n  Sthresh 1e-6\nend\n") < inp.index("*xyzfile")
    assert sub == "#SBATCH --mem=64800\n"
    assert apply_retry_strategies("singlepoint", failure, inp, sub, build_strategies())[0] == inp


def test_other_failures_keep_the_overlap_threshold():
    failure = FailureInfo(fail_reason=str(["Termination"]), previous_job_path="", attempt=2)
    assert "Sthresh" not in apply_retry_strategies("singlepoint", failure, _INPUT, "", build_strategies())[0]
