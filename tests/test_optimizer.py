import numpy as np
import optuna
import pytest

from src.backtesting import GROUPS
from src.optimizer import open_study,trial_weights,objective_metrics,optimize


def test_exact_zero_and_valid():
    params = {"on_"+g:i==0 for i,g in enumerate(GROUPS)}
    params.update({"w_"+g:.5 for g in GROUPS})
    assert trial_weights(optuna.trial.FixedTrial(params))==[1,0,0,0,0,0]
    params["on_"+GROUPS[0]]=False
    with pytest.raises(optuna.TrialPruned):
        trial_weights(optuna.trial.FixedTrial(params))


def test_resume_and_fingerprint(tmp_path):
    meta = dict(study="test",seed=42,objective="excess")
    original = np.ones(6)/6
    study = open_study(tmp_path,meta,original)
    study.optimize(lambda t:trial_weights(t)[0],n_trials=1)
    resumed = open_study(tmp_path,meta,original)
    assert resumed.best_value==pytest.approx(1/6)
    resumed.optimize(lambda t:0,n_trials=1)
    assert len(resumed.trials)==2
    other = open_study(tmp_path,dict(meta,objective="mean"),original)
    assert other.study_name!=study.study_name


def test_block_test_access(tmp_path):
    cfg = {"backtesting":{"optimization":{"objective":"excess"}}}
    with pytest.raises(ValueError,match="validação"):
        optimize(cfg,np.zeros((100,25)),[],{},dict(validation_end=80),tmp_path,[])


def test_no_unsigned_overflow():
    assert objective_metrics(np.array([8],dtype=np.uint8),9,0)["composite"]==pytest.approx(-1.1)
