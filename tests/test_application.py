"""Fluxo local com históricos artificiais isolados do banco experimental real."""
from io import BytesIO
from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest
import requests
import yaml

from src.combinations import uniform_sample,mask_to_combination
from src.data_updater import checked,update,restore_backup,fingerprint
from src.prediction_registry import Registry,serialize
from src.predictor import Predictor,export
from src.strategies import Strategies
from src import tasks

ROOT = Path(__file__).resolve().parents[1]


def workbook(n,seed=101,offset=0):
    masks = uniform_sample(n,seed)
    # Este conjunto é sintético. Mantém o mesmo prefixo independentemente do tamanho.
    rows = [[i+1+offset,(pd.Timestamp("2022-03-01")+pd.Timedelta(days=i)).strftime("%d/%m/%Y"),
             *mask_to_combination(mask)] for i,mask in enumerate(masks)]
    b = BytesIO()
    pd.DataFrame(rows,columns=["Concurso","Data Sorteio",*[f"Bola{i}" for i in range(1,16)]]).to_excel(
        b,index=False,sheet_name="LOTOFÁCIL",engine="openpyxl")
    return b.getvalue()


@pytest.fixture
def env(tmp_path):
    cfg = yaml.safe_load((ROOT/"config.yaml").read_text())
    path = tmp_path/"base.xlsx"
    cfg["data"]["path"] = str(path)
    cfg["scoring"]["normalization"]["sample_size"] = 200
    cfg["scoring"]["enabled"]["distribution"] = False
    cfg["combinations"]["cache"]["directory"] = str(tmp_path/"masks")
    reg = Registry(tmp_path/"registro.db")
    backups = tmp_path/"backups"
    update(path,workbook(25),reg,backups)
    return cfg,path,reg,backups


def test_integrated_prospective(env,tmp_path,monkeypatch):
    cfg,path,reg,backups = env
    instant = "2022-03-25T14:00:00+00:00"
    monkeypatch.setattr("src.predictor.now",lambda:instant)
    monkeypatch.setattr("src.prediction_registry.now",lambda:instant)
    p = Predictor(cfg,root=tmp_path)
    r = p.generate("original_weights",k=5,sample=300)
    assert len(r["games"])==len(r["baseline"])==5
    assert r["filters"]["exclude_previous_draws"]["distintas"]==25
    assert all(np.isclose(sum(g["contributions"].values()),g["score"]) for g in r["games"])
    assert r["games"]==p.generate("original_weights",k=5,sample=300)["games"]
    reg.register(r,p.df)
    with pytest.raises(ValueError,match="registrada"):
        reg.register(r,p.df)
    before = reg.records()[0]
    assert before["status"]=="pendente"
    monkeypatch.setattr("src.prediction_registry.now",lambda:"2022-03-27T13:00:00+00:00")
    meta = update(path,workbook(26),reg,backups)
    assert meta["avaliadas"]==1 and meta["novos"]==1
    assert reg.evaluate(checked(path))==0
    after = reg.records(26,"original_weights","prospectiva")[0]
    assert before["checksum"]==after["checksum"] and before["games"]==after["games"]
    outcome = after["evaluation"]
    for group in ["games","baseline"]:
        hits = [(g["mask"]&outcome["official"]).bit_count() for g in r[group]]
        assert hits==outcome[group]["hits"]
        assert np.isclose(outcome[group]["media"],np.mean(hits))
    assert after["history"]!=fingerprint(checked(path))
    folder = export(after,tmp_path/"exports")
    assert len(pd.read_csv(folder/"jogos.csv"))==10
    assert (folder/"execucao.json").read_text()==serialize(after)
    assert checked(Path(meta["backup"])).shape[0]==25


def test_update_rejects_incomplete_divergent_and_bad_connection(env,monkeypatch):
    _,path,reg,backups = env
    before = path.read_bytes()
    for payload in [workbook(22),workbook(26,seed=2),workbook(25,offset=-1)]:
        with pytest.raises(ValueError):
            update(path,payload,reg,backups)
    def offline(*a,**kw):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests,"get",offline)
    with pytest.raises(requests.ConnectionError):
        update(path,None,reg,backups)
    assert path.read_bytes()==before


def test_restore(env):
    _,path,reg,backups = env
    file = Path(update(path,workbook(26),reg,backups)["backup"])
    with pytest.raises(ValueError):
        restore_backup(path,file,reg)
    path.write_bytes(b"broken")
    restore_backup(path,file,reg)
    assert len(checked(path))==25
    file.write_bytes(b"invalid")
    with pytest.raises(ValueError,match="Checksum"):
        restore_backup(path,file,reg)


def test_late_registration_and_tamper(env,tmp_path):
    cfg,path,reg,backups = env
    p = Predictor(cfg,universe=uniform_sample(80),root=tmp_path)
    run = p.generate(k=4)
    update(path,workbook(26),reg,backups)
    reg.register(run,checked(path))
    assert reg.records()[0]["status"]=="retrospectiva"
    with sqlite3.connect(reg.path) as db:
        db.execute("UPDATE runs SET snapshot='{}'")
    assert reg.records()[0]["status"]=="inválida"


def test_same_day_is_not_prospective(env,tmp_path,monkeypatch):
    cfg,path,reg,backups = env
    instant = "2022-03-26T14:00:00+00:00"
    monkeypatch.setattr("src.predictor.now",lambda:instant)
    monkeypatch.setattr("src.prediction_registry.now",lambda:instant)
    p = Predictor(cfg,universe=uniform_sample(40),root=tmp_path)
    reg.register(p.generate(k=1),p.df)
    update(path,workbook(26),reg,backups)
    assert reg.records()[0]["status"]=="anterioridade incerta"


def test_custom_and_invalid_strategies(env,tmp_path):
    cfg,_,_,_ = env
    catalog = Strategies(cfg,tmp_path)
    for bad in [{"weights":[1]*6},{"version":"obsolete","weights":cfg["weights"]}]:
        with pytest.raises(ValueError):
            catalog.save("broken",bad)
    catalog.save("teste",{"weights":[1,0,0,0,0,0]})
    p = Predictor(cfg,universe=uniform_sample(150),root=tmp_path)
    r = p.generate("teste",k=2,window=15)
    assert r["weights"]["historical_frequency"]==1 and r["window"]==15
    with pytest.raises(ValueError,match="Nenhum"):
        p.generate("teste",k=1,filters={"include_numbers":list(range(1,16))})


def test_cancelled_and_duplicate_tasks(tmp_path):
    folder = tasks.launch("bt-benchmarks",{},tmp_path)
    with pytest.raises(ValueError):
        tasks.launch("bt-benchmarks",{},tmp_path)
    tasks.cancel(folder)
    for _ in range(100):
        if tasks.status(folder)["state"] not in tasks.ACTIVE:
            break
        time.sleep(.1)
    assert tasks.status(folder)["state"]=="cancelada"


def test_ui_pages(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    # Registro isolado até ao testar a ação de cadastro.
    monkeypatch.setattr("src.prediction_registry.Registry",lambda:Registry(tmp_path/"ui.sqlite3"))
    app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=40).run()
    assert len(app.sidebar.radio[0].options)==9
    assert app.sidebar.radio[0].options[:2]==["Home","Dashboard"]
    cache = ROOT/"data/processed/combinations/all_combinations.npy"
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.error and not app.exception, page
        if page=="Gerador experimental" and cache.exists():
            next(b for b in app.button if b.label.startswith("Gerar")).click().run()
            assert not app.error and not app.exception
            next(b for b in app.button if b.label.startswith("Registrar")).click().run()
            assert not app.error and not app.exception
            assert len(Registry(tmp_path/"ui.sqlite3").records())==1


def test_job_optimizer_isolated_and_resumable(env,tmp_path,monkeypatch):
    from src.optimizer import list_studies
    cfg,_,_,_ = env
    monkeypatch.chdir(tmp_path)
    cfg["backtesting"].update(min_training=5,k=3,simulations=5,bootstrap=39,
                              baseline_seeds=[1,2],cache=dict(directory="tmp_cache",max_mib=16))
    cfg["backtesting"]["modes"]["FAST"].update(draws=4,candidates=60,trials=2)
    cfg["backtesting"]["strategies"] = ["historical_only"]
    cfg["backtesting"]["optimization"]["study"]="fixture"
    folder = tmp_path/"job"
    folder.mkdir()
    (folder/"input.json").write_text(serialize(dict(block="optimize",config=cfg)))
    tasks.execute(folder)
    tasks.execute(folder)
    assert list_studies("data/processed/optimization").trials.tolist()==[2]
    v = pd.read_csv(folder/"results/optimization_validation_results.csv")
    assert v.concurso.max()<=20 and set(v.fase)=={"validation"}
    assert not (folder/"results/optimization_test_results.csv").exists()


def test_selective_report_cutoff(env,tmp_path,monkeypatch):
    import json
    import main
    cfg,path,reg,backups = env
    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text(yaml.safe_dump(cfg))
    out = Path("data/processed")
    out.mkdir(parents=True)
    checked(path).to_csv(out/"draws.csv",index=False)
    (out/"delay_statistics.csv").write_text("dezena\n1\n")
    update(path,workbook(26),reg,backups)
    monkeypatch.setattr(main,"run_engine",lambda *args:None)
    main.main("universe")
    index = json.loads((out/"report_cuts.json").read_text())
    assert index["delay_statistics.csv"]["corte"]==25
    assert index["draws.csv"]["corte"]==26
