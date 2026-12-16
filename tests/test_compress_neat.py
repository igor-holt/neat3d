import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
import jax.numpy as jnp

spec = importlib.util.spec_from_file_location('compress_neat', Path(__file__).resolve().parents[1] / 'py/compress_neat.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def oracle(objs):
    remaining = set(range(len(objs)))
    fronts = []
    while remaining:
        front = {i for i in remaining if not any(
            all(a <= b for a, b in zip(objs[j], objs[i])) and
            any(a < b for a, b in zip(objs[j], objs[i])) for j in remaining)}
        fronts.append(front)
        remaining -= front
    return fronts


def test_chain():
    a = np.array([[1,1],[2,2],[3,3]])
    assert m.pareto_select(a, 3).tolist() == [0,1,2]
    assert m.pareto_select(a, 1).tolist() == [0]


def test_fronts_not_counts():
    a = np.array([[0,3],[1,2],[2,1],[3,0],[3,3],[0,4],[0,5]])
    assert [f.tolist() for f in m.nondominated_fronts(a)] == [[0,1,2,3],[4,5],[6]]
    assert set(m.pareto_select(a, 6)) == set(range(6))


def test_crowding_and_duplicates():
    a = np.array([[0,4],[0,4],[1,3],[2,2],[3,1],[4,0],[4,0]])
    assert m.pareto_select(a, 2).tolist() == [0,5]
    assert m.pareto_select(a, 5).tolist() == [0,5,2,3,4]
    assert m.pareto_select(a, 7).tolist() == [0,5,2,3,4,1,6]
    assert m.pareto_select(np.ones((4,2)),4).tolist() == [0,1,2,3]


def test_oracle_and_permutations():
    rng = np.random.default_rng(593)
    for n in range(1, 31):
        for _ in range(5):
            a = rng.integers(0, 10, (n, 2))
            perm = rng.permutation(n)
            assert [set(f) for f in m.nondominated_fronts(a)] == oracle(a)
            assert [set(perm[f]) for f in m.nondominated_fronts(a[perm])] == oracle(a)
            order = m.pareto_select(a,n)
            assert len(set(order)) == n
            rank = {i:r for r,f in enumerate(oracle(a)) for i in f}
            assert [rank[i] for i in order] == sorted(rank.values())


@pytest.mark.parametrize('bad', [np.array([[np.nan,0]]), np.array([[0,np.inf]]), np.ones((2,3))])
def test_invalid_objectives(bad):
    with pytest.raises(ValueError): m.pareto_select(bad,1)


def test_survivor_count():
    assert m.pareto_select(np.ones((2,2)),0).size == 0
    assert m.pareto_select(np.empty((0,2)),0).size == 0
    with pytest.raises(ValueError): m.pareto_select(np.ones((2,2)),3)


def test_projection_export():
    x = jnp.array([[1.,1.,1.]])
    w = [jnp.ones((2,3,1)), jnp.full((2,1,3),4.)]
    e1, ec, curve = m.pop_fitness(w,x,5)
    assert np.array_equal(np.asarray(curve),np.full((2,5),.25))
    rec = m.export_embedding(w,x,['a'],0)
    assert rec['recon'] == [[1.5]*3]
    single = [v[0] for v in w]
    assert m.encode_decode_cycle(single,x,5) == (.25,.25,[.25]*5)
    assert np.array_equal(np.asarray(m.forward(single,x.reshape(-1))),[1.5]*3)
    assert np.mean((np.asarray(rec['recon'])-np.asarray(x))**2) == float(e1[0])
    with pytest.raises(ValueError): m.pop_fitness(w,x,0)


def test_report_front_and_tie():
    a = np.array([[1,2],[2,1],[4,4],[2,1],[4,0]])
    # (2,1) and (4,0) score 2; lower errC wins.
    idx, front = m.pareto_result(a,6)
    assert idx == 4
    assert front == [[6,1,2],[6,2,1],[6,2,1],[6,4,0]]


def test_run_world_json(tmp_path, monkeypatch):
    x = np.array([[.7,-.1,.2],[-.2,.1,-.3],[.1,.8,.2]],dtype=np.float32)
    ids = ['a','b','c']
    (tmp_path/'layout_t.json').write_text(json.dumps({'positions':dict(zip(ids,x.tolist()))}))
    (tmp_path/'world_t.json').write_text(json.dumps({'nodes':[{'id':i} for i in ids]}))
    monkeypatch.setattr(m,'DATA',str(tmp_path))
    monkeypatch.setattr(m,'RESULTS',str(tmp_path))
    monkeypatch.setattr(m,'ARCHS',[{'latent':2,'hidden':4}])
    evolve = m.evolve
    monkeypatch.setattr(m,'evolve',lambda *a,**kw:evolve(*a,**kw,P=12,G=3,elite=2))
    m.run_world('t')
    for mode in ['cppn','direct']:
        p=json.loads((tmp_path/f'pareto_t_2_4_{mode}.json').read_text())
        e=json.loads((tmp_path/f'embedding_t_2_4_{mode}.json').read_text())
        assert p['cycles']==5 and e['k']==2 and e['ids']==ids
        assert np.max(np.abs(e['recon']))<=1.5
        assert np.isclose(np.mean((np.asarray(e['recon'])-x)**2),p['err1'],rtol=1e-6,atol=1e-7)
        points=np.asarray(p['pareto'])[:,1:]
        assert len(oracle(points))==1
        assert [p['compression_ratio'],p['err1'],p['errC']] in p['pareto']


def test_mode_ties():
    a = {'err1': .2, 'errC': .3}
    b = {'err1': .1, 'errC': .3}
    assert m.compare_representatives(a,b) == ('direct',True,False)
    assert m.compare_representatives(a,a) == ('cppn',True,True)
    assert m.compare_representatives(a,{'err1':0.,'errC':.4}) == ('cppn',False,False)


def test_no_qualifying_architecture(tmp_path, monkeypatch, capsys):
    (tmp_path/'layout_t.json').touch()
    monkeypatch.setattr(m,'DATA',str(tmp_path))
    monkeypatch.setattr(m,'RESULTS',str(tmp_path))
    monkeypatch.setattr(m.sys,'argv',['compress_neat.py','t'])
    monkeypatch.setattr(m,'run_world',lambda _: {'archs':[{
        'ratio':6.,'hidden':4,'latent':2,'winner':'cppn',
        'cppn':{'err1':.1,'errC':.2},'direct':{'err1':.1,'errC':.3}}]})
    m.main()
    out = capsys.readouterr().out
    assert 'NO QUALIFYING t' in out and 'BEST t' not in out
