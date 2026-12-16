"""Local cumulative checkpoint tests without a model."""
import tempfile, hashlib
from pathlib import Path
from unittest.mock import patch
import colab_runner as r
from benchmark import DATA, SFT, load_oracle
from bbo_baseline.io import write_json

def check(root):
    m='weight_adaptive'
    p=dict(input_sequences=100, refinement_rounds=5, samples_per_seed=4, final_repeats=5,
           seed=0,truth_budget=1000,max_new_tokens=160,train_epochs=1,train_batch_size=8,
           seed_batch_size=4,directions=20,search_steps=16,prompt_length=8,outer_rounds=5,
           dimension=32,methods=[m])
    manifest=dict(parameters=p,checkpoint_sha256=SFT,oracle_state_id=load_oracle(DATA).state_id,
                  input_sha256={'labeled.jsonl':hashlib.sha256((DATA/'labeled.jsonl').read_bytes()).hexdigest()})
    folder=r.GROUP/m
    write_json(folder/'manifest.json',manifest)
    write_json(folder/'results.json',dict(rounds=[]))
    out=folder/m/'outer_01'
    def stage(i):
        write_json(out/f'refine_{i:02}/finished.json',dict(attempt='attempt_001'))
    for i in range(1,5):
        stage(i)
    partial=r.pack(m)
    def fake(cmd, env):
        assert cmd[-2:]==['--max-stages','1']
        stage(5)
        write_json(out/'round_summary.json',{})
    with patch.object(r,'worker',side_effect=fake) as worker:
        path=r.run_round(m,1,{})
        assert r.run_round(m,1,{}) is None
        worker.assert_called_once()
    assert path.is_file()
    with patch.object(r,'GROUP',root/'restored'):
        assert r.restore(path)==m
        assert r.status(m)==([1],5)
        try:
            r.restore(path)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Unsafe restore')
    with patch.object(r,'GROUP',root/'partial'):
        assert r.restore(partial)==m
        assert r.status(m)==([],4)
    with patch.object(r,'GROUP',root/'fresh'):
        def fresh(cmd,env):
            number=1 if not (r.GROUP/m/m/'outer_01/round_summary.json').exists() else 2
            assert cmd[-2:]==['--max-stages',str(5 if number==1 else 6)]
            write_json(r.GROUP/m/'manifest.json',manifest)
            write_json(r.GROUP/m/'results.json',dict(rounds=[]))
            write_json(r.GROUP/m/m/f'outer_{number:02}/round_summary.json',{})
        with patch.object(r,'worker',side_effect=fresh) as worker:
            for i in (1,2):
                assert r.run_round(m,i,{}).is_file()
                assert worker.call_count==i
    print('PASS: one outer round per call, local ZIP, full and partial restore, no overwrite')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:
        with patch.object(r,'GROUP',Path(temp)/'runs'),patch.object(r,'BASE',Path(temp)):
            check(Path(temp))
