from pathlib import Path
from real2sim_benchmark.scorer import score_task

def test_fixture_photo_score():
    root=Path(__file__).parent/'fixtures'/'tiny_scene'
    result=score_task(root/'task.json',root/'prediction')
    assert result['status']=='PASS'
    assert result['tracks']['photo']['covered_count']==2
    assert result['tracks']['photo']['psnr_db']['mean'] > 20

def test_missing_hidden_reference_is_not_pass():
    root=Path(__file__).parent/'fixtures'/'tiny_scene'
    pred=root/'prediction'
    missing=pred/'photo'/'frame_001.png'; backup=pred/'photo'/'frame_001.bak'
    missing.rename(backup)
    try:
        result=score_task(root/'task.json',pred)
        assert result['status']=='PARTIAL'
        assert result['tracks']['photo']['missing']
    finally:
        backup.rename(missing)
