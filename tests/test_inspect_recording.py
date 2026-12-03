from pipeline.replay import Recording, save_recording
from safety.contracts import Box, Detection
from scripts.inspect_recording import main


def test_prints_persons_at_the_nearest_time(tmp_path, capsys):
    dets = (Detection("person", 0.9, Box(10, 20, 30, 80)), Detection("helmet", 0.8, Box(12, 20, 20, 28)))
    rec = Recording("v.mp4", 100, 100, 10.0, 1, {}, ((0, 0.0, dets), (10, 1.0, dets)))
    path = tmp_path / "v.jsonl.gz"
    save_recording(rec, path)
    assert main([str(path), "--times", "0.9"]) == 0
    out = capsys.readouterr().out
    assert "t=1.00s" in out and "conf 0.90" in out and "20% wide x 60% tall" in out and "helmet" not in out
