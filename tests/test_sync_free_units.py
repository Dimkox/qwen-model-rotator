from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_sync_units_run_four_times_daily_as_user_oneshot():
    service = (ROOT / "qwen-sync-free.service").read_text()
    timer = (ROOT / "qwen-sync-free.timer").read_text()
    assert "Type=oneshot" in service
    assert "sync_free_models.py" in service
    assert "OnCalendar=*-*-* 00,06,12,18:07" in timer
    assert "Persistent=true" in timer
