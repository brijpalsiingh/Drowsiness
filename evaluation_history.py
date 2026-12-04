"""Load saved test results without confusing different checkpoints or splits."""
import hashlib
import json
import math
from pathlib import Path

METRIC_KEYS = ('accuracy', 'closed_recall', 'macro_f1')


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def find_saved_metrics(outputs, checkpoint, signature):
    """Return (metrics, legacy). Older reports are visibly marked as unverified
    for checkpoint identity; reports predating checkpoint modification are ignored.
    """
    if not checkpoint or not signature:
        return None, False
    path = Path(checkpoint).resolve()
    try:
        stat = path.stat()
        digest = checkpoint_digest(path)
    except OSError:
        return None, False
    verified = []
    legacy = []
    for report in Path(outputs).glob('test_*/test_metrics.json'):
        try:
            modified = report.stat().st_mtime_ns
            data = json.loads(report.read_text(encoding='utf-8'))
            if not data.get('manifest_verified') or data.get('manifest_signature') != signature:
                continue
            if Path(data['checkpoint']).resolve() != path:
                continue
            if not all(isinstance(data[k], (int, float)) and math.isfinite(data[k]) and 0 <= data[k] <= 1 for k in METRIC_KEYS):
                continue
            # Internal provenance for the GUI: use the actual matched report's folder.
            data['_report_path'] = str(report.resolve())
            saved_digest = data.get('checkpoint_sha256')
            if saved_digest:
                if saved_digest == digest:
                    verified.append((modified, data))
            elif modified >= stat.st_mtime_ns:
                legacy.append((modified, data))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    if verified:
        return max(verified, key=lambda x: x[0])[1], False
    if legacy:
        return max(legacy, key=lambda x: x[0])[1], True
    return None, False
