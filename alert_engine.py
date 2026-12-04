"""Time-based monitoring of *observed eye closure*, not a diagnosis of fatigue."""
from dataclasses import dataclass

@dataclass
class AlertSettings:
    caution_s: float = 0.5
    warning_s: float = 1.5
    recovery_s: float = 0.3

class AlertEngine:
    def __init__(self, settings=None):
        self.settings = settings or AlertSettings()
        self.reset()

    def reset(self):
        self.closed_since = None
        self.open_since = None
        self.alarm_sent = False
        self.status = 'Tracking Unavailable'

    def update(self, observation: str, timestamp: float):
        """Return status, confirmed closure duration, and new-alarm-event flag.

        observation: 'Closed', 'Open', or 'Uncertain'. Missing face => Uncertain.
        A continuous closed period is reset on uncertainty and after recovery.
        """
        s = self.settings
        if observation not in ('Open', 'Closed'):
            self.reset()
            return 'Tracking Unavailable', 0.0, False
        if observation == 'Open':
            self.closed_since = None
            if self.open_since is None:
                self.open_since = timestamp
            if timestamp - self.open_since >= s.recovery_s:
                self.alarm_sent = False
            self.status = 'Normal' if not self.alarm_sent else 'Recovery'
            return self.status, 0.0, False
        # Closed
        self.open_since = None
        if self.closed_since is None:
            self.closed_since = timestamp
        duration = max(0.0, timestamp - self.closed_since)
        if duration >= s.warning_s:
            self.status = 'Warning'
            alarm = not self.alarm_sent
            self.alarm_sent = True
            return self.status, duration, alarm
        if duration >= s.caution_s:
            self.status = 'Caution'
        else:
            self.status = 'Monitoring'
        return self.status, duration, False
