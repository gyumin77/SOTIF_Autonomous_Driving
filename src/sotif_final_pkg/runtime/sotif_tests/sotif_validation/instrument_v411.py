"""Attach one V4.11 perspective diagnostic to the existing B2 OBSERVE runner."""
import instrument_v410b2
from partial_policy_v410b2 import PreparedPartial
from visibility_v411 import VisibilityProbe


class PerspectiveShadow(PreparedPartial):
    def __init__(self):
        self.experiment = VisibilityProbe('perspective')
        super().__init__()

    def reset(self):
        super().reset()
        self.experiment.reset()
        self.diagnostic_anchor = None

    def accept_detection(self, now, stamp_ns, mask, centers):
        result = super().accept_detection(now, stamp_ns, mask, centers)
        if result['reason'] == 'exact_camera_detection':
            self.diagnostic_anchor = self.identity.lane
        return result

    def observe_camera(self, now, stamp_ns, image, state, accepted_dual=None):
        result = super().observe_camera(now, stamp_ns, image, state, accepted_dual)
        if result.get('join', {}).get('state') == 'IMAGE_CONFIRMED':
            self.diagnostic_anchor = self.identity.lane
        if result['state'] != 'SKIPPED' and self.last_frame_stamp == stamp_ns:
            result['v411_perspective'] = self.experiment.run(
                image, self.diagnostic_anchor, now, stamp_ns, state == 'NORMAL')
        if accepted_dual is not None:
            self.diagnostic_anchor = accepted_dual
        return result


if __name__ == '__main__':
    instrument_v410b2.PreparedPartial = PerspectiveShadow
    instrument_v410b2.main()
