"""Diagnostic D2 branch fitting observed ridges before lower line grouping."""
from d2_dual_shadow_v1 import DualShadow
from curve_search_v48 import search_curve


class RidgeShadow(DualShadow):
    def search(self, image, anchor, predicted, guard, diagnostics):
        lane = search_curve(image, anchor, candidate_guard=guard, diagnostics=diagnostics,
                            extended_view=True)
        if lane is not None:
            return 'extended_ridge', lane
        return super().search(image, anchor, predicted, guard, diagnostics)
