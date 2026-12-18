"""V4.9 experiments preserve the V4.6 search and refine validated dual candidates."""
from shared_curve_v49 import refine
from core_v46 import search_lower_lane, search_lower_reacquire


def search_lower_refined(image, anchor, predicted_centers=None, **kwargs):
    lane = search_lower_lane(image, anchor, predicted_centers, **kwargs)
    shared = {key: kwargs[key] for key in ('min_contrast', 'candidate_guard', 'diagnostics')
              if key in kwargs}
    return refine(image, lane, anchor, **shared)


def search_global_refined(image, anchor, **kwargs):
    lane = search_lower_reacquire(image, anchor, **kwargs)
    shared = {key: kwargs[key] for key in ('min_contrast', 'candidate_guard', 'diagnostics')
              if key in kwargs}
    return refine(image, lane, anchor, **shared)
