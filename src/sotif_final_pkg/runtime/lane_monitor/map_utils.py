"""Map transforms, provenance and topology. Pixel coordinates refer to pixel centers."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

NAMES = ('outer', 'inner', 'center')
COLORS = {'outer': (255, 0, 0), 'inner': (0, 165, 255), 'center': (0, 0, 255)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def affine_points(points, matrix):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.c_[p, np.ones(len(p))].dot(np.asarray(matrix).T)[:, :2]


def pixel_to_world(points, lane_map):
    return affine_points(points, lane_map['pixel_to_world']['matrix'])


def world_to_pixel(points, lane_map):
    return affine_points(points, np.linalg.inv(lane_map['pixel_to_world']['matrix']))


def source_image(lane_map):
    p = Path(lane_map['source_image']['path'])
    if not p.is_file() or sha256(p) != lane_map['source_image']['sha256']:
        raise ValueError('Source texture is missing or its hash changed; regenerate the map')
    im = cv2.imread(str(p))
    if im is None or list(im.shape[:2][::-1]) != lane_map['source_image']['size_px']:
        raise ValueError('Invalid source image dimensions')
    return im


def provenance_errors(lane_map):
    errors = []
    for label, item in lane_map['sources'].items():
        p = Path(item['path'])
        if not p.is_file() or sha256(p) != item['sha256']:
            errors.append('Source changed or missing: ' + label)
    return errors


def update_world(lane_map):
    for name in NAMES:
        b = lane_map['boundaries'][name]
        b['world_xy_m'] = pixel_to_world(b['pixel_uv'], lane_map).tolist()
    lane_map['regions'] = {
        'outer_band': {'shell': 'outer', 'hole': 'center'},
        'inner_band': {'shell': 'center', 'hole': 'inner'},
        'lane1': None, 'lane2': None,
        'identity_status': 'unconfirmed; outer_band and inner_band are geometric labels only'}


def validate_map(lane_map):
    """Reject nonfinite, self-intersecting and nonnested polygons without extra dependencies."""
    errors = []
    polys = {}
    for name in NAMES:
        b = lane_map['boundaries'][name]
        p = np.asarray(b['world_xy_m'], dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 4 or not np.isfinite(p).all():
            errors.append('Invalid boundary: ' + name)
            continue
        if not np.allclose(pixel_to_world(b['pixel_uv'], lane_map), p, atol=1e-9):
            errors.append('Pixel/world data disagree: ' + name)
        if b.get('marking_width_m', 0) <= 0 or b.get('uncertainty_m', -1) < 0:
            errors.append('Invalid width or uncertainty: ' + name)
        if len(b.get('direct_white_support', [])) != len(p):
            errors.append('Support array length mismatch: ' + name)
        if np.any(np.linalg.norm(np.roll(p, -1, axis=0)-p, axis=1) < 1e-9):
            errors.append('Zero length segment: ' + name)
        # Vectorized segment intersections, excluding adjacent edges.
        q = np.roll(p, -1, axis=0)
        r = q - p
        def cross(a, b):
            return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
        den = cross(r[:, None], r[None, :])
        delta = p[None, :] - p[:, None]
        safe = np.where(abs(den) > 1e-12, den, 1)
        t = cross(delta, r[None, :])/safe
        u = cross(delta, r[:, None])/safe
        hit = (abs(den) > 1e-12) & (t > 1e-8) & (t < 1-1e-8) & (u > 1e-8) & (u < 1-1e-8)
        if hit.any():
            errors.append('Self intersection: ' + name)
        polys[name] = p.astype(np.float32)
    for outer, inner in [('outer', 'center'), ('center', 'inner')]:
        if outer in polys and inner in polys:
            if not all(cv2.pointPolygonTest(polys[outer], tuple(map(float, p)), False) > 0 for p in polys[inner]):
                errors.append('Invalid nesting: ' + outer + '/' + inner)
            # Vertices alone do not prove containment for concave polygons.
            a, b = polys[outer], polys[inner]
            for start, end in zip(b, np.roll(b, -1, axis=0)):
                for t in np.linspace(0, 1, max(2, int(np.linalg.norm(end-start)/0.02))):
                    if cv2.pointPolygonTest(a, tuple(map(float, start+t*(end-start))), False) <= 0:
                        errors.append('Nested edge leaves polygon: ' + inner)
                        break
    return sorted(set(errors))


def polyline(image, pts, color, dashed=False, thickness=2):
    p = np.asarray(pts, float)
    if not dashed:
        cv2.polylines(image, [np.rint(p).astype(np.int32)], True, color, thickness, cv2.LINE_AA)
        return
    phase = 0.0
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        d = np.linalg.norm(b-a)
        if d < 1e-9:
            continue
        for t in np.arange(0, d, 1.0):
            if int((phase+t)/12) % 2 == 0:
                cv2.line(image, tuple(np.rint(a+(b-a)*t/d).astype(int)),
                         tuple(np.rint(a+(b-a)*min(t+1,d)/d).astype(int)), color, thickness, cv2.LINE_AA)
        phase += d


def overlay(lane_map, annotate=True):
    im = source_image(lane_map)
    for name in NAMES:
        boundary = lane_map['boundaries'][name]
        polyline(im, boundary['pixel_uv'], COLORS[name], name == 'center')
        if name == 'center':
            for point, support in zip(boundary['pixel_uv'][::5], boundary['direct_white_support'][::5]):
                if not support:
                    cv2.circle(im, tuple(np.rint(point).astype(int)), 2, (255, 0, 255), -1)
    if annotate:
        cv2.rectangle(im, (0, im.shape[0]-29), (im.shape[1], im.shape[0]), (25,25,25), -1)
        cv2.putText(im, 'ESTIMATED | blue outer | orange inner | red dashed divider | magenta: interpolated divider',
                    (8, im.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
    return im
