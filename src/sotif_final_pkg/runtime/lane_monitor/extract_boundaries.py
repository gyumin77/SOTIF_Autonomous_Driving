#!/usr/bin/env python3
"""Extract this world's road annulus, then fit its divider to observed white dashes."""
import argparse
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from map_utils import save_json, sha256, update_world, validate_map, overlay
from vehicle_geometry import inspect_vehicle


def resample(contour, spacing=3.0, smooth=2):
    p = np.asarray(contour, float).reshape(-1, 2)
    p = np.vstack((p, p[0]))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s, unique = np.unique(s, return_index=True)
    p = p[unique]
    t = np.arange(0, s[-1], spacing)
    p = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    for _ in range(smooth):
        p = (np.roll(p, 1, axis=0)+2*p+np.roll(p, -1, axis=0))/4
    return p


def contours(mask):
    return cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]


def white_snap(p, white, search=7):
    """Estimate line centers by a normal profile, retaining the road-derived prior."""
    tangent = np.roll(p, -2, axis=0)-np.roll(p, 2, axis=0)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-9)
    offsets = np.linspace(-search, search, 4*search+1)
    samples = p[:, None, :] + normal[:, None, :]*offsets[None, :, None]
    values = cv2.remap(white.astype(np.float32), samples[:, :, 0].astype(np.float32),
                       samples[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    weights = values * np.exp(-0.5*(offsets/4)**2)[None, :]
    observed = values.sum(axis=1) > 2
    shift = (weights*offsets).sum(axis=1)/np.maximum(weights.sum(axis=1), 1e-9)
    shift[~observed] = 0
    return p+normal*shift[:, None], observed


def extract(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Actual dominant road BGR=(72,71,76), infield=(121,118,116).
    dark = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] < 105) & (hsv[:, :, 2] > 40)).astype(np.uint8)
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if count < 2:
        raise ValueError('No road component found')
    road = (labels == (1+np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs = sorted(contours(road), key=cv2.contourArea, reverse=True)
    if len(cs) < 2 or cv2.contourArea(cs[1]) < 0.15*image.shape[0]*image.shape[1]:
        raise ValueError('Expected a road annulus; inspect segmentation')
    outer, inner = resample(cs[0]), resample(cs[1])
    white = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 190)).astype(np.uint8)
    outer, observed_outer = white_snap(outer, white)
    inner, observed_inner = white_snap(inner, white)
    # Road distance bisector is only a prior, never asserted to be ground truth.
    inside_outer = np.zeros_like(road)
    inside_inner = np.zeros_like(road)
    cv2.fillPoly(inside_outer, [np.rint(outer).astype(np.int32)], 1)
    cv2.fillPoly(inside_inner, [np.rint(inner).astype(np.int32)], 1)
    do = cv2.distanceTransform(inside_outer, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    di = cv2.distanceTransform(1-inside_inner, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    core = ((do > di) & (inside_outer > 0)).astype(np.uint8)
    prior = resample(max(contours(core), key=cv2.contourArea))
    tangent = np.roll(prior, -2, axis=0)-np.roll(prior, 2, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    # Keep elongated, small, tangent-aligned white components in the center corridor.
    n, labs, st, centers = cv2.connectedComponentsWithStats(white)
    accepted = np.zeros_like(road)
    for k in range(1, n):
        if not 12 <= st[k, cv2.CC_STAT_AREA] <= 400:
            continue
        yy, xx = np.nonzero(labs == k)
        points = np.c_[xx, yy]
        j = np.argmin(np.sum((prior-centers[k])**2, axis=1))
        if np.linalg.norm(prior[j]-centers[k]) > 14:
            continue
        vals, vecs = np.linalg.eigh(np.cov(points.T))
        if vals[-1] < 4*max(vals[0], 0.1) or abs(vecs[:, -1].dot(tangent[j])) < 0.90:
            continue
        accepted[labs == k] = 1
    snapped, supported = white_snap(prior, accepted, search=12)
    # Interpolate offsets through gaps between dashes, with periodic smoothing.
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    shift = ((snapped-prior)*normal).sum(axis=1)
    ids = np.flatnonzero(supported)
    if len(ids) < 10:
        raise ValueError('Insufficient observed divider support; manual annotation required')
    idx = np.arange(len(prior))
    shift = np.interp(idx, np.r_[ids-len(prior), ids, ids+len(prior)], np.tile(shift[ids], 3))
    for _ in range(15):
        shift = (np.roll(shift, 1)+2*shift+np.roll(shift, -1))/4
    center = prior+normal*shift[:, None]
    return {'outer': (outer, observed_outer), 'inner': (inner, observed_inner),
            'center': (center, supported)}, road, accepted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', type=Path, default=Path.home()/'AI_driving')
    ap.add_argument('--output', type=Path, default=Path(__file__).parent/'data')
    args = ap.parse_args()
    project, output = args.project.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    world = project/'src/simulation_pkg/worlds/track.world'
    root = ET.parse(world).getroot()
    ground = root.find(".//world/model[@name='ground']")
    visual = ground.find('link/visual')
    size = list(map(float, visual.findtext('geometry/plane/size').split()))
    pose = list(map(float, ground.findtext('pose').split()))
    if pose[3:5] != [0.0, 0.0] or visual.findtext('geometry/plane/normal') != '0 0 1':
        raise ValueError('Only horizontal +Z planes are supported')
    for element in [ground.find('link'), visual]:
        if any(float(v) != 0 for v in element.findtext('pose', '0 0 0 0 0 0').split()):
            raise ValueError('Nonzero link/visual pose requires composed transform support')
    script = visual.find('material/script')
    uris = [e.text for e in script.findall('uri')]
    model = uris[0].split('model://', 1)[1].split('/')[0]
    material = project/f'src/simulation_pkg/models/{model}/materials/scripts/track.material'
    material_name = script.findtext('name')
    text = material.read_text()
    if not re.search(r'\bmaterial\s+'+re.escape(material_name)+r'\s*\{', text):
        raise ValueError('Referenced material is missing')
    texture_name = re.search(r'\btexture\s+(\S+)', text).group(1)
    texture = material.parent.parent/'textures'/texture_name
    image = cv2.imread(str(texture))
    if image is None:
        raise ValueError('Cannot load referenced texture')
    h, w = image.shape[:2]
    c, s = np.cos(pose[5]), np.sin(pose[5])
    # Native unit_plane probe establishes local x=u-.5 and local y=.5-v.
    local = np.array([[size[0]/w, 0, size[0]*(0.5/w-0.5)],
                      [0, -size[1]/h, size[1]*(0.5-0.5/h)], [0, 0, 1.]])
    rotation = np.array([[c, -s, pose[0]], [s, c, pose[1]], [0, 0, 1]])
    vehicle_path = project/'src/simulation_pkg/models/prius_hybrid/model.sdf'
    files = {'world': world, 'material': material, 'texture': texture, 'vehicle_sdf': vehicle_path}
    candidates = []
    for p in list(project.rglob(texture_name))+list((Path.home()/'.gazebo/models').glob(f'{model}/materials/textures/{texture_name}')):
        candidates.append({'path': str(p), 'sha256': sha256(p), 'matches_referenced_texture': sha256(p) == sha256(texture)})
    lane_map = {
        'schema_version': 1,
        'source_image': {'path': str(texture), 'sha256': sha256(texture), 'size_px': [w, h]},
        'sources': {k: {'path': str(p), 'sha256': sha256(p)} for k, p in files.items()},
        'asset_resolution': {'world_material': material_name, 'world_uris': uris, 'texture_candidates': candidates,
                             'runtime_resource_resolution_verified': False, 'GAZEBO_MODEL_PATH': os.environ.get('GAZEBO_MODEL_PATH', '')},
        'ground_plane': {'size_m': size, 'pose_xyz_rpy': pose, 'normal': [0, 0, 1]},
        'pixel_to_world': {'matrix': (rotation@local).tolist(), 'pixel_convention': 'integer coordinates are pixel centers; image edges at -0.5 and size-0.5',
                           'mesh_uv_status': 'verified against installed Gazebo 11 unit_plane without starting simulation',
                           'landmark_alignment_status': 'unverified'},
        'validation': {'status': 'unverified', 'boundaries_reviewed': False,
                       'alignment_verified': False, 'lane_identities_confirmed': False,
                       'evidence': [], 'reason': 'Automatic estimates; no live landmark or vehicle comparison yet'},
        'boundaries': {}}
    result, road, accepted = extract(image)
    mpp = max(size[0]/w, size[1]/h)
    for name, (points, observed) in result.items():
        lane_map['boundaries'][name] = {
            'pixel_uv': points.tolist(), 'closed': True,
            'method': 'color road topology + normal white-line fit' if name != 'center' else 'road distance bisector + tangent-aligned observed dash fit + gap interpolation',
            'status': 'estimated_unverified', 'direct_white_support': observed.tolist(),
            'observed_fraction': float(np.mean(observed)),
            'marking_width_m': 3.5*mpp, 'marking_width_status': 'nominal image-derived estimate; review required',
            'uncertainty_m': (3 if name != 'center' else 8)*mpp,
            'uncertainty_status': 'conservative engineering margin; not a calibrated error bound'}
    update_world(lane_map)
    errors = validate_map(lane_map)
    if errors:
        raise ValueError('; '.join(errors))
    lane_map['validation']['status'] = 'static_checks_passed_runtime_unverified'
    lane_map['validation']['evidence'] = ['source SHA256 hashes', 'finite coordinates', 'pixel/world consistency', 'self-intersection test', 'nesting with edge sampling', 'Gazebo unit_plane UV probe in ../evidence/plane_uv_probe.txt']
    save_json(output/'lane_boundaries.json', lane_map)
    save_json(output/'vehicle_geometry.json', inspect_vehicle(vehicle_path))
    cv2.imwrite(str(output/'track_overlay.png'), overlay(lane_map))
    cv2.imwrite(str(output/'road_mask.png'), road*255)
    cv2.imwrite(str(output/'accepted_divider_marks.png'), accepted*255)
    print('Generated unverified lane map:', output/'lane_boundaries.json')
    print('Boundary support:', {k: round(v['observed_fraction'], 3) for k, v in lane_map['boundaries'].items()})


if __name__ == '__main__':
    main()
