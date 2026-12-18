"""Independent asset audit and passive Gazebo state comparison. Never fits offsets."""
import argparse
from collections import deque
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from map_utils import load_json, save_json, pixel_to_world, world_to_pixel, sha256
from vehicle_geometry import pose_matrix, parse_pose
from odometry import quaternion_matrix, matrix_quaternion, convert_pose

HERE = Path(__file__).resolve().parent


def forward_xy(matrix):
    """Physical forward is chassis -Y, not the chassis +X yaw axis."""
    direction = matrix[:2, :3] @ np.array([0., -1., 0.])
    return direction / np.linalg.norm(direction)


def pose_from_message(pose):
    p, q = pose.position, pose.orientation
    matrix, _ = quaternion_matrix([q.x, q.y, q.z, q.w])
    matrix[:3, 3] = [p.x, p.y, p.z]
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite Gazebo truth pose')
    return matrix


def pose_error(predicted, actual):
    relative = predicted[:3, :3].T @ actual[:3, :3]
    # atan2 is stable at zero where acos(trace) loses precision.
    sine = np.linalg.norm([relative[2,1]-relative[1,2], relative[0,2]-relative[2,0], relative[1,0]-relative[0,1]])/2
    cosine = np.clip((np.trace(relative)-1)/2, -1, 1)
    return dict(position_error_m=float(np.linalg.norm(predicted[:3,3]-actual[:3,3])),
                rotation_error_rad=float(math.atan2(sine, cosine)))


def audit_map(lane_map):
    """Reconstruct ground projection from source SDF, independently of saved affine."""
    world_path = Path(lane_map['sources']['world']['path'])
    ground = ET.parse(world_path).getroot().find(".//world/model[@name='ground']")
    link = ground.find("link[@name='ground']")
    visual = link.find("visual[@name='ground_visual']")
    matrix = pose_matrix(parse_pose(ground.find('pose'))) @ pose_matrix(parse_pose(link.find('pose'))) @ pose_matrix(parse_pose(visual.find('pose')))
    normal = list(map(float, visual.findtext('geometry/plane/normal').split()))
    if normal != [0,0,1] or not np.allclose(matrix[2,:3], [0,0,1]):
        raise ValueError('Only horizontal +Z ground visuals are supported')
    size = np.array(list(map(float, visual.findtext('geometry/plane/size').split())))
    width, height = lane_map['source_image']['size_px']
    material = Path(lane_map['sources']['material']['path']).read_text()
    name = visual.findtext('material/script/name')
    # This project's single material has no UV transforms or tiling.
    if len(re.findall(r'\bmaterial\s+\S+\s*\{', material)) != 1 or not re.search(r'\bmaterial\s+'+re.escape(name)+r'\s*\{', material):
        raise ValueError('Ambiguous material selection')
    if re.search(r'\b(scale|scroll|rotate|transform|wave_xform|anim_texture|env_map)\b', material):
        raise ValueError('Texture UV transforms require explicit handling')
    texture = re.search(r'\btexture\s+(\S+)', material).group(1)
    if texture != Path(lane_map['source_image']['path']).name:
        raise ValueError('World material and monitor texture disagree')
    pixels = np.array([[-.5,-.5], [width-.5,-.5], [-.5,height-.5],
                       [width-.5,height-.5], [180.,220.], [900.,700.]])
    local = np.c_[((pixels[:,0]+.5)/width-.5)*size[0],
                  (.5-(pixels[:,1]+.5)/height)*size[1], np.zeros(len(pixels)), np.ones(len(pixels))]
    expected = (matrix @ local.T).T[:,:2]
    actual = pixel_to_world(pixels, lane_map)
    errors = np.linalg.norm(actual-expected, axis=1)
    pixel_errors = np.linalg.norm(world_to_pixel(expected, lane_map)-pixels, axis=1)
    return dict(status='STATIC_CONSISTENT' if max(errors) < 1e-8 else 'UNKNOWN',
                world_path=str(world_path), world_sha256=sha256(world_path),
                material_name=name, texture=texture, plane_size_m=size.tolist(),
                plane_world_matrix=matrix.tolist(),
                max_world_error_m=float(max(errors)), max_pixel_error_px=float(max(pixel_errors)),
                landmarks=[dict(pixel_uv=p.tolist(), sdf_world_xy_m=w.tolist(), map_world_xy_m=a.tolist(),
                                error_m=float(e)) for p,w,a,e in zip(pixels, expected, actual, errors)],
                live_landmarks_verified=False,
                note='SDF/UV arithmetic checks only; these are not measured Gazebo runtime landmarks.')


class RuntimeAlignment:
    """Compare world/base_link odometry with independent world model/link states.

    State arrays are headerless. Receipt /clock times bound association error;
    this is not a claim of exact synchronization. No pose is changed by this class.
    """
    def __init__(self, model='ego_vehicle', max_skew=.03, position_tolerance=.15, angle_tolerance=.03, separation=5.):
        self.model = model
        self.max_skew, self.position_tolerance = max_skew, position_tolerance
        self.angle_tolerance, self.separation = angle_tolerance, separation
        self.states = {kind: deque(maxlen=120) for kind in ('model','link')}
        self.locations = []
        self.last_stamp = None
        self.latest = dict(status='UNKNOWN', reason='No independent Gazebo model/link states received')

    def receive(self, kind, names, matrices, stamp):
        if not math.isfinite(stamp) or stamp <= 0:
            return  # no usable /clock receipt time
        if len(names) != len(matrices) or len(set(names)) != len(names):
            raise ValueError('Malformed Gazebo state array')
        if self.states[kind] and stamp < self.states[kind][-1][0]:
            self.reset()
        self.states[kind].append((stamp, dict(zip(names, matrices))))

    def reset(self):
        for queue in self.states.values(): queue.clear()
        self.locations.clear()
        self.last_stamp = None

    def check(self, result):
        stamp = result['stamp_s']
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.reset()
        self.last_stamp = stamp
        output = dict(status='UNKNOWN', stamp_s=stamp, reason='Missing or stale independent Gazebo model/link poses',
                      separated_locations=len(self.locations), comparisons={},
                      thresholds=dict(max_receipt_skew_s=self.max_skew, position_m=self.position_tolerance,
                                      rotation_rad=self.angle_tolerance, separation_m=self.separation))
        if not result.get('reported_pose'):
            return output
        snapshots = {}
        for kind, queue in self.states.items():
            if not queue: return self._finish(output)
            received, states = min(queue, key=lambda item: abs(item[0]-stamp))
            if abs(received-stamp) > self.max_skew+1e-9: return self._finish(output)
            snapshots[kind] = states
            output[kind+'_receipt_skew_s'] = received-stamp
        pose = result['world_pose']
        chassis, _ = quaternion_matrix(pose['quaternion_xyzw'])
        chassis[:3,3] = [pose['x_m'],pose['y_m'],pose['z_m']]
        raw = result['reported_pose']
        base, _ = quaternion_matrix(raw['normalized_quaternion_xyzw'])
        base[:3,3] = raw['position_xyz_m']
        roles = [('model', self.model, chassis), ('link', self.model+'::chassis', chassis),
                 ('link', self.model+'::base_link', base)]
        for name,wheel in result['wheels'].items():
            matrix = np.eye(4); matrix[:3,3] = wheel['center_world_xyz_m']
            roles.append(('link', self.model+'::'+name, matrix))
        for kind,name,predicted in roles:
            if name not in snapshots[kind]: return self._finish(output)
            actual = snapshots[kind][name]
            error = pose_error(predicted, actual)
            if name.rsplit('::',1)[-1] in result['wheels']:
                error.pop('rotation_error_rad')  # wheel spin is not chassis attitude
            else:
                a, b = forward_xy(predicted), forward_xy(actual)
                error['forward_error_rad'] = float(abs(math.atan2(a[0]*b[1]-a[1]*b[0], a@b)))
            error.update(predicted_world_xyz_m=predicted[:3,3].tolist(), actual_world_xyz_m=actual[:3,3].tolist())
            output['comparisons'][name] = error
        bad = any(e['position_error_m'] > self.position_tolerance or e.get('rotation_error_rad',0) > self.angle_tolerance
                  for e in output['comparisons'].values())
        if bad:
            self.locations.clear()
            output['reason'] = 'Gazebo/odometry mismatch exceeds tolerance; no correction fitted'
        else:
            point = chassis[:2,3].copy()
            if all(np.linalg.norm(point-other) >= self.separation for other in self.locations):
                self.locations.append(point)
            output.update(separated_locations=len(self.locations),
                          status='VERIFIED' if len(self.locations) >= 3 else 'UNKNOWN',
                          reason='Compared at three separated locations' if len(self.locations) >= 3 else 'Need three separated locations')
        return self._finish(output)

    def _finish(self, output):
        self.latest = output
        return output


def static_report(lane_map, geometry):
    audit = audit_map(lane_map)
    fixed = pose_matrix(geometry['base_link_pose_model_xyzrpy'])
    checks = []
    # Widely separated synthetic chassis poses and headings; not a live drive.
    for xyzrpy in ([-2.55,-22.7,.011641,0,0,1.563693], [16,-3,.011641,0,0,-3.04], [-13,17,.011641,.02,-.03,-.6]):
        chassis = pose_matrix(xyzrpy)
        base = chassis @ fixed
        recovered, _ = convert_pose(geometry, 'world', 'base_link', base[:3,3], matrix_quaternion(base))
        checks.append(dict(chassis_xyzrpy=xyzrpy, **pose_error(recovered,chassis),
                           forward_world_xy=forward_xy(recovered).tolist(),
                           raw_to_chassis_xy_m=float(np.linalg.norm(base[:2,3]-chassis[:2,3]))))
    return dict(evaluation='UNKNOWN', map_audit=audit, synthetic_pose_checks=checks,
                live_gazebo_verified=False, live_position_error_m=None, live_heading_error_rad=None,
                reason='Static assets and synthetic math only; capture independent runtime poses and landmarks before certification.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, default=HERE/'data/lane_boundaries.json')
    parser.add_argument('--geometry', type=Path, default=HERE/'data/vehicle_geometry.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = static_report(load_json(args.map), load_json(args.geometry))
    save_json(args.output, report)
    print('UNKNOWN: static audit saved to', args.output)


def draw_diagnostics(image, lane_map, result, labels=None):
    """All endpoints pass through the same affine; image axes are not world axes."""
    import cv2
    def pixel(xy):
        return tuple(np.rint(world_to_pixel([xy], lane_map)[0]).astype(int))
    pose = result['world_pose']
    origin = np.array([pose['x_m'],pose['y_m']])
    cv2.drawMarker(image, pixel(origin), (255,255,0), cv2.MARKER_DIAMOND, 15, 2)
    forward = np.array(pose['forward_world_xy'])
    cv2.arrowedLine(image, pixel(origin), pixel(origin+2*forward), (255,255,0), 3, tipLength=.25)
    raw = result.get('reported_pose')
    if raw:
        xy = np.array(raw['position_xyz_m'][:2])
        cv2.drawMarker(image, pixel(xy), (255,0,255), cv2.MARKER_CROSS, 17, 2)
        rotation, _ = quaternion_matrix(raw['normalized_quaternion_xyzw'])
        cv2.arrowedLine(image, pixel(xy), pixel(xy+rotation[:2,0]), (255,0,255), 2, tipLength=.3)
        cv2.line(image, pixel(xy), pixel(origin), (200,200,200), 1)
    styles = [('front_left_wheel','FL',(0,255,255),cv2.MARKER_TRIANGLE_UP),
              ('front_right_wheel','FR',(0,255,0),cv2.MARKER_DIAMOND),
              ('rear_left_wheel','RL',(255,100,200),cv2.MARKER_SQUARE),
              ('rear_right_wheel','RR',(0,150,255),cv2.MARKER_TILTED_CROSS)]
    for name,label,color,shape in styles:
        if name not in result['wheels']: continue
        point = pixel(result['wheels'][name]['center'])
        cv2.drawMarker(image, point, color, shape, 11, 2)
        if labels is None:
            cv2.putText(image, label, (point[0]+7,point[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
        else:
            labels.append((label, point, color))
    comparisons = result.get('alignment',{}).get('comparisons',{})
    for name, comparison in comparisons.items():
        if '::' not in name:
            cv2.drawMarker(image, pixel(comparison['actual_world_xyz_m'][:2]), (255,255,255), cv2.MARKER_STAR, 19, 2)
    if labels is not None:
        return image
    # Put the legend outside map pixels so it cannot conceal a vehicle/landmark.
    map_height = image.shape[0]
    image = cv2.copyMakeBorder(image, 0, 72, 0, 0, cv2.BORDER_CONSTANT, value=(25,25,25))
    for offset,text in [(22,'ODOM: magenta + (+X axis) | CHASSIS: cyan diamond (-Y forward)'),
                        (42,'FL yellow triangle | FR green diamond | RL pink square | RR orange X'),
                        (62,'GAZEBO MODEL: white star | '+result.get('alignment',{}).get('status','UNKNOWN'))]:
        cv2.putText(image,text,(10,map_height+offset),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1)
    return image


if __name__ == '__main__': main()
