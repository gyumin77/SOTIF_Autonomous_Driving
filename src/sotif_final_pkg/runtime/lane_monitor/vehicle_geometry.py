"""Read collision geometry from SDF, preserving the model's unusual forward axis."""
from itertools import product
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from map_utils import sha256


def pose_matrix(values):
    x, y, z, r, p, yaw = values
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(yaw), np.sin(yaw)
    rot = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                    [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = [x, y, z]
    return t


def parse_pose(element):
    if element is not None and element.get('relative_to'):
        raise ValueError('relative_to SDF frames require explicit resolution')
    return list(map(float, (element.text if element is not None else '0 0 0 0 0 0').split()))


def inspect_vehicle(path):
    model = ET.parse(path).getroot().find('model')
    chassis = parse_pose(model.find("link[@name='chassis']/pose"))
    base = parse_pose(model.find("link[@name='base_link']/pose"))
    joint = model.find("joint[@name='base_link_connection']")
    if chassis != [0]*6 or joint is None or joint.get('type') != 'fixed' or joint.findtext('parent').strip() != 'chassis' or joint.findtext('child').strip() != 'base_link':
        raise ValueError('Expected model-origin chassis with fixed base_link connection')
    p3d = model.find("plugin[@filename='libgazebo_ros_p3d.so']")
    if p3d is None or p3d.findtext('body_name') != 'base_link' or p3d.findtext('frame_name', 'world') != 'world':
        raise ValueError('Expected P3D world/base_link pose')
    for tag in ('xyz_offset', 'xyz_offsets', 'rpy_offset', 'rpy_offsets'):
        if any(float(v) != 0 for v in p3d.findtext(tag, '0 0 0').split()):
            raise ValueError('P3D offsets require explicit compensation')
    wheels, collisions, footprint_points = {}, [], []
    for link in model.findall('link'):
        name = link.get('name')
        lp = parse_pose(link.find('pose'))
        lt = pose_matrix(lp)
        for col in link.findall('collision'):
            cp = parse_pose(col.find('pose'))
            ct = lt@pose_matrix(cp)
            geo = col.find('geometry')
            item = {'link': name, 'name': col.get('name'), 'link_pose': lp, 'collision_pose': cp}
            if geo.find('box') is not None:
                size = list(map(float, geo.findtext('box/size').split()))
                corners = np.array(list(product(*[[-d/2, d/2] for d in size])))
                corners = np.c_[corners, np.ones(8)]@ct.T
                item.update(type='box', size_m=size, projected_polygon=cv2.convexHull(corners[:, :2].astype(np.float32)).reshape(-1, 2).astype(float).tolist())
                footprint_points.extend(corners[:, :2])
            elif geo.find('sphere') is not None:
                radius = float(geo.findtext('sphere/radius'))
                item.update(type='sphere', radius_m=radius, center_model_xyz=ct[:3, 3].tolist())
                if 'wheel' in name:
                    visual = link.find('visual/geometry/cylinder')
                    wheels[name] = {'center_model_xyz': ct[:3, 3].tolist(), 'collision_radius_m': radius,
                                    'visual_radius_m': float(visual.findtext('radius')) if visual is not None else None,
                                    'visual_width_m': float(visual.findtext('length')) if visual is not None else None}
                theta = np.linspace(0, 2*np.pi, 48, endpoint=False)
                footprint_points.extend(ct[:2, 3]+radius*np.c_[np.cos(theta), np.sin(theta)])
            elif geo.find('cylinder') is not None:
                radius, length = float(geo.findtext('cylinder/radius')), float(geo.findtext('cylinder/length'))
                theta = np.linspace(0, 2*np.pi, 48, endpoint=False)
                pts = np.array([[radius*np.cos(t), radius*np.sin(t), z] for z in [-length/2,length/2] for t in theta])
                pts = np.c_[pts, np.ones(len(pts))]@ct.T
                footprint_points.extend(pts[:, :2])
                item.update(type='cylinder', radius_m=radius, length_m=length,
                            projected_polygon=cv2.convexHull(pts[:, :2].astype(np.float32)).reshape(-1,2).tolist())
            else:
                raise ValueError('Unsupported collision geometry: ' + name)
            collisions.append(item)
    if len(wheels) != 4:
        raise ValueError('Expected four spherical wheel collisions')
    def center(n):
        return np.array(wheels[n]['center_model_xyz'])
    front = (center('front_left_wheel')+center('front_right_wheel'))/2
    rear = (center('rear_left_wheel')+center('rear_right_wheel'))/2
    hull = cv2.convexHull(np.asarray(footprint_points, np.float32)).reshape(-1, 2)
    return {'sdf_path': str(path), 'sdf_sha256': sha256(path), 'reference_frame': 'model origin = chassis in SDF rest pose',
            'forward_model_xy': [0, -1], 'front_axle_model_xyz': front.tolist(), 'rear_axle_model_xyz': rear.tolist(),
            'wheelbase_m': float(np.linalg.norm(front[:2]-rear[:2])),
            'front_track_m': float(np.linalg.norm(center('front_left_wheel')-center('front_right_wheel'))),
            'rear_track_m': float(np.linalg.norm(center('rear_left_wheel')-center('rear_right_wheel'))),
            'wheels': wheels, 'collisions': collisions, 'conservative_hull_model_xy': hull.astype(float).tolist(),
            'footprint_note': 'convex hull of projected SDF collision volumes, including sensors; conservative at concavities',
            'dynamic_geometry_verified': False,
            'contact_note': 'Spherical collision ground contact is a point or solver patch, not the whole projected disk. Disk overlap is only possible contact. Rear axle articulation is not measured by the configured joint publisher.',
            'odom': {'expected_frame': 'world', 'expected_child': 'base_link',
                     'status': 'P3D link WorldPose; no reference link or offsets; world is Gazebo world',
                     'chassis_to_base_link_matrix': pose_matrix(base).tolist(),
                     'base_link_to_chassis_matrix': np.linalg.inv(pose_matrix(base)).tolist()},
            'base_link_pose_model_xyzrpy': base}


def transform_xy(points, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(points).reshape(-1, 2)@np.array([[c, s], [-s, c]])+np.array([x, y])


def world_geometry(geometry, x, y, yaw, world_matrix=None):
    t = pose_matrix([x, y, 0, 0, 0, yaw]) if world_matrix is None else world_matrix
    wheels = {n: {'center': (t@np.r_[w['center_model_xyz'], 1])[:2].tolist(),
                  'center_world_xyz_m': (t@np.r_[w['center_model_xyz'], 1])[:3].tolist(),
                  'radius': w['collision_radius_m']} for n, w in geometry['wheels'].items()}
    hull = transform_xy(geometry['conservative_hull_model_xy'], x, y, yaw)
    return wheels, hull
