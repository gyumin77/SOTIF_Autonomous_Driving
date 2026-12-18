#!/usr/bin/env python3
"""Annotate track boundaries and observe candidate wheel/lane contact in ROS 2.

This program does not publish driving commands or modify existing ROS nodes.
Boundaries and wheel patch dimensions are provisional until visually verified.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT_DEFAULT = Path.home() / "AI_driving"
COLORS = {"outer": (255, 125, 0), "divider": (0, 0, 255), "inner": (0, 145, 255)}  # BGR
NAMES = ("outer", "inner", "divider")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_pose(text):
    fields = list(map(float, (text or "0 0 0 0 0 0").split()))
    if len(fields) != 6:
        raise ValueError(f"Unexpected SDF pose: {text!r}")
    if abs(fields[3]) > 1e-3 or abs(fields[4]) > 1e-3:
        raise ValueError("A ground-plane pose has nonzero roll/pitch; review before using a 2D projection")
    return fields[0], fields[1], fields[5]


def compose(a, b):
    ax, ay, ayaw = a
    bx, by, byaw = b
    return (ax + math.cos(ayaw) * bx - math.sin(ayaw) * by,
            ay + math.sin(ayaw) * bx + math.cos(ayaw) * by,
            ayaw + byaw)


def ground_from_world(world_path, workspace, image_override=None):
    tree = ET.parse(world_path)
    root = tree.getroot()
    parents = {child: parent for parent in root.iter() for child in parent}
    candidates = []
    for visual in root.iter("visual"):
        size_elem = visual.find("./geometry/plane/size")
        if size_elem is None or not size_elem.text:
            continue
        sizes = tuple(map(float, size_elem.text.split()))
        if len(sizes) != 2 or min(sizes) < 10:
            continue
        transforms = []
        elem = visual
        while elem is not None and elem is not root:
            if elem.tag in ("visual", "link", "model", "include"):
                transforms.append(parse_pose(elem.findtext("pose")))
            elem = parents.get(elem)
        origin = (0.0, 0.0, 0.0)
        for transform in reversed(transforms):
            origin = compose(origin, transform)
        script_uris = [el.text.strip() for el in visual.findall("./material/script/uri") if el.text]
        candidates.append((sizes[0] * sizes[1], sizes, origin, script_uris))
    if not candidates:
        raise RuntimeError("No large textured ground plane was found in track.world")
    _, sizes, origin, uris = max(candidates, key=lambda entry: entry[0])
    if image_override:
        image_path = Path(image_override).expanduser().resolve()
    else:
        possible = []
        for uri in uris:
            if uri.startswith("model://"):
                suffix = uri[len("model://"):]
                model = suffix.split("/")[0]
                possible.append(workspace / "src/simulation_pkg/models" / model / "materials/textures/track.png")
            elif uri.startswith("file://"):
                possible.append(Path(uri[len("file://"):]).parent.parent / "textures/track.png")
        matches = [path for path in possible if path.exists()]
        if len(set(map(str, matches))) != 1:
            print("Ground material script URIs:", uris)
            raise RuntimeError("Could not uniquely resolve the ground texture. Pass --image FULL_PATH")
        image_path = matches[0].resolve()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Image could not be read: {image_path}")
    h, w = image.shape[:2]
    return {
        "world": str(world_path.resolve()),
        "world_sha256": sha256(world_path),
        "image": str(image_path),
        "image_sha256": sha256(image_path),
        "image_width": w,
        "image_height": h,
        "size_x_m": sizes[0],
        "size_y_m": sizes[1],
        "origin_x_m": origin[0],
        "origin_y_m": origin[1],
        "yaw_rad": origin[2],
        "uv_orientation_reviewed": False,
        "world_odom_alignment_reviewed": False,
    }


def px_to_world(u, v, geo):
    lx = ((u + .5) / geo["image_width"] - .5) * geo["size_x_m"]
    ly = (.5 - (v + .5) / geo["image_height"]) * geo["size_y_m"]
    c, s = math.cos(geo["yaw_rad"]), math.sin(geo["yaw_rad"])
    return (geo["origin_x_m"] + c * lx - s * ly,
            geo["origin_y_m"] + s * lx + c * ly)


def world_to_px(x, y, geo):
    dx, dy = x - geo["origin_x_m"], y - geo["origin_y_m"]
    c, s = math.cos(geo["yaw_rad"]), math.sin(geo["yaw_rad"])
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    u = (lx / geo["size_x_m"] + .5) * geo["image_width"] - .5
    v = (.5 - ly / geo["size_y_m"]) * geo["image_height"] - .5
    return u, v


def create_map(geo):
    return {
        "format": "ai-driving-lane-map-v1",
        "geometry": geo,
        "boundaries_px": {key: [] for key in NAMES},
        "lane2_side": "unverified",
        "manual_line_reviewed": False,
        "notes": "Outer, inner and divider are manual estimates. Not a certified physical lane boundary map.",
    }


def load_map(path, geo):
    if not path.exists():
        return create_map(geo)
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("format") != "ai-driving-lane-map-v1":
        raise ValueError("Unexpected map format")
    old = payload["geometry"]
    for key in ("world_sha256", "image_sha256", "image_width", "image_height", "size_x_m", "size_y_m"):
        if old.get(key) != geo.get(key):
            raise RuntimeError(f"Ground asset differs from the annotation: {key}")
    return payload


def write_map(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def draw_map(img, data, active=None):
    canvas = img.copy()
    for name in NAMES:
        arr = np.array(data["boundaries_px"].get(name, []), dtype=np.int32)
        if len(arr) > 1:
            cv2.polylines(canvas, [arr], len(arr) >= 8, COLORS[name], 2, cv2.LINE_AA)
        for idx, point in enumerate(arr):
            cv2.circle(canvas, tuple(point), 3 if idx else 5, COLORS[name], -1, cv2.LINE_AA)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (5, 5), (min(790, canvas.shape[1] - 5), 78), (20, 20, 20), -1)
    cv2.addWeighted(overlay, .80, canvas, .20, 0, canvas)
    msg = "1 OUTER (blue)   2 INNER (orange)   3 DIVIDER (red)"
    cv2.putText(canvas, msg, (15, 29), cv2.FONT_HERSHEY_SIMPLEX, .61, (255, 255, 255), 2, cv2.LINE_AA)
    counts = "  ".join(f"{key}:{len(data['boundaries_px'][key])}" for key in NAMES)
    label = f"Active: {active or '-'}   {counts}"
    cv2.putText(canvas, label, (15, 54), cv2.FONT_HERSHEY_SIMPLEX, .49, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def annotate(args, data, img):
    state = {"active": "outer", "status": ""}
    window = "Lane boundary annotation"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            # WINDOW_AUTOSIZE preserves 1:1 image-to-cursor coordinates.
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                data["boundaries_px"][state["active"]].append([int(x), int(y)])
        elif event == cv2.EVENT_RBUTTONDOWN:
            arr = data["boundaries_px"][state["active"]]
            if arr:
                arr.pop()

    cv2.setMouseCallback(window, on_mouse)
    print("Annotation controls: 1=outer, 2=inner, 3=divider, left-click=add, right-click/z=undo, x=clear active, s=save, q=quit")
    print("Collect boundary points around the complete track in sequence. Aim for at least 25-40 per ring, more on bends.")
    while True:
        frame = draw_map(img, data, state["active"])
        if state["status"]:
            cv2.putText(frame, state["status"], (15, min(frame.shape[0] - 15, 100)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, frame)
        key = cv2.waitKey(30) & 255
        if key == ord("1"):
            state["active"] = "outer"
        elif key == ord("2"):
            state["active"] = "inner"
        elif key == ord("3"):
            state["active"] = "divider"
        elif key == ord("z"):
            arr = data["boundaries_px"][state["active"]]
            if arr:
                arr.pop()
        elif key == ord("x"):
            data["boundaries_px"][state["active"]] = []
        elif key == ord("s"):
            write_map(args.map, data)
            state["status"] = f"Saved: {args.map}"
            print(state["status"])
        elif key in (ord("q"), 27):
            write_map(args.map, data)
            print(f"Saved: {args.map}")
            break
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                write_map(args.map, data)
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()


def center_inside(poly, q):
    return cv2.pointPolygonTest(poly, (float(q[0]), float(q[1])), False) >= 0


def validate_boundaries(data):
    polys = {}
    for name in NAMES:
        points = data["boundaries_px"].get(name, [])
        if len(points) < 8:
            raise ValueError(f"{name} needs at least 8 ordered points (has {len(points)})")
        poly = np.array(points, dtype=np.float32)
        if cv2.contourArea(poly) < 1000:
            raise ValueError(f"{name} polygon is too small")
        polys[name] = poly
    # Manual points may touch paint, so allow a tiny number of outside samples.
    for child, parent in (("inner", "divider"), ("divider", "outer")):
        ratio = sum(center_inside(polys[parent], q) for q in polys[child]) / len(polys[child])
        if ratio < .92:
            raise ValueError(f"{child} is not consistently nested within {parent}: {ratio:.1%}")
    return polys


def preview(args, data, image):
    canvas = draw_map(image, data)
    geo = data["geometry"]
    px = world_to_px(args.x, args.y, geo)
    p = (int(round(px[0])), int(round(px[1])))
    if not (0 <= p[0] < image.shape[1] and 0 <= p[1] < image.shape[0]):
        print(f"WARNING: vehicle world point maps outside image: {p}")
    cv2.drawMarker(canvas, p, (0, 255, 255), cv2.MARKER_CROSS, 28, 3)
    if args.yaw is not None:
        ex = args.x + 2 * math.cos(args.yaw)
        ey = args.y + 2 * math.sin(args.yaw)
        pp = world_to_px(ex, ey, geo)
        cv2.arrowedLine(canvas, p, tuple(map(lambda v: int(round(v)), pp)), (0, 255, 255), 3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), canvas)
    print(f"Vehicle world ({args.x:.3f}, {args.y:.3f}) -> texture pixel ({px[0]:.1f}, {px[1]:.1f})")
    print("CHECK this overlay against the Gazebo position before trusting any wheel contact analysis.")
    print(f"Saved: {args.output}")


def point_segment_distance(q, a, b):
    d = b - a
    den = float(np.dot(d, d))
    if den <= 1e-12:
        return float(np.linalg.norm(q-a))
    t = float(np.clip(np.dot(q-a, d)/den, 0, 1))
    return float(np.linalg.norm(q-(a+t*d)))


def polyline_distance(q, points):
    p = np.array(points, dtype=np.float64)
    return min(point_segment_distance(q, p[i], p[(i+1) % len(p)]) for i in range(len(p)))


def yaw_from_quat(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))


def run_monitor(args, data, image):
    polys = validate_boundaries(data)
    if args.lane not in ("outer", "inner"):
        raise ValueError("Choose --lane outer or --lane inner after reviewing lane2 identity")
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool, Float32
    geo = data["geometry"]
    inner_poly, divider_poly, outer_poly = polys["inner"], polys["divider"], polys["outer"]
    world_lines = {
        name: [np.array(px_to_world(float(u), float(v), geo), dtype=np.float64)
               for u, v in data["boundaries_px"][name]]
        for name in NAMES
    }
    boundaries = ("outer", "divider") if args.lane == "outer" else ("divider", "inner")
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)

    class LaneMonitor(Node):
        def __init__(self):
            super().__init__("lane_boundary_monitor")
            self.sub = self.create_subscription(Odometry, args.topic, self.cb, 10)
            self.pub = self.create_publisher(Bool, "/lane_contact_candidate", 10)
            self.dist_pub = self.create_publisher(Float32, "/lane_clearance_estimate_m", 10)
            self.last_sim_s = -math.inf
            self.last_print = -math.inf
            self.count = 0
            self.prev_contact = False
            self.rows = open(destination, "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.rows)
            self.writer.writerow(["sim_time_s", "x_m", "y_m", "yaw_rad", "lane_selected",
                                  "min_wheel_margin_m", "contact_candidate", "near_boundary", "wheel_status"])
            self.get_logger().warning(
                "PROVISIONAL monitor: the hand-drawn divider, UV registration, odom origin and wheel patch dimensions must be independently reviewed."
            )
            self.get_logger().info(f"Output CSV: {destination}")
            self.frame_no = 0

        def cb(self, msg):
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if stamp - self.last_sim_s < args.sample_period:
                return
            if stamp <= self.last_sim_s:
                return
            self.last_sim_s = stamp
            x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
            yaw = yaw_from_quat(msg.pose.pose.orientation)
            c, s = math.cos(yaw), math.sin(yaw)
            wheel_specs = [("FL", args.front_half_track, args.front_y),
                           ("FR", -args.front_half_track, args.front_y),
                           ("RL", args.rear_half_track, args.rear_y),
                           ("RR", -args.rear_half_track, args.rear_y)]
            # Wheel-specific sampled contact patches are approximate, NOT exact tire contact geometry.
            dvals = []
            markers = []
            wheel_results = []
            for name, wx, wy in wheel_specs:
                samples = []
                for u in (-args.wheel_half_width, 0.0, args.wheel_half_width):
                    for v in (-args.wheel_half_length, 0.0, args.wheel_half_length):
                        lx, ly = wx + u, wy + v
                        q = np.array([x + c*lx - s*ly, y + s*lx + c*ly], dtype=np.float64)
                        samples.append(q)
                inside_all = True
                min_d = math.inf
                for q in samples:
                    pix = world_to_px(q[0], q[1], geo)
                    inside_outer = center_inside(outer_poly, pix)
                    inside_divider = center_inside(divider_poly, pix)
                    inside_inner = center_inside(inner_poly, pix)
                    inside_lane = (inside_outer and not inside_divider) if args.lane == "outer" else (inside_divider and not inside_inner)
                    inside_all = inside_all and inside_lane
                    min_d = min(min_d, *(polyline_distance(q, world_lines[b]) for b in boundaries))
                signed = min_d if inside_all else -min_d
                dvals.append(signed)
                wheel_results.append((name, signed))
                center = np.array([x+c*wx-s*wy, y+s*wx+c*wy], dtype=np.float64)
                markers.append((name, world_to_px(center[0], center[1], geo), signed))
            min_clearance = min(dvals)
            contact = any(d <= args.contact_margin for d in dvals)
            near = any(d <= args.warning_margin for d in dvals)
            self.pub.publish(Bool(data=contact))
            self.dist_pub.publish(Float32(data=float(min_clearance)))
            if contact and not self.prev_contact:
                self.count += 1
            self.prev_contact = contact
            self.writer.writerow([f"{stamp:.3f}", f"{x:.4f}", f"{y:.4f}", f"{yaw:.4f}", args.lane,
                                  f"{min_clearance:.4f}", int(contact), int(near),
                                  ";".join(f"{key}:{value:.3f}" for key, value in wheel_results)])
            self.rows.flush()
            if stamp - self.last_print >= 1.0:
                self.get_logger().info(f"margin={min_clearance:+.3f} m  candidate={contact}  near={near}  episodes={self.count}")
                self.last_print = stamp
            if args.show:
                canvas = draw_map(image, data)
                for key, pixel, value in markers:
                    p = tuple(int(round(t)) for t in pixel)
                    color = (0, 0, 255) if value <= args.contact_margin else ((0, 255, 255) if value <= args.warning_margin else (0, 255, 0))
                    cv2.circle(canvas, p, 7, color, -1)
                    cv2.putText(canvas, key, (p[0]+8, p[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
                cv2.imshow("Lane monitor (PROVISIONAL)", canvas)
                cv2.waitKey(1)

        def destroy_node(self):
            self.rows.close()
            return super().destroy_node()

    rclpy.init()
    node = LaneMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        if args.show:
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("inspect", "annotate", "preview", "monitor"))
    p.add_argument("--workspace", type=Path, default=ROOT_DEFAULT)
    p.add_argument("--world", type=Path)
    p.add_argument("--image", type=Path, help="Override texture path if auto-selection is ambiguous")
    p.add_argument("--map", type=Path, help="Output annotation JSON")
    p.add_argument("--output", type=Path)
    p.add_argument("--x", type=float, default=-12.478993154858554)
    p.add_argument("--y", type=float, default=3.243909985696981)
    p.add_argument("--yaw", type=float, default=None)
    p.add_argument("--topic", default="/odom")
    p.add_argument("--lane", choices=("outer", "inner"), default=None)
    p.add_argument("--show", action="store_true", help="Show live map and wheel markers")
    p.add_argument("--sample-period", type=float, default=.10, help="Minimum simulated seconds between checks")
    p.add_argument("--contact-margin", type=float, default=0.0)
    p.add_argument("--warning-margin", type=float, default=.10)
    p.add_argument("--front-y", type=float, default=-1.41)
    p.add_argument("--rear-y", type=float, default=1.45)
    p.add_argument("--front-half-track", type=float, default=.76)
    p.add_argument("--rear-half-track", type=float, default=.786)
    p.add_argument("--wheel-half-width", type=float, default=.12)
    p.add_argument("--wheel-half-length", type=float, default=.14)
    args = p.parse_args()
    workspace = args.workspace.expanduser().resolve()
    world = (args.world or workspace / "src/simulation_pkg/worlds/track.world").expanduser()
    args.map = (args.map or workspace / "lane_monitor/lane_boundaries.json").expanduser()
    args.output = (args.output or (workspace / ("lane_monitor/pose_preview.png" if args.command == "preview" else "lane_monitor/lane_events.csv"))).expanduser()
    geo = ground_from_world(world, workspace, args.image)
    data = load_map(args.map, geo)
    img = cv2.imread(geo["image"], cv2.IMREAD_COLOR)
    if args.command == "inspect":
        print(json.dumps(geo, indent=2))
        print("Candidate image paths must match the live Gazebo ground texture and orientation.")
        print("Initial odom pose given by the user maps to pixel:", world_to_px(args.x, args.y, geo))
    elif args.command == "annotate":
        annotate(args, data, img)
    elif args.command == "preview":
        preview(args, data, img)
    elif args.command == "monitor":
        run_monitor(args, data, img)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, ET.ParseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
