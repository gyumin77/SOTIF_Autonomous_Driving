"""Offline-only geometry, lap accounting, and trial verdicts for SOTIF 3-lap test."""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path

BRIGHTNESS = (30, 40, 50, 60, 70, 80, 90, 100, 120, 140)
COLORS = ('white','yellow','cool_white')
GLARE = (('none','none',0.0),) + tuple(
    (vertical, horizontal, strength)
    for vertical in ('top', 'middle', 'bottom')
    for horizontal in ('left', 'center', 'right')
    for strength in (0.35, 0.70)
)
PILOT = ('CASE_1996','CASE_3193','CASE_3214','CASE_0001','CASE_0400','CASE_0799')
WHEELS = ('front_left','front_right','rear_left','rear_right')


def load_cases(file):
    with Path(file).open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=570:
        raise ValueError(f'Expected 570 no-shadow cases; got {len(rows)}')
    factors=[]
    for r in rows:
        if r.get('shadow_side')!='none':
            raise ValueError('Shadow cases are not permitted')
        key=(int(r['brightness_pct']),r['color'],r['glare_row'],r['glare_side'],round(float(r['glare_alpha']),2))
        factors.append(key)
    expected={(b,c,v,h,round(a,2)) for b in BRIGHTNESS for c in COLORS for v,h,a in GLARE}
    if set(factors)!=expected or len(set(factors))!=570 or len({x['case_id'] for x in rows})!=570:
        raise ValueError('Case catalog missing/duplicate combinations')
    return rows


def point_inside(p, polygon):
    x,y=p;inside=False
    for i in range(len(polygon)):
        x1,y1=polygon[i-1];x2,y2=polygon[i]
        if (y1>y)!=(y2>y) and x < (x2-x1)*(y-y1)/(y2-y1)+x1:
            inside=not inside
    return inside


def as_poly(p):
    if isinstance(p,dict):
        pts=p.get('world_xy_m')
    else: pts=p
    if not isinstance(pts,list) or len(pts)<8:
        raise ValueError('Lane boundary requires >=8 world XY points')
    out=[]
    for a in pts:
        if isinstance(a,dict):
            out.append((float(a.get('x',a.get('x_m'))),float(a.get('y',a.get('y_m')))))
        else:out.append((float(a[0]),float(a[1])))
    if any(not all(math.isfinite(v) for v in q) for q in out):
        raise ValueError('Non-finite lane point')
    return out


def point_to_segment_distance(p,a,b):
    vx=b[0]-a[0];vy=b[1]-a[1]
    t=max(0.0,min(1.0,((p[0]-a[0])*vx+(p[1]-a[1])*vy)/max(1e-12,vx*vx+vy*vy)))
    return math.hypot(p[0]-(a[0]+t*vx),p[1]-(a[1]+t*vy))


def near_boundary(p,polygon,tolerance):
    return any(point_to_segment_distance(p,polygon[i-1],polygon[i])<=tolerance for i in range(len(polygon)))


class LaneMap:
    """Four wheel CENTER projections outside the nominated lane, not tire-contact physics."""
    def __init__(self,path,lane='outer',margin=0.0):
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        self.validated=(d.get('validation',{}).get('boundaries_reviewed') is True and
                        d.get('validation',{}).get('alignment_verified') is True and
                        d.get('validation',{}).get('lane_identities_confirmed') is True)
        if d.get('schema_version')!=1 or not isinstance(d.get('boundaries'),dict):
            raise ValueError('Requires lane_monitor schema_version=1 with world_xy_m boundaries')
        self.polys={k:as_poly(d['boundaries'][k]) for k in ('outer','center','inner')}
        if lane not in ('outer','inner','whole_road'):
            raise ValueError('lane must be outer, inner or whole_road')
        self.lane=lane;self.margin=float(margin)

    def contains(self,p):
        polys=self.polys
        if self.lane=='whole_road':
            return point_inside(p,polys['outer']) and not point_inside(p,polys['inner'])
        if self.lane=='outer':
            return point_inside(p,polys['outer']) and not point_inside(p,polys['center'])
        return point_inside(p,polys['center']) and not point_inside(p,polys['inner'])

    def four_wheels_out(self,wheel_xy):
        # Being on a painted line is NOT unambiguously outside the lane.
        # Treat these borderline values as inside/uncertain, avoiding false failures.
        states={}
        for name in WHEELS:
            p=wheel_xy[name]
            borderline=any(near_boundary(p,self.polys[k],self.margin) for k in ('outer','center','inner')) if self.margin>0 else False
            states[name]='UNCERTAIN' if borderline else ('INSIDE' if self.contains(p) else 'OUTSIDE')
        return all(v=='OUTSIDE' for v in states.values()),states


def chassis_from_base_link(x, y, base_yaw, *, offset=(-0.03203, -2.29584), yaw_offset=-1.5708):
    """Convert Gazebo P3D world/base_link pose into world/chassis pose (flat track).

    SDF: T_world_base = T_world_chassis * T_chassis_base.
    Inverse transform is REQUIRED for spawn comparisons and lap tracking.
    """
    chassis_yaw = base_yaw - yaw_offset
    c = math.cos(chassis_yaw)
    s = math.sin(chassis_yaw)
    chassis_x = x - (c * offset[0] - s * offset[1])
    chassis_y = y - (s * offset[0] + c * offset[1])
    return chassis_x, chassis_y, chassis_yaw


def wheels_from_base_link(x,y,base_yaw, *, offset=(-0.03203,-2.29584),yaw_offset=-1.5708, wheel_offsets=None):
    """Gazebo P3D world/base_link -> world/chassis -> wheel center XY (flat-track approximation)."""
    wheel_offsets=wheel_offsets or {'front_left':(.759998,-1.41),'front_right':(-.760002,-1.41),
                                    'rear_left':(.785999,1.45),'rear_right':(-.785995,1.45)}
    chassis_x,chassis_y,chassis_yaw = chassis_from_base_link(
        x,y,base_yaw,offset=offset,yaw_offset=yaw_offset)
    c=math.cos(chassis_yaw);s=math.sin(chassis_yaw)
    return {name:(chassis_x+c*ox-s*oy,chassis_y+s*ox+c*oy) for name,(ox,oy) in wheel_offsets.items()}


class LapCounter:
    """Counts laps only after ~92% forward progress AND returning near the start gate."""
    def __init__(self,reference_path,*,gate_m=7.0):
        d=json.loads(Path(reference_path).read_text(encoding='utf-8'))
        samples=d.get('samples',[])
        self.pts=[]
        for p in samples:
            pt=(float(p['x_m']),float(p['y_m']))
            if not self.pts or math.dist(pt,self.pts[-1])>0.1:self.pts.append(pt)
        if len(self.pts)<25:raise ValueError('Reference trajectory too short')
        if math.dist(self.pts[0],self.pts[-1])>8:
            raise ValueError('Reference trajectory not closed')
        self.progress=[0.0]
        for a,b in zip(self.pts,self.pts[1:]):self.progress.append(self.progress[-1]+math.dist(a,b))
        self.length=self.progress[-1]+math.dist(self.pts[-1],self.pts[0])
        self.gate_m=gate_m
        self.last_s=None;self.forward=0.0;self.laps=0;self.max_offset=0.0;self.outlier_count=0
        self.start_xy=None

    def nearest(self,x,y):
        p=(x,y);best=(float('inf'),0.0)
        for i,a in enumerate(self.pts):
            b=self.pts[(i+1)%len(self.pts)]
            dx=b[0]-a[0];dy=b[1]-a[1];l2=dx*dx+dy*dy
            if l2<1e-12:continue
            t=max(0.0,min(1.0,((x-a[0])*dx+(y-a[1])*dy)/l2))
            dist=math.hypot(x-a[0]-t*dx,y-a[1]-t*dy)
            if dist<best[0]:best=(dist,(self.progress[i]+t*math.sqrt(l2))%self.length)
        return best

    def update(self,x,y):
        dist,s=self.nearest(x,y)
        self.max_offset=max(self.max_offset,dist)
        if self.start_xy is None:self.start_xy=(x,y)
        if self.last_s is None:
            self.last_s=s
            return False,dist
        delta=(s-self.last_s+self.length/2)%self.length-self.length/2
        if abs(delta)>5.0 or dist>7.0:
            self.outlier_count+=1
            return False,dist
        self.last_s=s
        if delta>0:self.forward+=delta
        # Gate is the REAL start pose, not the approximate trajectory's first point.
        if (self.forward >= (self.laps+0.92)*self.length and
                math.dist((x,y),self.start_xy)<=self.gate_m):
            self.laps+=1
            return True,dist
        return False,dist


def verdict(four_out,laps,reason):
    if four_out:return 'FOUR_WHEELS_OUT'
    if laps==3:return 'THREE_LAPS_COMPLETE'
    if reason:return 'INCOMPLETE'
    return 'INCOMPLETE'
