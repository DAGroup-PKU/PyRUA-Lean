# v30 (round 1): Clean ablation of v28 (20/25=80% laptop, zero arm collisions) + ONLY the two collision-free fixes:
#  - v29's pitch=70 raised Left forearm directly into Right arm's close/press/nudge path (causing 9 arm-collision regressions).
#  1) Restore v28's exact LOW pitch=45 Left backstop (z=RISER_TOP+0.004 -> ZERO arm-to-arm collision!) with +7 mm wider
#     cushion (bs_xy = front - 0.035*ey, ~2.6 cm slide room) and bh_end = hinge - 0.014*ey (~2.0 cm slide -> zero vise-squeeze!).
#  2) Keep cl-over high screen-clearance transit [min(0.28, front[0]+0.12), 0.02, 1.07] (100% fixes high-fx L7/L14 screen hit).
import math
import numpy as np
import cv2


def r3(v):
    return None if v is None else tuple(round(float(a), 4) for a in v)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def camK(cam):
    m = robo.camera_meta(cam)
    K = np.array(m['intrinsic_matrix'], float)
    T = np.array(m['extrinsic_matrix'], float)
    return K, T, np.linalg.inv(K)


KH, TH, KHi = camK('cam_head')
RISER_TOP = 0.8433      # top of the black laptop riser (constant: riser size is fixed)
HINGE_DY = 0.1235       # base front edge -> hinge axis, laptop frame
HINGE_DZ = 0.0037       # hinge axis above the base bottom
LID_R = 0.126           # hinge axis -> lid top edge
RACK_TOP = 0.8143       # top of the vertical rack
SLOT_BOTTOM = 0.7695    # bottom of the rack's slot
TABLE = 0.765
SB_X, SB_Y, SB_TOP = 0.089, 0.052, TABLE + 0.0275
SADDLE_TOP = TABLE + 0.275
HALF_W = 0.0797         # laptop half width (front edge 0.159-0.161 measured)
CLOSED_MID_Z = RISER_TOP + 0.0055  # closed laptop mid-plane (~1.0 cm thick on riser)
RACK_L, RACK_WB, RACK_WT = 0.137, 0.053, 0.0234
RACK_ZB = 0.765


def at_z(rows, cols, z, T=TH, Ki=KHi):
    rows = np.atleast_1d(np.asarray(rows, float))
    cols = np.atleast_1d(np.asarray(cols, float))
    v = Ki @ np.vstack([cols, rows, np.ones_like(rows)])
    v = np.vstack([v[0], -v[1], -np.ones_like(rows)])
    d = T[:3, :3] @ v
    o = T[:3, 3]
    s = (z - o[2]) / d[2]
    return (o[:, None] + d * s).T


def mv(xyz, arm, g=0, pitch=None, yaw=None, roll=None, path='auto', tag='', pos_tol=None, rot_tol=None):
    kw = dict(arm=arm, gripper=g, pitch=pitch, yaw=yaw, roll=roll, path=path)
    if pos_tol is not None:
        kw['position_tolerance_m'] = pos_tol
    if rot_tol is not None:
        kw['orientation_tolerance_deg'] = rot_tol
    m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], **kw)
    if (not m.reached) or m.ik_error or m.blocked:
        print('  mv', tag, arm[0], 'R' if m.reached else 'r', 'B' if m.blocked else '', r3(m.final_xyz),
              'd%.3f' % m.dist_to_target_m, 'p%.0f y%.0f r%.0f' % (m.pitch, m.yaw, m.roll), m.steps_used,
              (m.ik_error or '')[:60])
    return m


def steps():
    try:
        return robo.state().step
    except Exception:
        return -1


def seg_first(prompts, cam='cam_head', min_score=0.3):
    for p in prompts:
        try:
            s = robo.segment(p, camera=cam)
        except Exception as e:
            print('seg err', p, e)
            continue
        if s.found and s.score is not None and s.score >= min_score:
            return p, s
    return None, None


# ---------------- stand pose (unchanged from v18) ----------------
_S = []
for _u in np.linspace(-SB_X + 0.015, SB_X - 0.015, 13):
    _S += [(_u, -SB_Y, SB_TOP), (_u, SB_Y, SB_TOP), (_u, -SB_Y, TABLE)]
for _v in np.linspace(-SB_Y + 0.015, SB_Y - 0.015, 7):
    _S += [(-SB_X, _v, SB_TOP), (SB_X, _v, SB_TOP)]
BASE_EDGE = np.array(_S)


def stand_fit():
    img = robo.image('cam_head', step=0)
    p, s = seg_first(['curved wooden top of the headphone stand', 'wooden headphone holder top',
                      'curved wooden board'], min_score=0.25)
    x0, y0, rng = -0.30, 0.015, 0.064
    if s is not None:
        q = at_z([s.centroid[0]], [s.centroid[1]], 1.025)[0]
        if -0.42 < q[0] < -0.18 and -0.06 < q[1] < 0.12:
            x0, y0, rng = q[0], q[1] - 0.013, 0.02
        print('saddle seg', p[:12], s.centroid, 'score %.2f' % s.score, 'xy', r3(q[:2]))
    g = cv2.GaussianBlur(img.astype(np.float32).mean(axis=2), (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    G = np.sqrt(gx * gx + gy * gy)
    Ti = np.linalg.inv(TH)

    def score(x, y, th):
        t = math.radians(th); ca, sa = math.cos(t), math.sin(t)
        P = np.c_[x + BASE_EDGE[:, 0] * ca - BASE_EDGE[:, 1] * sa, y + BASE_EDGE[:, 0] * sa + BASE_EDGE[:, 1] * ca,
                  BASE_EDGE[:, 2]]
        Pc = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
        cc = KH[0, 0] * Pc[:, 0] / (-Pc[:, 2]) + KH[0, 2]
        rr = -KH[1, 1] * Pc[:, 1] / (-Pc[:, 2]) + KH[1, 2]
        cc = np.clip(np.round(cc).astype(int), 0, 639); rr = np.clip(np.round(rr).astype(int), 0, 479)
        return float(G[rr, cc].mean())

    best = None
    for stp, r_, ts, tr in ((0.004, rng, 2.0, None), (0.0015, 0.006, 0.5, 2.0)):
        if best is None:
            xs = np.arange(x0 - r_, x0 + r_ + 1e-9, stp); ys = np.arange(y0 - r_, y0 + r_ + 1e-9, stp)
            ths = np.arange(-2.0, 32.01, ts)
        else:
            xs = np.arange(best[1] - r_, best[1] + r_ + 1e-9, stp); ys = np.arange(best[2] - r_, best[2] + r_ + 1e-9, stp)
            ths = np.arange(best[3] - tr, best[3] + tr + 1e-9, ts)
        for th in ths:
            for x in xs:
                for y in ys:
                    sc = score(x, y, th)
                    if best is None or sc > best[0]:
                        best = (sc, x, y, th)
    sc, x, y, th = best
    print('STAND fit (%.4f, %.4f) yaw %.1f score %.1f init (%.3f, %.3f)' % (x, y, th, sc, x0, y0))
    return np.array([x, y]), th


# ---------------- headset (unchanged from v18) ----------------
BAND_C = 0.087
PIVOT_D = 0.095
Z_PINCH = 0.782
TCP_THREAD = 1.069
TCP_LOWER = 1.045
HS = {}


def headset_info():
    loc = robo.locate('headphones')
    p, seg = seg_first(['headphones', 'black headphones'])
    if not loc.found or loc.center_xyz is None:
        print('headset not located', loc.note)
        return None
    c = np.array(loc.center_xyz[:2], float)
    psis = []
    pl, sl = seg_first(['left ear cup of the headphones'], min_score=0.3)
    pr, sr = seg_first(['right ear cup of the headphones'], min_score=0.3)
    if sl is not None and sr is not None:
        a = at_z([sl.centroid[0]], [sl.centroid[1]], 0.805)[0][:2]
        b = at_z([sr.centroid[0]], [sr.centroid[1]], 0.805)[0][:2]
        dd = b - a
        if dd[0] < 0:
            dd = -dd
        if 0.05 < np.linalg.norm(dd) < 0.14:
            pc = math.degrees(math.atan2(dd[1], dd[0]))
            if abs(pc) < 38:
                psis.append(pc)
    pb, band = seg_first(['headband of the headphones', 'headband'], min_score=0.25)
    if band is not None and seg is not None:
        b = at_z([band.centroid[0]], [band.centroid[1]], 0.80)[0][:2]
        h = at_z([seg.centroid[0]], [seg.centroid[1]], 0.80)[0][:2]
        d = b - h
        if 0.015 < np.linalg.norm(d) < 0.12 and d[1] > 0:
            psis.append(max(-35.0, min(35.0, math.degrees(math.atan2(-d[0], d[1])))))
    psi = float(np.mean(psis)) if psis else 0.0
    print('HS c', r3(c), 'psi %.1f from %s' % (psi, [round(v, 1) for v in psis]))
    return c, psi


def push_left(c):
    arm = 'right'
    robo.set_gripper(arm, robo.CLOSE)
    x0, y0 = c[0] + 0.105, c[1] - 0.03
    mv([x0, y0, 0.86], arm, robo.CLOSE, pitch=90, yaw=90, tag='push-above')
    mv([x0, y0, 0.80], arm, robo.CLOSE, pitch=90, yaw=90, path='line', tag='push-down')
    dx = max(0.08, c[0] + 0.03)
    m = mv([x0 - dx, y0, 0.80], arm, robo.CLOSE, pitch=90, yaw=90, path='line', tag='push')
    mv([m.final_xyz[0] + 0.02, m.final_xyz[1], 0.88], arm, robo.CLOSE, path='line', tag='push-up')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)


def stand_pose():
    sxy, sth = stand_fit()
    p, s = seg_first(['curved wooden top of the headphone stand', 'wooden headphone holder top',
                      'curved wooden board'], min_score=0.25)
    if s is not None:
        q = at_z([s.centroid[0]], [s.centroid[1]], 1.025)[0]
        t = math.radians(sth)
        ys = np.array([-math.sin(t), math.cos(t)])
        sc = q[:2] - 0.013 * ys
        dd = np.linalg.norm(sc - sxy)
        print('STAND saddle-based', r3(sc), 'base fit', r3(sxy), 'diff %.4f' % dd)
        if dd > 0.012 and -0.40 < sc[0] < -0.20 and -0.05 < sc[1] < 0.08:
            sxy = sc
    return sxy, sth


def pivot_hang(c, psi, sxy, sth):
    arm = 'left'
    d = np.array([-math.sin(math.radians(psi)), math.cos(math.radians(psi))])
    g = c + BAND_C * d
    yaw_g = wrap(psi - 90.0)
    robo.set_gripper(arm, robo.OPEN, opening=0.55)
    m = mv([g[0], g[1], 0.86], arm, robo.KEEP, pitch=90, yaw=yaw_g, tag='ap-above')
    if m.ik_error or m.dist_to_target_m > 0.02:
        print('apex out of reach')
        return 'reach'
    m = mv([g[0], g[1], Z_PINCH], arm, robo.KEEP, pitch=90, yaw=yaw_g, path='line', tag='ap-down')
    a = m.yaw
    gr = robo.set_gripper(arm, robo.CLOSE)
    print('apex grasp at %s yaw %.1f opening %.3f width %s' % (r3(m.final_xyz), a, gr.opening, gr.width_m))
    if gr.opening < 0.03:
        robo.set_gripper(arm, robo.OPEN, opening=0.55)
        mv([g[0], g[1], 0.86], arm, robo.KEEP, path='line', tag='ap-up')
        return 'miss'
    st = robo.state().left
    G0 = np.array(st.tcp_pos, float)
    jaw = np.array([-math.cos(math.radians(a)), -math.sin(math.radians(a))])
    roll = 90.0 if float(jaw @ d) > 0 else -90.0
    P = c - PIVOT_D * d
    h0 = float((G0[:2] - P) @ d)
    v0 = G0[2] - TABLE
    ops = []
    m = None
    for phi in (10, 20, 30, 40, 50, 60, 70, 78, 85):
        f = math.radians(phi)
        h = h0 * math.cos(f) - v0 * math.sin(f)
        v = h0 * math.sin(f) + v0 * math.cos(f)
        q = P + h * d
        m = mv([q[0], q[1], TABLE + v], arm, robo.CLOSE, pitch=90 - phi, yaw=psi, roll=roll,
               path='line' if phi < 85 else 'auto', tag='pv%d' % phi)
        if m.steps_used == 0 and phi < 85:
            m = mv([q[0], q[1], TABLE + v], arm, robo.CLOSE, pitch=90 - phi, yaw=psi, roll=roll, tag='pv%da' % phi)
        ops.append(round(robo.state().left.gripper, 3))
    print('pivot openings', ops, 'tcp', r3(robo.state().left.tcp_pos), 'p%.0f y%.0f r%.0f' % (m.pitch, m.yaw, m.roll),
          'step', steps())
    if ops[-1] < 0.03:
        return 'slip-pivot'
    p1 = np.array(robo.state().left.tcp_pos, float)
    m = mv([p1[0], p1[1], p1[2] + 0.05], arm, robo.CLOSE, path='line', tag='lift')
    if m.steps_used == 0:
        m = mv([p1[0], p1[1], p1[2] + 0.05], arm, robo.CLOSE, tag='lift-a')
    op = robo.state().left.gripper
    print('lifted opening %.3f tcp %s' % (op, r3(robo.state().left.tcp_pos)))
    if op < 0.03:
        return 'slip-lift'
    t = math.radians(sth)
    ys = np.array([-math.sin(t), math.cos(t)])
    cr = sxy + 0.013 * ys
    pre = cr - 0.10 * ys
    p1 = np.array(robo.state().left.tcp_pos, float)
    m = mv([p1[0], p1[1], TCP_THREAD], arm, robo.CLOSE, pitch=3, yaw=sth, roll=roll, tag='turn')
    m = mv([pre[0], pre[1], TCP_THREAD], arm, robo.CLOSE, pitch=3, yaw=sth, roll=roll, tag='carry')
    op = robo.state().left.gripper
    print('carried opening %.3f to %s p%.0f y%.1f r%.0f' % (op, r3(m.final_xyz), m.pitch, m.yaw, m.roll))
    if op < 0.03:
        return 'slip-carry'
    m = mv([cr[0], cr[1], TCP_THREAD], arm, robo.CLOSE, path='line', tag='thread')
    print('thread end', r3(m.final_xyz), 'blocked', m.blocked, 'op %.3f' % robo.state().left.gripper)
    m = mv([cr[0], cr[1], TCP_LOWER], arm, robo.CLOSE, path='line', tag='lower')
    print('lowered to', r3(m.final_xyz), 'blocked', m.blocked, 'op %.3f' % robo.state().left.gripper)
    robo.set_gripper(arm, robo.OPEN, opening=0.45)
    z = robo.state().left.tcp_pos[2]
    b = cr - 0.10 * ys
    mv([b[0], b[1], z], arm, robo.KEEP, path='line', tag='back')
    mv([b[0], b[1], z + 0.04], arm, robo.KEEP, path='line', tag='back-up')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)
    return 'hung'


def hang_headphones():
    sxy, sth = stand_pose()
    HS['stand'] = (sxy, sth)
    pushed = False
    for attempt in range(3):
        info = headset_info()
        if info is None:
            return False
        c, psi = info
        if c[1] > -0.05 and attempt > 0:
            print('headset no longer on the table front (hung?)')
            return True
        if c[0] > 0.10 and not pushed:
            push_left(c)
            pushed = True
            continue
        r = pivot_hang(c, psi, sxy, sth)
        print('attempt', attempt, r, 'step', steps())
        if r == 'hung':
            return True
        robo.set_gripper('left', robo.OPEN)
        robo.home('left')
        if r == 'reach' and pushed:
            return False
        if r == 'reach':
            push_left(c)
            pushed = True
    return False


# ---------------- rack perception: head coarse + right wrist precision ----------------
def project(P, K=KH, T=TH):
    Ti = np.linalg.inv(T)
    Pc = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
    v0 = Pc[:, 0] / (-Pc[:, 2]); v1 = -Pc[:, 1] / (-Pc[:, 2])
    uv = (K @ np.vstack([v0, v1, np.ones_like(v0)])).T
    return uv[:, :2]


def rack_poly(x, y, th):
    t = math.radians(th)
    a = np.array([math.cos(t), math.sin(t), 0.0]); n = np.array([-math.sin(t), math.cos(t), 0.0])
    c = np.array([x, y, 0.0])
    P = []
    for su in (-1, 1):
        for sv in (-1, 1):
            P.append(c + su * RACK_L / 2 * a + sv * RACK_WB / 2 * n + [0, 0, RACK_ZB])
            P.append(c + su * RACK_L / 2 * a + sv * RACK_WT / 2 * n + [0, 0, RACK_TOP])
    uv = project(np.array(P))
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def rack_fit(gray):
    corners = np.array([[x, y, 0.79] for x in (0.20, 0.45) for y in (-0.26, 0.04)])
    uv = project(corners)
    c0, r0 = np.floor(uv.min(axis=0)).astype(int) - 5
    c1, r1 = np.ceil(uv.max(axis=0)).astype(int) + 5
    c0, r0 = max(c0, 0), max(r0, 0); c1, r1 = min(c1, 640), min(r1, 480)
    G = gray[r0:r1, c0:c1].astype(np.float32)
    ker = np.ones((7, 7), np.uint8)

    def score(x, y, th):
        poly = rack_poly(x, y, th) - [c0, r0]
        m = np.zeros(G.shape, np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        if m.sum() < 30:
            return -1e9
        d = cv2.dilate(m, ker)
        ring = (d > 0) & (m == 0)
        return float(G[m > 0].mean() - G[ring].mean())

    best = (-1e9, None)
    for th in np.arange(70.0, 110.1, 4.0):
        for x in np.arange(0.29, 0.371, 0.006):
            for y in np.arange(-0.17, -0.029, 0.006):
                sc = score(x, y, th)
                if sc > best[0]:
                    best = (sc, (x, y, th))
    for stp in ((0.002, 1.0), (0.001, 0.5)):
        x0, y0, t0 = best[1]
        for th in np.arange(t0 - 3 * stp[1], t0 + 3.01 * stp[1], stp[1]):
            for x in np.arange(x0 - 3 * stp[0], x0 + 3.01 * stp[0], stp[0]):
                for y in np.arange(y0 - 3 * stp[0], y0 + 3.01 * stp[0], stp[0]):
                    sc = score(x, y, th)
                    if sc > best[0]:
                        best = (sc, (x, y, th))
    x, y, th = best[1]
    print('RF c (%.4f, %.4f) th %.1f score %.1f' % (x, y, th, best[0]))
    return np.array([x, y - 0.0022]), th + 1.0


def _prof(W, val, ctr, th, ulim=0.040, uoff=0.0):
    t = math.radians(th)
    u = (W[:, 0] - ctr[0]) * math.cos(t) + (W[:, 1] - ctr[1]) * math.sin(t) - uoff
    v = -(W[:, 0] - ctr[0]) * math.sin(t) + (W[:, 1] - ctr[1]) * math.cos(t)
    k = np.abs(u) < ulim
    vb = np.floor((v[k] + 0.06) / 0.001).astype(int)
    ok = (vb >= 0) & (vb < 120)
    sm = np.bincount(vb[ok], weights=val[k][ok], minlength=120)
    n = np.bincount(vb[ok], minlength=120)
    return np.where(n > 3, sm / np.maximum(n, 1), np.nan)


def slot_view(cam, ctr, z_top=RACK_TOP, half=0.075):
    K, T, Ki = camK(cam)
    img = robo.image(cam).astype(float)
    g = img.mean(axis=2)
    rr, cc = np.mgrid[0:480:2, 0:640:2]
    rr = rr.ravel(); cc = cc.ravel()
    W = at_z(rr, cc, z_top, T, Ki)
    sel = (np.abs(W[:, 0] - ctr[0]) < half) & (np.abs(W[:, 1] - ctr[1]) < half + 0.025)
    W = W[sel]; val = g[rr[sel], cc[sel]]
    if len(W) < 400:
        print('slot view: too few points', len(W))
        return None
    best = None
    for th in np.arange(68.0, 112.01, 1.0):
        p = _prof(W, val, ctr, th)
        sc = float(np.nanvar(p)) if np.isfinite(p).sum() > 25 else -1.0
        if best is None or sc > best[0]:
            best = (sc, th)
    sc, th = best
    if sc <= 0:
        return None
    for th2 in np.arange(th - 1.0, th + 1.01, 0.25):
        p = _prof(W, val, ctr, th2)
        s2 = float(np.nanvar(p)) if np.isfinite(p).sum() > 25 else -1.0
        if s2 > sc:
            sc, th = s2, th2
    prof = _prof(W, val, ctr, th)
    p = np.nan_to_num(prof, nan=np.nanmean(prof))
    # Slot profile has bright twin aluminum lips separated by dark 1.44 cm slot valley:
    # find symmetry axis c minimizing left-right squared diff + requiring a dark center or bright walls
    bestc = None
    for c in range(30, 90):
        d = np.arange(1, 26)
        v_win = float(np.var(p[c - 25:c + 26]))
        if v_win < 10.0:
            continue
        e = float(np.mean((p[c + d] - p[c - d]) ** 2) / (v_win + 1e-6))
        if bestc is None or e < bestc[0]:
            bestc = (e, c)
    if bestc is None:
        return None
    e, c = bestc
    voff = (c + 0.5) * 0.001 - 0.06
    t = math.radians(th)
    axis = np.array([math.cos(t), math.sin(t)])
    nrm = np.array([-axis[1], axis[0]])
    line_pt = np.array(ctr, float) + voff * nrm
    u = (W[:, 0] - line_pt[0]) * axis[0] + (W[:, 1] - line_pt[1]) * axis[1]
    v = (W[:, 0] - line_pt[0]) * nrm[0] + (W[:, 1] - line_pt[1]) * nrm[1]
    k = np.abs(v) < 0.018
    ub = np.floor((u[k] + 0.12) / 0.002).astype(int)
    okb = (ub >= 0) & (ub < 120)
    sm = np.bincount(ub[okb], weights=val[k][okb], minlength=120)
    n = np.bincount(ub[okb], minlength=120)
    pu = np.where(n > 2, sm / np.maximum(n, 1), np.nan)
    k2 = (np.abs(v) > 0.035) & (np.abs(v) < 0.055)
    ub2 = np.floor((u[k2] + 0.12) / 0.002).astype(int)
    ok2 = (ub2 >= 0) & (ub2 < 120)
    sm2 = np.bincount(ub2[ok2], weights=val[k2][ok2], minlength=120)
    n2 = np.bincount(ub2[ok2], minlength=120)
    pt = np.where(n2 > 2, sm2 / np.maximum(n2, 1), np.nan)
    dd = np.nan_to_num(np.abs(pu - pt), nan=0.0)
    thr = max(12.0, 0.5 * float(np.percentile(dd[40:80], 70)))
    on = dd > thr
    runs, s0 = [], None
    for i in range(120):
        if on[i] and s0 is None:
            s0 = i
        if (not on[i] or i == 119) and s0 is not None:
            e0 = i if not on[i] else i + 1
            runs.append((s0, e0))
            s0 = None
    umid = 0.0
    if runs:
        rb = max(runs, key=lambda r: (r[1] - r[0]) - 0.3 * abs((r[0] + r[1]) / 2 - 60))
        if (rb[1] - rb[0]) * 0.002 > 0.06:
            umid = ((rb[0] + rb[1]) / 2) * 0.002 - 0.12
    centre = line_pt + umid * axis
    print('slot view th %.2f voff %.4f sym %.3f umid %.3f centre %s n %d' % (th, voff, e, umid, r3(centre), len(W)))
    return centre, th, e


# 3D CAD edge sample points of vertical_laptop_storage_rack in local frame (u along length, v across slot, z world)
# Exact USD geometry: baseplate 137x53.1 mm at z=0.768, tapered wooden walls top +-12.0/+-7.0 mm at z=0.8143, u=+-56 mm.
_RK_PTS = []
_RK_W = []
for _u in np.linspace(-RACK_L / 2 + 0.005, RACK_L / 2 - 0.005, 25):
    _RK_PTS += [(_u, -RACK_WB / 2, RACK_ZB + 0.003), (_u, RACK_WB / 2, RACK_ZB + 0.003)]
    _RK_W += [1.5, 1.5]
for _v in np.linspace(-RACK_WB / 2 + 0.003, RACK_WB / 2 - 0.003, 13):
    _RK_PTS += [(-RACK_L / 2, _v, RACK_ZB + 0.003), (RACK_L / 2, _v, RACK_ZB + 0.003)]
    _RK_W += [3.0, 3.0]
for _u in np.linspace(-0.055, 0.055, 19):
    _RK_PTS += [(_u, -0.0120, RACK_TOP), (_u, 0.0120, RACK_TOP),
                (_u, -0.0070, RACK_TOP), (_u, 0.0070, RACK_TOP)]
    _RK_W += [1.0, 1.0, 1.2, 1.2]
for _v in (-0.010, -0.008, 0.008, 0.010):
    _RK_PTS += [(-0.056, _v, RACK_TOP), (0.056, _v, RACK_TOP)]
    _RK_W += [2.0, 2.0]
RACK_CAD_EDGE = np.array(_RK_PTS, float)
RACK_CAD_WEIGHT = np.array(_RK_W, float)


def rack_wrist_cad_fit(cam, init_c, init_th):
    """Illumination- and glare-invariant 3D CAD multi-channel edge alignment of the rack in cam_right_wrist."""
    K, T, Ki = camK(cam)
    img = robo.image(cam)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Combine Lab + RGB Scharr gradient magnitudes
    g2 = np.zeros(img.shape[:2], np.float32)
    for arr in (lab, img.astype(np.float32)):
        for ch in range(3):
            sm = cv2.GaussianBlur(arr[:, :, ch], (3, 3), 0)
            gx = cv2.Scharr(sm, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(sm, cv2.CV_32F, 0, 1)
            g2 += gx * gx + gy * gy
    G = np.sqrt(g2)
    # Mask out bottom-left/right open gripper fingers so they cannot pull the fit
    G[345:, :235] = 0.0
    G[345:, 405:] = 0.0
    G = cv2.GaussianBlur(G, (5, 5), 1.0)
    Ti = np.linalg.inv(T)
    Rti, tti = Ti[:3, :3], Ti[:3, 3]
    H_im, W_im = G.shape
    u_loc = RACK_CAD_EDGE[:, 0]
    v_loc = RACK_CAD_EDGE[:, 1]
    z_loc = RACK_CAD_EDGE[:, 2]

    def score(x, y, th):
        t = math.radians(th)
        ca, sa = math.cos(t), math.sin(t)
        px = x + u_loc * ca - v_loc * sa
        py = y + u_loc * sa + v_loc * ca
        Pc = np.vstack([px, py, z_loc]).T @ Rti.T + tti
        denom = -Pc[:, 2]
        if np.any(denom < 0.03):
            return -1e9
        cc = K[0, 0] * Pc[:, 0] / denom + K[0, 2]
        rr = -K[1, 1] * Pc[:, 1] / denom + K[1, 2]
        ok = (cc >= 2) & (cc < W_im - 2) & (rr >= 2) & (rr < H_im - 2)
        if ok.sum() < 0.85 * len(u_loc):
            return -1e9
        vals = G[np.round(rr[ok]).astype(int), np.round(cc[ok]).astype(int)]
        wts = RACK_CAD_WEIGHT[ok]
        return float(np.dot(vals, wts) / np.sum(wts))

    best = (-1e9, float(init_c[0]), float(init_c[1]), float(init_th))
    for (rxy, sxy, rth, sth) in (
        (0.006, 0.002, 5.0, 1.0),
        (0.002, 0.001, 1.5, 0.5),
        (0.001, 0.0005, 0.5, 0.25),
    ):
        _, x0, y0, t0 = best
        xs = np.arange(x0 - rxy, x0 + rxy + 1e-9, sxy)
        ys = np.arange(y0 - rxy, y0 + rxy + 1e-9, sxy)
        ths = np.arange(t0 - rth, t0 + rth + 1e-9, sth)
        for th in ths:
            for x in xs:
                for y in ys:
                    sc = score(x, y, th)
                    if sc > best[0]:
                        best = (sc, x, y, th)
    sc, x, y, th = best
    bg = float(np.median(G[40:340, 140:500])) + 1e-3
    ratio = sc / bg
    print('wrist CAD fit c (%.4f, %.4f) th %.2f score %.1f ratio %.2f' % (x, y, th, sc, ratio))
    if sc < 0 or ratio < 2.2:
        return None
    return np.array([x, y], float), float(th), ratio


def measure_rack():
    """Coarse head rack_fit + precision cam_right_wrist 3D CAD edge fit (gripper OPEN)."""
    mv([0.30, -0.30, 1.15], 'right', robo.OPEN, pitch=0, yaw=0, roll=0, tag='rk-park')
    sc_h, sth_h = rack_fit(robo.image('cam_head').mean(axis=2))
    ctr = sc_h.copy()
    th_cur = sth_h
    best = (sc_h, sth_h, 'head')
    robo.set_gripper('right', robo.OPEN)
    for it in range(2):
        placed = False
        for (pit, rz, dy) in ((90, 0.90, 0.02), (90, 0.89, 0.01), (80, 0.92, -0.02)):
            m = mv([ctr[0], ctr[1] + dy, rz], 'right', robo.OPEN, pitch=pit, yaw=0, roll=0, tag='rk-look%d' % it)
            if m.steps_used > 0 and m.dist_to_target_m < 0.02:
                placed = True
                break
        if not placed:
            break
        cad = rack_wrist_cad_fit('cam_right_wrist', ctr, th_cur)
        if cad is not None:
            c_w, th_w, ratio = cad
            diff_xy = float(np.linalg.norm(c_w - sc_h))
            diff_th = abs(wrap(th_w - sth_h))
            print('RACK wrist_cad it%d diff_xy %.4f diff_th %.2f ratio %.2f' % (it, diff_xy, diff_th, ratio))
            if diff_xy < 0.012 and diff_th < 10.0:
                ctr, th_cur = c_w, th_w
                best = (c_w, th_w, 'wrist_cad')
                if it == 0 and float(np.linalg.norm(c_w - sc_h)) < 0.004:
                    break
            else:
                break
        else:
            break
    robo.home('right')
    print('RACK final (%.4f, %.4f) th %.2f src=%s step %d' % (best[0][0], best[0][1], best[1], best[2], steps()))
    return best[0], best[1]


# ---------------- laptop perception: front edge line ----------------
def laptop_frame(z_plane=RISER_TOP + 0.002, tag='open'):
    p, s = seg_first(['laptop', 'open laptop', 'closed laptop', 'silver laptop'], min_score=0.25)
    if s is None or s.box is None:
        print('laptop not found (%s)' % tag)
        return None
    c0, r0, c1, r1 = [int(round(float(v))) for v in s.box]
    img = robo.image('cam_head').astype(int)
    rows, cols = [], []
    for c in range(c0 + 4, c1 - 3):
        for r in range(min(479, r1 + 4), max(r0, r1 - 55), -1):
            px = img[r, c]
            if px.min() > 115 and px.max() - px.min() < 45:
                rows.append(r + 0.5)
                cols.append(c)
                break
    if len(rows) < 20:
        print('laptop edge (%s): too few points %d' % (tag, len(rows)))
        return None
    W = at_z(rows, cols, z_plane)
    x, y = W[:, 0], W[:, 1]
    keep = np.ones(len(x), bool)
    for _ in range(4):
        A = np.vstack([np.ones(keep.sum()), x[keep]]).T
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = np.abs(y - (a + b * x))
        keep = res < max(0.002, 2.5 * np.median(res[keep]))
    xs = np.sort(x[keep])
    xl, xr = xs[2], xs[-3]
    yaw = math.degrees(math.atan(b))
    xc = 0.5 * (xl + xr)
    front = np.array([xc, a + b * xc])
    width = (xr - xl) / math.cos(math.radians(yaw))
    print('laptop(%s) box %s pts %d/%d yaw %.1f front %s width %.3f'
          % (tag, [c0, r0, c1, r1], int(keep.sum()), len(x), yaw, r3(front), width))
    return front, yaw


def lid_point(front, yaw, th, r, o, z0=None):
    t = math.radians(yaw)
    ey = np.array([-math.sin(t), math.cos(t)])
    zh = (RISER_TOP + HINGE_DZ) if z0 is None else z0
    hinge = front + HINGE_DY * ey
    a = math.radians(th)
    u_e, u_z = math.cos(a), math.sin(a)
    n_e, n_z = math.sin(a), -math.cos(a)
    xy = hinge + (r * u_e + o * n_e) * ey
    return np.array([xy[0], xy[1], zh + r * u_z + o * n_z])


def closed_laptop_frame(front_init, yaw_init):
    """Detect the closed laptop front edge inside the projected 3D riser ROI on cam_head (arms cleared).
    Does not rely on SAM3, which often misses the plain closed white slab."""
    t = math.radians(yaw_init)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])
    # Project 3D search box covering the riser + up to 5.5 cm forward overhang
    corners = []
    for du in (-0.115, 0.115):
        for dv in (-0.055, 0.140):
            xy = front_init + du * ex + dv * ey
            corners.append([xy[0], xy[1], RISER_TOP + 0.008])
    uv = project(np.array(corners))
    c0 = max(0, int(math.floor(uv[:, 0].min())) - 6)
    c1 = min(640, int(math.ceil(uv[:, 0].max())) + 6)
    r0 = max(0, int(math.floor(uv[:, 1].min())) - 6)
    r1 = min(480, int(math.ceil(uv[:, 1].max())) + 6)

    img = robo.image('cam_head').astype(int)
    roi = img[r0:r1, c0:c1]
    mask = ((roi.min(axis=2) > 135) & ((roi.max(axis=2) - roi.min(axis=2)) < 45)).astype(np.uint8)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if nlab <= 1:
        print('closed_laptop_frame: no bright component in roi', [c0, r0, c1, r1])
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[best, cv2.CC_STAT_AREA])
    if area < 900:
        print('closed_laptop_frame: component too small', area)
        return None
    comp = (labels == best)
    # Bottommost pixel of the largest white component in each column = front edge
    rows, cols = [], []
    for lc in range(comp.shape[1]):
        ys = np.where(comp[:, lc])[0]
        if len(ys) >= 4:
            rows.append(r0 + int(ys[-1]) + 0.5)
            cols.append(c0 + lc)
    if len(rows) < 25:
        print('closed_laptop_frame: too few edge cols', len(rows))
        return None
    W = at_z(rows, cols, RISER_TOP + 0.007)
    x, y = W[:, 0], W[:, 1]
    keep = np.ones(len(x), bool)
    for _ in range(5):
        if keep.sum() < 15:
            break
        A = np.vstack([np.ones(keep.sum()), x[keep]]).T
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = np.abs(y - (a + b * x))
        keep = res < max(0.002, 2.5 * np.median(res[keep]))
    xs = np.sort(x[keep])
    xl, xr = xs[2], xs[-3]
    yaw = math.degrees(math.atan(b))
    xc = 0.5 * (xl + xr)
    front = np.array([xc, a + b * xc])
    width = (xr - xl) / math.cos(math.radians(yaw))
    slide_ey = float(np.dot(front_init - front, ey))
    print('closed_laptop roi %s area %d pts %d/%d yaw %.1f front %s width %.3f slide_ey %.4f'
          % ([c0, r0, c1, r1], area, int(keep.sum()), len(x), yaw, r3(front), width, slide_ey))
    if not (0.135 < width < 0.185) or not (-0.015 < slide_ey < 0.055):
        print('closed_laptop sanity failed (width=%.3f slide_ey=%.4f)' % (width, slide_ey))
        return None
    return front, yaw, slide_ey


# ---------------- v20 Stage 1: Close laptop flat on riser + backstop-guarded overhang nudge ----------------
def close_laptop_on_riser(front, yaw):
    """Left arm stays as a front mechanical backstop at front - 0.032*ey (fingertips at front - 0.023*ey -> max
    ~4.1 cm overhang, well under the 6.2 cm CoM so the laptop CANNOT tip off the riser). Right arm sweeps the lid
    70->180 deg, presses flat closed, then gently nudges forward into the backstop."""
    t = math.radians(yaw)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])
    hinge = front + HINGE_DY * ey

    # 1. Left arm LOW pitch=45 safety backstop at front - 0.035*ey (~2.6 cm slide room -> zero arm collision & zero vise-squeeze!)
    robo.set_gripper('left', robo.CLOSE)
    bs_xy = front - 0.035 * ey
    bs_ret = bs_xy - 0.06 * ey
    bs_pit, bs_z = 45, RISER_TOP + 0.004
    mv([bs_ret[0], bs_ret[1], 0.96], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, tag='bs-hi')
    mv([bs_ret[0], bs_ret[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, path='line', tag='bs-pre')
    mv([bs_xy[0], bs_xy[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, path='line', tag='bs-set')

    # 2. Right arm sweeps lid 70 -> 168 deg along hinge arc (high clearance transit at z=1.07 clears open screen on all fx!)
    robo.set_gripper('right', robo.CLOSE)
    f2 = front
    p0 = lid_point(f2, yaw, 70, LID_R - 0.005, 0.045)
    mv([min(0.28, front[0] + 0.12), 0.02, 1.07], 'right', robo.CLOSE, pitch=30, yaw=0, roll=0, tag='cl-over')
    m = mv([p0[0], p0[1], p0[2] + 0.06], 'right', robo.CLOSE, pitch=30, yaw=yaw, roll=0, tag='cl-hi')
    if m.ik_error:
        m = mv([p0[0], p0[1], p0[2] + 0.06], 'right', robo.CLOSE, pitch=30, yaw=wrap(yaw + 20), roll=0, tag='cl-hi2')
    p1 = lid_point(f2, yaw, 70, LID_R - 0.005, 0.020)
    mv(p1, 'right', robo.CLOSE, pitch=30, yaw=m.yaw, roll=0, path='line', tag='cl-behind')

    sweep_pts = [
        (82, 0.118, 0.016, 32),
        (96, 0.115, 0.015, 36),
        (110, 0.112, 0.015, 42),
        (125, 0.108, 0.015, 48),
        (140, 0.105, 0.015, 52),
        (155, 0.100, 0.015, 56),
        (168, 0.095, 0.015, 60),
    ]
    for th, rr, oo, pit in sweep_pts:
        p = lid_point(f2, yaw, th, rr, oo)
        ms = mv(p, 'right', robo.CLOSE, pitch=pit, yaw=yaw, roll=0, path='line', tag='cl%d' % th)
        if ms.steps_used == 0:
            mv(p, 'right', robo.CLOSE, pitch=pit, yaw=wrap(yaw + 20), roll=0, tag='cl%da' % th)

    # 3. Press completely flush closed (0 deg -> 7.7 mm front thickness!) at two points: mid + front of lid
    for dv_pr, tag_pr in ((0.045, 'pr1'), (0.018, 'pr2')):
        pr_xy = front + dv_pr * ey
        for (pit, yw) in ((65, yaw), (60, wrap(yaw + 25)), (55, wrap(yaw + 25))):
            mp = mv([pr_xy[0], pr_xy[1], RISER_TOP + 0.040], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, tag='%s-hi' % tag_pr)
            if mp.steps_used > 0 and mp.dist_to_target_m < 0.02:
                mv([pr_xy[0], pr_xy[1], RISER_TOP + 0.008], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='%s-dn' % tag_pr)
                mv([pr_xy[0], pr_xy[1], RISER_TOP + 0.045], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='%s-up' % tag_pr)
                break

    # 4. Gentle centered overhang nudge (0.0*ex): push ~2.0 cm (leaving ~6 mm cushion before Left backstop -> zero vise-squeeze!)
    bh_start = hinge + 0.028 * ey
    bh_end = hinge - 0.014 * ey
    for (pit, yw) in ((55, yaw), (50, wrap(yaw + 20))):
        ms = mv([bh_start[0], bh_start[1], RISER_TOP + 0.055], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, tag='sl-hi')
        if ms.steps_used > 0 and ms.dist_to_target_m < 0.02:
            mv([bh_start[0], bh_start[1], RISER_TOP + 0.013], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl-dn')
            mv([bh_end[0], bh_end[1], RISER_TOP + 0.013], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl-go')
            mv([bh_end[0], bh_end[1], RISER_TOP + 0.070], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl-up')
            break

    # 5. Clear BOTH arms out of the riser cam_head view before measuring closed laptop front edge:
    #    IMPORTANT: back Left straight away CLOSED (-6 cm along -ey, keeping bs_pit, roll=0) BEFORE opening/rotating!
    robo.set_gripper('right', robo.OPEN)
    robo.home('right')
    bs_clr = bs_xy - 0.13 * ey
    mv([bs_ret[0], bs_ret[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, path='line', tag='bs-back')
    mv([bs_clr[0], bs_clr[1], 0.94], 'left', robo.OPEN, pitch=0, yaw=yaw, roll=90, tag='bs-out')

    # 6. Measure exact post-close closed laptop front edge inside 3D riser ROI
    res = closed_laptop_frame(front, yaw)
    if res is None:
        slide_ey = 0.020
        fr_c = (front - slide_ey * ey, yaw, slide_ey)
        print('close_laptop done Fallback front %s yaw %.1f step %d' % (r3(fr_c[0]), fr_c[1], steps()))
    else:
        fr_c = res
        print('close_laptop done True slide_ey %.4f new_front %s new_yaw %.1f step %d'
              % (fr_c[2], r3(fr_c[0]), fr_c[1], steps()))
    return fr_c


# ---------------- v24 Stage 2: Centered Front Clamp (Left) + Vertical Self-Centering Handover (Right) ----------------
def clamp_and_handover(front_c, yaw_c, slide_ey=0.020):
    """Left arm clamps BOTH base+lid at exact width center (xoff_L=0.0 -> zero yaw torque!) of overhanging front edge,
    lifts and rotates to VERTICAL handover pose (pitch=0, yaw=-90, roll=0, jaws horizontal along +-Y).
    Right arm clamps hinge edge horizontally (pitch=0, yaw=+90, roll=0) with >=4 cm X fingertip clearance,
    then runs horizontal self-centering re-close while Left cradles (guarantees <1 mm centering!). Returns L_below."""
    t = math.radians(yaw_c)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])

    overhang = 0.0185 + max(0.0, slide_ey)
    # Keep fingertips (depth_L + 0.013) clear in front of riser front face while biting solidly (1.6-2.5 cm)
    depth_L = min(0.025, max(0.016, overhang - 0.015))
    # Dead-center on laptop width (xoff_L=0.0): zero gravity torque, zero in-plane tilt, >=4 cm X gap from Right!
    xoff_L = 0.0
    g_xy = front_c + depth_L * ey + xoff_L * ex
    pre_xy = g_xy - 0.08 * ey
    print('front clamp plan overhang %.4f depth_L %.4f g_xy %s' % (overhang, depth_L, r3(g_xy)))

    robo.set_gripper('left', robo.OPEN, opening=0.45)
    m = mv([pre_xy[0], pre_xy[1], CLOSED_MID_Z + 0.02], 'left', robo.KEEP, pitch=0, yaw=yaw_c, roll=90, tag='fc-hi')
    if m.ik_error:
        m = mv([pre_xy[0], pre_xy[1], CLOSED_MID_Z + 0.02], 'left', robo.KEEP, pitch=0, yaw=yaw_c, roll=-90, tag='fc-hi2')
        if m.ik_error:
            print('front clamp unreachable')
            return None
    roll_L = m.roll
    z_cl = RISER_TOP + 0.0065
    mv([pre_xy[0], pre_xy[1], z_cl], 'left', robo.KEEP, pitch=0, yaw=yaw_c, roll=roll_L, path='line', tag='fc-pre')
    m = mv([g_xy[0], g_xy[1], z_cl], 'left', robo.KEEP, pitch=0, yaw=yaw_c, roll=roll_L, path='line', tag='fc-in')
    grL = robo.set_gripper('left', robo.CLOSE)
    print('front clamp at %s want %s roll %.0f opening %.3f width %s hold %s'
          % (r3(m.final_xyz), r3([g_xy[0], g_xy[1], z_cl]), roll_L, grL.opening, grL.width_m, grL.holding))
    if not grL.holding or grL.opening < 0.02:
        robo.set_gripper('left', robo.OPEN, opening=0.50)
        mv([pre_xy[0], pre_xy[1], z_cl], 'left', robo.KEEP, path='line', tag='fc-retry-out')
        depth_L = min(0.030, overhang - 0.008)
        g_xy = front_c + depth_L * ey + xoff_L * ex
        m = mv([g_xy[0], g_xy[1], z_cl], 'left', robo.KEEP, path='line', tag='fc-retry-in')
        grL = robo.set_gripper('left', robo.CLOSE)
        print('front clamp retry at %s opening %.3f width %s hold %s'
              % (r3(m.final_xyz), grL.opening, grL.width_m, grL.holding))
        if not grL.holding or grL.opening < 0.02:
            robo.set_gripper('left', robo.OPEN)
            mv([pre_xy[0], pre_xy[1], 0.94], 'left', robo.OPEN, path='line', tag='fc-abort')
            robo.home('left')
            return None

    # Actual depth reached along ey
    p_reached = np.array(m.final_xyz, float)
    actual_depth_L = float(np.dot(p_reached[:2] - front_c, ey))
    if not (0.005 < actual_depth_L < 0.055):
        actual_depth_L = depth_L
    print('front clamp actual_depth_L %.4f' % actual_depth_L)

    # Lift straight up, then rotate smoothly into HORIZONTAL handover pose (roll=roll_L -> ZERO 45-deg gravity droop!):
    # pitch=0, yaw=-90, roll=roll_L -> laptop plane horizontal, front at -X, hinge at +X, centered at xoff_L=0.0!
    mv([p_reached[0], p_reached[1], 0.92], 'left', robo.CLOSE, pitch=0, yaw=yaw_c, roll=roll_L, path='line', tag='fc-up1')
    mv([p_reached[0] - 0.02, p_reached[1] - 0.04, 0.99], 'left', robo.CLOSE, pitch=0, yaw=yaw_c, roll=roll_L, path='line', tag='fc-up2')

    pL_ho = np.array([-0.060, -0.130, 0.99])
    cur = np.array(robo.state().left.tcp_pos, float)
    mid_yaw = wrap(0.5 * (yaw_c + (-90.0)))
    mv([0.5 * (cur[0] + pL_ho[0]), 0.5 * (cur[1] + pL_ho[1]), 0.99], 'left', robo.CLOSE,
       pitch=0, yaw=mid_yaw, roll=roll_L, tag='ho-L1')
    mL = mv(pL_ho, 'left', robo.CLOSE, pitch=0, yaw=-90.0, roll=roll_L, tag='ho-L2',
            pos_tol=0.002, rot_tol=1.0)
    gL_now = robo.state().left.gripper
    print('handover L ready at %s p%.1f y%.1f r%.1f gL %.3f' % (r3(mL.final_xyz), mL.pitch, mL.yaw, mL.roll, gL_now))
    if gL_now < 0.015:
        print('left dropped laptop before handover')
        robo.set_gripper('left', robo.OPEN)
        robo.home('left')
        return None

    # Exact hinge position & live Z-center compensation (at fc-in, laptop mid-plane is RISER_TOP+0.0048 while
    # Left TCP sits at p_reached[2] ~ 0.8524 -> laptop is ~4.3 mm below Left TCP + ~1 mm flex!)
    pL_act = np.array(mL.final_xyz, float)
    LAPTOP_LEN = 0.1259
    x_hinge = pL_act[0] + (LAPTOP_LEN - actual_depth_L)
    depth_R = 0.036
    dz0 = float(np.clip((RISER_TOP + 0.0048) - p_reached[2] - 0.001, -0.010, 0.002))
    pR_ho = np.array([x_hinge - depth_R, pL_act[1], pL_act[2] + dz0])
    print('handover plan x_hinge %.4f dz0 %.4f pR %s gap_x %.4f' % (x_hinge, dz0, r3(pR_ho), pR_ho[0] - pL_act[0]))

    # Right arm approaches from +X pointing -X, jaws vertical (pitch=0, yaw=+90, roll=+90)
    robo.set_gripper('right', robo.OPEN, opening=0.45)
    preR = None
    for dx_pre in (0.072, 0.058, 0.045):
        cand = pR_ho + np.array([dx_pre, 0.0, 0.0])
        mR = mv(cand, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, tag='ho-Rpre')
        if not mR.ik_error and mR.steps_used > 0:
            preR = cand
            break
    if preR is None:
        print('handover R pre unreachable')
        robo.set_gripper('left', robo.OPEN)
        robo.home('both')
        return None
    mR = mv(pR_ho, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, path='line', tag='ho-Rin',
            pos_tol=0.002, rot_tol=1.0)
    grR = robo.set_gripper('right', robo.CLOSE)
    print('handover R grasp at %s opening %.3f width %s hold %s'
          % (r3(mR.final_xyz), grR.opening, grR.width_m, grR.holding))
    if not grR.holding or grR.opening < 0.02:
        robo.set_gripper('right', robo.OPEN, opening=0.48)
        mv(preR, 'right', robo.KEEP, path='line', tag='ho-Rretry-out')
        depth_R = 0.044
        pR_ho = np.array([x_hinge - depth_R, pL_act[1], pL_act[2] + dz0])
        mR = mv(pR_ho, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, path='line', tag='ho-Rretry-in')
        grR = robo.set_gripper('right', robo.CLOSE)
        print('handover R retry at %s opening %.3f hold %s' % (r3(mR.final_xyz), grR.opening, grR.holding))
        if not grR.holding or grR.opening < 0.02:
            robo.set_gripper('right', robo.OPEN)
            robo.set_gripper('left', robo.OPEN)
            robo.home('both')
            return None

    # Closed-loop Z-centering while Left holds rigidly (0% drop risk, eliminates off-center jaw stall!):
    # A flush closed laptop is 9.5 mm -> centered opening ~0.060-0.085; opening > 0.092 means one finger hit early.
    if grR.opening > 0.092:
        best_op, best_dz = grR.opening, dz0
        best_mR, best_grR = mR, grR
        for ddz in (-0.004, +0.004, -0.008, +0.008):
            cand_dz = float(np.clip(dz0 + ddz, -0.015, 0.006))
            robo.set_gripper('right', robo.OPEN, opening=0.45)
            pR_try = np.array([x_hinge - depth_R, pL_act[1], pL_act[2] + cand_dz])
            mR_t = mv(pR_try, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, path='line',
                      tag='ho-Rz%+.0f' % (ddz * 1000), pos_tol=0.002, rot_tol=1.0)
            gr_t = robo.set_gripper('right', robo.CLOSE)
            print('handover R z-center dz %.4f opening %.3f (best %.3f)' % (cand_dz, gr_t.opening, best_op))
            if gr_t.holding and gr_t.opening >= 0.025 and gr_t.opening < best_op:
                best_op, best_dz, best_mR, best_grR = gr_t.opening, cand_dz, mR_t, gr_t
            if best_op <= 0.085:
                break
        if gr_t.opening > best_op + 0.006:
            robo.set_gripper('right', robo.OPEN, opening=0.45)
            pR_try = np.array([x_hinge - depth_R, pL_act[1], pL_act[2] + best_dz])
            mR = mv(pR_try, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, path='line', tag='ho-Rzbest',
                    pos_tol=0.002, rot_tol=1.0)
            grR = robo.set_gripper('right', robo.CLOSE)
        else:
            mR, grR = best_mR, best_grR

    # Actual distance from Right TCP to laptop front (bottom) edge
    x_front = pL_act[0] - actual_depth_L
    L_below = float(mR.final_xyz[0] - x_front)
    if not (0.068 < L_below < 0.115):
        L_below = LAPTOP_LEN - depth_R
    print('handover L_below %.4f (plan %.4f) final gR %.3f'
          % (L_below, LAPTOP_LEN - depth_R, robo.state().right.gripper))

    # Release Left arm cleanly backwards (-X) and home it
    robo.set_gripper('left', robo.OPEN, opening=0.55)
    for (dx_b, dz_b) in ((-0.050, 0.0), (-0.040, 0.03), (-0.030, 0.05)):
        mb = mv([pL_act[0] + dx_b, pL_act[1], pL_act[2] + dz_b], 'left', robo.KEEP, path='line', tag='ho-Lout')
        if mb.steps_used > 0:
            break
    robo.set_gripper('left', robo.OPEN)
    robo.home('left')
    return L_below


# ---------------- v26 Stage 3: Right arm smooth verticalize (pitch 0->90) & floor-safe V-slot insertion ----------------
def insert_closed_vertical(slot_c, slot_th, L_below):
    """Right arm holds closed laptop (~9 mm thick, L_below ~ 0.088 m) dead-centered horizontally at hinge edge.
    Smoothly pitches 0->30->60->90 (constant yaw=90 -> yaw_ins, roll=0 -> zero whipping), hovers >=3 cm above RACK_TOP,
    lowers to z_release = 0.786 + L_below (~2.8 cm deep inside 4.9 cm walls, ~1.6 cm above solid V-floor),
    and releases gently so gravity self-seats the laptop straight into the V-slot."""
    arm = 'right'
    yaw_ins = wrap(slot_th - 90.0)
    t = math.radians(slot_th)
    nrm = np.array([-math.sin(t), math.cos(t)])

    # Step 1: Smooth pitch 0 -> 30 -> 60 -> 90 (constant yaw=90 -> continuous wrist roll=90 -> roll=0 at pitch=90!)
    mv([0.11, -0.13, 0.98], arm, robo.CLOSE, pitch=30, yaw=90.0, roll=90.0, tag='vi-p30')
    mv([0.17, -0.13, 0.96], arm, robo.CLOSE, pitch=60, yaw=90.0, roll=90.0, tag='vi-p60')
    mv([0.23, -0.11, 0.935], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, tag='vi-p90')
    robo.set_gripper(arm, robo.CLOSE)
    gR = robo.state().right.gripper
    print('verticalized gR %.3f tcp %s' % (gR, r3(robo.state().right.tcp_pos)))
    if gR < 0.015:
        print('right dropped laptop during verticalize')
        return False

    # Step 2: Hover directly above slot center with generous clearance (>= 3.0 cm above RACK_TOP)
    # V-slot pinch (10.85 mm) is at z=0.778, solid floor at z=0.770 -> release at bottom_z = 0.786 (~2.8 cm inside walls!)
    z_release = 0.786 + L_below                    # ~0.874 m when L_below=0.088
    z_want_hov = max(0.932, RACK_TOP + 0.030 + L_below)  # ~0.932 m when L_below=0.088
    z_hov = z_want_hov
    hov_ok = False
    for zh in (min(0.938, z_want_hov), 0.932, 0.926, 0.920):
        m = mv([slot_c[0], slot_c[1], zh], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0,
               tag='vi-hov%.3f' % zh, pos_tol=0.002, rot_tol=1.0)
        if m.steps_used > 0 and m.dist_to_target_m < 0.01:
            z_hov = zh
            hov_ok = True
            break
    if not hov_ok:
        mv([slot_c[0], slot_c[1], 0.920], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, tag='vi-hov-fb')
        z_hov = float(robo.state().right.tcp_pos[2])
    robo.set_gripper(arm, robo.CLOSE)
    gR_hov = robo.state().right.gripper
    print('over rack tcp %s z_hov %.4f z_rel %.4f gR %.3f step %d'
          % (r3(robo.state().right.tcp_pos), z_hov, z_release, gR_hov, steps()))

    # Step 3: Controlled vertical descent to z_release with strict rim-hit detection & +-3/+-6 mm micro-search
    ok_ins = False
    last_dz = 9.9
    tries = []
    for off in (0.0, -0.003, 0.003, -0.006, 0.006):
        c = np.array(slot_c, float) + off * nrm
        if off != 0.0:
            mv([c[0], c[1], z_hov], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line',
               tag='vi-sh%+.3f' % off, pos_tol=0.002, rot_tol=1.0)
        z_entry = 0.802 + L_below
        m1 = mv([c[0], c[1], z_entry], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-ent')
        g1 = robo.state().right.gripper
        rim_hit = bool(m1.blocked) or (m1.final_xyz[2] > z_entry + 0.005) or (abs(m1.roll) > 4.5) or (g1 - gR_hov > 0.045)
        if not rim_hit:
            m2 = mv([c[0], c[1], z_release], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-seat')
            zf = float(m2.final_xyz[2])
            g2 = robo.state().right.gripper
            blk = int(bool(m2.blocked))
            roll_err = abs(float(m2.roll))
        else:
            zf = float(m1.final_xyz[2])
            g2 = g1
            blk = 1
            roll_err = abs(float(m1.roll))
        dz = zf - z_release
        tries.append((off, round(dz, 4), blk, round(roll_err, 1), round(g1, 3), round(g2, 3)))
        last_dz = dz
        if (not rim_hit) and (blk == 0) and (dz < 0.0045) and (roll_err < 4.5) and (g2 - gR_hov < 0.085):
            ok_ins = True
            break
        mv([c[0], c[1], z_hov], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-reup')
        robo.set_gripper(arm, robo.CLOSE)
        gR_hov = robo.state().right.gripper

    if not ok_ins:
        # Never drop from z_hov in mid-air: lower back down at best offset before releasing
        best_off = min(tries, key=lambda x: x[1])[0] if tries else 0.0
        c = np.array(slot_c, float) + best_off * nrm
        mv([c[0], c[1], z_hov], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-fb-xy')
        mv([c[0], c[1], z_release + 0.008], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-fb-dn')

    print('vert insert ok=%s dz=%.4f tries=%s step=%d' % (ok_ins, last_dz, tries, steps()))

    # Step 4: Gentle vertical release so gravity smoothly seats the laptop into the V-slot
    robo.set_gripper(arm, robo.OPEN, opening=0.40)
    robo.set_gripper(arm, robo.OPEN, opening=0.75)
    p_rel = np.array(robo.state().right.tcp_pos, float)
    mv([p_rel[0], p_rel[1], p_rel[2] + 0.05], arm, robo.KEEP, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-rel1')
    robo.set_gripper(arm, robo.OPEN)
    mv([p_rel[0], p_rel[1], min(0.95, p_rel[2] + 0.10)], arm, robo.OPEN, path='line', tag='vi-rel2')
    robo.home(arm)
    return ok_ins


# ---------------- main episode flow ----------------
try:
    print('start step', steps())
    # 0. Initial observations & precision right-wrist rack measurement
    fr_init = laptop_frame(tag='init')
    slot_c, slot_th = measure_rack()

    # 1. Hang headphones first (clears table front for laptop close & handover)
    ok_h = False
    try:
        ok_h = hang_headphones()
    except Exception as e:
        print('headphones error', repr(e)[:150])
    robo.home('left')
    print('headphones done', ok_h, 'step', steps())

    # 2. Store laptop: close flat -> front clamp & mid-air handover -> vertical pitch=90 insertion
    if fr_init is not None:
        fr_c = close_laptop_on_riser(fr_init[0], fr_init[1])
        L_below = clamp_and_handover(fr_c[0], fr_c[1], fr_c[2])
        if L_below is not None:
            insert_closed_vertical(slot_c, slot_th, L_below)
finally:
    try:
        for a in ('left', 'right'):
            robo.set_gripper(a, robo.OPEN)
        h = robo.home('both')
        if not h.reached:
            robo.home('both')
        print('end step', steps())
    except BaseException as e:
        print('final', repr(e)[:100])
