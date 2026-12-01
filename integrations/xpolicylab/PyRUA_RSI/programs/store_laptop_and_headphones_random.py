# v58 (round 3): Clean ablation combining the strictly verified winners of v56 (19/25=76%, 85.60) & v57 (L23->100/100):
#  1) Keeps v56/v57's rock-solid 23/25 (92.0%!) headset pipeline (thin-band 10/11=90.9%, thick-band 13-14/14=93-100%:
#     Z_PINCH=0.782, pivot_d=0.082, straight-up lift + uphill coat-hanger carry + 1.074m/+10mm wide-open downhill exit,
#     roll=+90 first priority, g.x>0.035 push_left, L11 pull_from_stand, L15 band_apex +-68 deg).
#  2) Restores v56/v48's rock-solid close_laptop backstop (bs_xy=front-0.038*ey, pitch=45, z=RISER_TOP+2mm, NO bs-yield
#     -> fixes v57's 5 pitch=52/0.040 regressions L00/L05/L12/L17/L21!).
#  3) Keeps v57's streamlined 3-offset forward tangent escape (u=-0.018, (0.0, -0.004, +0.004), no u=+0.024 bloat ->
#     saves 20+ steps and turns v56's truncated L23 into 100/100!).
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
RISER_TOP = 0.8433      # top of the black laptop riser (constant: laptop_stand/00001)
HINGE_DY = 0.1235       # base front edge -> hinge axis, laptop frame (identical across 00000..00003)
HINGE_DZ = 0.0037       # hinge axis above the base bottom
LID_R = 0.126           # hinge axis -> lid top edge
LAPTOP_W = 0.1793       # exact laptop body width (00000..00003)
LAPTOP_L = 0.1259       # exact laptop body depth (00000..00003)
RACK_TOP = 0.8143       # top of the vertical rack (vertical_laptop_storage_rack/00000)
SLOT_BOTTOM = 0.7695    # bottom of the rack's slot
TABLE = 0.765
SB_X, SB_Y, SB_TOP = 0.089, 0.052, TABLE + 0.0275
SADDLE_TOP = TABLE + 0.275
HALF_W = 0.0797         # laptop half width
CLOSED_MID_Z = RISER_TOP + 0.0055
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


def project(P, K=KH, T=TH):
    Ti = np.linalg.inv(T)
    Pc = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
    v0 = Pc[:, 0] / (-Pc[:, 2])
    v1 = -Pc[:, 1] / (-Pc[:, 2])
    uv = (K @ np.vstack([v0, v1, np.ones_like(v0)])).T
    return uv[:, :2]


def multichannel_grad(img, post_blur=0):
    """Illumination-, albedo-, and color-invariant Lab + RGB multichannel Scharr gradient magnitude."""
    u8 = np.ascontiguousarray(img[..., :3], dtype=np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    rgb = u8.astype(np.float32)
    g2 = np.zeros(u8.shape[:2], np.float32)
    for arr, wt in ((lab, 1.0), (rgb, 0.5)):
        for ch in range(3):
            sm = cv2.GaussianBlur(arr[:, :, ch], (3, 3), 0)
            gx = cv2.Scharr(sm, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(sm, cv2.CV_32F, 0, 1)
            g2 += wt * (gx * gx + gy * gy)
    G = np.sqrt(g2)
    if post_blur and post_blur >= 3:
        G = cv2.GaussianBlur(G, (post_blur, post_blur), 1.0)
    return G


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


# ---------------- stand pose (Lab+RGB multichannel edges + 3D workspace-filtered saddle) ----------------
_S = []
for _u in np.linspace(-SB_X + 0.015, SB_X - 0.015, 13):
    _S += [(_u, -SB_Y, SB_TOP), (_u, SB_Y, SB_TOP), (_u, -SB_Y, TABLE)]
for _v in np.linspace(-SB_Y + 0.015, SB_Y - 0.015, 7):
    _S += [(-SB_X, _v, SB_TOP), (SB_X, _v, SB_TOP)]
BASE_EDGE = np.array(_S)


def _find_saddle_candidate():
    try:
        cands = robo.detect_candidates(
            'cam_head',
            prompts=[
                'curved wooden top of the headphone stand',
                'wooden headphone holder top',
                'curved wooden board',
                'headphone stand',
            ],
            plane_z=1.025,
            workspace_xy=[-0.40, -0.20, -0.06, 0.11],
            geom_bounds={
                'min_length_m': 0.03,
                'max_length_m': 0.26,
                'min_width_m': 0.015,
                'max_width_m': 0.18,
                'min_area_px': 40,
            },
            min_score=0.18,
            early_stop_on_hit=True,
            max_candidates=4,
            return_masks=False,
        )
        if cands:
            c0 = cands[0]
            q = at_z([c0['rc'][0]], [c0['rc'][1]], 1.025)[0]
            print('saddle cand', c0['prompt'][:16], 'rc', [round(v, 1) for v in c0['rc']],
                  'score %.2f' % c0['score'], 'xy', r3(q[:2]))
            return q[:2]
    except Exception as e:
        print('saddle cand err', repr(e)[:120])
    return None


def stand_fit(saddle_xy=None):
    img = robo.image('cam_head', step=0)
    x0, y0, rng = -0.30, 0.015, 0.060
    if saddle_xy is not None:
        if -0.39 < saddle_xy[0] < -0.21 and -0.045 < saddle_xy[1] < 0.095:
            x0, y0, rng = float(saddle_xy[0]), float(saddle_xy[1]) - 0.013, 0.024
    G = multichannel_grad(img, post_blur=3)
    Ti = np.linalg.inv(TH)
    Rti, tti = Ti[:3, :3], Ti[:3, 3]
    bu, bv, bz = BASE_EDGE[:, 0], BASE_EDGE[:, 1], BASE_EDGE[:, 2]

    def score(x, y, th):
        t = math.radians(th)
        ca, sa = math.cos(t), math.sin(t)
        P = np.column_stack([x + bu * ca - bv * sa, y + bu * sa + bv * ca, bz])
        Pc = P @ Rti.T + tti
        cc = KH[0, 0] * Pc[:, 0] / (-Pc[:, 2]) + KH[0, 2]
        rr = -KH[1, 1] * Pc[:, 1] / (-Pc[:, 2]) + KH[1, 2]
        cc = np.clip(np.round(cc).astype(int), 0, 639)
        rr = np.clip(np.round(rr).astype(int), 0, 479)
        return float(G[rr, cc].mean())

    best = None
    for stp, r_, ts, tr in ((0.004, rng, 2.0, None), (0.0015, 0.006, 0.5, 2.0)):
        if best is None:
            xs = np.arange(max(-0.365, x0 - r_), min(-0.235, x0 + r_) + 1e-9, stp)
            ys = np.arange(max(-0.035, y0 - r_), min(0.068, y0 + r_) + 1e-9, stp)
            ths = np.arange(-2.0, 32.01, ts)
        else:
            xs = np.arange(best[1] - r_, best[1] + r_ + 1e-9, stp)
            ys = np.arange(best[2] - r_, best[2] + r_ + 1e-9, stp)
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


def stand_pose():
    saddle_xy = _find_saddle_candidate()
    sxy, sth = stand_fit(saddle_xy)
    if saddle_xy is not None:
        t = math.radians(sth)
        ys = np.array([-math.sin(t), math.cos(t)])
        sc = saddle_xy - 0.013 * ys
        dd = float(np.linalg.norm(sc - sxy))
        print('STAND saddle-based', r3(sc), 'base fit', r3(sxy), 'diff %.4f' % dd)
        if dd > 0.012 and -0.375 < sc[0] < -0.225 and -0.04 < sc[1] < 0.075:
            sxy = sc
    return sxy, sth


# ---------------- headset (clutter-filtered shared perception + deep-pinch uphill-hook pivot hang) ----------------
BAND_C = 0.087
PIVOT_D = 0.095
Z_PINCH = 0.782
TCP_THREAD = 1.069
TCP_LOWER = 1.045
HS = {}


def headset_info():
    c_sam = None
    rc_sam = None
    try:
        cands = robo.detect_candidates(
            'cam_head',
            prompts=['headphones', 'headset', 'over-ear headphones'],
            plane_z=0.79,
            workspace_xy=[-0.46, 0.44, -0.34, 0.08],
            exclude_boxes_3d=[
                [-0.06, 0.22, -0.07, 0.15],   # laptop riser zone
                [0.26, 0.40, -0.19, -0.01],   # vertical rack zone
                [-0.40, -0.21, -0.04, 0.10],  # headphone stand base zone
            ],
            geom_bounds={
                'min_length_m': 0.130,
                'max_length_m': 0.28,
                'min_width_m': 0.095,
                'max_width_m': 0.26,
                'min_area_px': 150,
            },
            min_score=0.18,
            early_stop_on_hit=True,
            max_candidates=4,
            return_masks=False,
        )
        if cands:
            c_sam = np.array(cands[0]['xy'], float)
            rc_sam = cands[0]['rc']
            HS['last_rc'] = rc_sam
            HS['cand_L'] = float(cands[0]['length_m'])
            print('HS cand', cands[0]['prompt'], 'xy', r3(c_sam), 'score %.2f' % cands[0]['score'],
                  'L%.3f W%.3f' % (cands[0]['length_m'], cands[0]['width_m']))
        else:
            HS['last_rc'] = None
            HS['cand_L'] = 0.18
    except Exception as e:
        HS['last_rc'] = None
        HS['cand_L'] = 0.18
        print('HS detect_candidates err', repr(e)[:120])

    loc = robo.locate('headphones')
    c = None
    if loc.found and loc.center_xyz is not None:
        cloc = np.array(loc.center_xyz[:2], float)
        in_ws = (-0.46 <= cloc[0] <= 0.44) and (-0.34 <= cloc[1] <= 0.08)
        in_riser = (-0.05 <= cloc[0] <= 0.21) and (-0.06 <= cloc[1] <= 0.14)
        in_rack = (0.27 <= cloc[0] <= 0.39) and (-0.18 <= cloc[1] <= -0.02)
        if in_ws and not in_riser and not in_rack:
            if c_sam is None or float(np.linalg.norm(cloc - c_sam)) < 0.08:
                c = cloc
            else:
                print('HS locate vs cand mismatch', r3(cloc), r3(c_sam), '-> prefer cand')
                c = c_sam
    if c is None:
        c = c_sam
    if c is None:
        print('headset not located', loc.note)
        return None

    # Localize ear cups & headband strictly inside +-0.16 m of headset center so clutter cannot corrupt psi
    hs_ws = [float(c[0] - 0.16), float(c[0] + 0.16), float(c[1] - 0.16), float(c[1] + 0.16)]
    psis = []
    try:
        lc = robo.detect_candidates('cam_head', prompts=['left ear cup of the headphones'], plane_z=0.805,
                                    workspace_xy=hs_ws, min_score=0.22, max_candidates=2)
        rc = robo.detect_candidates('cam_head', prompts=['right ear cup of the headphones'], plane_z=0.805,
                                    workspace_xy=hs_ws, min_score=0.22, max_candidates=2)
        if lc and rc:
            a = at_z([lc[0]['rc'][0]], [lc[0]['rc'][1]], 0.805)[0][:2]
            b = at_z([rc[0]['rc'][0]], [rc[0]['rc'][1]], 0.805)[0][:2]
            dd = b - a
            if dd[0] < 0:
                dd = -dd
            if 0.05 < np.linalg.norm(dd) < 0.15:
                pc = math.degrees(math.atan2(dd[1], dd[0]))
                if abs(pc) < 68:
                    psis.append(pc)
    except Exception as e:
        print('HS cup err', repr(e)[:80])

    HS['band_mask_xy'] = None
    try:
        bc = robo.detect_candidates('cam_head', prompts=['headband of the headphones', 'headband'],
                                    plane_z=0.80, workspace_xy=hs_ws, min_score=0.15, max_candidates=2,
                                    return_masks=True)
        if bc:
            b = at_z([bc[0]['rc'][0]], [bc[0]['rc'][1]], 0.80)[0][:2]
            if rc_sam is not None:
                h = at_z([rc_sam[0]], [rc_sam[1]], 0.80)[0][:2]
            else:
                h = c
            d = b - h
            if 0.018 < np.linalg.norm(d) < 0.12 and d[1] > 0.005:
                psis.append(max(-68.0, min(68.0, math.degrees(math.atan2(-d[0], d[1])))))
            bm = bc[0].get('mask')
            if bm is not None:
                rr_b, cc_b = np.nonzero(bm > 0)
                if len(rr_b) >= 20:
                    Wb = at_z(rr_b[::2], cc_b[::2], 0.79)[:, :2]
                    HS['band_mask_xy'] = Wb
    except Exception as e:
        print('HS band err', repr(e)[:80])

    psi = float(np.mean(psis)) if psis else 0.0
    HS['band_apex'] = None
    if HS.get('band_mask_xy') is not None:
        d_psi = np.array([-math.sin(math.radians(psi)), math.cos(math.radians(psi))])
        Wb = HS['band_mask_xy']
        proj = (Wb - c) @ d_psi
        thr = float(np.percentile(proj, 88.0))
        top_pts = Wb[proj >= thr]
        if len(top_pts) >= 5:
            g_ap = np.median(top_pts, axis=0)
            if 0.03 <= float(np.linalg.norm(g_ap - c)) <= 0.14:
                HS['band_apex'] = g_ap
    print('HS c', r3(c), 'psi %.1f from %s' % (psi, [round(v, 1) for v in psis]))
    return c, psi


def push_left(c):
    arm = 'right'
    robo.set_gripper(arm, robo.CLOSE)
    x0, y0 = c[0] + 0.105, c[1] - 0.03
    mv([x0, y0, 0.86], arm, robo.CLOSE, pitch=90, yaw=90, tag='push-above')
    mv([x0, y0, 0.80], arm, robo.CLOSE, pitch=90, yaw=90, path='line', tag='push-down')
    dx = max(0.12, c[0] + 0.05)
    m = mv([x0 - dx, y0, 0.80], arm, robo.CLOSE, pitch=90, yaw=90, path='line', tag='push')
    mv([m.final_xyz[0] + 0.02, m.final_xyz[1], 0.88], arm, robo.CLOSE, path='line', tag='push-up')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)


def pull_from_stand(c, psi):
    """Drag headset clear of the headphone stand saddle using angled closed Left fingers (pitch=55, forearm clear!)."""
    arm = 'left'
    d = np.array([-math.sin(math.radians(psi)), math.cos(math.radians(psi))])
    p_in = c + 0.035 * d
    p_out = np.array([min(-0.18, float(p_in[0]) + 0.07), max(-0.23, float(p_in[1]) - 0.09)])
    robo.set_gripper(arm, robo.CLOSE)
    mv([p_in[0], p_in[1] - 0.04, 0.87], arm, robo.CLOSE, pitch=55, yaw=0, roll=0, tag='st-pre')
    mv([p_in[0], p_in[1], 0.83], arm, robo.CLOSE, pitch=55, yaw=0, roll=0, path='line', tag='st-over')
    mv([p_in[0], p_in[1], 0.782], arm, robo.CLOSE, pitch=55, yaw=0, roll=0, path='line', tag='st-dn')
    mv([p_out[0], p_out[1], 0.785], arm, robo.CLOSE, pitch=55, yaw=0, roll=0, path='line', tag='st-pull')
    mv([p_out[0], p_out[1], 0.88], arm, robo.CLOSE, pitch=55, yaw=0, roll=0, path='line', tag='st-up')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)


def pivot_hang(c, psi, sxy, sth, retry_miss=False):
    arm = 'left'
    d = np.array([-math.sin(math.radians(psi)), math.cos(math.radians(psi))])
    g = c + BAND_C * d
    if HS.get('band_apex') is not None and (HS.get('cand_L', 0.18) > 0.22 or retry_miss):
        g_ap = HS['band_apex']
        print('HS band_apex override g %s -> %s (cand_L=%.3f retry=%s)' % (r3(g), r3(g_ap), HS.get('cand_L', 0.18), retry_miss))
        g = g_ap
        c = g - BAND_C * d
    # Always try roll=+90 (yaw=psi-90) first: v55_rnd25 proved 22/22=100% pass at roll=+90 vs 0/3 at roll=-90
    # (L09, L13, L15!). Only fall back to 180-deg wrist flip if psi-90 is genuinely blocked/unreachable.
    yaw_order = (wrap(psi - 90.0), wrap(psi + 90.0))

    m = None
    yaw_g = yaw_order[0]
    reached_grasp = False
    for yi, y_try in enumerate(yaw_order):
        robo.set_gripper(arm, robo.OPEN, opening=0.55)
        m_ab = mv([g[0], g[1], 0.87], arm, robo.KEEP, pitch=90, yaw=y_try, tag='ap-above%d' % yi)
        if m_ab.ik_error or m_ab.dist_to_target_m > 0.022 or m_ab.blocked:
            print('ap-above%d blocked/oor y=%.1f d=%.3f blk=%s' % (yi, y_try, m_ab.dist_to_target_m, m_ab.blocked))
            continue
        m_dn = mv([g[0], g[1], Z_PINCH], arm, robo.KEEP, pitch=90, yaw=y_try, path='line', tag='ap-down%d' % yi)
        if m_dn.ik_error:
            m_dn = mv([g[0], g[1], Z_PINCH + 0.002], arm, robo.KEEP, pitch=90, yaw=y_try, path='line', tag='ap-down%db' % yi)
        if (m_dn.final_xyz[2] > Z_PINCH + 0.012 or m_dn.blocked) and yi + 1 < len(yaw_order):
            print('ap-down%d blocked high z=%.4f -> flip wrist 180' % (yi, m_dn.final_xyz[2]))
            mv([g[0], g[1], 0.87], arm, robo.KEEP, path='line', tag='ap-flip-up')
            continue
        m = m_dn
        yaw_g = y_try
        reached_grasp = True
        break

    if not reached_grasp or m is None:
        print('apex out of reach')
        return 'reach'

    a = m.yaw
    gr = robo.set_gripper(arm, robo.CLOSE)
    print('apex grasp at %s yaw %.1f opening %.3f width %s' % (r3(m.final_xyz), a, gr.opening, gr.width_m))
    if gr.opening < 0.018 or gr.opening > 0.55:
        robo.set_gripper(arm, robo.OPEN, opening=0.55)
        mv([g[0], g[1], 0.87], arm, robo.KEEP, path='line', tag='ap-up')
        return 'miss'
    thin_band = gr.opening < 0.060
    min_op = 0.008 if thin_band else 0.030
    # headset/00010 contact_circle.radius = 0.0793m: pivot_d=0.082 gives h0=0.169m (exact bridge-to-cup-bottom length!)
    # rolling smoothly on the earcups and seating the 5.5mm thin band deep into the V-palm with zero pull-out tension.
    pivot_d = 0.082 if thin_band else PIVOT_D
    st = robo.state().left
    G0 = np.array(st.tcp_pos, float)
    # Pre-pivot safe slide:
    #  - STD (thick band): clear open laptop riser OR escape Left-shoulder IK dead-zone (proved 100/100 on L14!).
    #  - thin_band: avoid unnecessary table drag (drags slick 5.5mm strap toward tips!); ONLY slide gently left
    #    at constant z (zero upward pull!) when sitting directly in front of the laptop riser.
    h0_est = BAND_C + pivot_d
    q_end_est = G0[:2] - h0_est * d
    need_clear_riser = (G0[0] > -0.11 and G0[1] > -0.15) if thin_band else (G0[0] > -0.14 and G0[1] > -0.17)
    need_ik_shift = (not thin_band) and ((q_end_est[1] < -0.245) or (q_end_est[0] < -0.295))
    if need_clear_riser or need_ik_shift:
        x_lo_safe = -0.275 + h0_est * float(d[0])
        x_tgt = float(G0[0])
        if need_clear_riser:
            x_tgt = min(x_tgt, -0.145)
        if need_ik_shift and q_end_est[0] < -0.295:
            x_tgt = max(x_tgt, min(-0.145, x_lo_safe))
        y_max_stand = min(-0.065, float(sxy[1]) - 0.105) if (x_tgt < float(sxy[0]) + 0.14) else -0.065
        y_tgt = float(G0[1])
        if need_ik_shift and q_end_est[1] < -0.245:
            y_tgt = min(y_max_stand, max(y_tgt, -0.242 + h0_est * float(d[1])))
        max_dx = 0.075 if thin_band else 0.125
        dx_pull = float(np.clip(x_tgt - float(G0[0]), -max_dx, 0.105))
        dy_pull = 0.0 if thin_band else float(np.clip(y_tgt - float(G0[1]), -0.055, 0.090))
        if abs(dx_pull) > 0.012 or abs(dy_pull) > 0.012:
            z_pull = float(G0[2]) if thin_band else float(G0[2]) + 0.003
            mv([float(G0[0]) + dx_pull, float(G0[1]) + dy_pull, z_pull], arm, robo.CLOSE,
               pitch=90, yaw=yaw_g, path='line', tag='ap-pull')
            if thin_band:
                robo.set_gripper(arm, robo.CLOSE)
            G_new = np.array(robo.state().left.tcp_pos, float)
            dxy_pull = G_new[:2] - G0[:2]
            c = c + dxy_pull
            G0 = G_new
            op_pull = robo.state().left.gripper
            print('ap-pull delta %s G0 %s q_end_est %s op %.3f' % (r3(dxy_pull), r3(G0), r3(q_end_est), op_pull))
            if op_pull < min_op:
                return 'slip-pull'
    jaw = np.array([-math.cos(math.radians(a)), -math.sin(math.radians(a))])
    roll = 90.0 if float(jaw @ d) > 0 else -90.0
    P = c - pivot_d * d
    h0 = float((G0[:2] - P) @ d)
    v0 = G0[2] - TABLE
    ops = []
    m = None
    phis = (10, 20, 30, 40, 50, 60, 70, 78, 84) if thin_band else (10, 20, 30, 40, 50, 60, 70, 78, 85)
    for phi in phis:
        f = math.radians(phi)
        h = h0 * math.cos(f) - v0 * math.sin(f)
        v = h0 * math.sin(f) + v0 * math.cos(f)
        q = P + h * d
        m = mv([q[0], q[1], TABLE + v], arm, robo.CLOSE, pitch=90 - phi, yaw=psi, roll=roll,
               path='line' if phi < 84 else 'auto', tag='pv%d' % phi)
        if m.steps_used == 0 and phi < 84:
            m = mv([q[0], q[1], TABLE + v], arm, robo.CLOSE, pitch=90 - phi, yaw=psi, roll=roll, tag='pv%da' % phi)
        ops.append(round(robo.state().left.gripper, 3))
        if m.steps_used == 0 and phi >= 60:
            break
    if thin_band:
        robo.set_gripper(arm, robo.CLOSE)
        ops[-1] = round(robo.state().left.gripper, 3)
    print('pivot openings', ops, 'thin' if thin_band else 'std', 'tcp', r3(robo.state().left.tcp_pos),
          'p%.0f y%.0f r%.0f' % (m.pitch, m.yaw, m.roll), 'step', steps())
    if ops[-1] < min_op:
        return 'slip-pivot'
    p1 = np.array(robo.state().left.tcp_pos, float)
    # Straight-up lift first (lifts earcups clear of table with zero Y-whip -> fixes L17!), then uphill-hook carry
    # (pitch=-8 deg) for thin_band (coat-hanger carry: never abort thin_band on op<min_op after a confirmed pivot!).
    carry_pit = -8.0 if thin_band else 3.0
    lift_dz = 0.035 if thin_band else 0.05
    if thin_band:
        m = mv([p1[0], p1[1], p1[2] + lift_dz], arm, robo.CLOSE, path='line', tag='lift-hk')
        if m.steps_used == 0:
            m = mv([p1[0], max(p1[1] + 0.025, -0.25), p1[2] + lift_dz], arm, robo.CLOSE, path='line', tag='lift-hka')
    else:
        m = mv([p1[0], p1[1], p1[2] + lift_dz], arm, robo.CLOSE, path='line', tag='lift')
        if m.steps_used == 0:
            m = mv([max(p1[0], -0.26), max(p1[1] + 0.05, -0.21), p1[2] + lift_dz], arm, robo.CLOSE, path='line', tag='lift-fwd')
        if m.steps_used == 0:
            m = mv([max(p1[0], -0.26), max(p1[1] + 0.06, -0.20), p1[2] + lift_dz], arm, robo.CLOSE, tag='lift-a')
    op = robo.state().left.gripper
    print('lifted opening %.3f tcp %s p%.0f' % (op, r3(robo.state().left.tcp_pos), m.pitch))
    if (not thin_band) and op < min_op:
        return 'slip-lift'
    t = math.radians(sth)
    ys = np.array([-math.sin(t), math.cos(t)])
    cr = sxy + 0.013 * ys
    pre = cr - 0.10 * ys
    p1 = np.array(robo.state().left.tcp_pos, float)
    # Smooth IK-safe two-stage climb keeping uphill hook (pitch=-8) for thin_band, leveling to pitch=-1 at pre!
    z_th = 1.074 if thin_band else TCP_THREAD
    mid_x = 0.5 * (p1[0] + pre[0])
    mid_y = max(0.5 * (p1[1] + pre[1]), -0.18)
    mid_yaw = wrap(0.5 * (psi + sth))
    mt1 = mv([mid_x, mid_y, 1.025], arm, robo.CLOSE, pitch=carry_pit, yaw=mid_yaw, roll=roll, tag='turn1')
    if mt1.steps_used == 0:
        mv([pre[0], max(pre[1] - 0.04, -0.18), 1.025], arm, robo.CLOSE, pitch=carry_pit, yaw=sth, roll=roll, tag='turn1b')
    m = mv([pre[0], pre[1], z_th], arm, robo.CLOSE, pitch=carry_pit, yaw=sth, roll=roll, tag='carry')
    if thin_band:
        m = mv([pre[0], pre[1], z_th], arm, robo.CLOSE, pitch=-1.0, yaw=sth, roll=roll, path='line', tag='level')
        if m.steps_used == 0:
            m = mv([pre[0], pre[1], z_th], arm, robo.CLOSE, pitch=0.0, yaw=sth, roll=roll, tag='levelb')
    op = robo.state().left.gripper
    print('carried opening %.3f to %s p%.0f y%.1f r%.0f' % (op, r3(m.final_xyz), m.pitch, m.yaw, m.roll))
    if (not thin_band) and op < min_op:
        return 'slip-carry'
    cr_use = (cr + 0.010 * ys) if thin_band else cr
    m = mv([cr_use[0], cr_use[1], z_th], arm, robo.CLOSE, path='line', tag='thread')
    print('thread end', r3(m.final_xyz), 'blocked', m.blocked, 'op %.3f' % robo.state().left.gripper)
    m = mv([cr_use[0], cr_use[1], TCP_LOWER], arm, robo.CLOSE, path='line', tag='lower')
    print('lowered to', r3(m.final_xyz), 'blocked', m.blocked, 'op %.3f' % robo.state().left.gripper)
    z = robo.state().left.tcp_pos[2]
    b = cr_use - 0.10 * ys
    if thin_band:
        # Wide-open downhill release: open 0.55 to completely free the curved band, then slide back at pitch=+5 deg
        # and z-3mm so the upper finger tilts downhill and never scoops the headband back off the wooden saddle!
        robo.set_gripper(arm, robo.OPEN, opening=0.55)
        mb = mv([b[0], b[1], z - 0.003], arm, robo.KEEP, pitch=5.0, yaw=sth, roll=roll, path='line', tag='back')
        if mb.steps_used == 0:
            mv([b[0], b[1], z], arm, robo.KEEP, path='line', tag='back-fb')
        mv([b[0], b[1], z + 0.04], arm, robo.KEEP, path='line', tag='back-up')
        robo.set_gripper(arm, robo.OPEN)
    else:
        robo.set_gripper(arm, robo.OPEN, opening=0.45)
        mv([b[0], b[1], z], arm, robo.KEEP, path='line', tag='back')
        mv([b[0], b[1], z + 0.04], arm, robo.KEEP, path='line', tag='back-up')
        robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)
    return 'hung'


def hang_headphones():
    sxy, sth = stand_pose()
    HS['stand'] = (sxy, sth)
    pushed = False
    pulled_stand = False
    last_r = None
    for attempt in range(3):
        if attempt >= 2 and steps() > 45:
            print('headset budget guard at step', steps())
            return False
        info = headset_info()
        if info is None:
            return False
        c, psi = info
        last_rc = HS.get('last_rc')
        # Only assume already hung if detected near stand cradle high up in image (row < 165; saddle is 80..105, base ~205!)
        if c[1] > -0.05 and attempt > 0 and (last_rc is not None and last_rc[0] < 165):
            print('headset high near stand cradle (rc=%s -> hung)' % ([round(v, 1) for v in last_rc],))
            return True
        g_x_est = float(c[0]) - BAND_C * math.sin(math.radians(psi))
        if (c[0] > 0.10 or g_x_est > 0.035) and not pushed:
            push_left(c)
            pushed = True
            continue
        r = pivot_hang(c, psi, sxy, sth, retry_miss=(last_r == 'miss'))
        last_r = r
        print('attempt', attempt, r, 'step', steps())
        if r == 'hung':
            return True
        robo.set_gripper('left', robo.OPEN)
        robo.home('left')
        if r == 'reach' and attempt < 2:
            if c[0] > -0.05 and not pushed:
                push_left(c)
                pushed = True
            elif c[0] <= -0.05 and not pulled_stand:
                pull_from_stand(c, psi)
                pulled_stand = True
            else:
                return False
    return False


# ---------------- rack perception: wood-wall 3D CAD saturating Lab+RGB head + right wrist fit ----------------
# Exact vertical_laptop_storage_rack/00000 USD geometry:
#   Wooden walls: u in [-0.056, +0.056], top z=0.8143 outer v=+-12.0mm inner slot v=+-7.08mm,
#                 sloped outer wood wall to v=+-25.5mm at z=0.771; baseplate 137x53.1mm at z=0.768 (low weight so
#                 bright white/yellow tables cannot wash out the fit and nearby clutter cannot pull baseplate ends).
_RK_PTS = []
_RK_W = []
# 1. Top wooden wall lips (outer +-12.0mm, inner slot +-7.08mm) - strongest table-invariant anchor!
for _u in np.linspace(-0.054, 0.054, 23):
    _RK_PTS += [(_u, -0.0120, RACK_TOP), (_u, 0.0120, RACK_TOP),
                (_u, -0.0071, RACK_TOP), (_u, 0.0071, RACK_TOP)]
    _RK_W += [2.5, 2.5, 3.0, 3.0]
# 2. Wooden wall end faces at u=+-0.056 across z=0.778..0.8143 (locks along-slot center u=0!)
for _ze, _vout in ((RACK_TOP, 0.0120), (0.802, 0.0155), (0.790, 0.0195), (0.778, 0.0230)):
    for _v in np.linspace(0.0072, _vout, 3):
        _RK_PTS += [(-0.056, -_v, _ze), (-0.056, _v, _ze), (0.056, -_v, _ze), (0.056, _v, _ze)]
        _RK_W += [2.4, 2.4, 2.4, 2.4]
# 3. Bottom of wooden walls (strong shadow/color boundary)
for _u in np.linspace(-0.054, 0.054, 15):
    _RK_PTS += [(_u, -0.0255, 0.771), (_u, 0.0255, 0.771)]
    _RK_W += [1.5, 1.5]
# 4. Gentle secondary baseplate ends (cannot overpower wooden walls!)
for _v in np.linspace(-0.022, 0.022, 7):
    _RK_PTS += [(-RACK_L / 2, _v, RACK_ZB + 0.003), (RACK_L / 2, _v, RACK_ZB + 0.003)]
    _RK_W += [0.6, 0.6]
RACK_CAD_EDGE = np.array(_RK_PTS, float)
RACK_CAD_WEIGHT = np.array(_RK_W, float)
RACK_HEAD_EDGE = RACK_CAD_EDGE
RACK_HEAD_WEIGHT = RACK_CAD_WEIGHT


def _score_3d_cad_grid(G, K, T, pts_loc, weights, xs, ys, ths, min_ok_frac=0.85):
    """Vectorized 3D CAD edge alignment over (x, y, th) grid against gradient image G."""
    Ti = np.linalg.inv(T)
    Rti, tti = Ti[:3, :3], Ti[:3, 3]
    H_im, W_im = G.shape
    u_loc = pts_loc[:, 0]
    v_loc = pts_loc[:, 1]
    z_loc = pts_loc[:, 2]
    wts = weights / float(np.sum(weights))
    gx_m, gy_m = np.meshgrid(xs, ys, indexing='ij')
    gx_f = gx_m.ravel()
    gy_f = gy_m.ravel()
    xy_cam = gx_f[:, None] * Rti[None, :, 0] + gy_f[:, None] * Rti[None, :, 1]  # (M, 3)

    best = (-1e9, float(xs[0]), float(ys[0]), float(ths[0]))
    for th in ths:
        t = math.radians(float(th))
        ca, sa = math.cos(t), math.sin(t)
        du = u_loc * ca - v_loc * sa
        dv = u_loc * sa + v_loc * ca
        base_cam = np.column_stack([du, dv, z_loc]) @ Rti.T + tti  # (N, 3)
        Pc = xy_cam[:, None, :] + base_cam[None, :, :]             # (M, N, 3)
        denom = -Pc[:, :, 2]
        valid_z = denom > 0.03
        denom_safe = np.where(valid_z, denom, 1.0)
        cc = K[0, 0] * Pc[:, :, 0] / denom_safe + K[0, 2]
        rr = -K[1, 1] * Pc[:, :, 1] / denom_safe + K[1, 2]
        ok = valid_z & (cc >= 2) & (cc < W_im - 2) & (rr >= 2) & (rr < H_im - 2)
        ci = np.clip(np.round(cc).astype(np.int32), 0, W_im - 1)
        ri = np.clip(np.round(rr).astype(np.int32), 0, H_im - 1)
        vals = np.where(ok, G[ri, ci], 0.0)
        ok_w = np.where(ok, wts[None, :], 0.0).sum(axis=1)
        ok_frac = ok.mean(axis=1)
        scores = np.where(ok_frac >= min_ok_frac, (vals @ wts) / np.maximum(ok_w, 1e-6), -1e9)
        idx = int(np.argmax(scores))
        sc = float(scores[idx])
        if sc > best[0]:
            best = (sc, float(gx_f[idx]), float(gy_f[idx]), float(th))
    return best


def rack_head_cad_fit(img):
    """Illumination-, table-, and clutter-invariant saturating wood-wall 3D CAD Lab+RGB edge fit on cam_head,
    combined with workspace-tight SAM3 candidate prior & mask texture suppression."""
    G_raw = multichannel_grad(img, post_blur=0)
    g_ref = max(120.0, float(np.percentile(G_raw[150:420, 380:610], 85)))
    G = cv2.GaussianBlur(G_raw / (G_raw + g_ref), (5, 5), 1.0)

    sam_xy = None
    sam_mask = None
    try:
        cands = robo.detect_candidates(
            'cam_head',
            prompts=['vertical laptop stand', 'wooden laptop stand', 'laptop holder', 'wooden stand'],
            plane_z=0.79,
            workspace_xy=[0.288, 0.362, -0.162, -0.038],
            geom_bounds={
                'min_length_m': 0.075,
                'max_length_m': 0.22,
                'min_width_m': 0.020,
                'max_width_m': 0.11,
                'min_area_px': 120,
            },
            min_score=0.14,
            early_stop_on_hit=True,
            max_candidates=4,
            return_masks=True,
        )
        if cands:
            c0 = cands[0]
            sam_xy = np.array(c0['xy'], float)
            sam_mask = c0.get('mask')
            print('RACK sam cand', c0['prompt'], 'xy', r3(sam_xy), 'score %.2f' % c0['score'],
                  'L%.3f W%.3f' % (c0['length_m'], c0['width_m']))
    except Exception as e:
        print('RACK sam err', repr(e)[:120])

    def _run_search(G_map, x_lo, x_hi, y_lo, y_hi):
        b = _score_3d_cad_grid(
            G_map, KH, TH, RACK_HEAD_EDGE, RACK_HEAD_WEIGHT,
            np.arange(x_lo, x_hi + 1e-9, 0.005),
            np.arange(y_lo, y_hi + 1e-9, 0.005),
            np.arange(73.0, 107.1, 3.0),
        )
        for rxy, sxy, rth, sth in ((0.006, 0.002, 4.0, 1.0), (0.002, 0.001, 1.5, 0.5)):
            _, x0, y0, t0 = b
            t_lo = max(73.0, t0 - rth)
            t_hi = min(107.0, t0 + rth)
            b = _score_3d_cad_grid(
                G_map, KH, TH, RACK_HEAD_EDGE, RACK_HEAD_WEIGHT,
                np.arange(x0 - rxy, x0 + rxy + 1e-9, sxy),
                np.arange(y0 - rxy, y0 + rxy + 1e-9, sxy),
                np.arange(t_lo, t_hi + 1e-9, sth),
            )
        return b

    b_glob = _run_search(G, 0.292, 0.358, -0.158, -0.042)
    hyps = [(b_glob[0], np.array([b_glob[1], b_glob[2]], float), float(b_glob[3]), 'cad_glob')]

    if sam_xy is not None:
        G_sam = G
        if sam_mask is not None:
            dil = cv2.dilate((sam_mask > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            G_sam = np.where(dil, G, G * 0.25)
        x_lo = max(0.288, float(sam_xy[0]) - 0.022)
        x_hi = min(0.362, float(sam_xy[0]) + 0.022)
        y_lo = max(-0.162, float(sam_xy[1]) - 0.022)
        y_hi = min(-0.038, float(sam_xy[1]) + 0.022)
        b_sam = _run_search(G_sam, x_lo, x_hi, y_lo, y_hi)
        c_sam = np.array([b_sam[1], b_sam[2]], float)
        print('RF head glob (%.4f, %.4f) th %.1f sc %.3f | sam-local (%.4f, %.4f) th %.1f sc %.3f'
              % (b_glob[1], b_glob[2], b_glob[3], b_glob[0], c_sam[0], c_sam[1], b_sam[3], b_sam[0]))
        if b_sam[0] >= 0.82 * b_glob[0]:
            hyps.insert(0, (b_sam[0], c_sam, float(b_sam[3]), 'cad_sam'))
        elif float(np.linalg.norm(c_sam - hyps[0][1])) > 0.014:
            hyps.append((b_sam[0], c_sam, float(b_sam[3]), 'cad_sam'))
    else:
        print('RF head glob (%.4f, %.4f) th %.1f sc %.3f (no sam)' % (b_glob[1], b_glob[2], b_glob[3], b_glob[0]))

    out = []
    for h in hyps:
        if all(float(np.linalg.norm(h[1] - prev[1])) > 0.012 for prev in out):
            out.append(h)
    return out


def rack_wrist_cad_fit(cam, init_c, init_th, rxy0=0.012, min_ok_frac=0.82):
    """Clutter-, texture-, and glare-invariant saturating wood-wall 3D CAD Lab+RGB alignment in cam_right_wrist.
    On high-texture tables (purple diamonds, patterned mats), uses SAM3 mask on cam_right_wrist to suppress background."""
    K, T, Ki = camK(cam)
    img = robo.image(cam)
    G_raw = multichannel_grad(img, post_blur=0)
    G_raw[345:, :235] = 0.0
    G_raw[345:, 405:] = 0.0
    g_ref = max(100.0, float(np.percentile(G_raw[20:340, 120:520], 90)))
    G = cv2.GaussianBlur(G_raw / (G_raw + g_ref), (5, 5), 1.0)
    bg_raw = float(np.median(G[40:340, 140:500])) + 1e-4

    def _fit_on(G_map, c_in, th_in, r0, okf):
        best = (-1e9, float(c_in[0]), float(c_in[1]), float(np.clip(th_in, 73.0, 107.0)))
        for (rxy, sxy, rth, sth) in (
            (r0, 0.002, 8.0, 2.0),
            (0.003, 0.001, 2.5, 0.5),
            (0.001, 0.0005, 0.75, 0.25),
        ):
            _, x0, y0, t0 = best
            t_lo = max(73.0, t0 - rth)
            t_hi = min(107.0, t0 + rth)
            best = _score_3d_cad_grid(
                G_map, K, T, RACK_CAD_EDGE, RACK_CAD_WEIGHT,
                np.arange(x0 - rxy, x0 + rxy + 1e-9, sxy),
                np.arange(y0 - rxy, y0 + rxy + 1e-9, sxy),
                np.arange(t_lo, t_hi + 1e-9, sth),
                min_ok_frac=okf,
            )
        return best

    sc, x, y, th = _fit_on(G, init_c, init_th, rxy0, min_ok_frac)
    ratio = sc / bg_raw
    d_init = float(np.hypot(x - float(init_c[0]), y - float(init_c[1])))
    used_sam = False

    # High-texture table suppression via SAM3 mask on cam_right_wrist when unmasked fit is washed out or drifts >11mm
    # on dense patterned tablecloths (e.g. L14 purple diamonds, L20 blue polka dots). Never allow edge-clipped Y-drift!
    if bg_raw > 0.14 and (ratio < 1.44 or sc < 0.35 or (bg_raw > 0.21 and ratio < 1.65 and d_init > 0.011)):
        wmask = None
        for tp in ('wooden laptop stand', 'vertical laptop stand', 'wooden stand', 'laptop holder'):
            try:
                ms = robo.segment_mask(cam, text_prompt=tp, min_score=0.14)
            except Exception:
                ms = []
            for msc, m in ms:
                m_clean = (m > 0).copy()
                m_clean[345:, :235] = False
                m_clean[345:, 405:] = False
                area = int(m_clean.sum())
                if 2000 <= area <= 130000:
                    wmask = m_clean
                    break
            if wmask is not None:
                break
        if wmask is not None:
            dil = cv2.dilate(wmask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            G_m = np.where(dil, G, G * 0.15)
            rr_m, cc_m = np.nonzero(wmask)
            W_m = at_z(rr_m[::4], cc_m[::4], 0.80, T, Ki)
            c_sam_w = np.median(W_m[:, :2], axis=0)
            if (0.285 <= c_sam_w[0] <= 0.365 and -0.165 <= c_sam_w[1] <= -0.035
                    and float(np.linalg.norm(c_sam_w - init_c)) < 0.032):
                c_seed = c_sam_w
            else:
                c_seed = init_c
            sc2, x2, y2, th2 = _fit_on(G_m, c_seed, init_th, max(rxy0, 0.018), 0.82)
            bg2 = float(np.median(G_m[40:340, 140:500])) + 1e-4
            ratio2 = sc2 / bg2
            print('wrist SAM-masked CAD c (%.4f, %.4f) th %.2f sc %.3f ratio %.2f (seed %s)'
                  % (x2, y2, th2, sc2, ratio2, r3(c_seed)))
            d_sam = float(np.hypot(x2 - float(init_c[0]), y2 - float(init_c[1])))
            if sc2 >= 0.30 and ratio2 >= 2.0 and d_sam < 0.032 and (sc2 >= sc - 0.03 or ratio < 1.42):
                sc, x, y, th, ratio, used_sam = sc2, x2, y2, th2, ratio2, True

    print('wrist CAD fit c (%.4f, %.4f) th %.2f sc %.3f ratio %.2f bg %.3f sam=%s'
          % (x, y, th, sc, ratio, bg_raw, used_sam))
    if (not used_sam) and bg_raw > 0.20 and ratio < 1.68 and sc < 0.41 and d_init > 0.013:
        print('wrist CAD reject high-texture unmasked drift d_init=%.4f bg=%.3f ratio=%.2f sc=%.3f' % (d_init, bg_raw, ratio, sc))
        return None
    if not ((sc >= 0.34 and ratio >= 1.32) or (sc >= 0.28 and ratio >= 1.75)):
        return None
    return np.array([x, y], float), float(th), float(sc), float(ratio), used_sam


def measure_rack():
    """Coarse saturating wood-wall 3D CAD + SAM3 head fit -> precision cam_right_wrist 3D CAD fit (gripper OPEN)."""
    mv([0.30, -0.30, 1.15], 'right', robo.OPEN, pitch=0, yaw=0, roll=0, tag='rk-park')
    hyps = rack_head_cad_fit(robo.image('cam_head'))
    best = (hyps[0][1], hyps[0][2], hyps[0][3], 0.0, 0.0)
    robo.set_gripper('right', robo.OPEN)

    for hi, (_, sc_h, sth_h, htag) in enumerate(hyps):
        ctr = sc_h.copy()
        th_cur = sth_h
        matched = False
        best_h_sc = -1.0
        for it in range(2):
            placed = False
            for (pit, rz, dy) in ((90, 0.90, 0.02), (90, 0.89, 0.01), (80, 0.92, -0.02)):
                m = mv([ctr[0], ctr[1] + dy, rz], 'right', robo.OPEN, pitch=pit, yaw=0, roll=0,
                       tag='rk-look%d_%d' % (hi, it))
                if m.steps_used > 0 and m.dist_to_target_m < 0.02:
                    placed = True
                    break
            if not placed:
                break
            cad = rack_wrist_cad_fit('cam_right_wrist', ctr, th_cur,
                                     rxy0=(0.014 if it == 0 else 0.006),
                                     min_ok_frac=0.84)
            if cad is not None:
                c_w, th_w, sc_w, ratio, used_sam = cad
                diff_xy = float(np.linalg.norm(c_w - sc_h))
                diff_th = abs(wrap(th_w - sth_h))
                print('RACK wrist_cad h%d it%d diff_xy %.4f diff_th %.2f sc %.3f ratio %.2f'
                      % (hi, it, diff_xy, diff_th, sc_w, ratio))
                max_dxy = 0.032 if used_sam else 0.022
                max_dth = 18.0 if used_sam else 15.0
                if diff_xy < max_dxy and diff_th < max_dth and sc_w >= best_h_sc - 0.03:
                    ctr, th_cur = c_w, th_w
                    best_h_sc = max(best_h_sc, sc_w)
                    matched = True
                    if best[2] != 'wrist_cad' or sc_w > best[3]:
                        best = (c_w, th_w, 'wrist_cad', sc_w, ratio)
                    if it == 0 and diff_xy < 0.005 and sc_w >= 0.45:
                        break
                else:
                    break
            else:
                break
        if matched and best[3] >= 0.44:
            break

    robo.home('right')
    print('RACK final (%.4f, %.4f) th %.2f src=%s sc=%.3f ratio=%.2f step %d'
          % (best[0][0], best[0][1], best[1], best[2], best[3], best[4], steps()))
    return best[0], best[1]


# ---------------- color-invariant laptop perception (open + closed) ----------------
def _largest_component(mask_bool, seed_rc=None):
    u8 = (np.asarray(mask_bool) > 0).astype(np.uint8)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(u8)
    if nlab <= 1:
        return None, 0
    if seed_rc is not None:
        sr, sc = int(round(seed_rc[0])), int(round(seed_rc[1]))
        if 0 <= sr < u8.shape[0] and 0 <= sc < u8.shape[1]:
            lid = int(labels[sr, sc])
            if lid > 0 and int(stats[lid, cv2.CC_STAT_AREA]) >= 250:
                return (labels == lid), int(stats[lid, cv2.CC_STAT_AREA])
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best), int(stats[best, cv2.CC_STAT_AREA])


def _fit_front_edge_from_mask(mask_bool, z_plane, seed_rc=None):
    """Extract straight bottom front edge from a binary laptop mask via deterministic RANSAC + IRLS."""
    comp, area = _largest_component(mask_bool, seed_rc=seed_rc)
    if comp is None or area < 400:
        return None
    rows, cols = [], []
    ys_all, xs_all = np.nonzero(comp)
    c_min, c_max = int(xs_all.min()), int(xs_all.max())
    for c in range(c_min, c_max + 1):
        ys = np.nonzero(comp[:, c])[0]
        if len(ys) >= 5:
            rows.append(float(ys[-1]) + 0.5)
            cols.append(float(c))
    if len(rows) < 25:
        return None
    W = at_z(rows, cols, z_plane)
    x, y = W[:, 0], W[:, 1]
    n = len(x)

    # Deterministic RANSAC line init over evenly spaced anchor indices (immune to screen corners)
    idxs = np.unique(np.linspace(0, n - 1, min(n, 28)).astype(int))
    best_inliers = -1
    best_ab = None
    for i_idx in range(len(idxs)):
        i = idxs[i_idx]
        for j_idx in range(i_idx + 1, len(idxs)):
            j = idxs[j_idx]
            dx = x[j] - x[i]
            if abs(dx) < 0.04:
                continue
            b = (y[j] - y[i]) / dx
            if abs(math.degrees(math.atan(b))) > 24.0:
                continue
            a = y[i] - b * x[i]
            res = np.abs(y - (a + b * x))
            # Prefer frontmost strong line (small y) when two parallel lines tie
            inl = int(np.sum(res < 0.004))
            if inl > best_inliers:
                best_inliers = inl
                best_ab = (a, b)
    if best_ab is None or best_inliers < 20:
        return None
    a, b = best_ab
    keep = np.abs(y - (a + b * x)) < 0.005
    for _ in range(5):
        if keep.sum() < 18:
            break
        A = np.vstack([np.ones(keep.sum()), x[keep]]).T
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = np.abs(y - (a + b * x))
        keep = res < max(0.002, 2.5 * float(np.median(res[keep])))
    if keep.sum() < 18:
        return None
    xs = np.sort(x[keep])
    xl, xr = float(xs[2]), float(xs[-3])
    yaw = math.degrees(math.atan(b))
    xc = 0.5 * (xl + xr)
    front = np.array([xc, a + b * xc], float)
    width = (xr - xl) / max(0.5, math.cos(math.radians(yaw)))
    return {
        'front': front,
        'yaw': float(yaw),
        'width': float(width),
        'inliers': int(keep.sum()),
        'total': int(n),
        'area': int(area),
        'comp': comp,
    }


# 3D CAD rectangle model of the closed/base laptop footprint (u across width [-W/2, W/2], v from front edge [0, L])
_LP_PTS = []
_LP_W = []
for _u in np.linspace(-LAPTOP_W / 2 + 0.006, LAPTOP_W / 2 - 0.006, 25):
    _LP_PTS.append((_u, 0.0, 0.0))       # front edge (strongest!)
    _LP_W.append(2.6)
    _LP_PTS.append((_u, LAPTOP_L, 0.002))  # back hinge edge
    _LP_W.append(1.0)
for _v in np.linspace(0.008, LAPTOP_L - 0.008, 17):
    _LP_PTS.append((-LAPTOP_W / 2, _v, 0.001))
    _LP_W.append(1.5)
    _LP_PTS.append((LAPTOP_W / 2, _v, 0.001))
    _LP_W.append(1.5)
LAPTOP_CAD_REL = np.array(_LP_PTS, float)
LAPTOP_CAD_WEIGHT = np.array(_LP_W, float)


def _laptop_cad_fit(img, z_base, x_lo, x_hi, y_lo, y_hi, yaw_lo, yaw_hi):
    """3D CAD Lab+RGB multichannel Scharr rectangle edge fit for laptop base/closed lid (color-invariant)."""
    G = multichannel_grad(img, post_blur=5)
    pts = LAPTOP_CAD_REL.copy()
    pts[:, 2] += z_base
    b = _score_3d_cad_grid(
        G, KH, TH, pts, LAPTOP_CAD_WEIGHT,
        np.arange(x_lo, x_hi + 1e-9, 0.005),
        np.arange(y_lo, y_hi + 1e-9, 0.005),
        np.arange(yaw_lo, yaw_hi + 1e-9, 2.5),
    )
    for rxy, sxy, rth, sth in ((0.006, 0.002, 3.0, 1.0), (0.002, 0.001, 1.0, 0.5)):
        _, x0, y0, t0 = b
        b = _score_3d_cad_grid(
            G, KH, TH, pts, LAPTOP_CAD_WEIGHT,
            np.arange(x0 - rxy, x0 + rxy + 1e-9, sxy),
            np.arange(y0 - rxy, y0 + rxy + 1e-9, sxy),
            np.arange(t0 - rth, t0 + rth + 1e-9, sth),
        )
    sc, fx, fy, fyaw = b
    # Background gradient around riser crop
    corners = np.array([[x, y, z_base] for x in (x_lo - 0.08, x_hi + 0.08) for y in (y_lo - 0.05, y_hi + 0.16)])
    uv = project(corners)
    c0 = max(0, int(math.floor(uv[:, 0].min())))
    c1 = min(640, int(math.ceil(uv[:, 0].max())))
    r0 = max(0, int(math.floor(uv[:, 1].min())))
    r1 = min(480, int(math.ceil(uv[:, 1].max())))
    bg = float(np.median(G[r0:r1, c0:c1])) + 1e-3
    ratio = sc / bg
    return np.array([fx, fy], float), float(fyaw), float(sc), float(ratio)


def laptop_frame(z_plane=RISER_TOP + 0.002, tag='open'):
    """100% color-invariant open laptop front-edge detector using shared SAM3 masks + 3D CAD edge fallback."""
    img = robo.image('cam_head')
    G = multichannel_grad(img, post_blur=5)

    def _valid_open(fit):
        if fit is None:
            return False
        fr, yw, wd = fit['front'], fit['yaw'], fit['width']
        return (0.135 <= wd <= 0.205) and (-0.095 <= fr[1] <= -0.018) and (-0.035 <= fr[0] <= 0.165) and (-22.0 <= yw <= 15.0)

    def _edge_quality(fr, yw):
        pts = LAPTOP_CAD_REL.copy()
        pts[:, 2] += z_plane + 0.001
        t = math.radians(yw)
        ca, sa = math.cos(t), math.sin(t)
        P = np.column_stack([fr[0] + pts[:, 0] * ca - pts[:, 1] * sa,
                             fr[1] + pts[:, 0] * sa + pts[:, 1] * ca, pts[:, 2]])
        uv = project(P)
        ci = np.clip(np.round(uv[:, 0]).astype(int), 0, 639)
        ri = np.clip(np.round(uv[:, 1]).astype(int), 0, 479)
        return float(np.dot(G[ri, ci], LAPTOP_CAD_WEIGHT) / np.sum(LAPTOP_CAD_WEIGHT))

    screen_hint_x = None
    valid_fits = []

    for prompt_group in (['laptop', 'open laptop'], ['laptop keyboard', 'laptop base', 'computer']):
        try:
            cands = robo.detect_candidates(
                'cam_head',
                prompts=prompt_group,
                plane_z=RISER_TOP + 0.003,
                workspace_xy=[-0.08, 0.24, -0.14, 0.28],
                geom_bounds={'min_length_m': 0.08, 'max_length_m': 0.40, 'min_width_m': 0.05, 'max_width_m': 0.35, 'min_area_px': 400},
                min_score=0.14,
                early_stop_on_hit=False,
                max_candidates=6,
                return_masks=True,
            )
        except Exception as e:
            print('laptop detect_candidates err', prompt_group, repr(e)[:120])
            cands = []

        for cand in cands:
            m = cand.get('mask')
            if m is None:
                continue
            fit = _fit_front_edge_from_mask(m, z_plane)
            if fit is None:
                continue
            fr, yw, wd = fit['front'], fit['yaw'], fit['width']
            print('  lp cand[%s] sc%.2f pts %d/%d yaw %.1f front %s w %.3f'
                  % (cand['prompt'], cand['score'], fit['inliers'], fit['total'], yw, r3(fr), wd))
            if _valid_open(fit):
                eq = _edge_quality(fr, yw)
                w_pen = abs(wd - 0.175) * 400.0
                rank = cand['score'] * 40.0 + eq * 0.25 - w_pen
                valid_fits.append((rank, fit, cand['prompt'], cand['score'], eq))
            elif -0.04 <= fr[0] <= 0.17 and 0.12 <= wd <= 0.22:
                # Screen-only or shifted mask still gives an accurate X hint for CAD fallback
                if screen_hint_x is None:
                    screen_hint_x = float(fr[0])
        if valid_fits:
            break

    if valid_fits:
        valid_fits.sort(key=lambda z: z[0], reverse=True)
        _, best, prm, sc, eq = valid_fits[0]
        print('laptop(%s) SAM[%s] sc%.2f pts %d/%d yaw %.1f front %s width %.3f eq %.1f'
              % (tag, prm, sc, best['inliers'], best['total'], best['yaw'], r3(best['front']), best['width'], eq))
        return best['front'], best['yaw']

    # Fallback: color-invariant 3D CAD Lab+RGB multichannel edge fit on the riser
    x_lo = -0.02 if screen_hint_x is None else max(-0.025, screen_hint_x - 0.035)
    x_hi = 0.15 if screen_hint_x is None else min(0.155, screen_hint_x + 0.035)
    fr_cad, yw_cad, sc_cad, ratio_cad = _laptop_cad_fit(img, z_plane + 0.001, x_lo, x_hi, -0.085, -0.030, -14.0, 4.0)
    print('laptop(%s) CAD fallback front %s yaw %.1f sc %.1f ratio %.2f (hint_x=%s)'
          % (tag, r3(fr_cad), yw_cad, sc_cad, ratio_cad, None if screen_hint_x is None else round(screen_hint_x, 3)))
    return fr_cad, yw_cad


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
    """100% color-invariant closed laptop front-edge detector inside the 3D riser ROI (arms cleared).
    Combines:
      A) SAM3 interactive point-prompt (2 pos on closed lid + 2 neg on exposed left/right black-riser flanks +
         2 neg in front/behind) and text-prompt masks, filtered by exact 17.9 x 12.6 cm 3D footprint (rejects 30.7 cm riser).
      B) 3D CAD Lab+RGB multichannel Scharr rectangle edge fit over slide_x, slide_ey, d_yaw."""
    t = math.radians(yaw_init)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])

    corners = []
    for du in (-0.118, 0.118):
        for dv in (-0.062, 0.148):
            xy = front_init + du * ex + dv * ey
            corners.append([xy[0], xy[1], RISER_TOP + 0.008])
    uv = project(np.array(corners))
    c0 = max(0, int(math.floor(uv[:, 0].min())) - 6)
    c1 = min(640, int(math.ceil(uv[:, 0].max())) + 6)
    r0 = max(0, int(math.floor(uv[:, 1].min())) - 6)
    r1 = min(480, int(math.ceil(uv[:, 1].max())) + 6)

    img = robo.image('cam_head')
    G = multichannel_grad(img, post_blur=5)

    # ---- Method B: 3D CAD Lab+RGB multichannel Scharr rectangle fit (always computed as verifier & fallback) ----
    fr_cad, yw_cad, sc_cad, ratio_cad = _laptop_cad_fit(
        img, RISER_TOP + 0.0075,
        float(front_init[0]) - 0.024, float(front_init[0]) + 0.024,
        float(front_init[1]) - 0.048, float(front_init[1]) + 0.012,
        float(yaw_init) - 10.0, float(yaw_init) + 10.0,
    )
    slide_cad = float(np.dot(front_init - fr_cad, ey))
    print('closed_laptop CAD front %s yaw %.1f slide_ey %.4f sc %.1f ratio %.2f'
          % (r3(fr_cad), yw_cad, slide_cad, sc_cad, ratio_cad))

    # ---- Method A: SAM3 point-prompt (with black-riser-flank negatives!) + text-prompt masks ----
    pts_3d = np.array([
        [*(front_init + 0.038 * ey), RISER_TOP + 0.009],                  # pos 1: front-center of closed lid
        [*(front_init + 0.078 * ey), RISER_TOP + 0.009],                  # pos 2: mid-back of closed lid
        [*(front_init - 0.125 * ex + 0.055 * ey), RISER_TOP + 0.002],     # neg 1: left exposed riser wing
        [*(front_init + 0.125 * ex + 0.055 * ey), RISER_TOP + 0.002],     # neg 2: right exposed riser wing
        [*(front_init - 0.075 * ey), RISER_TOP],                          # neg 3: table in front of overhang
        [*(front_init + 0.165 * ey), RISER_TOP],                          # neg 4: behind riser
    ])
    uv_pts = project(pts_3d)
    pts_xy = [[float(np.clip(u, 1, 638)), float(np.clip(v, 1, 478))] for u, v in uv_pts]
    seed_rc = (pts_xy[0][1], pts_xy[0][0])

    raw_masks = []
    try:
        for sc, m in robo.segment_mask('cam_head', points=pts_xy, point_labels=[1, 1, 0, 0, 0, 0],
                                       box=[c0, r0, c1, r1], min_score=0.15, multimask=True):
            raw_masks.append(('pt_box', float(sc), m))
    except Exception as e:
        print('closed pt_box err', repr(e)[:100])
    try:
        for sc, m in robo.segment_mask('cam_head', points=pts_xy[:4], point_labels=[1, 1, 0, 0],
                                       min_score=0.15, multimask=True):
            raw_masks.append(('pt4', float(sc), m))
    except Exception as e:
        print('closed pt4 err', repr(e)[:100])
    for tp in ('closed laptop', 'laptop'):
        try:
            for sc, m in robo.segment_mask('cam_head', text_prompt=tp, min_score=0.12):
                raw_masks.append((tp, float(sc), m))
        except Exception as e:
            print('closed text err', tp, repr(e)[:100])

    best_sam = None
    for src, sc, m in raw_masks:
        roi_m = np.zeros_like(m, dtype=bool)
        roi_m[r0:r1, c0:c1] = m[r0:r1, c0:c1]
        comp, area = _largest_component(roi_m, seed_rc=seed_rc)
        if comp is None or area < 700:
            continue
        # Verify 3D closed-lid extents along (ex, ey) -> cleanly rejects 30.7 cm riser merge!
        rr_c, cc_c = np.nonzero(comp)
        Wc = at_z(rr_c[::2], cc_c[::2], RISER_TOP + 0.008)
        u_vals = (Wc[:, :2] - front_init) @ ex
        v_vals = (Wc[:, :2] - front_init) @ ey
        w_ex = float(np.percentile(u_vals, 98.5) - np.percentile(u_vals, 1.5))
        l_ey = float(np.percentile(v_vals, 98.5) - np.percentile(v_vals, 1.5))
        if not (0.140 <= w_ex <= 0.198 and 0.085 <= l_ey <= 0.155):
            continue
        fit = _fit_front_edge_from_mask(comp, RISER_TOP + 0.007, seed_rc=seed_rc)
        if fit is None:
            continue
        fr, yw, wd = fit['front'], fit['yaw'], fit['width']
        slide_ey = float(np.dot(front_init - fr, ey))
        dyaw = abs(wrap(yw - yaw_init))
        if not (0.138 <= wd <= 0.196 and -0.015 <= slide_ey <= 0.055 and dyaw <= 15.0):
            continue
        # Edge score on multichannel gradient
        pts = LAPTOP_CAD_REL.copy()
        pts[:, 2] += RISER_TOP + 0.0075
        tt = math.radians(yw)
        ca, sa = math.cos(tt), math.sin(tt)
        P = np.column_stack([fr[0] + pts[:, 0] * ca - pts[:, 1] * sa,
                             fr[1] + pts[:, 0] * sa + pts[:, 1] * ca, pts[:, 2]])
        uv_e = project(P)
        ci = np.clip(np.round(uv_e[:, 0]).astype(int), 0, 639)
        ri = np.clip(np.round(uv_e[:, 1]).astype(int), 0, 479)
        eq = float(np.dot(G[ri, ci], LAPTOP_CAD_WEIGHT) / np.sum(LAPTOP_CAD_WEIGHT))
        dim_err = abs(w_ex - LAPTOP_W) + abs(l_ey - LAPTOP_L)
        rank = eq * 0.35 + sc * 25.0 - dim_err * 300.0
        if best_sam is None or rank > best_sam[0]:
            best_sam = (rank, fr, yw, slide_ey, wd, w_ex, l_ey, src, sc, eq, area)

    if best_sam is not None:
        _, fr_s, yw_s, sl_s, wd_s, w_ex, l_ey, src, sc, eq, area = best_sam
        diff_sc = float(np.linalg.norm(fr_s - fr_cad))
        HS['closed_src'] = 'sam'
        print('closed_laptop SAM[%s] sc%.2f area %d w_ex %.3f l_ey %.3f w %.3f yaw %.1f front %s slide_ey %.4f eq %.1f diff_cad %.4f'
              % (src, sc, area, w_ex, l_ey, wd_s, yw_s, r3(fr_s), sl_s, eq, diff_sc))
        return fr_s, yw_s, sl_s

    if ratio_cad >= 1.75 and (-0.015 <= slide_cad <= 0.055):
        HS['closed_src'] = 'cad'
        print('closed_laptop using CAD fit (no valid SAM mask)')
        return fr_cad, yw_cad, slide_cad

    HS['closed_src'] = None
    print('closed_laptop_frame: both SAM and CAD failed')
    return None


# ---------------- Stage 1: Close laptop flat on riser + backstop-guarded overhang nudge (proven v30) ----------------
def close_laptop_on_riser(front, yaw):
    t = math.radians(yaw)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])
    hinge = front + HINGE_DY * ey

    # 1. Left arm pitch=45 mid-height safety backstop at front - 0.038*ey, z=RISER_TOP+0.002 (proven in v48 & v56!):
    #    - Caps forward slide at <= 3.0cm -> max overhang <= 4.85cm (14.5mm safely behind 6.30cm gravity tipping cliff!)
    #    - Never retracts mid-close (avoids v55 bs-yield drag-off and v57 pitch=52/0.040 regressions on L00/05/12/17/21).
    robo.set_gripper('left', robo.CLOSE)
    bs_xy = front - 0.038 * ey
    bs_ret = bs_xy - 0.055 * ey
    bs_pit, bs_z = 45, RISER_TOP + 0.002
    m_bs = mv([bs_ret[0], bs_ret[1], 0.96], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, tag='bs-hi')
    if m_bs.ik_error:
        bs_pit = 40
        mv([bs_ret[0], bs_ret[1], 0.96], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, tag='bs-hi-fb')
    mv([bs_ret[0], bs_ret[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, path='line', tag='bs-pre')
    mv([bs_xy[0], bs_xy[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, path='line', tag='bs-set')

    # 2. Right arm sweeps lid 70 -> 168 deg along hinge arc:
    #    Back-clutter-safe +4.6cm offset at z_top-0.002, then gentle upper-bezel contact (+2.0cm, z_top-0.002 -> avoids
    #    the cl76 +7mm vertical jamming impulse!) transitioning smoothly into v30's proven cl82..cl168 arc.
    robo.set_gripper('right', robo.CLOSE)
    f2 = front
    xy_top = hinge + LID_R * math.cos(math.radians(70.0)) * ey
    z_top = RISER_TOP + HINGE_DZ + LID_R * math.sin(math.radians(70.0))
    d_beh = 0.046
    p_beh_xy = xy_top + d_beh * ey
    p_beh = np.array([p_beh_xy[0], p_beh_xy[1], z_top - 0.002])
    z_clear = max(1.045, z_top + 0.080)

    for (xs, ys_c, zs) in (
        (min(0.29, max(0.22, float(p_beh[0]) + 0.14)), float(p_beh[1]) + 0.010, z_clear),
        (min(0.27, max(0.20, float(p_beh[0]) + 0.12)), float(p_beh[1]), 1.035),
        (min(0.28, float(front[0]) + 0.14), 0.06, 1.06),
    ):
        mside = mv([xs, ys_c, zs], 'right', robo.CLOSE, pitch=30, yaw=0, roll=0, tag='cl-side')
        if not mside.ik_error and mside.steps_used > 0:
            break

    m = None
    pit0, yw0 = 35, yaw
    for pit_try in (35, 32, 30):
        for zt in (z_clear, z_top + 0.055):
            for yw_try in (yaw, wrap(yaw + 20), wrap(yaw + 30)):
                cand_m = mv([p_beh[0], p_beh[1], zt], 'right', robo.CLOSE, pitch=pit_try, yaw=yw_try, roll=0, tag='cl-top')
                if not cand_m.ik_error and cand_m.steps_used > 0:
                    m, pit0, yw0 = cand_m, pit_try, cand_m.yaw
                    break
            if m is not None:
                break
        if m is not None:
            break
    if m is None:
        m = mv([p_beh[0], p_beh[1], z_top + 0.055], 'right', robo.CLOSE, pitch=30, yaw=wrap(yaw + 25), roll=0, tag='cl-top-fb')
        pit0, yw0 = 30, m.yaw

    # Drop straight down behind screen (+4.8 cm behind y_top, z=z_top-0.003 -> clears back clutter & wrist chin!)
    mb = mv(p_beh, 'right', robo.CLOSE, pitch=pit0, yaw=yw0, roll=0, path='line', tag='cl-behind')
    if mb.steps_used == 0:
        pit0 = 30
        mb = mv(p_beh, 'right', robo.CLOSE, pitch=pit0, yaw=yw0, roll=0, tag='cl-behind-fb')

    # Gentle upper-bezel contact (+2.0cm, z_top-0.002) -> smoothly engages screen without +7mm vertical jamming!
    p_push0 = np.array([xy_top[0] + 0.020 * ey[0], xy_top[1] + 0.020 * ey[1], z_top - 0.002])
    mp0 = mv(p_push0, 'right', robo.CLOSE, pitch=pit0, yaw=yw0, roll=0, path='line', tag='cl74')
    if mp0.steps_used == 0:
        mv(p_push0, 'right', robo.CLOSE, pitch=30, yaw=wrap(yaw + 20), roll=0, tag='cl74a')

    sweep_pts = [
        (82, 0.118, 0.016, max(pit0, 34)),
        (96, 0.115, 0.015, 38),
        (110, 0.112, 0.015, 44),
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

    # 3. Press completely flush closed at two riser-supported points (+48mm, +22mm -> safely behind 18.5mm riser edge!)
    for dv_pr, tag_pr in ((0.048, 'pr1'), (0.022, 'pr2')):
        pr_xy = front + dv_pr * ey
        for (pit, yw) in ((65, yaw), (60, wrap(yaw + 25)), (55, wrap(yaw + 25))):
            mp = mv([pr_xy[0], pr_xy[1], RISER_TOP + 0.045], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, tag='%s-hi' % tag_pr)
            if mp.steps_used > 0 and mp.dist_to_target_m < 0.025:
                for _rp in range(2):
                    mpd = mv([pr_xy[0], pr_xy[1], RISER_TOP + 0.008], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='%s-dn' % tag_pr)
                    if mpd.final_xyz[2] <= RISER_TOP + 0.023:
                        break
                mv([pr_xy[0], pr_xy[1], RISER_TOP + 0.048], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='%s-up' % tag_pr)
                break

    # 4. Safe centered overhang nudge: start 36mm behind hinge (always drops cleanly on bare riser behind lid, zero
    #    full 2.5cm clamp bite, and 15mm safe margin from the 6.30cm gravity tipping cliff!).
    bh_start = hinge + 0.036 * ey
    bh_end = hinge - 0.003 * ey
    for (pit, yw) in ((55, yaw), (50, wrap(yaw + 20))):
        ms = mv([bh_start[0], bh_start[1], RISER_TOP + 0.055], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, tag='sl-hi')
        if ms.steps_used > 0 and ms.dist_to_target_m < 0.02:
            mv([bh_start[0], bh_start[1], RISER_TOP + 0.013], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl-dn')
            mv([bh_end[0], bh_end[1], RISER_TOP + 0.013], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl-go')
            mv([bh_end[0], bh_end[1], RISER_TOP + 0.070], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl-up')
            break

    # 5. Clear BOTH arms out of the riser cam_head view (closed straight retreat before opening/rotating)
    robo.set_gripper('right', robo.OPEN)
    robo.home('right')
    bs_clr = bs_xy - 0.13 * ey
    mv([bs_ret[0], bs_ret[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yaw, roll=0, path='line', tag='bs-back')
    mv([bs_clr[0], bs_clr[1], 0.94], 'left', robo.OPEN, pitch=0, yaw=yaw, roll=90, tag='bs-out')

    # 6. Measure exact post-close closed laptop front edge (color-invariant SAM3 + 3D CAD!)
    res = closed_laptop_frame(front, yaw)
    # 6b. Safe SAM-verified conditional 2nd short push ONLY when closed laptop is confirmed flat on riser with
    #     under-slide (0.0 <= slide_ey < 0.014, |dyaw| < 12 deg): zero risk on already-slid or off-riser cases!
    if res is not None and HS.get('closed_src') == 'sam' and (-0.008 <= res[2] < 0.014) and abs(wrap(res[1] - yaw)) < 12.0:
        fr_m, yw_m, sl_m = res
        print('close_laptop SAM under-slide (%.4f) -> guarded 2nd nudge' % sl_m)
        tm = math.radians(yw_m)
        ey_m = np.array([-math.sin(tm), math.cos(tm)])
        hinge_m = fr_m + HINGE_DY * ey_m
        bs2_xy = fr_m - max(0.026, 0.038 - max(0.0, sl_m)) * ey_m
        bs2_ret = bs2_xy - 0.055 * ey_m
        robo.set_gripper('left', robo.CLOSE)
        mv([bs2_ret[0], bs2_ret[1], 0.94], 'left', robo.CLOSE, pitch=bs_pit, yaw=yw_m, roll=0, tag='bs2-hi')
        mv([bs2_ret[0], bs2_ret[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yw_m, roll=0, path='line', tag='bs2-pre')
        mv([bs2_xy[0], bs2_xy[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yw_m, roll=0, path='line', tag='bs2-set')
        robo.set_gripper('right', robo.CLOSE)
        bh2_s = hinge_m + 0.034 * ey_m
        bh2_e = hinge_m - 0.008 * ey_m
        for (pit, yw) in ((55, yw_m), (50, wrap(yw_m + 20))):
            ms2 = mv([bh2_s[0], bh2_s[1], RISER_TOP + 0.055], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, tag='sl2-hi')
            if ms2.steps_used > 0 and ms2.dist_to_target_m < 0.02:
                mv([bh2_s[0], bh2_s[1], RISER_TOP + 0.013], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl2-dn')
                mv([bh2_e[0], bh2_e[1], RISER_TOP + 0.013], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl2-go')
                mv([bh2_e[0], bh2_e[1], RISER_TOP + 0.070], 'right', robo.CLOSE, pitch=pit, yaw=yw, roll=0, path='line', tag='sl2-up')
                break
        robo.set_gripper('right', robo.OPEN)
        robo.home('right')
        mv([bs2_ret[0], bs2_ret[1], bs_z], 'left', robo.CLOSE, pitch=bs_pit, yaw=yw_m, roll=0, path='line', tag='bs2-back')
        mv([bs2_xy[0] - 0.13 * ey_m[0], bs2_xy[1] - 0.13 * ey_m[1], 0.94], 'left', robo.OPEN, pitch=0, yaw=yw_m, roll=90, tag='bs2-out')
        res2 = closed_laptop_frame(front, yaw)
        if res2 is not None:
            res = res2
    if res is None:
        slide_ey = 0.020
        fr_c = (front - slide_ey * ey, yaw, slide_ey)
        print('close_laptop done Fallback front %s yaw %.1f step %d' % (r3(fr_c[0]), fr_c[1], steps()))
    else:
        fr_c = res
        print('close_laptop done True slide_ey %.4f new_front %s new_yaw %.1f step %d'
              % (fr_c[2], r3(fr_c[0]), fr_c[1], steps()))
    return fr_c


# ---------------- Stage 2: Centered Front Clamp (Left) + Self-Centering Horizontal Handover (Right) ----------------
def clamp_and_handover(front_c, yaw_c, slide_ey=0.020, front_init=None, yaw_init=None, prefer_elevated=False):
    t = math.radians(yaw_c)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])

    overhang = 0.0185 + max(0.0, slide_ey)
    depth_L = min(0.025, max(0.016, overhang - 0.015))
    xoff_L = 0.0
    g_xy = front_c + depth_L * ey + xoff_L * ex
    z_cl = RISER_TOP + 0.0065
    print('front clamp plan overhang %.4f depth_L %.4f g_xy %s elev=%s'
          % (overhang, depth_L, r3(g_xy), prefer_elevated))

    # Clutter-adaptive front clamp: when headphones remain un-hung on table front (prefer_elevated), start directly at
    # pitch=18 deg so low wrist does not plow headphones into the laptop overhang (L9!). Also tighten fc-pre clutter
    # detection (+4.5 mm) and re-measure closed_laptop_frame() after any missed clamp in case laptop shifted back.
    grL = None
    m = None
    roll_L = 90.0
    pit_used = 0.0
    xoff_used = 0.0
    clamp_plan = (
        [(18.0, 0.0), (24.0, 0.0), (29.0, 0.0), (24.0, 0.032), (29.0, 0.032)]
        if prefer_elevated
        else [(0.0, 0.0), (18.0, 0.0), (24.0, 0.0), (29.0, 0.0), (24.0, 0.032)]
    )
    for attempt_idx, (pit_fc, xoff_try) in enumerate(clamp_plan):
        d_try = depth_L if pit_fc < 22.0 else min(0.028, max(depth_L, overhang - 0.010))
        g_try = front_c + d_try * ey + xoff_try * ex
        pre_dist = 0.050 if pit_fc >= 24.0 else 0.062
        pre_try = g_try - pre_dist * ey
        robo.set_gripper('left', robo.OPEN, opening=0.48)
        if attempt_idx > 0:
            cur_l = robo.state().left.tcp_pos
            mv([cur_l[0], cur_l[1], 0.94], 'left', robo.KEEP, pitch=pit_fc, yaw=yaw_c, roll=90, tag='fc-lift%d' % attempt_idx)
        m_hi = mv([pre_try[0], pre_try[1], CLOSED_MID_Z + 0.030], 'left', robo.KEEP,
                  pitch=pit_fc, yaw=yaw_c, roll=90, tag='fc-hi%d' % attempt_idx)
        if m_hi.ik_error:
            m_hi = mv([pre_try[0], pre_try[1], CLOSED_MID_Z + 0.030], 'left', robo.KEEP,
                      pitch=pit_fc, yaw=yaw_c, roll=-90, tag='fc-hi%db' % attempt_idx)
            if m_hi.ik_error:
                continue
        roll_L = m_hi.roll
        if m_hi.final_xyz[2] > CLOSED_MID_Z + 0.045:
            print('fc-hi%d blocked high (z=%.4f) -> escalate pitch' % (attempt_idx, m_hi.final_xyz[2]))
            continue
        m_pre = mv([pre_try[0], pre_try[1], z_cl], 'left', robo.KEEP,
                   pitch=pit_fc, yaw=yaw_c, roll=roll_L, path='line', tag='fc-pre%d' % attempt_idx)
        has_next = (attempt_idx + 1 < len(clamp_plan))
        pre_tol = 0.0045 if has_next else 0.011
        if m_pre.final_xyz[2] > z_cl + pre_tol or (has_next and m_pre.blocked and m_pre.final_xyz[2] > z_cl + 0.0025):
            print('fc-pre%d blocked by front clutter (z=%.4f want %.4f blk=%s xoff=%.3f) -> escalate'
                  % (attempt_idx, m_pre.final_xyz[2], z_cl, m_pre.blocked, xoff_try))
            continue
        m = mv([g_try[0], g_try[1], z_cl], 'left', robo.KEEP,
               pitch=pit_fc, yaw=yaw_c, roll=roll_L, path='line', tag='fc-in%d' % attempt_idx)
        grL = robo.set_gripper('left', robo.CLOSE)
        print('front clamp[%d pit%.0f xoff%.3f] at %s want %s roll %.0f opening %.3f width %s hold %s'
              % (attempt_idx, pit_fc, xoff_try, r3(m.final_xyz), r3([g_try[0], g_try[1], z_cl]), roll_L, grL.opening, grL.width_m, grL.holding))
        if grL.holding and (0.020 <= grL.opening <= 0.220):
            depth_L = d_try
            pit_used = pit_fc
            xoff_used = xoff_try
            break
        # Open, back out cleanly out of riser cam view, and re-measure closed laptop in case it slid back
        robo.set_gripper('left', robo.OPEN, opening=0.50)
        mv([pre_try[0], pre_try[1], z_cl + 0.012], 'left', robo.KEEP, path='line', tag='fc-out%d' % attempt_idx)
        if attempt_idx + 1 < len(clamp_plan) and front_init is not None and yaw_init is not None:
            mv([pre_try[0] - 0.08, pre_try[1] - 0.09, 0.94], 'left', robo.OPEN, pitch=0, yaw=yaw_c, roll=90, tag='fc-clr%d' % attempt_idx)
            refit = closed_laptop_frame(front_init, yaw_init)
            if refit is not None:
                front_c, yaw_c, slide_ey = refit
                t = math.radians(yaw_c)
                ex = np.array([math.cos(t), math.sin(t)])
                ey = np.array([-math.sin(t), math.cos(t)])
                overhang = 0.0185 + max(0.0, slide_ey)
                depth_L = min(0.025, max(0.016, overhang - 0.012))
                print('front clamp refit front %s yaw %.1f slide_ey %.4f depth_L %.4f'
                      % (r3(front_c), yaw_c, slide_ey, depth_L))
        grL = None

    if grL is None or m is None or not grL.holding or grL.opening < 0.02:
        robo.set_gripper('left', robo.OPEN)
        cur_l = robo.state().left.tcp_pos
        mv([cur_l[0], cur_l[1], 0.94], 'left', robo.OPEN, path='line', tag='fc-abort')
        robo.home('left')
        return None

    p_reached = np.array(m.final_xyz, float)
    actual_depth_L = float(np.dot(p_reached[:2] - front_c, ey))
    if not (0.005 < actual_depth_L < 0.055):
        actual_depth_L = depth_L
    print('front clamp actual_depth_L %.4f pit_used %.0f' % (actual_depth_L, pit_used))

    mv([p_reached[0], p_reached[1], 0.92], 'left', robo.CLOSE, pitch=0.5 * pit_used, yaw=yaw_c, roll=roll_L, path='line', tag='fc-up1')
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

    pL_act = np.array(mL.final_xyz, float)
    x_hinge = pL_act[0] + (LAPTOP_L - actual_depth_L)
    depth_R = 0.036
    dz0 = float(np.clip((RISER_TOP + 0.0048) - p_reached[2] - 0.001, -0.010, 0.002))
    y_ho_R = pL_act[1] + xoff_used
    pR_ho = np.array([x_hinge - depth_R, y_ho_R, pL_act[2] + dz0])
    print('handover plan x_hinge %.4f dz0 %.4f pR %s gap_x %.4f xoff %.3f'
          % (x_hinge, dz0, r3(pR_ho), pR_ho[0] - pL_act[0], xoff_used))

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
        pR_ho = np.array([x_hinge - depth_R, y_ho_R, pL_act[2] + dz0])
        mR = mv(pR_ho, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, path='line', tag='ho-Rretry-in')
        grR = robo.set_gripper('right', robo.CLOSE)
        print('handover R retry at %s opening %.3f hold %s' % (r3(mR.final_xyz), grR.opening, grR.holding))
        if not grR.holding or grR.opening < 0.02:
            robo.set_gripper('right', robo.OPEN)
            robo.set_gripper('left', robo.OPEN)
            robo.home('both')
            return None

    if grR.opening > 0.092:
        best_op, best_dz = grR.opening, dz0
        best_mR, best_grR = mR, grR
        for ddz in (-0.004, +0.004, -0.008, +0.008):
            cand_dz = float(np.clip(dz0 + ddz, -0.015, 0.006))
            robo.set_gripper('right', robo.OPEN, opening=0.45)
            pR_try = np.array([x_hinge - depth_R, y_ho_R, pL_act[2] + cand_dz])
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
            pR_try = np.array([x_hinge - depth_R, y_ho_R, pL_act[2] + best_dz])
            mR = mv(pR_try, 'right', robo.KEEP, pitch=0, yaw=90.0, roll=90.0, path='line', tag='ho-Rzbest',
                    pos_tol=0.002, rot_tol=1.0)
            grR = robo.set_gripper('right', robo.CLOSE)
        else:
            mR, grR = best_mR, best_grR

    x_front = pL_act[0] - actual_depth_L
    L_below = float(mR.final_xyz[0] - x_front)
    if not (0.068 < L_below < 0.115):
        L_below = LAPTOP_L - depth_R
    print('handover L_below %.4f (plan %.4f) final gR %.3f'
          % (L_below, LAPTOP_L - depth_R, robo.state().right.gripper))

    robo.set_gripper('left', robo.OPEN, opening=0.55)
    for (dx_b, dz_b) in ((-0.050, 0.0), (-0.040, 0.03), (-0.030, 0.05)):
        mb = mv([pL_act[0] + dx_b, pL_act[1], pL_act[2] + dz_b], 'left', robo.KEEP, path='line', tag='ho-Lout')
        if mb.steps_used > 0:
            break
    robo.set_gripper('left', robo.OPEN)
    robo.home('left')
    return L_below


# ---------------- Stage 3: Smooth verticalize (pitch 0->90) & clutter-safe floor-safe V-slot insertion ----------------
def insert_closed_vertical(slot_c, slot_th, L_below):
    arm = 'right'
    yaw_ins = wrap(slot_th - 90.0)
    t = math.radians(slot_th)
    tang = np.array([math.cos(t), math.sin(t)])
    if tang[1] < 0:
        tang = -tang
    nrm = np.array([-math.sin(t), math.cos(t)])

    mv([0.11, -0.13, 0.98], arm, robo.CLOSE, pitch=30, yaw=90.0, roll=90.0, tag='vi-p30')
    mv([0.17, -0.13, 0.96], arm, robo.CLOSE, pitch=60, yaw=90.0, roll=90.0, tag='vi-p60')
    mp90 = mv([0.23, -0.11, 0.965], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, tag='vi-p90')
    if mp90.ik_error or mp90.steps_used == 0:
        mv([0.23, -0.11, 0.945], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, tag='vi-p90b')
    robo.set_gripper(arm, robo.CLOSE)
    gR_p90 = robo.state().right.gripper
    print('verticalized gR %.3f tcp %s' % (gR_p90, r3(robo.state().right.tcp_pos)))
    if gR_p90 < 0.015:
        print('right dropped laptop during verticalize')
        return False

    z_release = 0.786 + L_below
    slot_use = np.array(slot_c, float)
    z_hov = 0.945
    hov_ok = False
    for zh in (0.985, 0.972, 0.960, 0.950, 0.942, 0.934, 0.924):
        m = mv([slot_use[0], slot_use[1], zh], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0,
               tag='vi-hov%.3f' % zh, pos_tol=0.002, rot_tol=1.0)
        if m.steps_used > 0 and m.dist_to_target_m < 0.012:
            z_hov = zh
            hov_ok = True
            break
    if not hov_ok:
        mv([slot_use[0], slot_use[1], 0.920], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, tag='vi-hov-fb')
        z_hov = float(robo.state().right.tcp_pos[2])
    robo.set_gripper(arm, robo.CLOSE)
    gR_hov = robo.state().right.gripper
    print('over rack tcp %s z_hov %.4f z_rel %.4f gR %.3f (p90 %.3f) step %d'
          % (r3(robo.state().right.tcp_pos), z_hov, z_release, gR_hov, gR_p90, steps()))

    def _try_tang_escape(base_c, zh_cur, g_ref):
        """Shift +-2.6 cm along rack slot tangent at IK-safe z<=0.955 to clear end-of-rack clutter & re-squeeze lid."""
        zh_esc = min(float(zh_cur), 0.955)
        for u_sh in (-0.026, +0.026, -0.034):
            cand = np.array(base_c, float) + u_sh * tang
            mv([cand[0], cand[1], zh_esc], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line',
               tag='vi-tan%+.0f' % (u_sh * 1000), pos_tol=0.002, rot_tol=1.0)
            robo.set_gripper(arm, robo.CLOSE)
            g_now = robo.state().right.gripper
            print('  vi tangent escape u=%+.3f c=%s gR=%.3f (ref %.3f)' % (u_sh, r3(cand), g_now, g_ref))
            if 0.015 <= g_now <= g_ref + 0.018:
                return cand, g_now
        return np.array(base_c, float), robo.state().right.gripper

    if gR_hov >= 0.015 and (gR_hov - gR_p90 > 0.022):
        print('vi-hov lid pry detected (%.3f -> %.3f): escaping end-of-rack clutter' % (gR_p90, gR_hov))
        slot_use, gR_hov = _try_tang_escape(slot_c, z_hov, gR_p90)

    ok_ins = False
    last_dz = 9.9
    tries = []

    def _probe_normal_list(base_c, offsets, zh_use, tag_pfx='vi'):
        nonlocal ok_ins, last_dz, gR_hov, slot_use
        for off in offsets:
            if gR_hov < 0.015:
                print('vert insert abort: laptop dropped (gR_hov=%.3f)' % gR_hov)
                break
            c = np.array(base_c, float) + off * nrm
            if off != 0.0 or tag_pfx != 'vi':
                mv([c[0], c[1], zh_use], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line',
                   tag='%s-sh%+.3f' % (tag_pfx, off), pos_tol=0.002, rot_tol=1.0)
            z_entry = 0.802 + L_below
            m1 = mv([c[0], c[1], z_entry], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='%s-ent' % tag_pfx)
            g1 = robo.state().right.gripper
            rim_hit = bool(m1.blocked) or (m1.final_xyz[2] > z_entry + 0.005) or (abs(m1.roll) > 4.5) or (g1 - gR_p90 > 0.045) or (g1 < 0.015)
            if not rim_hit:
                m2 = mv([c[0], c[1], z_release], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='%s-seat' % tag_pfx)
                zf, g2, blk, roll_err = float(m2.final_xyz[2]), robo.state().right.gripper, int(bool(m2.blocked)), abs(float(m2.roll))
            else:
                zf, g2, blk, roll_err = float(m1.final_xyz[2]), g1, 1, abs(float(m1.roll))
            dz = zf - z_release
            tries.append((off if tag_pfx == 'vi' else round(off + 1.0, 4), round(dz, 4), blk, round(roll_err, 1), round(g1, 3), round(g2, 3)))
            last_dz = dz
            wall_straddle = (g1 - gR_p90 >= 0.032 and g2 - gR_p90 >= 0.035) or (g1 - gR_p90 >= 0.038 and g2 - gR_p90 >= 0.020)
            if (not rim_hit) and (blk == 0) and (dz < 0.0045) and (roll_err < 4.5) and (g1 >= 0.015) and (g2 >= 0.015) and (not wall_straddle):
                slot_use = np.array(base_c, float)
                ok_ins = True
                break
            mv([c[0], c[1], zh_use], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='%s-reup' % tag_pfx)
            robo.set_gripper(arm, robo.CLOSE)
            gR_hov = robo.state().right.gripper

    # 1. Primary central normal search (+-6mm)
    _probe_normal_list(slot_use, (0.0, -0.003, 0.003, -0.006, 0.006), z_hov, 'vi')

    # 2. Early forward tangent escape (u=-0.018, 3 offsets only -> clears back-of-rack clutter like L06 green mug while
    #    keeping laptop deep enough in V-slot to pinch lid closed, and saves 20+ steps so L23 never truncates!)
    if (not ok_ins) and (gR_hov >= 0.015):
        zh_esc = min(float(z_hov), 0.955)
        base_u = np.array(slot_use, float) - 0.018 * tang
        print('vert insert all-blocked -> tangent escape u=-0.018 base=%s' % (r3(base_u),))
        _probe_normal_list(base_u, (0.0, -0.004, 0.004), zh_esc, 'vit')

    # 3. Outer normal offsets (+-9/12mm) if still unseated
    if (not ok_ins) and (gR_hov >= 0.015):
        _probe_normal_list(slot_use, (-0.009, 0.009, -0.012, 0.012), z_hov, 'vi')

    if not ok_ins:
        prim = [tr for tr in tries if abs(tr[0]) <= 0.015]
        best_tr = min(prim, key=lambda x: (max(0.0, x[1] - 0.005) * 20.0 + x[5])) if prim else None
        best_off = best_tr[0] if best_tr is not None else 0.0
        c = np.array(slot_use, float) + best_off * nrm
        mv([c[0], c[1], z_hov], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-fb-xy')
        mv([c[0], c[1], z_release + 0.008], arm, robo.CLOSE, pitch=90, yaw=yaw_ins, roll=0.0, path='line', tag='vi-fb-dn')

    print('vert insert ok=%s dz=%.4f tries=%s step=%d' % (ok_ins, last_dz, tries, steps()))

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

    # Adaptive order: if headset headband grasp sits inside Left-wrist collision zone of the open laptop on the riser
    # (e.g. L3, L5, L9), store the laptop FIRST (with clutter-elevated pitch=18 front clamp) so ap-down cannot disturb
    # the open laptop, then hang headphones with an empty riser!
    laptop_first = False
    if fr_init is not None:
        try:
            hs_peek = headset_info()
            if hs_peek is not None:
                c_pk, psi_pk = hs_peek
                d_pk = np.array([-math.sin(math.radians(psi_pk)), math.cos(math.radians(psi_pk))])
                g_pk = c_pk + BAND_C * d_pk
                lp_left_x = float(fr_init[0][0]) - LAPTOP_W * 0.5
                if (lp_left_x - 0.065 < g_pk[0] < float(fr_init[0][0]) + 0.04) and (g_pk[1] > float(fr_init[0][1]) - 0.048):
                    laptop_first = True
                print('order check g_pk %s lp_left_x %.3f lp_y %.3f -> laptop_first=%s'
                      % (r3(g_pk), lp_left_x, float(fr_init[0][1]), laptop_first))
        except Exception as e:
            print('order check err', repr(e)[:120])

    def _run_headphones():
        ok = False
        try:
            ok = hang_headphones()
        except Exception as e:
            print('headphones error', repr(e)[:150])
        robo.home('left')
        print('headphones done', ok, 'step', steps())
        return ok

    def _run_laptop(prefer_elevated=False, refresh_open=False):
        fr_use = fr_init
        if fr_use is None:
            return
        if refresh_open:
            fr_post = laptop_frame(tag='post_hs')
            if fr_post is not None and float(np.linalg.norm(fr_post[0] - fr_use[0])) < 0.045:
                fr_use = fr_post
        fr_c = close_laptop_on_riser(fr_use[0], fr_use[1])
        L_below = clamp_and_handover(
            fr_c[0], fr_c[1], fr_c[2],
            front_init=fr_use[0], yaw_init=fr_use[1], prefer_elevated=prefer_elevated,
        )
        if L_below is not None:
            insert_closed_vertical(slot_c, slot_th, L_below)

    if laptop_first:
        _run_laptop(prefer_elevated=True, refresh_open=False)
        _run_headphones()
    else:
        ok_h = _run_headphones()
        _run_laptop(prefer_elevated=(not ok_h), refresh_open=True)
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
