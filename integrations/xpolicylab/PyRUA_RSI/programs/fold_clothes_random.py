# fold_clothes v14 (fold_dual_arm_v1: gentle synchronized dual-arm fold_body/release/park + v12 clean perception):
#  - Perception: exact guarded shared_perception_v2 from v12 (native SAM3 masks, robot_mask, Frame-0
#    DINOv2 fabric prototype, AREA0 cap, 0.25 m centroid shift tolerance, no duplicate measure()).
#  - Sleeves: exact baseline v9 sleeve targets & home(side) (plus non-invasive IK yaw fallback).
#  - Gentle Dual-Arm Synchronization (v14 fixes over v13):
#     * Lower peak lift (0.895 vs 0.935), smooth pitch ramp (90->65->50->45), and 2.5 cm gentler
#       dual-arm target (vmax - 0.045) to stop over-dragging the collar/chest (+6..9 cm) and shearing
#       folded sleeves out of sleeve_close.
#     * Safer dual-arm release at z=0.805 (vs 0.793) + 8.5 cm vertical retract before park_both() to
#       prevent tilted-finger cloth snag/PhysX explosion (rnd s2L4, s2L13).
#     * Tighter post-body sleeve guard (ext > max(0.172, ext_s + 0.025) or ext > 0.20; 0/139 FP).
VARIANT = 'B'
FINE = True
SUB = 0.045
import math
import time
import numpy as np
import cv2

T0 = time.time()
meta = robo.camera_meta('cam_head')
K = np.array(meta['intrinsic_matrix'], float)
E = np.array(meta['extrinsic_matrix'], float)
ZC = 0.772          # height used to back-project head pixels of the cloth (table 0.765 + ~7 mm)
ZG = 0.781          # grasp-point height for a pinch on the table (lowest allowed ~0.780)
CELL = 0.004
BUDGET = 500
NSTEP = [0]
BOX0 = [None]       # first garment bbox [x0, y0, x1, y1]
LAST_BOX = [None]   # most recent valid garment bbox
AREA0 = [None]      # first garment mask pixel area
PROTO = [None]      # Frame-0 DINOv2 fabric prototype vectors (full, inner)


def pix_to_table(rows, cols, z=ZC):
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)], -1) @ E[:3, :3].T
    t = (z - E[2, 3]) / d[..., 2]
    return E[:3, 3] + d * t[..., None]


def world_to_pix(xyz):
    p = (np.asarray(xyz, float).reshape(-1, 3) - E[:3, 3][None, :]) @ E[:3, :3]
    d = np.maximum(-p[:, 2], 1e-4)
    u = K[0, 0] * p[:, 0] / d + K[0, 2]
    v = -K[1, 1] * p[:, 1] / d + K[1, 2]
    return np.stack([u, v], axis=1)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def left_steps():
    return BUDGET - NSTEP[0]


def box_ok(box):
    """A later mask must stay near the garment's initial footprint (allowing +V fold shift upward in image)."""
    if BOX0[0] is None:
        return True
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = BOX0[0]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return (
        a0 - 35 <= cx <= a1 + 35
        and b0 - 65 <= cy <= b1 + 35
        and x0 > a0 - 50
        and x1 < a1 + 50
        and y0 > b0 - 75
        and y1 < b1 + 45
    )


def _clean_mask(mask, min_area=1200):
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if int(m.sum()) < min_area:
        return None
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    areas = st[1:, cv2.CC_STAT_AREA]
    k_main = 1 + int(np.argmax(areas))
    main_area = int(st[k_main, cv2.CC_STAT_AREA])
    if main_area < min_area:
        return None
    keep = (lab == k_main)
    mx, my = float(cent[k_main][0]), float(cent[k_main][1])
    for k in range(1, n):
        if k == k_main:
            continue
        if int(st[k, cv2.CC_STAT_AREA]) >= max(400, int(0.08 * main_area)):
            if math.hypot(float(cent[k][0]) - mx, float(cent[k][1]) - my) < 150.0:
                keep |= (lab == k)
    return keep


def _inner_crop_box(mask, fallback_box):
    rr, cc = np.nonzero(mask)
    if len(rr) < 100:
        return list(fallback_box)
    r0, r1 = int(np.percentile(rr, 22)), int(np.percentile(rr, 78))
    c0, c1 = int(np.percentile(cc, 25)), int(np.percentile(cc, 75))
    if (r1 - r0) < 32 or (c1 - c0) < 32:
        return list(fallback_box)
    return [c0, r0, c1, r1]


def _embed_boxes(boxes):
    if not boxes or not hasattr(robo, 'embed_regions'):
        return None
    try:
        vecs = robo.embed_regions('cam_head', boxes, pad_ratio=0.06, mode='bbox_cls')
        if vecs is not None and len(vecs) == len(boxes):
            return np.asarray(vecs, dtype=np.float32)
    except Exception as e:
        print('embed_regions err:', repr(e)[:70])
    return None


def _proto_sim(mask, bbox):
    if PROTO[0] is None or not hasattr(robo, 'embed_regions'):
        return None
    inner = _inner_crop_box(mask, bbox)
    vecs = _embed_boxes([bbox, inner])
    if vecs is None or len(vecs) < 2:
        return None
    pf, pi = PROTO[0]
    return float(0.45 * float(np.dot(vecs[0], pf)) + 0.55 * float(np.dot(vecs[1], pi)))


def _garment_mask_legacy():
    best = None
    for p in ('clothes', 'garment', 'shirt', 'folded clothes', 'cloth'):
        try:
            s = robo.segment(p)
        except Exception as e:
            print('segment error', p, e)
            continue
        if s.found and s.box is not None and s.area_px > 2500 and box_ok(s.box):
            if best is None or (s.score or 0) > (best.score or 0):
                best = s
            if (s.score or 0) > 0.85:
                break
    if best is None and BOX0[0] is None:
        return None, 0.0
    img = robo.image('cam_head')
    if best is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in best.box]
    else:
        x0, y0, x1, y1 = [int(round(v)) for v in BOX0[0]]
    pad = 30
    R0, R1 = max(0, y0 - pad), min(480, y1 + pad + 1)
    Cc0, Cc1 = max(0, x0 - pad), min(640, x1 + pad + 1)
    roi = np.ascontiguousarray(img[R0:R1, Cc0:Cc1, ::-1])
    m = np.zeros(roi.shape[:2], np.uint8)
    rx, ry = max(1, x0 - Cc0), max(1, y0 - R0)
    rw = min(roi.shape[1] - rx - 1, x1 - x0 + 1)
    rh = min(roi.shape[0] - ry - 1, y1 - y0 + 1)
    bgm = np.zeros((1, 65), np.float64)
    fgm = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, m, (rx, ry, rw, rh), bgm, fgm, 5, cv2.GC_INIT_WITH_RECT)
        f = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    except Exception:
        f = np.zeros(roi.shape[:2], np.uint8)
        f[ry:ry + rh, rx:rx + rw] = 1
    full = np.zeros((480, 640), bool)
    full[R0:R1, Cc0:Cc1] = f > 0
    full = _clean_mask(full, min_area=1200)
    sc = float(best.score or 0.0) if best is not None else 0.0
    if BOX0[0] is None and best is not None and full is not None:
        BOX0[0] = [x0, y0, x1, y1]
        LAST_BOX[0] = [x0, y0, x1, y1]
        AREA0[0] = int(full.sum())
    return full, sc


def garment_mask(frame=None):
    if not hasattr(robo, 'detect_candidates'):
        return _garment_mask_legacy()

    is_init = (frame is None and BOX0[0] is None)
    max_area_cap = 75000 if (is_init or AREA0[0] is None) else int(1.08 * AREA0[0])
    if is_init:
        prompts = ['clothes', 'long sleeve shirt', 'shirt', 'garment', 'sweater', 'cloth']
        ws = [-0.42, 0.42, -0.46, 0.22]
        gb = {
            'min_length_m': 0.24, 'max_length_m': 0.78,
            'min_width_m': 0.14, 'max_width_m': 0.50,
            'min_aspect': 1.0, 'max_aspect': 6.0,
            'min_area_px': 4000, 'max_area_px': max_area_cap,
        }
    else:
        prompts = ['clothes', 'folded clothes', 'shirt', 'garment', 'cloth']
        cx, cy = (float(frame['c'][0]), float(frame['c'][1])) if frame is not None else (0.0, -0.16)
        ws = [cx - 0.34, cx + 0.34, cy - 0.30, cy + 0.38]
        gb = {
            'min_length_m': 0.11, 'max_length_m': 0.78,
            'min_width_m': 0.07, 'max_width_m': 0.50,
            'min_aspect': 1.0, 'max_aspect': 8.0,
            'min_area_px': 1800, 'max_area_px': max_area_cap,
        }

    cands = []
    try:
        cands = robo.detect_candidates(
            'cam_head',
            prompts=prompts,
            plane_z=ZC,
            min_score=0.10,
            workspace_xy=ws,
            geom_bounds=gb,
            exclude_robot=True,
            robot_pad_px=4.0,
            dedup_radius_m=0.04,
            early_stop_on_hit=True,
            max_candidates=6,
            return_masks=True,
        )
    except Exception as e:
        print('detect_candidates err:', repr(e)[:80])
        cands = []

    valid = []
    for c in cands:
        mk = c.get('mask')
        bb = c.get('bbox_xyxy')
        if mk is None or bb is None:
            continue
        if not is_init and not box_ok(bb):
            continue
        cm = _clean_mask(mk, min_area=3500 if is_init else 1500)
        if cm is None:
            continue
        if not is_init and AREA0[0] is not None and int(cm.sum()) > int(1.08 * AREA0[0]):
            continue
        valid.append((c, cm, bb))

    best_mask, best_sc, best_bb, best_sim = None, 0.0, None, None
    if valid:
        sims = [None] * len(valid)
        if not is_init and PROTO[0] is not None and len(valid) > 1:
            boxes_batch = []
            for _, cm, bb in valid:
                boxes_batch.append(bb)
                boxes_batch.append(_inner_crop_box(cm, bb))
            vecs = _embed_boxes(boxes_batch)
            if vecs is not None and len(vecs) == 2 * len(valid):
                pf, pi = PROTO[0]
                for i in range(len(valid)):
                    sims[i] = float(0.45 * float(np.dot(vecs[2 * i], pf)) + 0.55 * float(np.dot(vecs[2 * i + 1], pi)))
        best_rank = -1e9
        for i, (c, cm, bb) in enumerate(valid):
            sc = float(c.get('score', 0.0))
            xy = np.asarray(c.get('xy', [0.0, -0.16]), float)
            area = int(cm.sum())
            if is_init:
                d_cen = float(np.linalg.norm(xy - np.array([0.0, -0.16])))
                rank = sc + 0.35 * min(1.0, area / 18000.0) - 1.2 * d_cen
            else:
                ref_xy = frame['c'] if frame is not None else np.array([0.0, -0.16])
                d_cen = float(np.linalg.norm(xy - ref_xy))
                sim = sims[i] if sims[i] is not None else 0.0
                rank = sc + (0.8 * sim if sims[i] is not None else 0.0) - 0.8 * d_cen
            if rank > best_rank:
                best_rank = rank
                best_mask, best_sc, best_bb, best_sim = cm, sc, bb, sims[i]

        if best_mask is not None and not is_init and PROTO[0] is not None and best_sim is None and best_sc < 0.45:
            best_sim = _proto_sim(best_mask, best_bb)
            if best_sim is not None and best_sim < 0.34:
                print('mask: rejected low-score/low-sim candidate sc=%.2f sim=%.2f' % (best_sc, best_sim))
                best_mask = None

    if best_mask is None and hasattr(robo, 'segment_mask'):
        rob_m = None
        if hasattr(robo, 'robot_mask'):
            try:
                rob_m = robo.robot_mask('cam_head', pad_px=4.0, scale=0.85, between=True)
            except Exception:
                rob_m = None
        ref_box = LAST_BOX[0] or BOX0[0]
        if ref_box is not None:
            a0, b0, a1, b1 = ref_box
            sbox = [max(0, a0 - 12), max(0, b0 - 35), min(639, a1 + 12), min(479, b1 + 12)]
            pts = [[0.5 * (a0 + a1), max(10.0, 0.38 * b0 + 0.62 * b1)]]
        else:
            uv0 = world_to_pix([[0.0, -0.16, ZC]])[0]
            sbox = [150, 140, 490, 385]
            pts = [[float(uv0[0]), float(uv0[1])]]
        try:
            res = robo.segment_mask('cam_head', points=pts, point_labels=[1], box=sbox, min_score=0.08, multimask=True)
        except Exception as e:
            print('segment_mask fallback err:', repr(e)[:70])
            res = []
        fb_area_cap = int(1.05 * AREA0[0]) if (not is_init and AREA0[0] is not None) else 60000
        best_rank = -1e9
        for sc, mk in res:
            mb = np.asarray(mk, dtype=bool)
            if rob_m is not None and rob_m.shape == mb.shape:
                mb = mb & ~rob_m
            cm = _clean_mask(mb, min_area=1500)
            if cm is None:
                continue
            area = int(cm.sum())
            if area > fb_area_cap:
                continue
            rr, cc = np.nonzero(cm)
            bb = [int(cc.min()), int(rr.min()), int(cc.max()) + 1, int(rr.max()) + 1]
            if not is_init and not box_ok(bb):
                continue
            sim = _proto_sim(cm, bb) if (not is_init and PROTO[0] is not None) else None
            if sim is not None and sim < 0.36:
                continue
            rank = float(sc) + (1.0 * sim if sim is not None else 0.0)
            if rank > best_rank:
                best_rank = rank
                best_mask, best_sc, best_bb, best_sim = cm, float(sc), bb, sim
        if best_mask is not None:
            print('mask: interactive SAM3 fallback hit sc=%.2f area=%d' % (best_sc, int(best_mask.sum())))

    if best_mask is None:
        return None, 0.0

    rr, cc = np.nonzero(best_mask)
    bb = [int(cc.min()), int(rr.min()), int(cc.max()) + 1, int(rr.max()) + 1]
    LAST_BOX[0] = bb
    if is_init:
        BOX0[0] = bb
        AREA0[0] = int(best_mask.sum())
        inner = _inner_crop_box(best_mask, bb)
        vecs = _embed_boxes([bb, inner])
        if vecs is not None and len(vecs) >= 2:
            PROTO[0] = (vecs[0], vecs[1])
    sim_s = (' sim=%.2f' % best_sim) if best_sim is not None else ''
    print('mask: sam3 score %.2f area %d box %s%s' % (best_sc, int(best_mask.sum()), bb, sim_s))
    return best_mask, best_sc


def measure(frame=None):
    mask, sc = garment_mask(frame=frame)
    if mask is None or int(mask.sum()) < 1500:
        print('garment not found')
        return None
    rr, cc = np.nonzero(mask)
    P = pix_to_table(rr, cc)[:, :2]
    cells = np.unique(np.round(P / CELL).astype(int), axis=0) * CELL
    if frame is None:
        c = cells.mean(0)
        w, V = np.linalg.eigh(np.cov((cells - c).T))
        e = V[:, int(np.argmax(w))]
        if e[0] < 0:
            e = -e
        th = math.atan2(e[1], e[0])
        if abs(math.degrees(th)) > 40:
            th = 0.0
    else:
        c, th = frame['c'], frame['th']
        shift = float(np.linalg.norm(cells.mean(0) - c))
        if shift > 0.25:
            print('mask far from the garment (shift=%.3f), ignored' % shift)
            return None
    ex = np.array([math.cos(th), math.sin(th)])
    ey = np.array([-math.sin(th), math.cos(th)])
    U = (cells - c) @ ex
    W = (cells - c) @ ey
    g = dict(
        c=c, th=th, ex=ex, ey=ey, U=U, V=W,
        umin=float(U.min()), umax=float(U.max()), vmin=float(W.min()), vmax=float(W.max()),
    )
    print('garment: centre (%.3f, %.3f) yaw %.1f  u [%.3f, %.3f]  v [%.3f, %.3f]  cells %d' % (
        c[0], c[1], math.degrees(th), g['umin'], g['umax'], g['vmin'], g['vmax'], len(cells)))
    return g


def world(g, u, v):
    p = g['c'] + u * g['ex'] + v * g['ey']
    return float(p[0]), float(p[1])


def mv(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, path='line', alts=True, tag='', yaw_alts=()):
    tries = [pitch]
    if alts and pitch == 90:
        tries = [90, 75, 60]
    elif alts and pitch is not None and pitch < 90:
        tries = [pitch, max(30, pitch - 15), 45]
    yaws = [yaw] + [y for y in yaw_alts if y != yaw]
    last = None
    for yw in yaws:
        for p in tries:
            try:
                r = robo.move_to(list(xyz), arm=arm, gripper=gripper, pitch=p, yaw=yw, roll=roll, path=path)
                NSTEP[0] += r.steps_used
            except ValueError as e:
                print('  move ValueError', tag, e)
                return None
            last = r
            if r.ik_error is None:
                break
            if path == 'line':
                try:
                    r = robo.move_to(list(xyz), arm=arm, gripper=gripper, pitch=p, yaw=yw, roll=roll, path='auto')
                    NSTEP[0] += r.steps_used
                    last = r
                    if r.ik_error is None:
                        break
                except ValueError:
                    pass
        if last is not None and last.ik_error is None:
            break
    r = last
    if r is None:
        return None
    if r.reached and r.ik_error is None and not r.blocked:
        return r
    print('  %s %s -> (%.3f %.3f %.3f) reached=%s d=%.3f p/y/r=%.0f/%.0f/%.0f steps=%d%s%s' % (
        tag, arm, r.final_xyz[0], r.final_xyz[1], r.final_xyz[2], r.reached, r.dist_to_target_m,
        r.pitch, r.yaw, r.roll, r.steps_used, ' IK:' + r.ik_error[:50] if r.ik_error else '',
        ' BLOCKED' if r.blocked else ''))
    return r


def mv_both(left_xyz, right_xyz, pitch=None, yaw_l=None, yaw_r=None, roll_l=None, roll_r=None,
            gripper=0, path='line', alts=True, tag=''):
    """Synchronized dual-arm move via robo.move_both, with pitch/auto retry and sequential fallback."""
    if not hasattr(robo, 'move_both'):
        mv('left', left_xyz, pitch=pitch, yaw=yaw_l, roll=roll_l, gripper=gripper, path=path, alts=alts, tag=tag)
        mv('right', right_xyz, pitch=pitch, yaw=yaw_r, roll=roll_r, gripper=gripper, path=path, alts=alts, tag=tag)
        return None
    tries = [pitch]
    if alts and pitch == 90:
        tries = [90, 75, 60]
    elif alts and pitch is not None and pitch < 90:
        tries = [pitch, max(30, pitch - 15), 45]
    last = None
    for p in tries:
        lspec = {'xyz': list(left_xyz)}
        rspec = {'xyz': list(right_xyz)}
        if p is not None:
            lspec['pitch'] = p
            rspec['pitch'] = p
        if yaw_l is not None:
            lspec['yaw'] = yaw_l
        if yaw_r is not None:
            rspec['yaw'] = yaw_r
        if roll_l is not None:
            lspec['roll'] = roll_l
        if roll_r is not None:
            rspec['roll'] = roll_r
        try:
            r = robo.move_both(lspec, rspec, gripper=gripper, path=path)
            NSTEP[0] += int(r.get('steps_used', 0))
            last = r
            if not r.get('ik_error'):
                break
            if path == 'line':
                r = robo.move_both(lspec, rspec, gripper=gripper, path='auto')
                NSTEP[0] += int(r.get('steps_used', 0))
                last = r
                if not r.get('ik_error'):
                    break
        except Exception as e:
            print('  move_both err', tag, repr(e)[:70])
            last = None
            break
    if last is None or last.get('ik_error'):
        print('  move_both fallback to sequential:', tag, (last or {}).get('ik_error', '')[:60])
        mv('left', left_xyz, pitch=pitch, yaw=yaw_l, roll=roll_l, gripper=gripper, path=path, alts=alts, tag=tag)
        mv('right', right_xyz, pitch=pitch, yaw=yaw_r, roll=roll_r, gripper=gripper, path=path, alts=alts, tag=tag)
        return last
    if not last.get('reached') or last.get('blocked'):
        ld = (last.get('left') or {}).get('dist_to_target_m', 0)
        rd = (last.get('right') or {}).get('dist_to_target_m', 0)
        print('  %s both reached=%s d=(%.3f, %.3f) steps=%d%s' % (
            tag, last.get('reached'), ld, rd, int(last.get('steps_used', 0)),
            ' BLOCKED' if last.get('blocked') else ''))
    return last


def grip(arm, cmd):
    g = robo.set_gripper(arm, cmd)
    if g.step is not None:
        NSTEP[0] = int(g.step)
    return g


def grip_both(cmd):
    if hasattr(robo, 'set_grippers'):
        g = robo.set_grippers(cmd, cmd)
        st = (g.get('status') or {}).get('step')
        if st is not None:
            NSTEP[0] = int(st)
        else:
            NSTEP[0] += int(g.get('steps_used', 0))
        return g
    grip('left', cmd)
    return grip('right', cmd)


def home(arm):
    h = None
    for _ in range(3):
        h = robo.home(arm)
        NSTEP[0] += h.steps_used
        if not h.reached:
            print('  home %s reached=%s err=%.3f steps=%d' % (arm, h.reached, h.max_joint_error_rad, h.steps_used))
        if h.reached or h.truncated:
            return h
    return h


PARK = {'left': ([-0.30, -0.207, 0.922], 40.0), 'right': ([0.30, -0.207, 0.922], -40.0)}


def park(arm):
    st = robo.state().arm(arm)
    if st.tcp_pos[2] < 0.86:
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.88], gripper=robo.OPEN, alts=False, tag='up')
    p, yaw = PARK[arm]
    r = mv(arm, p, pitch=0.0, yaw=yaw, roll=0.0, gripper=robo.OPEN, path='auto', alts=False, tag='park')
    if r is None or r.ik_error is not None:
        mv(arm, [p[0], p[1] + 0.03, p[2] + 0.02], pitch=30.0, yaw=0.0, roll=0.0, gripper=robo.OPEN, path='auto', alts=False, tag='park2')


def park_both():
    """Park both arms simultaneously (clear of head camera, ~40 deg out so back_to_origin does not fire)."""
    if not hasattr(robo, 'move_both'):
        park('left')
        park('right')
        return
    st = robo.state()
    pl, yl = PARK['left']
    pr, yr = PARK['right']
    if st.left.tcp_pos[2] < 0.86 or st.right.tcp_pos[2] < 0.86:
        mv_both(
            [st.left.tcp_pos[0], st.left.tcp_pos[1], max(0.88, st.left.tcp_pos[2])],
            [st.right.tcp_pos[0], st.right.tcp_pos[1], max(0.88, st.right.tcp_pos[2])],
            gripper=robo.OPEN, path='line', alts=False, tag='up_both',
        )
    mv_both(pl, pr, pitch=0.0, yaw_l=yl, yaw_r=yr, roll_l=0.0, roll_r=0.0,
            gripper=robo.OPEN, path='auto', alts=False, tag='park_both')


def over():
    try:
        return bool(robo.state().truncated)
    except Exception:
        return False


# ---------------------------------------------------------------- body
def corner(g, side):
    U, V = g['U'], g['V']
    s = -1.0 if side == 'left' else 1.0
    sel = (V < g['vmin'] + 0.10) & (np.abs(U) < 0.17) & (s * U > -0.02)
    if sel.sum() < 10:
        sel = (V < g['vmin'] + 0.10) & (s * U > -0.02)
    proj = s * U[sel] - V[sel]
    k = proj > proj.max() - 0.01
    return float(U[sel][k].mean()), float(V[sel][k].mean())


def side_bottom(g, side):
    U, V = g['U'], g['V']
    sel = ((U < -0.02) if side == 'left' else (U > 0.02)) & (np.abs(U) < 0.09)
    return float(V[sel].min()) if sel.sum() > 10 else g['vmin']


def carry(sides, pts, tag, drag=False):
    """Carry held points smoothly; when both arms participate, move them in gentle synchronized lockstep."""
    if len(sides) == 2 and not drag and hasattr(robo, 'move_both'):
        prof_sync = [(0.0, 0.855, 90), (0.35, 0.895, 65), (0.75, 0.875, 50), (1.0, 0.835, 45)]
        p0L, p1L, _ = pts['left']
        p0R, p1R, _ = pts['right']
        for frac, z, pitch in prof_sync:
            qL = p0L + frac * (p1L - p0L)
            qR = p0R + frac * (p1R - p0R)
            mv_both([qL[0], qL[1], z], [qR[0], qR[1], z], pitch=pitch,
                    gripper=robo.CLOSE, path='line', tag='%s %.2f' % (tag, frac))
        return
    # Single-arm fallback
    prof = [(0.0, 0.87, 90), (0.35, 0.935, 45), (0.8, 0.895, 45), (1.0, 0.832, 45)]
    for frac, z, pitch in prof:
        for arm in sides:
            p0, p1, _ = pts[arm]
            q = p0 + frac * (p1 - p0)
            mv(arm, [q[0], q[1], z], pitch=pitch, gripper=robo.CLOSE, tag='%s %.2f' % (tag, frac))


def release(sides):
    if len(sides) == 2 and hasattr(robo, 'move_both'):
        st = robo.state()
        mv_both(
            [st.left.tcp_pos[0], st.left.tcp_pos[1], 0.805],
            [st.right.tcp_pos[0], st.right.tcp_pos[1], 0.805],
            gripper=robo.CLOSE, path='line', alts=False, tag='lower_both',
        )
        grip_both(robo.OPEN)
        st = robo.state()
        mv_both(
            [st.left.tcp_pos[0], st.left.tcp_pos[1], st.left.tcp_pos[2] + 0.085],
            [st.right.tcp_pos[0], st.right.tcp_pos[1], st.right.tcp_pos[2] + 0.085],
            gripper=robo.OPEN, path='line', alts=False, tag='up_both',
        )
        return
    for arm in sides:
        st = robo.state().arm(arm)
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.793], gripper=robo.CLOSE, alts=False, tag='lower')
    for arm in sides:
        grip(arm, robo.OPEN)
    for arm in sides:
        st = robo.state().arm(arm)
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], st.tcp_pos[2] + 0.07], gripper=robo.OPEN, alts=False, tag='up')


def hem_grasp(g, arm):
    s = -1.0 if arm == 'left' else 1.0
    th = math.degrees(g['th'])
    cu, cv = corner(g, arm)
    gu, gv = cu - s * 0.02, cv + 0.01
    yaw = wrap(th)
    return cu, cv, gu, gv, yaw


def fold_body(g, g0, sides=('left', 'right')):
    tv = g0['vmax'] - (0.045 if (len(sides) == 2 and hasattr(robo, 'move_both')) else 0.02)
    pts = {}
    for arm in sides:
        cu, cv, gu, gv, yaw = hem_grasp(g, arm)
        x, y = world(g, gu, gv)
        x2, y2 = world(g, 0.95 * gu, tv)
        pts[arm] = (np.array([x, y]), np.array([x2, y2]), yaw)
        print('hem %s: corner (u %.3f v %.3f) grasp (%.3f, %.3f) -> (%.3f, %.3f)' % (arm, cu, cv, x, y, x2, y2))
    if len(sides) == 2 and hasattr(robo, 'move_both'):
        p0L, _, yawL = pts['left']
        p0R, _, yawR = pts['right']
        grip_both(robo.OPEN)
        mv_both([p0L[0], p0L[1], 0.85], [p0R[0], p0R[1], 0.85],
                pitch=90, yaw_l=yawL, yaw_r=yawR, gripper=robo.OPEN, path='auto', tag='above hem')
        mv_both([p0L[0], p0L[1], ZG], [p0R[0], p0R[1], ZG],
                pitch=90, yaw_l=yawL, yaw_r=yawR, gripper=robo.OPEN, path='line', tag='down hem')
        grip_both(robo.CLOSE)
    else:
        for arm in sides:
            p0, _, yaw = pts[arm]
            grip(arm, robo.OPEN)
            mv(arm, [p0[0], p0[1], 0.85], pitch=90, yaw=yaw, path='auto', tag='above hem')
            mv(arm, [p0[0], p0[1], ZG], pitch=90, yaw=yaw, tag='down')
            grip(arm, robo.CLOSE)
    carry(tuple(sides), pts, 'fold')
    release(tuple(sides))


def refold_v4(g, side, mode='perp'):
    s_ = -1.0 if side == 'left' else 1.0
    th = math.degrees(g['th'])
    cu, cv = corner(g, side)
    if mode == 'diag':
        gu, gv = cu - s_ * 0.0085, cv + 0.0085
        yaw = wrap(th + (45.0 if side == 'left' else -45.0))
    else:
        gu, gv = cu - s_ * 0.02, cv + 0.008
        yaw = wrap(th + 90.0)
    x, y = world(g, gu, gv)
    x2, y2 = world(g, 0.85 * gu, g['vmax'] - 0.03)
    print('refold %s (%s): corner (u %.3f v %.3f) grasp (%.3f, %.3f) -> (%.3f, %.3f)' % (side, mode, cu, cv, x, y, x2, y2))
    p0, p1 = np.array([x, y]), np.array([x2, y2])
    grip(side, robo.OPEN)
    mv(side, [x, y, 0.85], pitch=90, yaw=yaw, path='auto', tag='above hem')
    mv(side, [x, y, ZG], pitch=90, yaw=yaw, tag='down')
    grip(side, robo.CLOSE)
    mv(side, [x, y, 0.83], gripper=robo.CLOSE, tag='lift')
    for frac, z, pitch in ((0.17, 0.86, 85), (0.33, 0.875, 80), (0.5, 0.875, 75), (0.67, 0.86, 70), (0.83, 0.835, 65), (1.0, 0.81, 60)):
        q = p0 + frac * (p1 - p0)
        mv(side, [q[0], q[1], z], pitch=pitch, yaw=0.0, roll=0.0, gripper=robo.CLOSE, tag='refold %.2f' % frac)
    mv(side, [x2, y2, 0.795], gripper=robo.CLOSE, tag='lower')
    grip(side, robo.OPEN)
    st = robo.state().arm(side)
    mv(side, [st.tcp_pos[0], st.tcp_pos[1], st.tcp_pos[2] + 0.07], gripper=robo.OPEN, tag='up')


def fold_sleeve(g, g0, side):
    arm = side
    s = -1.0 if side == 'left' else 1.0
    U, V = g['U'], g['V']
    lo = V < g0['vmax'] - 0.05
    if lo.sum() < 20:
        lo = V < 1e9
    um, uM = float(U[lo].min()), float(U[lo].max())
    sel = lo & ((U < um + 0.025) if side == 'left' else (U > uM - 0.025))
    cu, cv = float(U[sel].mean()), float(V[sel].mean())
    gu = cu - s * 0.015
    gx, gy = world(g, gu, cv)
    cands = [(-s * 0.05, g0['vmax'] - 0.10), (-s * 0.03, g0['vmax'] - 0.13), (-s * 0.01, g0['vmax'] - 0.16)]
    th_deg = math.degrees(g['th'])
    yaw = wrap(th_deg + 90.0)
    print('%s sleeve: cuff (u %.3f v %.3f) grasp (%.3f, %.3f)' % (side, cu, cv, gx, gy))
    grip(arm, robo.OPEN)
    mv(arm, [gx, gy, 0.85], pitch=90, yaw=yaw, path='auto', tag='above cuff')
    mv(arm, [gx, gy, ZG], pitch=90, yaw=yaw, tag='down')
    grip(arm, robo.CLOSE)
    mv(arm, [gx, gy, 0.845], gripper=robo.CLOSE, tag='lift')
    tx, ty = world(g, *cands[0])
    mv(arm, [(gx + tx) / 2, (gy + ty) / 2, 0.88], pitch=90, gripper=robo.CLOSE, tag='carry')
    used = None
    for k, (tu, tv) in enumerate(cands):
        tx, ty = world(g, tu, tv)
        r = mv(arm, [tx, ty, 0.82], pitch=90, gripper=robo.CLOSE, tag='over target %d' % k)
        if r is not None and r.ik_error is None:
            used = k
            break
    if used is None:
        for k, (tu, tv) in enumerate(cands + [(0.0, g0['vmax'] - 0.14)]):
            tx, ty = world(g, tu, tv)
            r = mv(arm, [tx, ty, 0.82], pitch=90, yaw=0.0, gripper=robo.CLOSE, path='auto', tag='over fallback %d' % k, yaw_alts=(wrap(th_deg),))
            if r is not None and r.ik_error is None:
                used = 'fb%d' % k
                break
    print('  %s cuff placed with target %s at (%.3f, %.3f)' % (side, used, tx, ty))
    r_lo = mv(arm, [tx, ty, 0.795], gripper=robo.CLOSE, alts=False, tag='lower')
    if r_lo is None or r_lo.ik_error is not None:
        st = robo.state().arm(arm)
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.795], gripper=robo.CLOSE, alts=True, tag='lower_cur')
    grip(arm, robo.OPEN)
    st = robo.state().arm(arm)
    mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.87], gripper=robo.OPEN, alts=False, tag='up')


def need_rise(g0):
    return (g0['vmax'] - g0['vmin'] - 0.135) / 2.0


def extents(g, vtop=None):
    if vtop is None:
        return {'left': -g['umin'], 'right': g['umax']}
    sel = g['V'] < vtop
    if sel.sum() < 20:
        return {'left': -g['umin'], 'right': g['umax']}
    return {'left': float(-g['U'][sel].min()), 'right': float(g['U'][sel].max())}


try:
    g0 = measure()
    if g0 is not None:
        need = need_rise(g0) + 0.01
        print('need fold-line rise %.3f' % need)
        cur_g = g0
        for side in ('left', 'right'):
            for attempt in range(2):
                gs = cur_g if cur_g is not None else g0
                ext = extents(gs)[side]
                if attempt > 0:
                    print('%s sleeve check: extent %.3f, steps left %d' % (side, ext, left_steps()))
                    if ext < 0.20 or left_steps() < 260:
                        break
                fold_sleeve(gs, g0, side)
                home(side)
                cur_g = measure(g0) or gs
        gb = cur_g if cur_g is not None else g0
        ext_s = extents(gb, g0['vmax'] - 0.05)
        b0 = {s: side_bottom(g0, s) for s in ('left', 'right')}
        fold_body(gb, g0)
        park_both()
        print('body fold done (dual-arm sync), steps used %d, t %.0f s' % (NSTEP[0], time.time() - T0))
        for attempt in range(2):
            gc = measure(g0)
            if gc is None:
                break
            rise = {s: side_bottom(gc, s) - b0[s] for s in ('left', 'right')}
            ext = extents(gc, g0['vmax'] - 0.05)
            print('check: rise %.3f %.3f (need %.3f), sleeves %.3f %.3f (were %.3f %.3f), steps left %d' % (
                rise['left'], rise['right'], need, ext['left'], ext['right'], ext_s['left'], ext_s['right'], left_steps()))
            out = [s for s in ('left', 'right') if ext[s] > max(0.172, ext_s[s] + 0.025) or ext[s] > 0.20]
            flat = [s for s in ('left', 'right') if rise[s] < 0.035]
            if out and left_steps() >= 110:
                side = max(out, key=lambda s: ext[s])
                fold_sleeve(gc, g0, side)
                park(side)
            elif len(flat) == 2 and left_steps() >= 115:
                print('both sides flat: synchronized dual-arm fold_body again')
                fold_body(gc, g0)
                park_both()
            elif flat and left_steps() >= 100:
                side = min(flat, key=lambda s: rise[s])
                print('%s side did not fold: fold it again' % side)
                fold_body(gc, g0, sides=(side,))
                park(side)
            else:
                break
    if not over():
        home('both')
    print('first home done, steps used %d, t %.0f s' % (NSTEP[0], time.time() - T0))
    done_sides = []
    for attempt in range(3):
        if over() or g0 is None or left_steps() < 85:
            break
        gc = measure(g0)
        if gc is None:
            break
        ext = extents(gc, g0['vmax'] - 0.05)
        rise = {s: side_bottom(gc, s) - b0[s] for s in ('left', 'right')}
        print('after home: sleeves %.3f %.3f, rise %.3f %.3f, steps left %d' % (ext['left'], ext['right'], rise['left'], rise['right'], left_steps()))
        out = [s for s in ('left', 'right') if ext[s] > max(0.172, ext_s[s] + 0.025) or ext[s] > 0.20]
        if out:
            side = max(out, key=lambda s: ext[s])
            fold_sleeve(gc, g0, side)
        elif rise['left'] < 0.035 and rise['right'] < 0.035 and left_steps() >= 115:
            fold_body(gc, g0)
        else:
            order = sorted(('left', 'right'), key=lambda s: (s in done_sides, rise[s]))
            side = order[0]
            if rise[side] < 0.035:
                fold_body(gc, g0, sides=(side,))
            else:
                refold_v4(gc, side, mode='perp' if side not in done_sides else 'diag')
            done_sides.append(side)
        home('both')
    if not over():
        home('both')
    st = robo.state()
    print('final grippers %.2f %.2f steps used %d truncated %s t %.0f s' % (st.left.gripper, st.right.gripper, NSTEP[0], st.truncated, time.time() - T0))
except BaseException as e:
    print('stopped:', repr(e)[:200], 'steps used', NSTEP[0], 't %.0f s' % (time.time() - T0))
