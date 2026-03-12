#!/usr/bin/env python3
"""
NAMI C-UAS VTOL Drone — Mesh Generator
Configuration: Quadplane Tiltrotor (0-90° tilt)
- Von Karman ogive nose + cylindrical fuselage + Haack tail
- NACA 0015 swept tapered wings (1100mm span)
- 4 aerodynamic booms with tilt motor mounts
- Clean motor housings with detail grooves
- 2-blade propellers with pitch geometry
- V-tail empennage (35° dihedral)
- EO/IR sensor dome (hemisphere)
"""

import numpy as np
import struct
import os

OUT = os.path.expanduser("~/.gz/models/nami_cuav_vtol/meshes")
os.makedirs(OUT, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# STL WRITER
# ─────────────────────────────────────────────────────────────────────────────
def write_stl(name, verts, faces):
    verts = np.array(verts, dtype=np.float32)
    faces = np.array(faces, dtype=np.int32)
    path = os.path.join(OUT, name)
    with open(path, "wb") as f:
        hdr = f"NAMI-CUAV-1 {name}".encode()
        f.write(hdr + b"\x00" * (80 - len(hdr)))
        f.write(struct.pack("<I", len(faces)))
        for tri in faces:
            v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            e1, e2 = v1 - v0, v2 - v0
            n = np.cross(e1, e2)
            L = np.linalg.norm(n)
            n = n / L if L > 1e-12 else np.array([0, 0, 1], dtype=np.float32)
            f.write(struct.pack("<fff", *n.astype(np.float32)))
            f.write(struct.pack("<fff", *v0))
            f.write(struct.pack("<fff", *v1))
            f.write(struct.pack("<fff", *v2))
            f.write(struct.pack("<H", 0))
    print(f"  ✓ {name:30s}  {len(faces):6d} triangles")


# ─────────────────────────────────────────────────────────────────────────────
# SURFACE OF REVOLUTION  (axis = Z, outward normals)
# ─────────────────────────────────────────────────────────────────────────────
def revolve(z_prof, r_prof, n=64, cap_start=True, cap_end=True):
    m = len(z_prof)
    verts = []
    for z, r in zip(z_prof, r_prof):
        for j in range(n):
            a = 2 * np.pi * j / n
            verts.append([r * np.cos(a), r * np.sin(a), z])

    faces = []
    for i in range(m - 1):
        for j in range(n):
            jn = (j + 1) % n
            a, b = i * n + j,  i * n + jn
            c, d = (i+1)*n + j, (i+1)*n + jn
            faces.append([a, b, c])   # outward winding
            faces.append([b, d, c])

    if cap_start and r_prof[0] < 1e-4:
        tip = len(verts)
        verts.append([0, 0, z_prof[0]])
        for j in range(n):
            faces.append([tip, (j+1) % n, j])

    if cap_end and r_prof[-1] < 1e-4:
        tail = len(verts)
        verts.append([0, 0, z_prof[-1]])
        base = (m - 1) * n
        for j in range(n):
            faces.append([tail, base + j, base + (j+1) % n])

    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


# ─────────────────────────────────────────────────────────────────────────────
# 1. FUSELAGE — Von Karman nose + cylinder + Haack tail  (axis = Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_fuselage():
    L, R     = 0.90, 0.062   # total length, max radius
    Ln, Lt   = 0.30, 0.26    # nose length, tail length
    Lb       = L - Ln - Lt   # body length
    N        = 48

    z, r = [0.0], [0.0]      # pointed nose tip

    # Von Karman ogive
    for i in range(1, N + 1):
        t  = i / N
        th = np.arccos(1 - 2 * t)
        rn = R / np.sqrt(np.pi) * np.sqrt(th - np.sin(2 * th) / 2)
        z.append(t * Ln);  r.append(rn)

    # Cylindrical body
    for i in range(1, N + 1):
        z.append(Ln + i * Lb / N);  r.append(R)

    # Haack series tail taper
    for i in range(1, N + 1):
        t = i / N
        z.append(Ln + Lb + t * Lt)
        r.append(R * (1 - t ** 1.45) + 0.006 * (1 - t))

    z.append(L);  r.append(0.004)   # tiny tail point

    verts, faces = revolve(z, r, n=80)
    write_stl("fuselage.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 2. WING — NACA 0015, tapered + swept  (one panel, Y = span direction)
# ─────────────────────────────────────────────────────────────────────────────
def naca0015(x):
    t = 0.15
    x = np.clip(x, 0, 1)
    return 5*t*(0.2969*np.sqrt(x+1e-9) - 0.1260*x - 0.3516*x**2
                + 0.2843*x**3 - 0.1015*x**4)


def make_wing():
    half_span   = 0.52
    root_chord  = 0.22
    tip_chord   = 0.12
    sweep       = 0.07      # LE sweep at tip (m)
    nc, ns      = 28, 36    # chord / span divisions

    verts = []
    ppspan = (nc + 1) * 2

    for i in range(ns + 1):
        st    = i / ns
        y     = st * half_span
        chord = root_chord + (tip_chord - root_chord) * st
        x_le  = sweep * st

        for j in range(nc + 1):
            ct  = j / nc
            x   = x_le + ct * chord - root_chord * 0.30
            th  = naca0015(ct) * chord
            verts.append([x,  y,  th])          # upper
            verts.append([x,  y, -th * 0.82])   # lower

    faces = []

    def quad(a, b, c, d, flip=False):
        if not flip:
            faces.extend([[a, b, c], [b, d, c]])
        else:
            faces.extend([[a, c, b], [b, c, d]])

    for i in range(ns):
        for j in range(nc):
            u00 = i*ppspan + j*2;   u01 = u00 + 2
            u10 = (i+1)*ppspan + j*2; u11 = u10 + 2
            l00, l01, l10, l11 = u00+1, u01+1, u10+1, u11+1
            quad(u00, u01, u10, u11)             # upper surface
            quad(l00, l01, l10, l11, flip=True)  # lower surface (flipped)

        # span-wise LE closure
        u0 = i*ppspan;       l0 = u0+1
        u1 = (i+1)*ppspan;   l1 = u1+1
        faces.extend([[u0, l0, u1], [u1, l0, l1]])
        # span-wise TE closure
        u0 = i*ppspan + nc*2;       l0 = u0+1
        u1 = (i+1)*ppspan + nc*2;   l1 = u1+1
        faces.extend([[u0, u1, l0], [l0, u1, l1]])

    # Root cap (y=0 face)
    for j in range(nc):
        u = j*2; l = u+1; un = (j+1)*2; ln = un+1
        faces.extend([[u, l, un], [un, l, ln]])

    # Tip cap
    tb = ns * ppspan
    for j in range(nc):
        u = tb+j*2; l = u+1; un = tb+(j+1)*2; ln = un+1
        faces.extend([[u, un, l], [l, un, ln]])

    write_stl("wing.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 3. BOOM — smooth tapered arm  (axis = Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_boom():
    L, R0, R1 = 0.30, 0.017, 0.011
    N = 24
    z = [i / N * L for i in range(N + 1)]
    r = [R0 + (R1 - R0) * (i / N) for i in range(N + 1)]
    # Smooth cosine taper
    r = [R0 + (R1 - R0) * (1 - np.cos(np.pi * i / N)) / 2 for i in range(N + 1)]

    verts, faces = revolve(z, r, n=36, cap_start=True, cap_end=True)
    write_stl("boom.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 4. TILT ARM — motor pivot bracket  (axis = Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_tilt_arm():
    pts = [
        (0.000, 0.000),
        (0.004, 0.022),  # lower flange
        (0.010, 0.019),
        (0.010, 0.019),
        (0.060, 0.019),
        (0.066, 0.022),  # upper flange
        (0.070, 0.000),
    ]
    z = [p[0] for p in pts]
    r = [p[1] for p in pts]
    verts, faces = revolve(z, r, n=36)
    write_stl("tilt_arm.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 5. MOTOR HOUSING — clean can with detail grooves  (axis = Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_motor_housing():
    pts = [
        (0.000, 0.000),
        (0.004, 0.036),   # bottom face
        (0.009, 0.033),   # lower groove
        (0.013, 0.036),
        (0.046, 0.036),
        (0.050, 0.033),   # upper groove
        (0.054, 0.036),   # top face
        (0.058, 0.000),
    ]
    z = [p[0] for p in pts]
    r = [p[1] for p in pts]
    verts, faces = revolve(z, r, n=56)
    write_stl("motor_housing.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 6. PROPELLER — 2-blade with pitch, elliptic thickness  (spin axis = Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_propeller():
    prop_r  = 0.127
    hub_r   = 0.022
    n_blades= 2
    nr, nc  = 22, 20

    def chord_fn(rt):   return 0.038 * np.sin(np.pi * rt ** 0.65)
    def pitch_fn(rt):   return np.radians(32 * (1 - 0.45 * rt))
    def thick_fn(rt):   return 0.007 * (1 - 0.55 * rt) + 0.0015

    all_verts, all_faces = [], []
    base_idx = 0

    for b in range(n_blades):
        bangle = b * np.pi
        bverts = []

        for i in range(nr + 1):
            rt   = i / nr
            r    = hub_r + rt * (prop_r - hub_r)
            c    = chord_fn(rt)
            p    = pitch_fn(rt)
            th   = thick_fn(rt)
            # blade direction
            bx   = np.cos(bangle);  by = np.sin(bangle)
            tx   = -np.sin(bangle); ty = np.cos(bangle)

            for j in range(nc + 1):
                ct   = j / nc
                off  = (ct - 0.28) * c        # chord offset (25% LE)
                yt   = th * np.sqrt(max(0, 1 - (2*ct-1)**2))
                pz   = np.sin(p) * off * 0.6
                bverts.append([r*bx + off*tx, r*by + off*ty,  pz + yt])
                bverts.append([r*bx + off*tx, r*by + off*ty,  pz - yt*0.65])

        ppspan = (nc + 1) * 2
        bfaces = []

        for i in range(nr):
            for j in range(nc):
                u00 = i*ppspan + j*2;   u01 = u00+2
                u10 = (i+1)*ppspan+j*2; u11 = u10+2
                l00,l01,l10,l11 = u00+1,u01+1,u10+1,u11+1
                bfaces.extend([[u00,u01,u10],[u01,u11,u10]])
                bfaces.extend([[l00,l10,l01],[l01,l10,l11]])
            # LE / TE closures
            u0=i*ppspan; l0=u0+1; u1=(i+1)*ppspan; l1=u1+1
            bfaces.extend([[u0,l0,u1],[u1,l0,l1]])
            u0=i*ppspan+nc*2; l0=u0+1; u1=(i+1)*ppspan+nc*2; l1=u1+1
            bfaces.extend([[u0,u1,l0],[l0,u1,l1]])
        # tip
        tb = nr * ppspan
        for j in range(nc):
            u=tb+j*2; l=u+1; un=tb+(j+1)*2; ln=un+1
            bfaces.extend([[u,un,l],[l,un,ln]])
        # root
        for j in range(nc):
            u=j*2; l=u+1; un=(j+1)*2; ln=un+1
            bfaces.extend([[u,l,un],[un,l,ln]])

        all_verts.extend(bverts)
        for f in bfaces:
            all_faces.append([f[0]+base_idx, f[1]+base_idx, f[2]+base_idx])
        base_idx += len(bverts)

    # Hub
    hub_pts = [(0.000,0.000),(0.004,0.024),(0.009,0.022),
               (0.013,0.022),(0.018,0.024),(0.022,0.000)]
    hz = [p[0] for p in hub_pts]
    hr = [p[1] for p in hub_pts]
    hv, hf = revolve(hz, hr, n=40)
    offset = len(all_verts)
    all_verts.extend(hv.tolist())
    for f in hf:
        all_faces.append([int(f[0])+offset, int(f[1])+offset, int(f[2])+offset])

    write_stl("propeller.stl", all_verts, all_faces)


# ─────────────────────────────────────────────────────────────────────────────
# 7. V-TAIL PANEL — NACA 0012, 35° dihedral applied in SDF  (axis = Y = span)
# ─────────────────────────────────────────────────────────────────────────────
def make_vtail():
    half_span  = 0.18
    root_chord = 0.17
    tip_chord  = 0.10
    sweep      = 0.055
    nc, ns     = 20, 18

    def naca0012(x):
        t = 0.12
        x = np.clip(x, 0, 1)
        return 5*t*(0.2969*np.sqrt(x+1e-9) - 0.1260*x
                    - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)

    verts = []
    ppspan = (nc + 1) * 2

    for i in range(ns + 1):
        st    = i / ns
        y     = st * half_span
        chord = root_chord + (tip_chord - root_chord) * st
        x_le  = sweep * st
        for j in range(nc + 1):
            ct  = j / nc
            x   = x_le + ct * chord - root_chord * 0.28
            th  = naca0012(ct) * chord
            verts.append([x, y,  th])
            verts.append([x, y, -th * 0.80])

    faces = []
    for i in range(ns):
        for j in range(nc):
            u00=i*ppspan+j*2; u01=u00+2
            u10=(i+1)*ppspan+j*2; u11=u10+2
            l00,l01,l10,l11=u00+1,u01+1,u10+1,u11+1
            faces.extend([[u00,u01,u10],[u01,u11,u10]])
            faces.extend([[l00,l10,l01],[l01,l10,l11]])
        u0=i*ppspan; l0=u0+1; u1=(i+1)*ppspan; l1=u1+1
        faces.extend([[u0,l0,u1],[u1,l0,l1]])
        u0=i*ppspan+nc*2; l0=u0+1; u1=(i+1)*ppspan+nc*2; l1=u1+1
        faces.extend([[u0,u1,l0],[l0,u1,l1]])

    tb = ns * ppspan
    for j in range(nc):
        u=tb+j*2; l=u+1; un=tb+(j+1)*2; ln=un+1
        faces.extend([[u,un,l],[l,un,ln]])
    for j in range(nc):
        u=j*2; l=u+1; un=(j+1)*2; ln=un+1
        faces.extend([[u,l,un],[un,l,ln]])

    write_stl("vtail.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 8. SENSOR DOME — EO/IR hemisphere  (opens toward -Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_sensor_dome():
    R  = 0.040
    nl = 28
    z  = [R * np.sin(i / nl * np.pi / 2) for i in range(nl + 1)]
    r  = [R * np.cos(i / nl * np.pi / 2) for i in range(nl + 1)]
    # Flip so dome opens downward
    z  = [-zi for zi in z]
    verts, faces = revolve(z, r, n=64, cap_start=False, cap_end=True)
    write_stl("sensor_dome.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# 9. LANDING GEAR LEG — slim tapered strut  (axis = Z)
# ─────────────────────────────────────────────────────────────────────────────
def make_landing_gear():
    pts = [
        (0.000, 0.000),
        (0.004, 0.009),
        (0.100, 0.007),
        (0.120, 0.009),
        (0.130, 0.000),
    ]
    z = [p[0] for p in pts]
    r = [p[1] for p in pts]
    verts, faces = revolve(z, r, n=20)
    write_stl("landing_gear.stl", verts, faces)


# ─────────────────────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════╗")
    print("║  NAMI C-UAS VTOL — Mesh Generator        ║")
    print("╚══════════════════════════════════════════╝\n")
    make_fuselage()
    make_wing()
    make_boom()
    make_tilt_arm()
    make_motor_housing()
    make_propeller()
    make_vtail()
    make_sensor_dome()
    make_landing_gear()
    print(f"\n  All meshes → {OUT}")
    print("  Run: gz sim ~/.gz/models/nami_cuav_vtol/model.sdf\n")
