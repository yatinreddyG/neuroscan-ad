"""Generates the illustrated (not real) axial brain slice used on the home and login pages.
Usage: python tools/make_illustration.py > alz_app/templates/_hero_slice.svg.html"""
import math
import random

random.seed(7)
W, H, cx, cy = 480, 300, 240, 150


def blob(rx, ry, amps, n=540):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        r = 1 + sum(a * math.sin(k * t + ph) for k, a, ph in amps)
        pts.append((cx + rx * r * math.cos(t), cy + ry * r * math.sin(t)))
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z"


def amps(base, ks):
    return [(k, base * random.uniform(.5, 1.0), random.uniform(0, 6.28)) for k in ks]


skull = blob(206, 128, [(2, .012, 0)])
brain = blob(191, 115, amps(.004, [23, 31]))
gm = blob(176, 103, amps(.012, [17, 21, 26, 31]))
wm = blob(146, 82, amps(.03, [11, 14, 17, 19]))
v = lambda s: (f"M{cx-58},{cy+s*4} C{cx-25},{cy+s*26} {cx+25},{cy+s*26} {cx+56},{cy+s*6} "
               f"C{cx+22},{cy+s*12} {cx-22},{cy+s*12} {cx-58},{cy+s*4}Z")
print(f'''<svg viewBox="0 0 {W} {H}" role="img" aria-label="Illustration of an axial MRI brain slice with a heat map">
  <defs>
    <radialGradient id="hb" cx="50%" cy="50%" r="55%"><stop offset="0" stop-color="#8f979c"/><stop offset=".8" stop-color="#6d757a"/><stop offset="1" stop-color="#545b60"/></radialGradient>
    <radialGradient id="heat" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ffd166" stop-opacity=".9"/><stop offset=".35" stop-color="#ef476f" stop-opacity=".65"/><stop offset=".7" stop-color="#7b2cbf" stop-opacity=".3"/><stop offset="1" stop-color="#7b2cbf" stop-opacity="0"/></radialGradient>
    <clipPath id="bc"><path d="{brain}"/></clipPath>
    <filter id="soft"><feGaussianBlur stdDeviation="1.4"/></filter>
  </defs>
  <path d="{skull}" fill="none" stroke="#cfd6da" stroke-width="6" opacity=".8"/>
  <path d="{brain}" fill="url(#hb)"/>
  <g clip-path="url(#bc)">
    <path d="{gm}" fill="none" stroke="#3a4044" stroke-width="2.5" opacity=".55" filter="url(#soft)"/>
    <path d="{wm}" fill="#c4cacd" opacity=".6" filter="url(#soft)"/>
    <path d="{v(-1)}" fill="#1c1f22" filter="url(#soft)"/>
    <path d="{v(1)}" fill="#1c1f22" filter="url(#soft)"/>
    <path d="M{cx-195},{cy} L{cx-66},{cy} M{cx+64},{cy} L{cx+195},{cy}" stroke="#2a2f33" stroke-width="2.5"/>
    <ellipse cx="{cx+22}" cy="{cy+50}" rx="80" ry="42" fill="url(#heat)"/>
    <ellipse cx="{cx+22}" cy="{cy-50}" rx="62" ry="32" fill="url(#heat)" opacity=".65"/>
  </g>
</svg>''')
