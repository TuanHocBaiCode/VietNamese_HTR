"""VNOnDB InkML: inspect/truth extraction/stroke rasterization.
No assumption that one .inkml equals one sample. Fail loudly on unsupported traces.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import re
import numpy as np
from PIL import Image, ImageDraw


def tag(x):
    return x.tag.split('}')[-1].lower()


def find_truth(group):
    for e in group.iter():
        if tag(e) in {'tg_truth', 'truth'} and (e.text or '').strip():
            return e.text.strip()
        if tag(e) == 'annotation' and e.attrib.get('type', '').lower() in {'truth','transcription'} and (e.text or '').strip():
            return e.text.strip()
    return None


def trace_points(txt):
    # Absolute coordinate traces: 'x y, x y, ...' with optional extra channels.
    # Delta notation (!) and repeated/interpolated InkML encoding is intentionally rejected.
    points = []
    for chunk in (txt or '').strip().split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        if any(mark in chunk for mark in ('!', "'", '"')):
            raise ValueError('InkML relative/delta trace encoding requires a specialized decoder')
        parts = chunk.split()
        if len(parts) < 2:
            raise ValueError('InkML point without X Y: '+repr(chunk[:60]))
        x, y = float(parts[0]), float(parts[1]);points.append((x,y))
    return points


def extract_groups(path):
    tree = ET.parse(path)
    root = tree.getroot()
    # Select innermost truth-bearing groups to avoid duplicate crops.
    groups = []
    for el in root.iter():
        if tag(el) != 'tracegroup':
            continue
        child_with_truth = any(tag(ch) == 'tracegroup' and find_truth(ch) for ch in el)
        if child_with_truth:
            continue
        truth = find_truth(el)
        if not truth:
            continue
        traces = [trace_points(ch.text) for ch in el.iter() if tag(ch)=='trace']
        traces = [t for t in traces if t]
        if traces:
            groups.append((truth,traces))
    return groups


def rasterize(traces,height=64,pad=6,stroke=2):
    pts=[p for t in traces for p in t]
    if not pts:raise ValueError('No stroke points')
    a=np.array(pts,dtype=np.float64)
    if not np.isfinite(a).all():raise ValueError('Nonfinite coordinate')
    lo=a.min(0);hi=a.max(0)
    span=np.maximum(hi-lo,1e-6)
    scale=(height-2*pad)/max(span[1], 1.)
    width=max(2*pad+1,int(round(span[0]*scale))+2*pad)
    if width > 12000:raise ValueError('Unreasonably wide image: '+str(width))
    im=Image.new('L',(width,height),255)
    d=ImageDraw.Draw(im)
    for t in traces:
        v=[(int(round((x-lo[0])*scale+pad)),int(round((y-lo[1])*scale+pad))) for x,y in t]
        if len(v)==1:d.ellipse((v[0][0]-1,v[0][1]-1,v[0][0]+1,v[0][1]+1), fill=0)
        elif v:d.line(v,fill=0,width=stroke,joint='curve')
    return im
