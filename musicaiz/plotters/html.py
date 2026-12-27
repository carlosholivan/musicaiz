"""Self-contained HTML views of a piece, with its segments and harmony."""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, List, Optional, Tuple

from musicaiz.io import musicxml
from musicaiz.io.score_data import ScoreData, key_signature

if TYPE_CHECKING:
    from musicaiz.features import Segmentation
    from musicaiz.harmony.analysis import ChordLabel
    from musicaiz.loaders import Musa

MAX_COLORS = 8


def key_prefix(key: str) -> str:
    """The usual short name of a key: Ab major -> Ab, F minor -> f."""
    tonic, mode = key.split()
    return tonic if mode == "major" else tonic[0].lower() + tonic[1:]


def _page(template: str, title: str, data: dict, body: str = "") -> str:
    # "<" is escaped so that no text of the file can close the script tag
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    page = template.replace("%TITLE%", html.escape(title)).replace("%STYLE%", _STYLE)
    return page.replace("%BODY%", body).replace("%DATA%", payload)


def _title(musa: Musa) -> str:
    return Path(musa.file).stem if musa.file else "Untitled"


def _table(segments: Optional[Segmentation], harmony: Optional[List[ChordLabel]]) -> str:
    out = []
    if segments is not None:
        rows = "".join(
            f"<tr><td>{s.label}</td><td>{s.start_bar + 1}</td><td>{s.end_bar + 1}</td>"
            f"<td>{s.start_sec:.2f}</td><td>{s.end_sec:.2f}</td></tr>"
            for level in segments.levels().values() for s in level
        )
        out.append(
            "<details><summary>Segments as a table</summary><table><tr><th>Segment</th><th>First bar</th>"
            f"<th>Last bar</th><th>Start (s)</th><th>End (s)</th></tr>{rows}</table></details>"
        )
    if harmony:
        rows = "".join(
            f"<tr><td>{c.bar + 1}</td><td>{c.start_sec:.2f}</td><td>{html.escape(c.key)}</td>"
            f"<td>{html.escape(c.numeral)}</td></tr>" for c in harmony
        )
        out.append(
            "<details><summary>Chords as a table</summary><table><tr><th>Bar</th><th>Start (s)</th>"
            f"<th>Key</th><th>Chord</th></tr>{rows}</table></details>"
        )
    return "".join(out)


def pianoroll_html(
    musa: Musa,
    segments: Optional[Segmentation] = None,
    harmony: Optional[List[ChordLabel]] = None,
    title: Optional[str] = None,
) -> str:
    """
    Draws an interactive pianoroll that needs no other file nor connection.

    Parameters
    ----------

    musa: Musa
        The piece.

    segments: Optional[Segmentation]
        Sections, phrases and motifs to show over the notes.

    harmony: Optional[List[ChordLabel]]
        Keys and chords to show under the notes.

    title: Optional[str]
        By default, the name of the file.

    Returns
    -------

    page: str
        The HTML page.
    """
    tracks = [
        {"name": i.name or f"Track {k + 1}", "drums": bool(i.is_drum)}
        for k, i in enumerate(musa.instruments)
    ] or [{"name": "Track 1", "drums": False}]
    data = {
        "tpq": musa.resolution,
        "tracks": tracks,
        "notes": [
            [n.start_ticks, n.end_ticks, n.pitch, n.instrument_idx or 0, n.velocity, n.pitch_name,
             round(n.start_sec, 3), n.bar_idx or 0]
            for n in musa.notes
        ],
        "bars": [b.start_ticks for b in musa.bars],
        "beats": [b.start_ticks for b in musa.beats],
        "end": musa.bars[-1].end_ticks if musa.bars else 1,
        "lanes": [
            {"name": f"{level.capitalize()}s",
             "items": [[s.start_tick, s.end_tick, s.label, s.index + 1, s.start_bar, s.end_bar] for s in items]}
            for level, items in (segments.levels().items() if segments is not None else ())
        ],
        "harmony": [
            [c.start_tick, c.end_tick, c.numeral, key_prefix(c.key), c.key, c.bar] for c in harmony or ()
        ],
    }
    title = title or _title(musa)
    return _page(_PIANOROLL, title, data, _table(segments, harmony))


def _notes(score: ScoreData) -> List[List[Tuple[int, int, int]]]:
    """Start, end and pitch of the notes of each track that has some."""
    return [sorted((n.start, n.end, n.pitch) for n in track.notes) for track in score.tracks if track.notes]


def _load_tree(file: Path):
    """The engraving of a file, as a MusicXML tree."""
    from musicaiz.io import KERN_EXTENSIONS, MEI_EXTENSIONS
    from musicaiz.io.kern import load_kern_tree
    from musicaiz.io.mei import load_mei_tree

    extension = Path(file).suffix.lower()
    if extension in KERN_EXTENSIONS:
        return load_kern_tree(file)
    return load_mei_tree(file) if extension in MEI_EXTENSIONS else musicxml.load_tree(file)


def annotated_musicxml(
    musa: Musa,
    segments: Optional[Segmentation] = None,
    harmony: Optional[List[ChordLabel]] = None,
    title: Optional[str] = None,
    all_tempos: bool = True,
):
    """
    The score as a MusicXML tree, with its segments and chords written on it.

    A piece that was loaded from MusicXML keeps its original engraving, unless its notes have changed. Without
    ``all_tempos``, a performance with a tempo in each beat only gets the usual one, because the numbers would cover
    the notes.
    """
    score = musa.to_score()
    if not score.key_signatures and any(not n.is_drum for n in musa.notes):
        score.key_signatures = [(0, *key_signature(musa.key()))]
    original = musa.file is not None and musa._is_engraved(musa.file) and not musa.is_quantized
    if original and Path(musa.file).exists():
        root = _load_tree(musa.file)
        original = _notes(musicxml.parse_musicxml(root).rescale(score.resolution)) == _notes(score)
    else:
        original = False
    if not original:
        if not all_tempos and len(score.tempos) > max(len(musa.bars), 1):
            score.tempos = [(0, float(round(median(bpm for _, bpm in score.tempos))))]
        root = musicxml.build_musicxml(score, title or _title(musa))
    bars = [b.start_ticks for b in musa.bars]

    def mark(tick: int, bar: int, text: str, kind: str):
        return musicxml.Mark(bar, tick - bars[bar], text, kind)

    marks = []
    if segments is not None:
        kinds = {"section": "rehearsal", "phrase": "words", "motif": "words"}
        # the longest level goes last, so it is written outside the others
        for level, items in reversed(list(segments.levels().items())):
            prefix = {"section": "S", "phrase": "P", "motif": "m"}[level]
            marks += [mark(s.start_tick, s.start_bar, f"{prefix}{s.index + 1}", kinds[level]) for s in items]
    key = None
    for c in harmony or ():
        text = c.numeral if c.key == key else f"{key_prefix(c.key)}: {c.numeral}"
        key = c.key
        marks.append(mark(c.start_tick, c.bar, text, "below"))
    musicxml.annotate(root, marks, score.resolution, score.pickup if original else 0)
    return root


def score_svg(
    musa: Musa,
    segments: Optional[Segmentation] = None,
    harmony: Optional[List[ChordLabel]] = None,
    title: Optional[str] = None,
    bars: Optional[Tuple[int, int]] = None,
) -> List[str]:
    """
    Engraves the score, one SVG per page. Only very long pieces need several.

    ``bars`` are the first and the last bar to engrave, counting from 1.
    """
    try:
        import verovio
    except ImportError as error:
        raise ImportError("Engraving scores needs verovio: pip install musicaiz[score]") from error
    first, last = bars or (1, len(musa.bars))
    if not 1 <= first <= last or first > len(musa.bars):
        raise ValueError(f"The bars {first} to {last} are not valid: the piece has {len(musa.bars)}.")
    # verovio only sets the folder of its fonts in the thread that imports it
    verovio.setDefaultResourcePath(str(Path(verovio.__file__).parent / "data"))
    toolkit = verovio.toolkit()
    toolkit.setOptions({
        "pageWidth": 2400, "pageHeight": 60000, "scale": 40, "adjustPageHeight": True,
        "header": "none", "footer": "none", "breaks": "auto", "svgViewBox": True,
    })
    if bars is not None:
        toolkit.select({"measureRange": f"{first}-{min(last, len(musa.bars))}"})
    if not toolkit.loadData(musicxml.to_string(annotated_musicxml(musa, segments, harmony, title, all_tempos=False))):
        raise ValueError("The score could not be engraved.")
    shaded = {
        bar: s.label for s in (segments.phrases[::2] if segments is not None else ())
        for bar in range(s.start_bar, s.end_bar + 1)
    }
    pages, bar = [], first - 1
    for page in range(toolkit.getPageCount()):
        root = ET.fromstring(toolkit.renderToSVG(page + 1))
        for measure in root.iter(f"{_SVG}g"):
            if measure.get("class", "").split()[:1] == ["measure"]:
                if bar in shaded:
                    _shade(measure, shaded[bar])
                bar += 1
        pages.append(ET.tostring(root, encoding="unicode"))
    return pages


_SVG = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", _SVG[1:-1])
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def _shade(measure: ET.Element, label: str) -> None:
    """Colors the background of a measure."""
    x, y = [], []
    for staff in measure.findall(f"{_SVG}g"):
        if staff.get("class", "").split()[:1] == ["staff"]:
            for line in staff.findall(f"{_SVG}path"):
                numbers = [float(n) for n in re.findall(r"-?[0-9.]+", line.get("d", ""))]
                x += numbers[::2]
                y += numbers[1::2]
    if not x:
        return
    rect = ET.Element(
        f"{_SVG}rect", x=f"{min(x):g}", y=f"{min(y) - 180:g}", width=f"{max(x) - min(x):g}",
        height=f"{max(y) - min(y) + 360:g}", fill="#257de0", stroke="none",
    )
    rect.set("fill-opacity", "0.09")
    ET.SubElement(rect, f"{_SVG}title").text = label
    measure.insert(0, rect)


def score_html(
    musa: Musa,
    segments: Optional[Segmentation] = None,
    harmony: Optional[List[ChordLabel]] = None,
    title: Optional[str] = None,
    bars: Optional[Tuple[int, int]] = None,
) -> str:
    """Engraves the score in an HTML page. Needs ``pip install musicaiz[score]``."""
    title = title or _title(musa)
    pages = score_svg(musa, segments, harmony, title, bars)
    legend = '<p class="hint">S: section, P: phrase, m: motif. Shaded bars alternate with each phrase.</p>' \
        if segments is not None else ""
    body = f'{legend}<div class="score">{"".join(pages)}</div>' + _table(segments, harmony)
    return _page(_SCORE, title, {}, body)


_STYLE = """
:root{color-scheme:light;--surface:#fff;--raised:#f6f6f6;--ink:#191919;--ink2:#666;--grid:#e6e6e6;--bar:#c9c9c9;
--row:#f4f4f4;--segA:#e3e3e3;--segB:#f1f1f1;--focus:#257de022;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;--other:#8a8a8a}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--surface:#191919;--raised:#242424;--ink:#efefef;--ink2:#9c9c9c;
--grid:#2b2b2b;--bar:#4a4a4a;--row:#1f1f1f;--segA:#3a3a3a;--segB:#2a2a2a;--focus:#338ced2e;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--other:#8a8a8a}}
*{box-sizing:border-box}
body{margin:0;padding:20px;background:var(--surface);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
h1{font-size:20px;margin:0 0 12px;overflow-wrap:anywhere}
.hint{color:var(--ink2);margin:0 0 12px}
.controls{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin-bottom:12px}
.controls button{font:inherit;color:inherit;background:var(--raised);border:1px solid var(--bar);border-radius:6px;padding:3px 10px;cursor:pointer}
.controls label{display:inline-flex;gap:6px;align-items:center;cursor:pointer}
.swatch{width:10px;height:10px;border-radius:2px;display:inline-block}
details{margin-top:14px}summary{cursor:pointer}
table{border-collapse:collapse;margin-top:8px;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:3px 16px 3px 0;border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:500}
"""

_PIANOROLL = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%TITLE%</title><style>%STYLE%
#view{position:relative;overflow-x:auto;overflow-y:hidden;border:1px solid var(--grid);border-radius:6px}
#view canvas{position:sticky;left:0;display:block}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);padding:6px 9px;border-radius:6px;font-size:12px;display:none;z-index:2;white-space:pre-line}
</style></head><body><h1>%TITLE%</h1>
<div class="controls" id="controls"><button id="out" aria-label="Zoom out">−</button><button id="in" aria-label="Zoom in">+</button><button id="fit">Fit</button></div>
<div id="view" tabindex="0" role="img" aria-label="Pianoroll of %TITLE%"><canvas></canvas><div id="space"></div></div>
<div id="tip"></div>%BODY%
<script id="data" type="application/json">%DATA%</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),$=i=>document.getElementById(i);
const view=$('view'),canvas=view.querySelector('canvas'),ctx=canvas.getContext('2d'),tip=$('tip');
const LEFT=66,LANE=22,RULER=20,hidden=new Set();
let lo=127,hi=0;for(const n of D.notes){lo=Math.min(lo,n[2]);hi=Math.max(hi,n[2])}
if(lo>hi){lo=60;hi=72}lo=Math.max(0,lo-2);hi=Math.min(127,hi+2);
const rowH=Math.max(5,Math.min(12,Math.round(460/(hi-lo+1)))),top0=RULER+D.lanes.length*LANE+(D.lanes.length?6:0),
rollH=(hi-lo+1)*rowH,harmonyY=top0+rollH+6,H=harmonyY+(D.harmony.length?LANE*2:0);
let scale=1,focus=null,width=0,colors={};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function readColors(){for(const c of ['surface','raised','ink','ink2','grid','bar','row','segA','segB','focus','other'])colors[c]=css('--'+c);
colors.tracks=D.tracks.map((t,i)=>i<8?css('--s'+(i+1)):colors.other)}
const fitScale=()=>(view.clientWidth-LEFT-2)/D.end;
const X=t=>LEFT+t*scale-view.scrollLeft;
function resize(){width=view.clientWidth;const r=devicePixelRatio||1;canvas.width=width*r;canvas.height=H*r;canvas.style.width=width+'px';canvas.style.height=H+'px';
ctx.setTransform(r,0,0,r,0,0);layout()}
function layout(){$('space').style.width=Math.max(width-2,LEFT+D.end*scale)+'px';$('space').style.height='1px';$('space').style.marginTop='-1px';draw()}
function text(s,x,y,w,c){ctx.fillStyle=c;if(ctx.measureText(s).width<=w){ctx.fillText(s,x,y);return true}return false}
function draw(){if(width<=LEFT||scale<=0)return;const c=ctx;c.clearRect(0,0,width,H);c.font='12px system-ui,sans-serif';c.textBaseline='middle';
const a=view.scrollLeft/scale,b=a+(width-LEFT)/scale;
for(let p=lo;p<=hi;p++)if([1,3,6,8,10].includes(p%12)){c.fillStyle=colors.row;c.fillRect(LEFT,top0+(hi-p)*rowH,width,rowH)}
const beatPx=D.beats.length>1?(D.end/D.beats.length)*scale:0;
if(beatPx>9){c.fillStyle=colors.grid;for(const t of D.beats)if(t>=a&&t<=b)c.fillRect(X(t),top0,1,rollH)}
const barPx=D.end/Math.max(1,D.bars.length)*scale;let every=1;while(barPx*every<34)every*=every===1?4:2;
D.bars.forEach((t,i)=>{if(t<a-1||t>b)return;const m=i%every===0;if(barPx>5||m){c.fillStyle=colors.bar;c.fillRect(X(t),top0,1,rollH)}
if(m){c.fillStyle=colors.ink2;c.fillText(i+1,X(t)+3,RULER/2)}});
if(focus){c.fillStyle=colors.focus;c.fillRect(X(focus[0]),top0,(focus[1]-focus[0])*scale,rollH)}
for(const n of D.notes){if(n[1]<a||n[0]>b||hidden.has(n[3]))continue;const w=Math.max(1.5,(n[1]-n[0])*scale-1);
c.fillStyle=colors.tracks[n[3]]||colors.other;c.globalAlpha=.45+.55*n[4]/127;c.beginPath();c.roundRect(X(n[0]),top0+(hi-n[2])*rowH+.5,w,rowH-1,Math.min(2,w/2));c.fill()}
c.globalAlpha=1;
D.lanes.forEach((l,k)=>{const y=RULER+k*LANE;for(const s of l.items){if(s[1]<a||s[0]>b)continue;const x=X(s[0]),w=(s[1]-s[0])*scale;
c.fillStyle=s[3]%2?colors.segA:colors.segB;c.fillRect(x,y,Math.max(1,w-2),LANE-3);
const lx=Math.max(x,LEFT)+5,room=x+w-lx-6;text(s[2],lx,y+LANE/2-1,room,colors.ink)||text(String(s[3]),lx-1,y+LANE/2-1,room,colors.ink)}});
if(D.harmony.length){let key=null,free=-1e9;D.harmony.forEach((h,i)=>{const x=X(h[0]),w=(h[1]-h[0])*scale;
if(h[3]!==key){key=h[3];let j=i;while(j+1<D.harmony.length&&D.harmony[j+1][3]===key)j++;const e=X(D.harmony[j][1]);
if(e>LEFT&&x<width){c.fillStyle=colors.segA;c.fillRect(x,harmonyY,Math.max(1,e-x-2),LANE-3);const lx=Math.max(x,LEFT)+5;
text(h[4],lx,harmonyY+LANE/2-1,e-lx-6,colors.ink)||text(h[3],lx-2,harmonyY+LANE/2-1,e-lx-2,colors.ink)}}
if(h[1]<a||h[0]>b)return;c.fillStyle=colors.bar;c.fillRect(x,harmonyY+LANE,1,LANE-3);
const lx=Math.max(x,LEFT)+4;if(lx>free&&text(h[2],lx,harmonyY+LANE*1.5-1,x+w-lx-2,colors.ink))free=lx})}
c.fillStyle=colors.surface;c.fillRect(0,0,LEFT,H);c.fillStyle=colors.ink2;
c.fillText('Bar',8,RULER/2);D.lanes.forEach((l,k)=>c.fillText(l.name,8,RULER+k*LANE+LANE/2-1));
for(let p=lo;p<=hi;p++)if(p%12===0){c.fillText('C'+(p/12-1),LEFT-26,top0+(hi-p+.5)*rowH)}
if(D.harmony.length){c.fillText('Key',8,harmonyY+LANE/2-1);c.fillText('Chord',8,harmonyY+LANE*1.5-1)}
c.fillStyle=colors.bar;c.fillRect(LEFT-1,top0,1,rollH)}
function zoom(f,at){at=at??width/2;const t=(at-LEFT+view.scrollLeft)/scale;scale=Math.max(fitScale(),Math.min(4*96/D.tpq,scale*f));layout();view.scrollLeft=t*scale+LEFT-at;draw()}
$('in').onclick=()=>zoom(1.5);$('out').onclick=()=>zoom(1/1.5);$('fit').onclick=()=>{scale=fitScale();view.scrollLeft=0;layout()};
view.addEventListener('scroll',draw);
view.addEventListener('wheel',e=>{if(e.ctrlKey||e.metaKey){e.preventDefault();zoom(Math.exp(-e.deltaY/200),e.clientX-view.getBoundingClientRect().left)}},{passive:false});
function hit(x,y){if(x<LEFT)return;const t=(x-LEFT+view.scrollLeft)/scale,pad=3/scale;
if(y>=RULER&&y<RULER+D.lanes.length*LANE){const s=D.lanes[Math.floor((y-RULER)/LANE)].items.find(s=>t>=s[0]&&t<s[1]);
return s&&{seg:s,text:s[2]+'\\nBars '+(s[4]+1)+' to '+(s[5]+1)}}
if(D.harmony.length&&y>=harmonyY){const h=D.harmony.find(h=>t>=h[0]&&t<h[1]);return h&&{seg:h,text:h[2]+' in '+h[4]+'\\nBar '+(h[5]+1)}}
const p=hi-Math.floor((y-top0)/rowH);const n=D.notes.find(n=>n[2]===p&&t>=n[0]-pad&&t<=n[1]+pad&&!hidden.has(n[3]));
return n&&{text:n[5]+'  '+D.tracks[n[3]].name+'\\nBar '+(n[7]+1)+', '+n[6].toFixed(2)+' s\\nVelocity '+n[4]}}
view.addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect(),h=hit(e.clientX-r.left,e.clientY-r.top),f=h&&h.seg||null;
if(f!==focus){focus=f;draw()}if(!h){tip.style.display='none';return}tip.textContent=h.text;tip.style.display='block';
tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(e.clientY+14,innerHeight-tip.offsetHeight-8)+'px'});
view.addEventListener('pointerleave',()=>{tip.style.display='none';if(focus){focus=null;draw()}});
if(D.tracks.length>1)D.tracks.forEach((t,i)=>{const l=document.createElement('label'),b=document.createElement('input'),s=document.createElement('span');
b.type='checkbox';b.checked=true;b.onchange=()=>{b.checked?hidden.delete(i):hidden.add(i);draw()};s.className='swatch';s.style.background=i<8?'var(--s'+(i+1)+')':'var(--other)';
l.append(b,s,document.createTextNode(t.name));$('controls').append(l)});
readColors();matchMedia('(prefers-color-scheme:dark)').addEventListener('change',()=>{readColors();draw()});
width=view.clientWidth;scale=Math.max(fitScale(),Math.min(24,(width-LEFT)/16/(D.end/Math.max(1,D.bars.length))*1)*1);resize();
new ResizeObserver(()=>{scale=Math.max(scale,fitScale());resize()}).observe(view);
</script></body></html>
"""

_SCORE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%TITLE%</title><style>%STYLE%
.score{background:#fff;color:#191919;border-radius:6px;padding:8px}
.score svg{width:100%;height:auto;display:block}
</style></head><body><h1>%TITLE%</h1>%BODY%</body></html>
"""
