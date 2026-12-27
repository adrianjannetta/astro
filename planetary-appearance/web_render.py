import json, datetime as dt
from pathlib import Path
import planetary_renderer as pr

def parse_time(s):
    try: t=dt.datetime.fromisoformat(s.replace('Z','+00:00'))
    except ValueError:
        for fmt in ('%Y-%b-%d %H:%M:%S.%f', '%Y-%b-%d %H:%M:%S', '%Y-%b-%d %H:%M'):
            try:
                t=dt.datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError('Unrecognised Horizons epoch: '+s)
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)

def render_web(raw, options):
    o=json.loads(options); data=json.loads(raw); epoch=parse_time(o['epoch']); entries=[pr.PlanetEphemeris(**x) for x in data['planets']]
    def at(t):
        found={e.name:e for e in entries if parse_time(e.epoch_utc)==t}
        if set(found)!={p.name for p in pr.PLANETS}: raise ValueError('Missing exact ephemerides for '+t.isoformat())
        return found
    out=Path('/tmp/planetary-output.'+o['format']); kwargs=dict(theme=o['theme'],dpi=o['dpi'],canvas_aspect=o['aspect'],use_texture_maps=o['textures'],title=o['title'] or None)
    if o['mode']=='month':
        start,mid,end=pr.build_month_epochs(epoch); times={'mid':at(mid)}
        for key,t in [('start',start),('end',end)]: times[key]=at(t) if o['triplets'] else times['mid']
        payload=dict(start=start,mid=mid,end=end,by_time=times)
        pr.render_publication_figure_month(payload,mid,[out],subtitle=pr.build_month_subtitle(mid,start,mid,end,o['triplets']),mercury_venus_triplets=o['triplets'],**kwargs)
    else: pr.render_publication_figure(list(at(epoch).values()),epoch,[out],**kwargs)
    return str(out)
