"""Fetch exact geocentric Horizons data on a normal Python host, not in browser."""
import argparse, datetime as dt, time
from pathlib import Path
import planetary_renderer as pr
p=argparse.ArgumentParser(); p.add_argument('--month'); p.add_argument('--date'); a=p.parse_args()
if bool(a.month)==bool(a.date): p.error('Specify exactly one of --month or --date')
epoch=pr.parse_epoch(a.date,a.month)
root=Path(__file__).resolve().parent; (root/'data').mkdir(exist_ok=True)
if a.month:
    epochs=pr.build_month_epochs(epoch); key=epoch.strftime('%Y-%m'); entries=[]
    for e in epochs:
        entries.extend(pr.get_ephemerides(e,root/'.cache')); time.sleep(1)
else:
    key=epoch.strftime('%Y-%m-%dT%H-%M'); entries=pr.get_ephemerides(epoch,root/'.cache')
pr.write_metadata(entries,epoch,root/'data'/f'{key}.json')
print('Prepared',key)
