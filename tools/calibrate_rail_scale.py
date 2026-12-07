#!/usr/bin/env python3
"""Offline rail geometry calibration from ruler measurements. No motor commands.
Stop the application first. --steps is the absolute difference in reported steps
between two stationary positions; --measured-mm is the measured physical movement;
--safe-travel-mm is the usable carriage-centre travel from the HOME reference mark,
with clearance at both ends. Measure under load, repeat both directions. Do not
use this to compensate for inconsistent slip or missed steps.
"""
import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from configure_rail_urdf import URDFS, apply

ROOT = Path(__file__).resolve().parents[1]

def calculate(steps, measured_mm, safe_mm):
    if steps <= 0 or not math.isfinite(measured_mm) or not math.isfinite(safe_mm) or measured_mm <= 0 or safe_mm <= 0:
        raise ValueError('Measurements must be positive and finite')
    spm = steps / measured_mm
    if not .1 <= spm <= 1000:
        raise ValueError('Implausible step scale')
    max_steps = min(2600, math.floor(safe_mm * spm)) # firmware hard maximum unchanged
    travel = max_steps / spm
    if max_steps <= 0 or not 50 <= travel <= 2000:
        raise ValueError('Calibrated travel outside supported 50–2000 mm range')
    return spm, max_steps, travel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--measured-mm',type=float,required=True)
    p.add_argument('--safe-travel-mm',type=float,required=True)
    p.add_argument('--apply',action='store_true',help='write calibration and all four URDFs; default only reports')
    a=p.parse_args()
    try: spm, max_steps, travel=calculate(a.steps,a.measured_mm,a.safe_travel_mm)
    except ValueError as exc: p.error(str(exc))
    config=ROOT/'arm_calibration_config_v2.json'
    c=json.loads(config.read_text())
    axis=ET.parse(ROOT/'robot_arm_calibrated.urdf').find("joint[@name='rail_joint']/axis").attrib['xyz']
    direction=1 if float(axis.split()[0])>0 else -1
    print(f'Proposed: {spm:.6f} steps/mm; 0..{max_steps} steps; {travel:.2f} mm usable travel; direction {direction:+d}X')
    if not a.apply:
        print('Preview only. Repeat measurement; use --apply only after checking consistency and clearance.')
        return
    paths=[config]+[ROOT/n for n in URDFS]
    for path in paths:
        if not path.is_file(): raise FileNotFoundError(path)
    for path in paths:
        backup=path.with_name(path.name+'.before_rail_calibration')
        if not backup.exists(): shutil.copy2(path,backup)
    c['rail'].update(steps_per_mm=spm,min_steps=0,max_steps=max_steps,operational_home_steps=0,
                     max_speed_sps=min(250.,50.*spm),accel_sps2=min(100.,20.*spm))
    for path in paths[1:]: apply(str(path),direction,travel/1000.,False)
    temp=config.with_suffix('.json.tmp');temp.write_text(json.dumps(c,indent=2)+'\n');temp.replace(config)
    (ROOT/'.reach_cache.json').unlink(missing_ok=True)
    print('Saved. Restart, manually home, press V, then rail verify. No firmware hard travel increase was made.')

if __name__=='__main__': main()
