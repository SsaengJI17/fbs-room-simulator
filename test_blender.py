"""CPU-only integration smoke test for Blender export and manual calibration."""
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import bpy

with tempfile.TemporaryDirectory() as directory:
    out=Path(directory)
    pts=np.array([[0,0,0],[2,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
    colors=np.array([[255,0,0],[0,255,0],[0,0,255],[255,255,255]],dtype=np.uint8)
    np.savez(out/"points_for_blender.npz",points=pts,colors=colors)
    subprocess.run([sys.executable,str(Path(__file__).parent/"export_blender.py"),str(out)],check=True)
    assert (out/"FBS_room.blend").stat().st_size>0
    bpy.ops.wm.open_mainfile(filepath=str(out/"FBS_room.blend"))
    obj=bpy.data.objects["ROOM_SCAN__UNCALIBRATED"]
    assert len(obj.data.vertices)==4
    assert obj.data.color_attributes.get("ScanRGB") is not None
    assert obj.modifiers[0].type=="NODES"
    for v in obj.data.vertices:
        v.select=v.index in (0,1)
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    exec(bpy.data.texts["01_CALIBRATE_TWO_VERTICES.py"].as_string(),{})
    assert obj.name=="ROOM_SCAN__CALIBRATED"
    assert abs((obj.data.vertices[1].co-obj.data.vertices[0].co).length-1.8)<1e-5
    print("Blender file reopen, RGB, modifier and 180cm calibration: OK")
