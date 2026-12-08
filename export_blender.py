"""Run in a separate bpy 4.5 environment. No GPU required."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Vector

out=Path(sys.argv[-1]).resolve()
with np.load(out/"points_for_blender.npz") as data:
    points=np.ascontiguousarray(data["points"],dtype=np.float32)
    rgb=data["colors"].astype(np.float32)/255
if len(points)<3:
    raise ValueError("Not enough points")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.unit_settings.system="METRIC"
scene.unit_settings.length_unit="CENTIMETERS"
# No metric scale is assumed. The user calibrates this object with two points.
mesh=bpy.data.meshes.new("Scan vertices")
mesh.vertices.add(len(points))
mesh.vertices.foreach_set("co",points.ravel())
mesh.update()
color=mesh.color_attributes.new(name="ScanRGB",type="BYTE_COLOR",domain="POINT")
rgba=np.ones((len(rgb),4),dtype=np.float32)
rgba[:,:3]=rgb
color.data.foreach_set("color_srgb",rgba.ravel())
mesh.color_attributes.active_color=color
obj=bpy.data.objects.new("ROOM_SCAN__UNCALIBRATED",mesh)
scene.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
obj.select_set(True)
obj["scale_status"]="UNCALIBRATED: select two scan vertices and run the calibration text"
obj["point_count"]=len(points)
obj["reference_tile_3_m"]=1.8

# Geometry Nodes: render actual point primitives, not millions of spheres.
# Edit Mode still exposes original mesh vertices for snapping/measurement.
material=bpy.data.materials.new("Scan color")
material.use_nodes=True
nodes=material.node_tree.nodes
nodes.clear()
attr=nodes.new("ShaderNodeAttribute")
attr.attribute_name="ScanRGB"
em=nodes.new("ShaderNodeEmission")
output=nodes.new("ShaderNodeOutputMaterial")
material.node_tree.links.new(attr.outputs["Color"],em.inputs["Color"])
material.node_tree.links.new(em.outputs[0],output.inputs["Surface"])
mesh.materials.append(material)
group=bpy.data.node_groups.new("FBS point display","GeometryNodeTree")
group.interface.new_socket(name="Geometry",in_out="INPUT",socket_type="NodeSocketGeometry")
group.interface.new_socket(name="Geometry",in_out="OUTPUT",socket_type="NodeSocketGeometry")
r=group.interface.new_socket(name="Point radius",in_out="INPUT",socket_type="NodeSocketFloat")
lo,hi=np.percentile(points,[2,98],axis=0)
span=max(float(np.linalg.norm(hi-lo)),1e-6)
r.default_value=span/1800
r.min_value=0.000001
gin=group.nodes.new("NodeGroupInput")
gout=group.nodes.new("NodeGroupOutput")
mtp=group.nodes.new("GeometryNodeMeshToPoints")
mtp.mode="VERTICES"
setmat=group.nodes.new("GeometryNodeSetMaterial")
setmat.inputs["Material"].default_value=material
group.links.new(gin.outputs["Geometry"],mtp.inputs["Mesh"])
group.links.new(gin.outputs["Point radius"],mtp.inputs["Radius"])
group.links.new(mtp.outputs["Points"],setmat.inputs["Geometry"])
group.links.new(setmat.outputs["Geometry"],gout.inputs["Geometry"])
mod=obj.modifiers.new("Point display (toggle off for Edit Mode)","NODES")
mod.node_group=group
mod.show_in_editmode=False

# Put a 1.8 m reference edge in a hidden collection, not in the scan.
coll=bpy.data.collections.new("Metric references (unhide AFTER calibration)")
scene.collection.children.link(coll)
refmesh=bpy.data.meshes.new("180 cm")
refmesh.from_pydata([(0,0,0),(1.8,0,0)],[(0,1)],[])
ref=bpy.data.objects.new("180 cm reference",refmesh)
coll.objects.link(ref)
coll.hide_viewport=True
coll.hide_render=True

# Embedded manual calibration script. Select two original vertices in Edit Mode,
# then switch to Object Mode before running it in the Text Editor.
cal=bpy.data.texts.new("01_CALIBRATE_TWO_VERTICES.py")
cal.write("""import bpy
from mathutils import Vector
REAL_METERS = 1.8  # change to known reference length if needed
obj = bpy.context.view_layer.objects.active
if obj is None or obj.type != 'MESH' or not obj.name.startswith('ROOM_SCAN'):
    raise RuntimeError('Select the ROOM_SCAN object')
if obj.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
verts = [v for v in obj.data.vertices if v.select]
if len(verts) != 2:
    raise RuntimeError('Select exactly two scan vertices in Edit Mode, then return to Object Mode')
a, b = [obj.matrix_world @ v.co for v in verts]
d = (b-a).length
if d <= 0:
    raise RuntimeError('Reference vertices must be distinct')
factor = REAL_METERS/d
obj.scale *= factor
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
for m in obj.modifiers:
    if m.type == 'NODES' and m.node_group:
        for item in m.node_group.interface.items_tree:
            if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name == 'Point radius':
                m[item.identifier] = float(m.get(item.identifier,item.default_value))*factor
obj.name='ROOM_SCAN__CALIBRATED'
obj['scale_status']='Manually calibrated; verify other dimensions'
obj['last_scale_factor']=factor
obj['reference_length_m']=REAL_METERS
print('Scale factor:',factor,'reference length (m):',REAL_METERS)
""")
instructions=bpy.data.texts.new("00_READ_ME")
instructions.write("""FBS ROOM SCAN - measurement reference, NOT a watertight mesh.

1. Initial scale is arbitrary and orientation is approximate.
2. Find 3 adjacent floor tiles, or another measured reference.
3. Select ROOM_SCAN, Tab into Edit Mode, deselect all (Alt+A).
4. Select exactly two vertices at the reference endpoints (Shift-click).
5. Tab back to Object Mode, open Scripting > Text Editor.
6. Open 01_CALIBRATE_TWO_VERTICES.py and Run Script. Default = 1.8 m.
7. Use Measure tool (ruler icon); in Edit Mode you can snap to actual vertices.
8. Check independently measured room dimensions and one piece of furniture.
9. Do not trust hidden surfaces or use nonuniform scale to force agreement.
10. Point display modifier may be toggled off for a lighter view.
    Use material preview for RGB; solid mode can be faster.
11. If needed, rotate the scan to align floor with XY, then apply rotation.
Save calibrated file under a new name.
""")
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=="VIEW_3D":
            space=area.spaces.active
            space.region_3d.view_location=Vector((lo+hi)/2)
            space.region_3d.view_distance=span*1.5
            space.clip_end=max(1000,span*100)
            space.clip_start=max(0.000001,min(.001,span/10000))
            space.shading.type="SOLID"
            space.shading.color_type="VERTEX"
bpy.ops.wm.save_as_mainfile(filepath=str(out/"FBS_room.blend"),compress=True)
print("Saved",out/"FBS_room.blend",flush=True)
