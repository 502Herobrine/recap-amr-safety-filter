"""Gazebo Classic static worlds generated from the exact audit geometry."""

import math
import xml.etree.ElementTree as ET


def box(world, name, xyz, size):
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = " ".join(map(str, [*xyz, 0, 0, 0]))
    link = ET.SubElement(model, "link", name="body")
    for kind in ("collision", "visual"):
        item = ET.SubElement(link, kind, name=kind)
        geometry = ET.SubElement(item, "geometry")
        ET.SubElement(ET.SubElement(geometry, "box"), "size").text = " ".join(map(str, size))


def world_xml(spec, name, real_time_update_rate=1000):
    root = ET.Element("sdf", version="1.6")
    world = ET.SubElement(root, "world", name=name)
    ET.SubElement(world, "gravity").text = "0 0 -9.81"
    physics = ET.SubElement(world, "physics", name="ode", type="ode")
    ET.SubElement(physics, "max_step_size").text = "0.001"
    ET.SubElement(physics, "real_time_update_rate").text = str(real_time_update_rate)
    solver = ET.SubElement(ET.SubElement(physics, "ode"), "solver")
    ET.SubElement(solver, "type").text = "quick"
    ET.SubElement(solver, "iters").text = "100"
    light = ET.SubElement(world, "light", name="sun", type="directional")
    ET.SubElement(light, "pose").text = "0 0 10 0 0 0"
    ET.SubElement(light, "diffuse").text = "0.8 0.8 0.8 1"
    ET.SubElement(light, "direction").text = "-0.5 0.2 -1"
    box(world, "floor", [0, 0, -0.05], [30, 20, 0.1])
    lo, hi, half = spec["x_min"], spec["x_max"], spec["width"] / 2
    top = spec.get("pocket_top", half)
    camera = ET.SubElement(ET.SubElement(world, "gui"), "camera", name="user_camera")
    ET.SubElement(
        camera, "pose"
    ).text = f"{(lo + hi) / 2} {(top - half) / 2 - 6} 9 0 {math.atan2(9, 6)} {math.pi / 2}"
    ET.SubElement(camera, "view_controller").text = "orbit"
    box(world, "bottom", [(lo + hi) / 2, -half - 0.075, 0.5], [hi - lo, 0.15, 1])
    box(world, "top", [(lo + hi) / 2, top + 0.075, 0.5], [hi - lo, 0.15, 1])
    for x, label in ((lo - 0.075, "left_end"), (hi + 0.075, "right_end")):
        box(world, label, [x, (top - half) / 2, 0.5], [0.15, top + half + 0.3, 1])
    if "pocket_top" in spec:
        for a, b, label in (
            (lo, spec["pocket_x_min"], "left_shoulder"),
            (spec["pocket_x_max"], hi, "right_shoulder"),
        ):
            box(world, label, [(a + b) / 2, (half + top) / 2, 0.5], [b - a, top - half, 1])
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"
