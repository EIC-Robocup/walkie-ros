"""
Show Walkie with the real robot's meshes in MuJoCo.

MuJoCo cannot read COLLADA files or STL files above 200000 faces, so description/mujoco/walkie.xml draws those
links (arms, hands, wheels, bottom depth camera) with their low-poly collision shapes. This module writes a copy of
walkie.xml whose visual geoms use the meshes that the real robot's URDF names, with their colours. The meshes are
converted once to MuJoCo's binary format and cached. Only the visual geoms and the rate of the head 3D lidar change:
collisions, masses, joints, the other sensors and the source walkie.xml stay as they are.
"""
import hashlib
import os
from pathlib import Path
import struct
from xml.etree import ElementTree as ET

import numpy as np
import xacro

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
PACKAGE_URI = "package://walkie_description/"
STL_MAX_FACES = 200000        # limit of MuJoCo's STL reader
DEFAULT_RGBA = (0.5, 0.5, 0.5, 1.0)
LIDAR_3D_RATE = 2             # Hz of the head 3D lidar, see _slow_lidar
FORMAT = "1"                  # change when the conversion changes: old cache files are then not used


def _tag(element):
    return element.tag.rsplit("}", 1)[-1]


def _materials(root):
    """Diffuse colour (r, g, b, a) of every material id."""
    colours = {}
    for material in root.iterfind(".//c:library_materials/c:material", NS):
        effect = material.find("c:instance_effect", NS).get("url")[1:]
        colour = root.find(f".//c:effect[@id='{effect}']//c:diffuse/c:color", NS)
        colours[material.get("id")] = tuple(map(float, colour.text.split())) if colour is not None else DEFAULT_RGBA
    return colours


def _geometry(mesh, name):
    """[(material symbol, triangle corners (n, 3, 3))] of one COLLADA <mesh>."""
    sources = {}
    for source in mesh.iterfind("c:source", NS):
        accessor = source.find("c:technique_common/c:accessor", NS)
        stride = int(accessor.get("stride", 1))
        sources[source.get("id")] = np.array(source.find("c:float_array", NS).text.split(), float).reshape(-1, stride)
    positions = {v.get("id"): sources[v.find("c:input[@semantic='POSITION']", NS).get("source")[1:]]
                 for v in mesh.iterfind("c:vertices", NS)}
    parts = []
    for primitive in mesh:
        if _tag(primitive) in ("source", "vertices", "extra"):
            continue
        if _tag(primitive) != "triangles":
            raise ValueError(f"{name}: <{_tag(primitive)}> is not supported, only <triangles>")
        if int(primitive.get("count")) == 0:
            continue
        inputs = primitive.findall("c:input", NS)
        width = 1 + max(int(i.get("offset")) for i in inputs)
        vertex = next(i for i in inputs if i.get("semantic") == "VERTEX")
        index = np.array(primitive.find("c:p", NS).text.split(), int).reshape(-1, width)[:, int(vertex.get("offset"))]
        parts.append((primitive.get("material"), positions[vertex.get("source")[1:]][index, :3].reshape(-1, 3, 3)))
    return parts


def _matrix(node, name):
    result = np.eye(4)
    for element in node:
        if _tag(element) == "matrix":
            result = result @ np.array(element.text.split(), float).reshape(4, 4)
        elif _tag(element) in ("translate", "rotate", "scale", "lookat", "skew"):
            raise ValueError(f"{name}: node transform <{_tag(element)}> is not supported, only <matrix>")
    return result


def read_dae(path):
    """{rgba: triangle corners (n, 3, 3)} of a COLLADA file, in metres."""
    root = ET.parse(path).getroot()
    colours = _materials(root)
    geometries = {g.get("id"): g.find("c:mesh", NS) for g in root.iterfind(".//c:library_geometries/c:geometry", NS)}
    unit = root.find("c:asset/c:unit", NS)
    metre = float(unit.get("meter", 1.0)) if unit is not None else 1.0
    parts = {}

    def visit(node, parent):
        pose = parent @ _matrix(node, path)
        for instance in node.iterfind("c:instance_geometry", NS):
            bound = {b.get("symbol"): b.get("target")[1:] for b in instance.iterfind(".//c:instance_material", NS)}
            for symbol, corners in _geometry(geometries[instance.get("url")[1:]], path):
                rgba = colours.get(bound.get(symbol), DEFAULT_RGBA)
                corners = (corners @ pose[:3, :3].T + pose[:3, 3]) * metre
                if np.linalg.det(pose[:3, :3]) < 0:       # mirrored: keep the faces pointing outward
                    corners = corners[:, ::-1]
                parts.setdefault(rgba, []).append(corners)
        for child in node.iterfind("c:node", NS):
            visit(child, pose)

    for scene in root.iterfind(".//c:visual_scene", NS):
        for node in scene.iterfind("c:node", NS):
            visit(node, np.eye(4))
    if not parts:
        raise ValueError(f"{path}: no triangles found")
    return {rgba: np.concatenate(corners) for rgba, corners in parts.items()}


def read_stl(path):
    """Triangle corners (n, 3, 3) of a binary STL file."""
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * count:
        raise ValueError(f"{path}: not a binary STL file")
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    return np.frombuffer(data, record, count, 84)["corners"].astype(float)


def write_msh(path, corners):
    """Write triangle corners as a MuJoCo .msh file; equal corners become one vertex."""
    vertices, index = np.unique(corners.reshape(-1, 3).astype("<f4"), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3).astype("<i4")
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(struct.pack("<4i", len(vertices), 0, 0, len(faces)) + vertices.tobytes() + faces.tobytes())
    os.replace(temporary, path)


def convert(source, cache):
    """[(msh file, rgba or None)] for a mesh file, one per colour; converted only when the source has changed."""
    source, cache = Path(source), Path(cache)
    key = hashlib.sha1(FORMAT.encode() + source.read_bytes()).hexdigest()[:12]
    folder = cache / f"{source.stem}-{key}"
    index = folder / "parts.txt"
    if not index.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        parts = read_dae(source) if source.suffix.lower() == ".dae" else {None: read_stl(source)}
        lines = []
        for i, (rgba, corners) in enumerate(parts.items()):
            write_msh(folder / f"{i}.msh", corners)
            lines.append(" ".join(f"{v:g}" for v in rgba) if rgba else "-")
        temporary = index.with_name(f"parts.{os.getpid()}.tmp")
        temporary.write_text("\n".join(lines))
        os.replace(temporary, index)                      # last: marks a complete conversion
    return [(folder / f"{i}.msh", None if line == "-" else line)
            for i, line in enumerate(index.read_text().splitlines())]


def _needs_conversion(path):
    if path.suffix.lower() == ".dae":
        return True
    if path.suffix.lower() != ".stl":
        return False
    with open(path, "rb") as stream:
        return int.from_bytes(stream.read(84)[80:84], "little") > STL_MAX_FACES


def _numbers(text, default):
    return [float(v) for v in (text or default).split()]


def _rpy_to_quat(rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.array(rpy) / 2), np.sin(np.array(rpy) / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def _slow_lidar(root):
    """
    Lower the update rate of the head 3D lidar. It casts its rays against the robot's visual meshes too (the plugin
    cannot leave them out), which slows the simulation with the detailed ones. The demo does not use its cloud.
    """
    rate = root.find("extension/plugin/instance[@name='unitree_l2']/config[@key='update_rate']")
    if rate is None:
        raise ValueError("walkie.xml: no update_rate of the 3D lidar 'unitree_l2'")
    rate.set("value", str(LIDAR_3D_RATE))


def write_robot(description_dir, output, cache):
    """Write walkie.xml with the real robot's visual meshes to `output`; returns the names of the changed links."""
    description, output = Path(description_dir), Path(output)
    model = ET.parse(description / "mujoco" / "walkie.xml")
    root = model.getroot()
    compiler, asset = root.find("compiler"), root.find("asset")
    # The copy lies in another folder: paths of the kept meshes become absolute.
    compiler.set("meshdir", str((description / "mujoco" / compiler.get("meshdir", ".")).resolve()))
    urdf = ET.fromstring(xacro.process_file(str(description / "robots" / "gz_walkie.urdf.xacro"),
                                            mappings={"ros2_control": "real_robot"}).toxml())
    palette = {m.get("name"): m.find("color").get("rgba") for m in urdf.iter("material") if m.find("color") is not None}
    bodies = {b.get("name"): b for b in root.iter("body")}
    changed, meshes = [], {}
    for link in urdf.findall("link"):
        visuals = link.findall("visual")
        files = [v.find("geometry/mesh") for v in visuals]
        paths = [description / m.get("filename").removeprefix(PACKAGE_URI) if m is not None else None for m in files]
        if not any(p is not None and _needs_conversion(p) for p in paths):
            continue
        name = link.get("name")
        if len(visuals) != 1:
            raise ValueError(f"link '{name}': expected one visual, found {len(visuals)}")
        body = bodies[name]
        old = [g for g in body.findall("geom") if g.get("name") == f"{name}_visual"]
        if len(old) != 1:
            raise ValueError(f"walkie.xml: no single geom '{name}_visual'")
        position = list(body).index(old[0])
        body.remove(old[0])
        origin, material = visuals[0].find("origin"), visuals[0].find("material")
        origin = origin if origin is not None else ET.Element("origin")
        scale = files[0].get("scale", "1 1 1")
        for i, (file, rgba) in enumerate(convert(paths[0], cache)):
            if (file, scale) not in meshes:
                meshes[file, scale] = f"real_{file.parent.name}_{i}" + (f"_{len(meshes)}" if scale != "1 1 1" else "")
                # shell: CAD meshes are not always closed, and these have no mass anyway
                ET.SubElement(asset, "mesh", name=meshes[file, scale], file=str(file), scale=scale, inertia="shell")
            if rgba is None and material is not None:
                rgba = palette.get(material.get("name"))
            body.insert(position + i, ET.Element("geom", {
                "name": f"{name}_visual" + (f"_{i}" if i else ""), "type": "mesh", "mesh": meshes[file, scale],
                "pos": " ".join(f"{v:.9g}" for v in _numbers(origin.get("xyz"), "0 0 0")),
                "quat": " ".join(f"{v:.9g}" for v in _rpy_to_quat(_numbers(origin.get("rpy"), "0 0 0"))),
                "contype": "0", "conaffinity": "0", "group": old[0].get("group"), "density": "0",
                "rgba": rgba or " ".join(map(str, DEFAULT_RGBA))}))
        changed.append(name)
    _slow_lidar(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    model.write(temporary, encoding="utf-8", xml_declaration=True)
    os.replace(temporary, output)
    return changed
