# inject_urdf_masses.py
import xml.etree.ElementTree as ET
import numpy as np
import os

INPUT_URDF = "robot_arm_with_gripper.urdf"
OUTPUT_URDF = "robot_arm_calibrated.urdf"

# Exact 692.0g mapping from your measured component list (in grams)
EXACT_MASSES_G = {
    # Base plates (101g) + Metal pillar (18g) = 119g
    "base_link": 119.0,
    # Base & Shoulder MG996R (57g x 2) + 2x Servo holders (16g x 2) + 11g unnamed bearing/hardware = 157g
    "servo_link": 157.0,
    # 2x C-shaped holders (22g x 2) = 44g
    "dual_u_link": 44.0,
    # Elbow & Wrist Pitch MG996R (57g x 2) + 2x Servo holders (16g x 2) + 13g unnamed hardware = 159g
    "cylinder_brackets_link": 159.0,
    # Open C-shaped holder (19g) + Wrist Roll MG996R (57g) = 76g
    "u_bracket_link": 76.0,
    # Gripper MG996R servo = 57g
    "tool_servo_link": 57.0,
    # 2x L-brackets (7.5g each) = 15g
    "tool_support_lower_link": 7.5,
    "tool_support_upper_link": 7.5,
    # Gripper assembly (65g total distributed across palm, horns, gears, fingers, and spacers)
    "wrist_horn_link": 5.0,
    "tool_gripper_palm_link": 18.0,
    "tool_servo_horn_link": 4.0,
    "tool_lower_drive_gear_link": 6.0,
    "tool_upper_drive_gear_link": 6.0,
    "tool_lower_finger_link": 5.5,
    "tool_upper_finger_link": 5.5,
    "tool_lower_finger_under_link": 2.5,
    "tool_upper_finger_under_link": 2.5,
    "tool_upper_small_link_link": 1.5,
    "tool_upper_small_link_back_link": 1.5,
    "tool_lower_small_link_link": 1.5,
    "tool_lower_small_link_back_link": 1.5,
    "tool_center_spacer_link": 0.8,
    "tool_upper_link_spacer_link": 0.8,
    "tool_lower_link_spacer_link": 0.8,
    "tool_rear_spacer_left_link": 1.05,
    "tool_rear_spacer_right_link": 1.05,
    # v12.14 linear rail (P1): NOT measured - visual/inertial placeholders, excluded from the arm total below.
    "rail_base_link": 1200.0,
    "rail_carriage_link": 150.0,
}
RAIL_LINKS = ("rail_base_link", "rail_carriage_link")

# Realistic bounding boxes (meters) and CoM offsets for links if trimesh isn't installed
LINK_GEOM_FALLBACK = {
    "base_link":               ([0.0, 0.0, 0.039], [0.09, 0.09, 0.078]),
    "servo_link":              ([0.0, 0.0, 0.015], [0.05, 0.06, 0.055]),
    "dual_u_link":             ([0.0, 0.0, 0.052], [0.04, 0.03, 0.103]),
    "cylinder_brackets_link":  ([0.0, 0.0, 0.072], [0.05, 0.05, 0.143]),
    "u_bracket_link":          ([0.0, -0.006, 0.038], [0.04, 0.04, 0.065]),
    "tool_gripper_palm_link":  ([0.015, 0.035, 0.0], [0.04, 0.06, 0.02]),
    "tool_servo_link":         ([0.020, 0.020, 0.020], [0.04, 0.02, 0.04]),
}

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False


def compute_inertial(link_elem, mass_kg, urdf_dir):
    name = link_elem.attrib["name"]
    vis = link_elem.find("visual")
    vis_xyz = [0.0, 0.0, 0.0]
    if vis is not None and vis.find("origin") is not None:
        vis_xyz = [float(v) for v in vis.find("origin").attrib.get("xyz", "0 0 0").split()]

    if HAS_TRIMESH and vis is not None:
        mesh_el = vis.find("geometry/mesh")
        if mesh_el is not None:
            stl_path = os.path.join(urdf_dir, mesh_el.attrib["filename"])
            if os.path.exists(stl_path):
                m = trimesh.load(stl_path, force='mesh')
                m.apply_scale(0.001)
                if m.volume > 1e-9:
                    m.density = mass_kg / m.volume
                    com = m.center_mass + np.array(vis_xyz)
                    I = m.moment_inertia
                    return com, (I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2])

    com, (lx, ly, lz) = LINK_GEOM_FALLBACK.get(name, (vis_xyz, [0.025, 0.025, 0.025]))
    ixx = (1.0 / 12.0) * mass_kg * (ly**2 + lz**2)
    iyy = (1.0 / 12.0) * mass_kg * (lx**2 + lz**2)
    izz = (1.0 / 12.0) * mass_kg * (lx**2 + ly**2)
    return com, (ixx, 0.0, 0.0, iyy, 0.0, izz)


def build_calibrated_urdf():
    tree = ET.parse(INPUT_URDF)
    root = tree.getroot()
    urdf_dir = os.path.dirname(os.path.abspath(INPUT_URDF))

    total_g = 0.0
    for link in root.findall("link"):
        name = link.attrib["name"]
        mass_g = EXACT_MASSES_G.get(name, 2.0)
        if name not in RAIL_LINKS:
            total_g += mass_g
        mass_kg = mass_g / 1000.0

        com, (ixx, ixy, ixz, iyy, iyz, izz) = compute_inertial(link, mass_kg, urdf_dir)
        inertial = link.find("inertial")
        if inertial is None:
            inertial = ET.SubElement(link, "inertial")
        else:
            inertial.clear()

        ET.SubElement(inertial, "origin", xyz=f"{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{mass_kg:.6f}")
        ET.SubElement(inertial, "inertia",
                      ixx=f"{ixx:.7f}", ixy=f"{ixy:.7f}", ixz=f"{ixz:.7f}",
                      iyy=f"{iyy:.7f}", iyz=f"{iyz:.7f}", izz=f"{izz:.7f}")

    # Set MG996R realistic torque (1.05 Nm) and velocity limits
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is not None and joint.attrib.get("type") == "revolute":
            limit.set("effort", "1.05")
            limit.set("velocity", "3.2")

    # 1. Add TCP Link at exact fingertip midpoint (+8.8cm along palm X, +3.5cm along palm Y)
    if root.find("link[@name='tcp_link']") is None:
        tcp = ET.SubElement(root, "link", name="tcp_link")
        inert = ET.SubElement(tcp, "inertial")
        ET.SubElement(inert, "origin", xyz="0 0 0")
        ET.SubElement(inert, "mass", value="0.0001")
        ET.SubElement(inert, "inertia", ixx="1e-8", ixy="0", ixz="0", iyy="1e-8", iyz="0", izz="1e-8")

        j_tcp = ET.SubElement(root, "joint", name="tcp_fixed", type="fixed")
        ET.SubElement(j_tcp, "parent", link="tool_gripper_palm_link")
        ET.SubElement(j_tcp, "child", link="tcp_link")
        ET.SubElement(j_tcp, "origin", xyz="0.088 0.035 0.0", rpy="0 0 0")

    # 2. Add Camera Link 2.5cm behind the gripper palm (-0.025m X), centered (0.035m Y), 4cm above palm (+0.04m Z)
    # RPY aligns OpenCV optical axes (+Z forward along fingers, +X right, +Y down)
    if root.find("link[@name='camera_link']") is None:
        cam = ET.SubElement(root, "link", name="camera_link")
        inert = ET.SubElement(cam, "inertial")
        ET.SubElement(inert, "origin", xyz="0 0 0")
        ET.SubElement(inert, "mass", value="0.035")  # 35g webcam
        ET.SubElement(inert, "inertia", ixx="1e-5", ixy="0", ixz="0", iyy="1e-5", iyz="0", izz="1e-5")

        j_cam = ET.SubElement(root, "joint", name="camera_mount_fixed", type="fixed")
        ET.SubElement(j_cam, "parent", link="tool_gripper_palm_link")
        ET.SubElement(j_cam, "child", link="camera_link")
        ET.SubElement(j_cam, "origin", xyz="-0.025 0.035 0.040", rpy="-1.5707963 0 -1.5707963")

    ET.indent(tree, space="  ")
    tree.write(OUTPUT_URDF, encoding="utf-8", xml_declaration=True)
    print(f"[SUCCESS] Generated '{OUTPUT_URDF}' with exact hardware mass = {total_g:.1f}g (+ 35g camera)")


if __name__ == "__main__":
    build_calibrated_urdf()
