# ЧАСТЬ 1. Библиотеки, векторная математика и геометрия

import tkinter as tk
from tkinter import ttk
from dataclasses import dataclass, field
from pathlib import Path
import math
import base64
import struct
import zlib

WIDTH = 640
HEIGHT = 480
BACKGROUND = (24, 28, 38)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(v, k):
    return (v[0] * k, v[1] * k, v[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    )


def length(v):
    return math.sqrt(dot(v, v))


def normalize(v):
    size = length(v)
    if size < 1e-10:
        return (0.0, 0.0, 0.0)
    return mul(v, 1.0 / size)


def apply_matrix(matrix, vector):
    return tuple(sum(a * b for a, b in zip(row, vector)) for row in matrix)


def rotation_matrix(angles):
    ax, ay, az = angles
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    # Rz @ Ry @ Rx для векторов-столбцов.
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )

# ЧАСТЬ 2. Создание объектов, преобразования и камера

@dataclass(frozen=True)
class Face:
    vertices: tuple[int, ...]
    normal_indices: tuple[int, ...]
    uv_indices: tuple[int | None, ...] = ()


@dataclass
class Mesh:
    vertices: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]]
    faces: list[Face]
    position: tuple[float, float, float]
    color: tuple[int, int, int]
    scale: float
    texcoords: list[tuple[float, float]] = field(default_factory=list)

    def model_matrix(self, rotation, global_scale, translation=(0, 0, 0)):
        scale = self.scale * global_scale
        # T @ R @ S: масштаб, поворот, затем перенос.
        rows = tuple(
            (*mul(row, scale), offset + shift)
            for row, offset, shift in zip(rotation, self.position, translation)
        )
        return (*rows, (0, 0, 0, 1))


def obj_index(value, count):
    index = int(value)
    if index == 0 or not -count <= index <= count:
        raise ValueError(f"Недопустимый индекс OBJ: {index}")
    return index - 1 if index > 0 else count + index


def load_obj(path, position, color, scale):
    """Загружает выпуклые грани и индекс нормали vn для каждой вершины грани."""
    vertices, normals, faces, texcoords = [], [], [], []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        kind, *values = fields
        try:
            if kind in ("v", "vn"):
                x, y, z = map(float, values[:3])
                vector = (x, y, z)
                if kind == "v":
                    vertices.append(vector)
                else:
                    normal = normalize(vector)
                    if normal == (0.0, 0.0, 0.0):
                        raise ValueError("Нулевая нормаль vn")
                    normals.append(normal)
            elif kind == "vt":
                u, v = map(float, values[:2])
                texcoords.append((u, v))
            elif kind == "f":
                corners = [value.split("/") for value in values]
                if len(corners) < 3 or any(len(c) != 3 or not c[2] for c in corners):
                    raise ValueError("Грани нужны минимум три вершины со ссылками на vn")
                vertex_indices = tuple(obj_index(c[0], len(vertices)) for c in corners)
                normal_indices = tuple(obj_index(c[2], len(normals)) for c in corners)
                uv_indices = tuple(obj_index(c[1], len(texcoords)) if c[1] else None for c in corners)
                faces.append(Face(vertex_indices, normal_indices, uv_indices))
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not faces:
        raise ValueError(f"{path}: в модели нет граней")
    # Вращаем вокруг центра габаритов модели, даже если исходный OBJ смещён.
    center = tuple((min(axis) + max(axis)) / 2 for axis in zip(*vertices))
    vertices = [sub(vertex, center) for vertex in vertices]
    return Mesh(vertices, normals, faces, position, color, scale, texcoords)


def create_objects():
    script_file = globals().get("__file__")
    filenames = ("cube.obj", "sphere.obj", "utah_teapot_lowpoly.obj")
    if script_file:
        project_dir = Path(script_file).resolve().parent
    else:
        project_dir = Path.cwd()
        if not all((project_dir / name).is_file() for name in filenames):
            project_dir = Path.home() / "Documents" / "ChatGPT" / "KG9"
    return [
        load_obj(project_dir / filenames[0], (-1.45, 0, 0), (65, 155, 235), 0.72),
        load_obj(project_dir / filenames[1], (1.35, 0, 0), (235, 145, 65), 0.82),
        load_obj(project_dir / filenames[2], (0, -0.15, 1.35), (105, 205, 135), 1.45),
    ]


class Camera:
    def __init__(self, position, target=(0.0, 0.0, 0.0),
                 focal_length=430.0, near=0.08, far=100.0):
        self.position = position
        self.direction = normalize(sub(target, position))
        if self.direction == (0.0, 0.0, 0.0):
            raise ValueError("Камера и цель должны находиться в разных точках")
        if not 0 < near < far or focal_length <= 0:
            raise ValueError("Некорректные параметры перспективы")
        self.near = near
        self.far = far

        right = normalize(cross(self.direction, (0.0, 1.0, 0.0)))
        if right == (0.0, 0.0, 0.0):
            right = (1.0, 0.0, 0.0)
        up = cross(right, self.direction)
        self.view_matrix = (
            (*right, -dot(right, position)),
            (*up, -dot(up, position)),
            (*self.direction, -dot(self.direction, position)),
            (0, 0, 0, 1),
        )

        # В координатах камеры глубина z положительна, w после проекции равен z.
        depth_scale = far / (far - near)
        self.projection_matrix = (
            (2 * focal_length / WIDTH, 0, 0, 0),
            (0, 2 * focal_length / HEIGHT, 0, 0),
            (0, 0, depth_scale, -near * depth_scale),
            (0, 0, 1, 0),
        )

    def project(self, world_point):
        camera_point = apply_matrix(self.view_matrix, (*world_point, 1))
        x, y, _, w = apply_matrix(self.projection_matrix, camera_point)
        if w <= self.near or w > self.far:
            return None
        sx = WIDTH * 0.5 * (1 + x / w)
        sy = HEIGHT * 0.5 * (1 - y / w)
        return sx, sy, w


def edge_function(a, b, x, y):
    return (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])


def shade_color(base, intensity):
    intensity = max(0.18, intensity)
    intensity = 0.28 + 0.72 * intensity
    return tuple(max(0, min(255, int(channel * intensity))) for channel in base)

# ЧАСТЬ 3. Отсечение нелицевых граней, растеризация и Z-буфер

def rasterize_triangle(frame, zbuffer, p0, p1, p2, color, use_zbuffer, fragment=None):
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    x2, y2, z2 = p2

    area = edge_function((x0, y0), (x1, y1), x2, y2)
    if abs(area) < 1e-8:
        return

    min_x = max(0, math.ceil(min(x0, x1, x2) - 0.5))
    max_x = min(WIDTH - 1, math.floor(max(x0, x1, x2) - 0.5))
    min_y = max(0, math.ceil(min(y0, y1, y2) - 0.5))
    max_y = min(HEIGHT - 1, math.floor(max(y0, y1, y2) - 0.5))

    inv_z0, inv_z1, inv_z2 = 1.0 / z0, 1.0 / z1, 1.0 / z2

    for py in range(min_y, max_y + 1):
        for px in range(min_x, max_x + 1):
            w0 = edge_function((x1, y1), (x2, y2), px + 0.5, py + 0.5) / area
            w1 = edge_function((x2, y2), (x0, y0), px + 0.5, py + 0.5) / area
            w2 = 1.0 - w0 - w1

            if w0 >= -1e-7 and w1 >= -1e-7 and w2 >= -1e-7:
                reciprocal_depth = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2
                if reciprocal_depth <= 0:
                    continue
                depth = 1.0 / reciprocal_depth
                index = py * WIDTH + px
                if not use_zbuffer or depth < zbuffer[index]:
                    zbuffer[index] = depth
                    if fragment is None:
                        frame[index] = color
                    else:
                        # Перспективно корректные веса для атрибутов вершин.
                        weights = (w0 * inv_z0 * depth, w1 * inv_z1 * depth, w2 * inv_z2 * depth)
                        frame[index] = fragment(weights)


def render_scene(objects, angles, global_scale, camera,
                 culling_enabled, zbuffer_enabled):
    frame = [BACKGROUND] * (WIDTH * HEIGHT)
    zbuffer = [float("inf")] * (WIDTH * HEIGHT)
    rotation = rotation_matrix(angles)
    light = normalize((-0.5, 0.8, -0.6))
    triangles = []

    for mesh in objects:
        model = mesh.model_matrix(rotation, global_scale)
        world_vertices = [
            apply_matrix(model, (*vertex, 1))[:3] for vertex in mesh.vertices
        ]
        projected = [camera.project(vertex) for vertex in world_vertices]
        # При положительном равномерном масштабе направление нормали меняет только поворот.
        world_normals = [apply_matrix(rotation, normal) for normal in mesh.normals]

        for face in mesh.faces:
            first = face.vertices[0]
            first_normal = face.normal_indices[0]
            flat_face = all(i == first_normal for i in face.normal_indices)
            if culling_enabled and flat_face:
                view_direction = sub(camera.position, world_vertices[first])
                if dot(world_normals[first_normal], view_direction) <= 0:
                    continue

            intensity = sum(dot(world_normals[i], light) for i in face.normal_indices)
            color = shade_color(mesh.color, intensity / len(face.normal_indices))
            pa = projected[first]
            for b, c in zip(face.vertices[1:], face.vertices[2:]):
                pb, pc = projected[b], projected[c]
                if pa is None or pb is None or pc is None:
                    continue
                # Для сглаженных нормалей ориентацию поверхности даёт порядок вершин.
                if culling_enabled and not flat_face and edge_function(pa, pb, pc[0], pc[1]) <= 0:
                    continue
                average_depth = (pa[2] + pb[2] + pc[2]) / 3.0
                triangles.append((average_depth, pa, pb, pc, color))

    if not zbuffer_enabled:
        triangles.sort(key=lambda item: item[0], reverse=True)

    for _, pa, pb, pc, color in triangles:
        rasterize_triangle(frame, zbuffer, pa, pb, pc, color, zbuffer_enabled)

    return encode_frame(frame)


def encode_frame(frame):
    raw_image = bytearray()
    for y in range(HEIGHT):
        raw_image.append(0)
        start = y * WIDTH
        for x in range(WIDTH):
            raw_image.extend(frame[start + x])

    def png_chunk(chunk_type, data):
        chunk = chunk_type + data
        crc = zlib.crc32(chunk) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk + struct.pack(">I", crc)

    png_data = bytearray(b"\x89PNG\r\n\x1a\n")
    png_data.extend(png_chunk(
        b"IHDR", struct.pack(">2I5B", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    ))
    png_data.extend(png_chunk(b"IDAT", zlib.compress(bytes(raw_image))) )
    png_data.extend(png_chunk(b"IEND", b""))

    return base64.b64encode(bytes(png_data)).decode("ascii")

# Пользовательский интерфейс

class GraphicsLab:
    def __init__(self, root):
        self.root = root
        self.root.title("Лабораторная работа №8 — Удаление невидимых граней")
        self.root.resizable(False, False)

        self.objects = create_objects()
        self.photo = None
        self.animation_mode = None
        self.animation_job = None

        self.angle_x = tk.DoubleVar(master=root, value=20)
        self.angle_y = tk.DoubleVar(master=root, value=25)
        self.angle_z = tk.DoubleVar(master=root, value=0)
        self.scale = tk.DoubleVar(master=root, value=1.0)
        self.camera_angle = tk.DoubleVar(master=root, value=35)
        self.camera_height = tk.DoubleVar(master=root, value=2.2)
        self.camera_distance = tk.DoubleVar(master=root, value=7.0)
        self.culling = tk.BooleanVar(master=root, value=True)
        self.zbuffer = tk.BooleanVar(master=root, value=True)

        self.build_interface()
        self.update_scene()

    def build_interface(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack()

        self.canvas = tk.Canvas(
            main, width=WIDTH, height=HEIGHT,
            bg="#181c26", highlightthickness=1,
            highlightbackground="#596273"
        )
        self.canvas.grid(row=0, column=0, rowspan=20, padx=(0, 12))

        panel = ttk.Frame(main, width=260)
        panel.grid(row=0, column=1, sticky="n")
        panel.grid_propagate(False)

        ttk.Label(panel, text="Управление сценой",
                  font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 8))

        self.add_slider(panel, "Вращение X", self.angle_x, -180, 180)
        self.add_slider(panel, "Вращение Y", self.angle_y, -180, 180)
        self.add_slider(panel, "Вращение Z", self.angle_z, -180, 180)
        self.add_slider(panel, "Масштаб объектов", self.scale, 0.4, 1.5)

        ttk.Separator(panel).pack(fill="x", pady=8)
        ttk.Label(panel, text="Параметры камеры",
                  font=("Arial", 11, "bold")).pack(anchor="w")
        self.add_slider(panel, "Орбита камеры", self.camera_angle, 0, 360)
        self.add_slider(panel, "Высота камеры", self.camera_height, 0.5, 5.0)
        self.add_slider(panel, "Расстояние камеры", self.camera_distance, 4, 12)

        ttk.Separator(panel).pack(fill="x", pady=8)
        ttk.Checkbutton(
            panel, text="Отсечение нелицевых граней",
            variable=self.culling, command=self.update_scene
        ).pack(anchor="w", pady=3)
        ttk.Checkbutton(
            panel, text="Использовать Z-буфер",
            variable=self.zbuffer, command=self.update_scene
        ).pack(anchor="w", pady=3)

        ttk.Button(panel, text="Сбросить параметры",
                   command=self.reset).pack(fill="x", pady=(12, 5))
        self.rotation_button = ttk.Button(
            panel, command=lambda: self.toggle_animation("objects")
        )
        self.rotation_button.pack(fill="x", pady=3)
        self.orbit_button = ttk.Button(
            panel, command=lambda: self.toggle_animation("camera")
        )
        self.orbit_button.pack(fill="x", pady=3)
        self.update_animation_buttons()

        self.status = ttk.Label(panel, text="Готово", wraplength=245)
        self.status.pack(anchor="w", pady=(12, 0))

        ttk.Label(
            panel,
            text="Объекты: куб, сфера и чайник.\n"
                 "Все вычисления и закраска выполняются программно.",
            wraplength=245, justify="left"
        ).pack(anchor="w", pady=(12, 0))

    def add_slider(self, parent, label, variable, low, high):
        block = ttk.Frame(parent)
        block.pack(fill="x", pady=3)
        ttk.Label(block, text=label).pack(anchor="w")
        slider = ttk.Scale(
            block, from_=low, to=high, variable=variable,
            command=lambda value: self.update_scene()
        )
        slider.pack(fill="x")

    def get_camera_position(self):
        angle = math.radians(self.camera_angle.get())
        distance = self.camera_distance.get()
        height = self.camera_height.get()
        return (
            distance * math.sin(angle),
            height,
            distance * math.cos(angle)
        )

    def update_scene(self):
        angles = (
            math.radians(self.angle_x.get()),
            math.radians(self.angle_y.get()),
            math.radians(self.angle_z.get())
        )
        camera = Camera(self.get_camera_position())

        encoded = render_scene(
            self.objects, angles, self.scale.get(), camera,
            self.culling.get(), self.zbuffer.get()
        )
        self.photo = tk.PhotoImage(master=self.canvas, data=encoded, format="PNG")
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

        mode = "Z-буфер включён" if self.zbuffer.get() else "Z-буфер выключен"
        cull = "отсечение включено" if self.culling.get() else "отсечение выключено"
        self.status.config(text=f"{mode}\n{cull}\nКамера: {tuple(round(v, 2) for v in camera.position)}")

    def reset(self):
        self.stop_animation()
        self.update_animation_buttons()
        self.angle_x.set(20)
        self.angle_y.set(25)
        self.angle_z.set(0)
        self.scale.set(1.0)
        self.camera_angle.set(35)
        self.camera_height.set(2.2)
        self.camera_distance.set(7.0)
        self.culling.set(True)
        self.zbuffer.set(True)
        self.update_scene()

    def update_animation_buttons(self):
        self.rotation_button.config(text=(
            "Остановить вращение" if self.animation_mode == "objects" else "Вращать объекты"
        ))
        self.orbit_button.config(text=(
            "Остановить облёт" if self.animation_mode == "camera" else "Облететь сцену"
        ))

    def stop_animation(self):
        self.animation_mode = None
        if self.animation_job is not None:
            self.root.after_cancel(self.animation_job)
            self.animation_job = None

    def toggle_animation(self, mode):
        was_running = self.animation_mode == mode
        self.stop_animation()
        if not was_running:
            self.animation_mode = mode
            self.animate()
        self.update_animation_buttons()

    def animate(self):
        if self.animation_mode == "objects":
            self.angle_y.set((self.angle_y.get() + 2 + 180) % 360 - 180)
        else:
            self.camera_angle.set((self.camera_angle.get() + 0.8) % 360)
        self.update_scene()
        self.animation_job = self.root.after(40, self.animate)


if __name__ == "__main__":
    window = tk.Tk()
    app = GraphicsLab(window)
    window.mainloop()
