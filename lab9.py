import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, ttk


script_file = globals().get("__file__")
PROJECT_DIR = Path(script_file).resolve().parent if script_file else Path.cwd()
if not script_file and not (PROJECT_DIR / "lab8.py").is_file():
    PROJECT_DIR = Path.home() / "Documents" / "ChatGPT" / "KG9"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from lab8 import (
    BACKGROUND, HEIGHT, WIDTH, Camera, apply_matrix, dot, edge_function,
    encode_frame, load_obj, mul, normalize, rasterize_triangle, rotation_matrix, sub,
)


GOURAUD = "Гуро — Ламберт"
TOON = "Фонг — туншейдинг"
TEXTURED = "Текстурирование"
DEFAULT_COLOR = (87, 181, 244)
DEFAULT_ANGLES = (15, 25, 0)
DEFAULT_LIGHT = (2.5, 3.8, 4.0)


# Часть 0. Камера из лабораторной №8

DEFAULT_CAMERA_POSITION = (2.3, 1.8, 7.6)
CAMERA_STEP = 0.25
CAMERA_TURN = math.radians(4)
SPHERE_MIN_DISTANCE = 3.2
SOLIDS_MIN_DISTANCE = 4.5
MAX_CAMERA_DISTANCE = 24.0
CAMERA_KEYS = {
    "w": ("height", 1), "ц": ("height", 1), "cyrillic_tse": ("height", 1),
    "s": ("height", -1), "ы": ("height", -1), "cyrillic_yeru": ("height", -1),
    "a": ("orbit", -1), "ф": ("orbit", -1), "cyrillic_ef": ("orbit", -1),
    "d": ("orbit", 1), "в": ("orbit", 1), "cyrillic_ve": ("orbit", 1),
    "z": ("zoom", 1), "я": ("zoom", 1), "cyrillic_ya": ("zoom", 1),
    "x": ("zoom", -1), "ч": ("zoom", -1), "cyrillic_che": ("zoom", -1),
}


# Общая подготовка сцены и интерполяция

def create_scene():
    models = PROJECT_DIR / "models"
    sphere = load_obj(PROJECT_DIR / "sphere.obj", (0, 0, 0), DEFAULT_COLOR, 1.65)
    solids = (
        load_obj(models / "tetrahedron_regular.obj", (-2.0, 0, 0), DEFAULT_COLOR, 0.72),
        load_obj(PROJECT_DIR / "cube.obj", (0, 0, 0), DEFAULT_COLOR, 0.78),
        load_obj(models / "octahedron_regular.obj", (2.05, 0, 0), DEFAULT_COLOR, 1.24),
    )
    return sphere, solids


def interpolate(values, weights):
    return tuple(
        sum(weight * component for weight, component in zip(weights, channel))
        for channel in zip(*values)
    )


def rgb(values):
    return tuple(max(0, min(255, round(value))) for value in values)


def bilinear_weights(u, v):
    return ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)


def quad_chart(vertices):
    a, b, c, d = vertices
    axis_x, axis_y, diagonal = sub(b, a), sub(d, a), sub(c, a)
    xx, xy, yy = dot(axis_x, axis_x), dot(axis_x, axis_y), dot(axis_y, axis_y)
    dx, dy = dot(diagonal, axis_x), dot(diagonal, axis_y)
    determinant = xx * yy - xy * xy
    cx = (yy * dx - xy * dy) / determinant
    cy = (xx * dy - xy * dx) / determinant
    return ((0.0, 0.0), (1.0, 0.0), (cx, cy), (0.0, 1.0))


def quad_weights(x, y, dx, dy):
    b = 1 + x * dy + y * dx
    discriminant = max(0.0, b * b - 4 * dx * dy * x * y)
    uv = 2 * x * y / (b + math.sqrt(discriminant))
    u = max(0.0, min(1.0, x - dx * uv))
    v = max(0.0, min(1.0, y - dy * uv))
    return bilinear_weights(u, v)


def quad_fragment(shade, chart, corner):
    bx, by = chart[corner]
    cx, cy = chart[corner + 1]
    dx, dy = chart[2][0] - 1, chart[2][1] - 1

    def fragment(weights):
        _, wb, wc = weights
        x, y = wb * bx + wc * cx, wb * by + wc * cy
        return shade(quad_weights(x, y, dx, dy))

    return fragment


# Часть 1. Освещение и шейдинг Гуро — Ламберт

def lambert(normal, position, light_position):
    light_direction = normalize(sub(light_position, position))
    return max(0.0, dot(normal, light_direction))


def gouraud_shader(positions, normals, light_position, base_color):
    colors = [
        tuple(channel * lambert_value for channel in base_color)
        for lambert_value in (
            lambert(normal, point, light_position)
            for normal, point in zip(normals, positions)
        )
    ]

    def fragment(weights):
        return rgb(interpolate(colors, weights))

    return fragment


# Часть 2. Шейдинг Фонга и туншейдинг

def toon_intensity(diffuse):
    if diffuse < 0.05:
        return 0.14
    if diffuse < 0.35:
        return 0.38
    if diffuse < 0.7:
        return 0.68
    return 1.0


def toon_shader(positions, normals, light_position, base_color):
    def fragment(weights):
        normal = normalize(interpolate(normals, weights))
        point = interpolate(positions, weights)
        intensity = toon_intensity(lambert(normal, point, light_position))
        return rgb(channel * intensity for channel in base_color)

    return fragment


# Часть 3. Текстурирование

TEXTURE_SIZE = 64


def make_texture():
    palette = ((36, 110, 150), (72, 177, 174), (230, 160, 65), (165, 88, 125))
    pixels = []
    for y in range(TEXTURE_SIZE):
        row = []
        for x in range(TEXTURE_SIZE):
            tile_x, local_x = divmod(x, 8)
            tile_y, local_y = divmod(y, 8)
            color = palette[(tile_x + 2 * tile_y) % len(palette)]
            if local_x == 0 or local_y == 0:
                color = (24, 35, 54)
            elif 2 <= local_x <= 3 and 4 <= local_y <= 5:
                color = (246, 235, 190)
            row.append(color)
        pixels.append(row)
    return pixels


TEXTURE = make_texture()


def sample_texture(u, v):
    x = max(0.0, min(1.0, u)) * (TEXTURE_SIZE - 1)
    y = (1 - max(0.0, min(1.0, v))) * (TEXTURE_SIZE - 1)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, TEXTURE_SIZE - 1), min(y0 + 1, TEXTURE_SIZE - 1)
    corners = (TEXTURE[y0][x0], TEXTURE[y0][x1], TEXTURE[y1][x1], TEXTURE[y1][x0])
    return rgb(interpolate(corners, bilinear_weights(x - x0, y - y0)))


def textured_shader(texcoords):

    def fragment(weights):
        return sample_texture(*interpolate(texcoords, weights))

    return fragment


def texture_triangle(shade, corner):
    def fragment(weights):
        wa, wb, wc = weights
        return shade((wa, wb, wc, 0) if corner == 1 else (wa, 0, wb, wc))

    return fragment


# Общая растеризация

def render_frame(meshes, camera, mode, angles, scale, translation, light_position,
                 base_color=DEFAULT_COLOR):
    frame = [BACKGROUND] * (WIDTH * HEIGHT)
    zbuffer = [float("inf")] * len(frame)
    rotation = rotation_matrix(angles)

    for mesh in meshes:
        model = mesh.model_matrix(rotation, scale, translation)
        world = [apply_matrix(model, (*vertex, 1))[:3] for vertex in mesh.vertices]
        projected = [camera.project(vertex) for vertex in world]
        world_normals = [apply_matrix(rotation, normal) for normal in mesh.normals]

        for face in mesh.faces:
            points = [projected[i] for i in face.vertices]
            if any(point is None for point in points):
                continue
            chart = None
            if mode == TEXTURED:
                texcoords = tuple(mesh.texcoords[i] for i in face.uv_indices)
                shade = textured_shader(texcoords)
            else:
                positions = [world[i] for i in face.vertices]
                normals = [world_normals[i] for i in face.normal_indices]
                make_shader = gouraud_shader if mode == GOURAUD else toon_shader
                shade = make_shader(positions, normals, light_position, base_color)
                if len(points) == 4:
                    chart = quad_chart(positions)
            a = points[0]

            for corner in range(1, len(points) - 1):
                b, c = points[corner:corner + 2]
                if edge_function(a, b, c[0], c[1]) <= 0:
                    continue
                fragment = shade
                if chart is not None:
                    fragment = quad_fragment(shade, chart, corner)
                elif mode == TEXTURED and len(points) == 4:
                    fragment = texture_triangle(shade, corner)
                rasterize_triangle(frame, zbuffer, a, b, c, None, True, fragment=fragment)

    return frame


# Интерфейс и запуск

class LightingLab:
    def __init__(self, root):
        self.root = root
        root.title("Лабораторная работа №9 — Освещение и текстурирование")
        root.resizable(False, False)
        self.sphere, self.solids = create_scene()
        self.camera_position = DEFAULT_CAMERA_POSITION
        self.mode = tk.StringVar(master=root, value=GOURAUD)
        self.angles = self.variables(DEFAULT_ANGLES)
        self.scale = tk.DoubleVar(master=root, value=1)
        self.translation = self.variables((0, 0, 0))
        self.light = self.variables(DEFAULT_LIGHT)
        self.base_color = DEFAULT_COLOR
        self.photo = None
        self.draw_job = None
        self.build_interface()
        root.bind("<KeyPress>", self.move_camera, add="+")
        self.canvas.focus_set()
        self.draw()

    def variables(self, values):
        return tuple(tk.DoubleVar(master=self.root, value=value) for value in values)

    def build_interface(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack()
        self.canvas = tk.Canvas(main, width=WIDTH, height=HEIGHT, highlightthickness=0,
                                takefocus=True)
        self.canvas.grid(row=0, column=0, padx=(0, 12))
        self.canvas.bind("<Button-1>", lambda event: self.canvas.focus_set())
        self.canvas_image = self.canvas.create_image(0, 0, anchor="nw")

        panel = ttk.Frame(main)
        panel.grid(row=0, column=1, sticky="new")
        ttk.Label(panel, text="Режим отрисовки").pack(anchor="w")
        modes = ttk.Combobox(
            panel, textvariable=self.mode, values=(GOURAUD, TOON, TEXTURED),
            state="readonly", width=27,
        )
        modes.pack(fill="x", pady=(3, 6))
        modes.bind("<<ComboboxSelected>>", self.change_mode)
        self.scene_label = ttk.Label(panel, text="Сфера", wraplength=230)
        self.scene_label.pack(anchor="w", pady=(0, 8))

        tabs = ttk.Notebook(panel)
        tabs.pack(fill="x")
        transforms = ttk.Frame(tabs, padding=8)
        self.lighting_tab = ttk.Frame(tabs, padding=8)
        self.tabs = tabs
        tabs.add(transforms, text="Преобразования")
        tabs.add(self.lighting_tab, text="Свет")

        for axis, variable in zip("XYZ", self.angles):
            self.add_slider(transforms, f"Поворот {axis}", variable, -180, 180)
        self.add_slider(transforms, "Масштаб", self.scale, 0.5, 1.4)
        for axis, variable in zip("XYZ", self.translation):
            self.add_slider(transforms, f"Перенос {axis}", variable, -1.5, 1.5)

        for axis, variable in zip("XYZ", self.light):
            self.add_slider(self.lighting_tab, f"Источник света {axis}", variable, -6, 6)
        self.color_button = ttk.Button(self.lighting_tab, command=self.choose_color)
        self.color_button.pack(fill="x", pady=(8, 0))
        self.update_color_label()
        ttk.Button(panel, text="Сбросить параметры", command=self.reset).pack(fill="x", pady=8)
        ttk.Label(
            panel,
            text="Камера\nW/S — подняться и опуститься\nA/D — облёт влево и вправо\n"
                 "Z/X — приблизиться и отдалиться",
        ).pack(anchor="w")

    def add_slider(self, parent, label, variable, low, high):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        value = ttk.Label(row, width=6, anchor="e", text=f"{variable.get():.2f}")
        value.pack(side="right")

        def update(*_):
            value.config(text=f"{variable.get():.2f}")
            self.queue_draw()

        ttk.Scale(parent, variable=variable, from_=low, to=high).pack(fill="x")
        variable.trace_add("write", update)

    def change_mode(self, event=None):
        textured = self.mode.get() == TEXTURED
        self.scene_label.config(text="Тетраэдр, куб и октаэдр" if textured else "Сфера")
        if textured:
            self.tabs.select(0)
        self.tabs.tab(self.lighting_tab, state="disabled" if textured else "normal")
        self.queue_draw()

    def update_color_label(self):
        color = "#{:02x}{:02x}{:02x}".format(*self.base_color)
        self.color_button.config(text=f"Цвет объекта {color}")

    def choose_color(self):
        selected, _ = colorchooser.askcolor(self.base_color, parent=self.root, title="Цвет объекта")
        if selected is not None:
            self.base_color = rgb(selected)
            self.update_color_label()
            self.queue_draw()

    # Часть 0. Управление камерой

    def move_camera(self, event):
        movement = CAMERA_KEYS.get(event.char.lower()) or CAMERA_KEYS.get(event.keysym.lower())
        if movement is None:
            return

        axis, sign = movement
        target = self.camera_target()
        if axis == "orbit":
            self.place_camera(target, orbit=sign * CAMERA_TURN)
        elif axis == "height":
            self.place_camera(target, height=sign * CAMERA_STEP)
        else:
            self.place_camera(target, approach=sign * CAMERA_STEP)
        self.queue_draw()
        return "break"

    def camera_target(self):
        return tuple(v.get() for v in self.translation)

    def place_camera(self, target, *, orbit=0.0, approach=0.0, height=0.0):
        x, y, z = sub(self.camera_position, target)
        offset = (x, y + height, z)
        distance = math.hypot(*offset)
        if distance < 1e-8:
            offset = DEFAULT_CAMERA_POSITION
            distance = math.hypot(*offset)

        minimum = SOLIDS_MIN_DISTANCE if self.mode.get() == TEXTURED else SPHERE_MIN_DISTANCE
        radius = max(minimum, min(MAX_CAMERA_DISTANCE, distance - approach))
        if orbit:
            offset = apply_matrix(rotation_matrix((0, orbit, 0)), offset)
        offset = mul(offset, radius / distance)
        self.camera_position = tuple(value + delta for value, delta in zip(target, offset))

    # Общие действия интерфейса

    def reset(self):
        for variables, defaults in (
            (self.angles, DEFAULT_ANGLES), (self.translation, (0, 0, 0)), (self.light, DEFAULT_LIGHT),
        ):
            for variable, value in zip(variables, defaults):
                variable.set(value)
        self.scale.set(1)
        self.base_color = DEFAULT_COLOR
        self.camera_position = DEFAULT_CAMERA_POSITION
        self.update_color_label()
        self.queue_draw()

    def queue_draw(self):
        if self.draw_job is None:
            self.draw_job = self.root.after(25, self.draw)

    def draw(self):
        self.draw_job = None
        mode = self.mode.get()
        meshes = self.solids if mode == TEXTURED else (self.sphere,)
        target = self.camera_target()
        self.place_camera(target)
        camera = Camera(self.camera_position, target)
        frame = render_frame(
            meshes, camera, mode, tuple(math.radians(v.get()) for v in self.angles),
            self.scale.get(), target,
            tuple(v.get() for v in self.light), self.base_color,
        )
        self.photo = tk.PhotoImage(master=self.canvas, data=encode_frame(frame), format="PNG")
        self.canvas.itemconfigure(self.canvas_image, image=self.photo)


if __name__ == "__main__":
    window = tk.Tk()
    try:
        app = LightingLab(window)
    except Exception:
        window.destroy()
        raise
    window.mainloop()
