import taichi as ti
import numpy as np
from PIL import Image
import math

ti.init(arch=ti.gpu)

WIDTH, HEIGHT = 800, 800
IMAGE_SIZE = (400, 400) 
SPEED = 0.005
HOLD_FRAMES = 300

def load_processed_data(path_a, path_b, size):
    def get_data(path):
        try:
            img = Image.open(path).resize(size).convert('RGB')
        except FileNotFoundError:
            print(f"Error: Missing {path}")
            exit()
        data = np.asarray(img)
        colors = data.reshape(-1, 3)
        brightness = np.mean(colors, axis=1)
        
        x = np.arange(size[0])
        y = np.arange(size[1])
        xv, yv = np.meshgrid(x, y)
        coords = np.stack((xv.flatten(), yv.flatten()), axis=1)
        return coords, colors, brightness

    coords_a, colors_a, bright_a = get_data(path_a)
    coords_b, _, bright_b = get_data(path_b)

    sort_a = np.argsort(bright_a)
    sort_b = np.argsort(bright_b)

    sorted_start = coords_a[sort_a]
    sorted_color = colors_a[sort_a]
    sorted_end = coords_b[sort_b]

    off_x = (WIDTH - size[0]) / 2
    off_y = (HEIGHT - size[1]) / 2
    
    sorted_start = ((sorted_start + [off_x, off_y]) / [WIDTH, HEIGHT]).astype(np.float32)
    sorted_end = ((sorted_end + [off_x, off_y]) / [WIDTH, HEIGHT]).astype(np.float32)

    sorted_start[:, 1] = 1.0 - sorted_start[:, 1]
    sorted_end[:, 1] = 1.0 - sorted_end[:, 1]
    
    sorted_color = sorted_color.astype(np.uint32)
    colors_int = (sorted_color[:, 0] << 16) + (sorted_color[:, 1] << 8) + sorted_color[:, 2]
    colors_int = colors_int.astype(np.int32)
    
    return sorted_start, sorted_end, colors_int

# Make sure 'assets' folder exists or change paths here
start_np, end_np, colors_np = load_processed_data("assets/start.jpg", "assets/end.jpg", IMAGE_SIZE)
n_particles = len(start_np)

pos = ti.Vector.field(2, dtype=ti.f32, shape=n_particles)
target = ti.Vector.field(2, dtype=ti.f32, shape=n_particles)
origin = ti.Vector.field(2, dtype=ti.f32, shape=n_particles)
colors = ti.field(dtype=ti.i32, shape=n_particles)

origin.from_numpy(start_np)
target.from_numpy(end_np)
colors.from_numpy(colors_np)

@ti.kernel
def update_particles(t: ti.f32, raw_time: ti.f32):
    for i in range(n_particles):
        noise_strength = 1.0 - t
        noise_mag = 0.05 * ti.sin(t * 3.14159) * noise_strength
        
        wave = 0.0
        if t > 0:
            wave = ti.sin(origin[i].y * 10.0 + raw_time * 5.0) * noise_mag
        
        pos[i] = origin[i] + (target[i] - origin[i]) * t
        pos[i].x += wave

gui = ti.GUI("Taichi Morph", res=(WIDTH, HEIGHT), background_color=0x111111)

frame = 0

while gui.running:
    if frame < HOLD_FRAMES:
        t = 0.0
        active_time = 0.0
    else:
        active_frame = frame - HOLD_FRAMES
        t = min(active_frame * SPEED, 1.0)
        active_time = active_frame * SPEED
    
    update_particles(t, active_time)
    
    gui.circles(pos.to_numpy(), radius=1.5, color=colors.to_numpy())
    gui.show()
    
    if t < 1.0:
        frame += 1