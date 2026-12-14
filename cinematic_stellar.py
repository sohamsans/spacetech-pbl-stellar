import taichi as ti
import numpy as np
import math
import time
import os

# Initialize Taichi on GPU (Headless compute mode)
ti.init(arch=ti.cuda)

# ==============================================================================
# PHASE 1: MATHEMATICAL FRAMEWORK & STATE CLASSES
# ==============================================================================

class AstroConstants:
    G = 0.002              
    k_B = 0.1              
    m_H = 1.0              
    a = 0.002              
    c = 15.0               
    M_sun = 1000.0         
    Chandra_Limit = 1.44 * M_sun
    TOV_Limit = 2.5 * M_sun 

@ti.dataclass
class StarState:
    mass: ti.f32
    radius: ti.f32
    mu: ti.f32
    phase: ti.i32 
    time: ti.f32 

# ==============================================================================
# PHASE 2: THE SPH SOLVER & DISK DYNAMICS
# ==============================================================================

MAX_PARTICLES = 16384 
SMOOTHING_LEN = 0.15
DT = 0.005 

pos = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
vel = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)
acc = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES) 
density = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
pressure = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
temperature = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
mass_p = ti.field(dtype=ti.f32, shape=MAX_PARTICLES)
colors = ti.Vector.field(3, dtype=ti.f32, shape=MAX_PARTICLES)

global_state = StarState.field(shape=())

@ti.kernel
def init_star():
    global_state[None].mass = 5.0 * AstroConstants.M_sun 
    global_state[None].radius = 1.2
    global_state[None].mu = 0.61
    global_state[None].phase = 0
    global_state[None].time = 0.0
    
    for i in pos:
        r = global_state[None].radius * ti.pow(ti.random(), 1.0/3.0)
        theta = ti.random() * 2.0 * math.pi
        phi = ti.math.acos(2.0 * ti.random() - 1.0)
        
        pos[i] = ti.Vector([
            r * ti.math.sin(phi) * ti.math.cos(theta),
            r * ti.math.sin(phi) * ti.math.sin(theta),
            r * ti.math.cos(phi)
        ])
        
        core_temp = 500.0 
        surface_temp = 100.0
        temperature[i] = surface_temp + (core_temp - surface_temp) * (1.0 - (r / global_state[None].radius))
        
        mass_p[i] = global_state[None].mass / MAX_PARTICLES
        vel[i] = ti.Vector([0.0, 0.0, 0.0])
        acc[i] = ti.Vector([0.0, 0.0, 0.0])

@ti.func
def W(r, h):
    res = 0.0
    if 0 <= r and r <= h:
        res = (315.0 / (64.0 * math.pi * h**9)) * (h**2 - r**2)**3
    return res

@ti.func
def grad_W_spiky(r_vec, r_norm, h):
    res = ti.Vector([0.0, 0.0, 0.0])
    if 0 < r_norm and r_norm <= h:
        coeff = - (45.0 / (math.pi * h**6)) * (h - r_norm)**2
        res = coeff * (r_vec / r_norm)
    return res

@ti.kernel
def compute_physics():
    for i in pos:
        rho = 0.0
        for j in range(MAX_PARTICLES):
            r_vec = pos[i] - pos[j]
            r_norm = r_vec.norm()
            if r_norm < SMOOTHING_LEN:
                rho += mass_p[j] * W(r_norm, SMOOTHING_LEN)
        
        density[i] = ti.max(rho, 0.1) 
        
        safe_temp = ti.max(temperature[i], 1.0)
        p_gas = (density[i] * AstroConstants.k_B * safe_temp) / global_state[None].mu
        p_rad = AstroConstants.a * ti.pow(safe_temp, 4)
        p_deg = 2.0 * ti.pow(density[i], 5.0/3.0) 
        
        if global_state[None].phase >= 2: 
            p_deg = 0.0 
        if global_state[None].phase == 3: 
            p_gas = 0.0
            p_rad = 0.0 

        pressure[i] = p_gas + p_rad + p_deg

@ti.kernel
def compute_forces():
    for i in pos:
        f_press = ti.Vector([0.0, 0.0, 0.0])
        f_grav = ti.Vector([0.0, 0.0, 0.0])
        
        for j in range(MAX_PARTICLES):
            if i != j:
                r_vec = pos[i] - pos[j]
                r_norm = r_vec.norm()
                
                if 0.001 < r_norm and r_norm < SMOOTHING_LEN:
                    term = (pressure[i] / (density[i]**2)) + (pressure[j] / (density[j]**2))
                    f_press -= mass_p[j] * term * grad_W_spiky(r_vec, r_norm, SMOOTHING_LEN)
                
                eps = 0.1
                r_norm_soft = ti.sqrt(r_norm**2 + eps**2)
                f_grav -= (AstroConstants.G * mass_p[j] * r_vec) / (r_norm_soft**3)

        acc[i] = f_press + f_grav
        acc[i] += -0.02 * pos[i] 

@ti.kernel
def integrate_and_disk_dynamics():
    global_state[None].time += DT
    Rs = (2.0 * AstroConstants.G * global_state[None].mass) / (AstroConstants.c**2)
    
    for i in pos:
        r_norm = pos[i].norm()
        if global_state[None].phase == 2:
            if abs(pos[i].x) < 0.3 and abs(pos[i].z) < 0.3 and r_norm > 0.2:
                jet_dir = 1.0 if pos[i].y > 0 else -1.0
                acc[i].y += jet_dir * 40.0 
                acc[i].x -= pos[i].x * 10.0
                acc[i].z -= pos[i].z * 10.0

        elif global_state[None].phase == 3:
            if r_norm > Rs:
                acc[i].y -= pos[i].y * 25.0 
                spin_dir = ti.Vector([-pos[i].z, 0.0, pos[i].x]).normalized()
                orbital_velocity = spin_dir * (14.0 / ti.sqrt(ti.max(r_norm, 0.1)))
                vel[i] = vel[i] * 0.85 + orbital_velocity * 0.15
                acc[i] -= (pos[i] / r_norm) * 2.5
            else:
                vel[i] = ti.Vector([0.0, 0.0, 0.0])
                acc[i] = ti.Vector([0.0, 0.0, 0.0])
                pos[i] = (pos[i] / r_norm) * (Rs * ti.random()) 

        vel[i] += acc[i] * DT
        
        v_norm = vel[i].norm()
        max_v = 2.0
        if global_state[None].phase == 1: max_v = 4.0 
        if global_state[None].phase == 2: max_v = 35.0 
        if global_state[None].phase == 3: max_v = 15.0 
            
        if v_norm > max_v:
            vel[i] = (vel[i] / v_norm) * max_v
            
        damping = 0.96 if global_state[None].phase != 3 else 0.99
        vel[i] *= damping 
        pos[i] += vel[i] * DT

# ==============================================================================
# CINEMATIC TRIGGERS & COLOR MAPPING
# ==============================================================================

@ti.kernel
def trigger_wolfrayet():
    global_state[None].phase = 1
    for i in pos:
        r_norm = pos[i].norm()
        if r_norm > 0.3:
            vel[i] += (pos[i] / ti.max(r_norm, 0.001)) * 3.0
            temperature[i] = 150.0 
        else:
            temperature[i] = 800.0 

@ti.kernel
def trigger_hypernova():
    global_state[None].phase = 2
    for i in pos:
        r_norm = pos[i].norm()
        if abs(pos[i].x) < 0.2 and abs(pos[i].z) < 0.2:
            jet_dir = 1.0 if pos[i].y > 0 else -1.0
            vel[i].y += jet_dir * 40.0
            temperature[i] = 2500.0 
        elif r_norm > 0.1:
            vel[i] += (pos[i] / ti.max(r_norm, 0.001)) * 18.0
            temperature[i] = 1000.0 
        else:
            temperature[i] = 200.0

@ti.kernel
def trigger_accretion_disk():
    global_state[None].phase = 3
    for i in pos:
        temperature[i] = 500.0 

@ti.kernel
def update_fancy_colors():
    time_val = global_state[None].time
    Rs = (2.0 * AstroConstants.G * global_state[None].mass) / (AstroConstants.c**2)
    
    for i in pos:
        r_norm = pos[i].norm()
        v_norm = vel[i].norm()
        
        if global_state[None].phase == 0:
            t_norm = ti.math.clamp(temperature[i] / 500.0, 0.0, 1.0)
            colors[i] = ti.Vector([t_norm * 0.5, 0.8 * t_norm + 0.2, 1.0])
        elif global_state[None].phase == 1:
            if r_norm < 0.4:
                colors[i] = ti.Vector([1.0, 0.9, 0.6])
            else:
                turbulence = ti.math.sin(r_norm * 10.0 - time_val * 5.0) * 0.5 + 0.5
                colors[i] = ti.Vector([0.8 + turbulence * 0.2, 0.2 * turbulence, 0.1])
        elif global_state[None].phase == 2:
            if abs(pos[i].x) < 0.4 and abs(pos[i].z) < 0.4 and abs(pos[i].y) > 0.5:
                speed_hue = ti.math.clamp(v_norm / 35.0, 0.0, 1.0)
                colors[i] = ti.Vector([0.8 - speed_hue*0.4, 0.5 - speed_hue*0.3, 1.0]) 
            else:
                t_norm = ti.math.clamp(temperature[i] / 1000.0, 0.0, 1.0)
                colors[i] = ti.Vector([1.0, t_norm * 0.6, t_norm * 0.2])
        elif global_state[None].phase == 3:
            if r_norm <= Rs * 1.1:
                colors[i] = ti.Vector([0.0, 0.0, 0.0]) 
            else:
                speed_factor = ti.math.clamp(v_norm / 15.0, 0.0, 1.0)
                colors[i] = ti.Vector([0.5 + speed_factor * 0.5, 0.1 + speed_factor * 0.7, 0.5 - speed_factor * 0.3])

# ==============================================================================
# EXPORT ENGINE: WRITING PLY FILES FOR BLENDER
# ==============================================================================

def export_to_ply(frame_idx, pos_data, color_data, export_dir="export"):
    """Writes particle data to a standard .ply file format readable by Blender."""
    filename = os.path.join(export_dir, f"frame_{frame_idx:04d}.ply")
    
    # Convert colors from [0.0, 1.0] to [0, 255] integer
    color_data_int = np.clip(color_data * 255.0, 0, 255).astype(np.uint8)
    
    with open(filename, 'w') as f:
        # PLY Header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pos_data)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        # PLY Data body
        for i in range(len(pos_data)):
            p = pos_data[i]
            c = color_data_int[i]
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")

# ==============================================================================
# HEADLESS SIMULATION LOOP
# ==============================================================================
def run_headless_simulation():
    print("================================================================")
    print(">>> HOLLYWOOD PIPELINE: HEADLESS EXPORT INITIATED <<<")
    print("================================================================")
    
    export_dir = "export"
    os.makedirs(export_dir, exist_ok=True)
    print(f"Directory '{export_dir}/' ready.")

    init_star()
    
    # Simulation settings
    total_frames = 600       # Generate 600 frames (25 seconds of footage at 24fps)
    physics_steps_per_frame = 3 # Run physics at higher precision than frame export
    
    for frame in range(total_frames):
        seq_time = frame * (DT * physics_steps_per_frame)
        
        # --- Cinematic Story Director ---
        if seq_time > 4.0 and global_state[None].phase == 0:
            print(f"\n[Frame {frame}] Phase 2: Wolf-Rayet Instability...")
            trigger_wolfrayet()
        elif seq_time > 11.0 and global_state[None].phase == 1:
            print(f"\n[Frame {frame}] Phase 3: HYPERNOVA DETONATION & GAMMA-RAY BURST!")
            trigger_hypernova()
        elif seq_time > 18.0 and global_state[None].phase == 2:
            print(f"\n[Frame {frame}] Phase 4: Black Hole Singularity. Forming Keplerian Accretion Disk...")
            trigger_accretion_disk()

        # --- Physics Compute ---
        for _ in range(physics_steps_per_frame):
            compute_physics()
            compute_forces()
            integrate_and_disk_dynamics()
            
        update_fancy_colors()
        
        # --- Export Data to Disk ---
        # Pull GPU arrays down to CPU memory (NumPy)
        pos_np = pos.to_numpy()
        colors_np = colors.to_numpy()
        
        export_to_ply(frame, pos_np, colors_np, export_dir)
        
        # Progress Bar
        if frame % 10 == 0:
            progress = (frame / total_frames) * 100
            print(f"Simulating & Exporting: [{int(progress)}%] Frame {frame:04d} / {total_frames}")

    print("\n>>> EXPORT COMPLETE! <<<")
    print(f"Generated 600 .ply files in the '{export_dir}/' folder.")
    print("Proceed to Blender for Volumetric Rendering.")

if __name__ == "__main__":
    run_headless_simulation()