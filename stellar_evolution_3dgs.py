import taichi as ti
import numpy as np
import math
import os
import csv

# Initialize Taichi on GPU (Headless compute mode)
ti.init(arch=ti.cuda)

# ==============================================================================
# PHASE 1: MATHEMATICAL FRAMEWORK & CONSTANTS
# ==============================================================================

class AstroConstants:
    G = 0.002              
    k_B = 0.1              
    a = 0.002              
    c = 15.0               
    M_sun = 1000.0         

@ti.dataclass
class StarState:
    mass: ti.f32
    radius: ti.f32
    mu: ti.f32
    phase: ti.i32 
    time: ti.f32 

# ==============================================================================
# PHASE 2: HIGH-FIDELITY SPH SOLVER
# ==============================================================================

MAX_PARTICLES = 32768 # Masterpiece Density (Takes longer to sim, looks incredible)
SMOOTHING_LEN = 0.12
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
    global_state[None].mass = 0.3 * AstroConstants.M_sun # Start as a Red Dwarf
    global_state[None].radius = 0.5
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
        
        core_temp = 50.0 # Cool red dwarf
        surface_temp = 10.0
        temperature[i] = surface_temp + (core_temp - surface_temp) * (1.0 - (r / global_state[None].radius))
        mass_p[i] = global_state[None].mass / MAX_PARTICLES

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
        
        if global_state[None].phase >= 5: # Supernova/Pulsar
            p_deg = 0.0 
        if global_state[None].phase == 6: # Black Hole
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
        acc[i] += -0.05 * pos[i] # Keep centered

@ti.kernel
def integrate_and_kinematics():
    global_state[None].time += DT
    Rs = (2.0 * AstroConstants.G * global_state[None].mass) / (AstroConstants.c**2)
    phase = global_state[None].phase
    
    for i in pos:
        r_norm = pos[i].norm()
        
        # Supernova / Pulsar Jets (Phase 5)
        if phase == 5:
            if abs(pos[i].x) < 0.2 and abs(pos[i].z) < 0.2 and r_norm > 0.1:
                jet_dir = 1.0 if pos[i].y > 0 else -1.0
                acc[i].y += jet_dir * 50.0 
                acc[i].x -= pos[i].x * 15.0
                acc[i].z -= pos[i].z * 15.0
            # Pulsar Spin
            if r_norm < 0.15:
                spin_dir = ti.Vector([-pos[i].z, 0.0, pos[i].x]).normalized()
                acc[i] += spin_dir * 60.0

        # Accretion Disk (Phase 6)
        elif phase == 6:
            if r_norm > Rs:
                acc[i].y -= pos[i].y * 30.0 
                spin_dir = ti.Vector([-pos[i].z, 0.0, pos[i].x]).normalized()
                orbital_velocity = spin_dir * (18.0 / ti.sqrt(ti.max(r_norm, 0.1)))
                vel[i] = vel[i] * 0.8 + orbital_velocity * 0.2
                acc[i] -= (pos[i] / r_norm) * 3.0
            else:
                vel[i] = ti.Vector([0.0, 0.0, 0.0])
                acc[i] = ti.Vector([0.0, 0.0, 0.0])
                pos[i] = (pos[i] / r_norm) * (Rs * ti.random()) 

        vel[i] += acc[i] * DT
        
        # Velocity Clamping per phase
        max_v = 3.0
        if phase == 2: max_v = 5.0  # Red Giant expansion
        if phase == 4: max_v = 8.0  # Wolf-Rayet winds
        if phase == 5: max_v = 40.0 # Supernova blast
        if phase == 6: max_v = 20.0 # Disk swirl
            
        if vel[i].norm() > max_v:
            vel[i] = (vel[i] / vel[i].norm()) * max_v
            
        damping = 0.96 if phase != 6 else 0.99
        vel[i] *= damping 
        pos[i] += vel[i] * DT

# ==============================================================================
# CINEMATIC STORY TRIGGERS (THE ACCRETION JOURNEY)
# ==============================================================================

@ti.kernel
def trigger_main_sequence():
    global_state[None].phase = 1
    global_state[None].mass = 1.0 * AstroConstants.M_sun
    for i in pos:
        mass_p[i] = global_state[None].mass / MAX_PARTICLES
        temperature[i] = 120.0 if pos[i].norm() < 0.3 else 30.0

@ti.kernel
def trigger_red_giant():
    global_state[None].phase = 2
    global_state[None].mass = 1.5 * AstroConstants.M_sun
    for i in pos:
        mass_p[i] = global_state[None].mass / MAX_PARTICLES
        if pos[i].norm() > 0.2:
            temperature[i] = 150.0 # Puff up the envelope
            vel[i] += (pos[i] / ti.max(pos[i].norm(), 0.001)) * 2.0
        else:
            temperature[i] = 300.0

@ti.kernel
def trigger_blue_supergiant():
    global_state[None].phase = 3
    global_state[None].mass = 15.0 * AstroConstants.M_sun
    for i in pos:
        mass_p[i] = global_state[None].mass / MAX_PARTICLES
        temperature[i] = 600.0 
        vel[i] -= (pos[i] / ti.max(pos[i].norm(), 0.001)) * 3.0 # Gravity crush

@ti.kernel
def trigger_wolfrayet():
    global_state[None].phase = 4
    for i in pos:
        if pos[i].norm() > 0.3:
            vel[i] += (pos[i] / ti.max(pos[i].norm(), 0.001)) * 5.0
            temperature[i] = 200.0 
        else:
            temperature[i] = 900.0 

@ti.kernel
def trigger_supernova_pulsar():
    global_state[None].phase = 5
    global_state[None].mass = 2.0 * AstroConstants.M_sun # Mass lost to explosion
    for i in pos:
        mass_p[i] = global_state[None].mass / MAX_PARTICLES
        if pos[i].norm() > 0.15:
            vel[i] += (pos[i] / ti.max(pos[i].norm(), 0.001)) * 25.0
            temperature[i] = 1500.0 
        else:
            temperature[i] = 2000.0 

@ti.kernel
def trigger_black_hole():
    global_state[None].phase = 6
    global_state[None].mass = 4.0 * AstroConstants.M_sun # Accreted matter
    for i in pos:
        mass_p[i] = global_state[None].mass / MAX_PARTICLES
        temperature[i] = 800.0 

@ti.kernel
def update_colors():
    phase = global_state[None].phase
    Rs = (2.0 * AstroConstants.G * global_state[None].mass) / (AstroConstants.c**2)
    pulse = (ti.math.sin(global_state[None].time * 50.0) + 1.0) * 0.5 
    
    for i in pos:
        r_norm = pos[i].norm()
        v_norm = vel[i].norm()
        
        if phase == 0: # Red Dwarf
            colors[i] = ti.Vector([0.8, 0.1, 0.05])
        elif phase == 1: # Main Sequence (Sun)
            t_norm = ti.math.clamp(temperature[i] / 150.0, 0.0, 1.0)
            colors[i] = ti.Vector([1.0, t_norm * 0.9 + 0.1, t_norm * 0.2])
        elif phase == 2: # Red Giant
            if r_norm < 0.2: colors[i] = ti.Vector([1.0, 0.8, 0.5])
            else: colors[i] = ti.Vector([0.9, 0.2, 0.05])
        elif phase == 3: # Blue Supergiant
            colors[i] = ti.Vector([0.2, 0.5, 1.0])
        elif phase == 4: # Wolf-Rayet
            if r_norm < 0.3: colors[i] = ti.Vector([1.0, 0.9, 0.6])
            else: colors[i] = ti.Vector([0.9, 0.1, 0.3])
        elif phase == 5: # Supernova / Pulsar
            if r_norm < 0.15:
                intensity = 0.5 + pulse * 0.5
                colors[i] = ti.Vector([0.1, 0.8 * intensity, 1.0 * intensity])
            else:
                colors[i] = ti.Vector([0.6, 0.2, 1.0]) 
        elif phase == 6: # Black Hole
            if r_norm <= Rs * 1.1: colors[i] = ti.Vector([0.0, 0.0, 0.0]) 
            else:
                speed = ti.math.clamp(v_norm / 20.0, 0.0, 1.0)
                colors[i] = ti.Vector([0.5 + speed * 0.5, 0.1 + speed * 0.7, 0.5 - speed * 0.3])

# ==============================================================================
# HOLLYWOOD EXPORTER
# ==============================================================================

def export_to_ply(frame_idx, pos_data, color_data, export_dir="export"):
    filename = os.path.join(export_dir, f"frame_{frame_idx:04d}.ply")
    color_data_int = np.clip(color_data * 255.0, 0, 255).astype(np.uint8)
    
    with open(filename, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pos_data)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for i in range(len(pos_data)):
            p, c = pos_data[i], color_data_int[i]
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n")

def run_headless_simulation():
    print(">>> MASTERPIECE SIMULATION INITIATED (32,768 Particles) <<<")
    print("WARNING: Due to extreme particle density, this may take 10-15 minutes to calculate.")
    
    export_dir = "export"
    os.makedirs(export_dir, exist_ok=True)
    
    # Initialize Telemetry CSV
    csv_file = open(os.path.join(export_dir, "telemetry.csv"), "w", newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Frame", "Phase_Name", "Mass_M_sun", "Status"])

    init_star()
    total_frames = 1000 # Extended to 41 seconds for the full epic journey
    physics_steps_per_frame = 3 
    
    phase_names = [
        "Phase 1: Red Dwarf (Forming)", "Phase 2: Main Sequence (Stable)", 
        "Phase 3: Red Giant (Expanding)", "Phase 4: Blue Supergiant (Accreting)", 
        "Phase 5: Wolf-Rayet (Shedding)", "Phase 6: Supernova & Pulsar", "Phase 7: Black Hole Singularity"
    ]
    
    for frame in range(total_frames):
        seq_time = frame * (DT * physics_steps_per_frame)
        
        # The Director's Timeline
        if seq_time > 3.0 and global_state[None].phase == 0: trigger_main_sequence()
        elif seq_time > 6.0 and global_state[None].phase == 1: trigger_red_giant()
        elif seq_time > 9.0 and global_state[None].phase == 2: trigger_blue_supergiant()
        elif seq_time > 12.0 and global_state[None].phase == 3: trigger_wolfrayet()
        elif seq_time > 15.0 and global_state[None].phase == 4: trigger_supernova_pulsar()
        elif seq_time > 20.0 and global_state[None].phase == 5: trigger_black_hole()

        for _ in range(physics_steps_per_frame):
            compute_physics()
            compute_forces()
            integrate_and_kinematics()
            
        update_colors()
        
        # Export Data
        pos_np = pos.to_numpy()
        colors_np = colors.to_numpy()
        export_to_ply(frame, pos_np, colors_np, export_dir)
        
        # Write Telemetry for Blender UI
        current_mass = global_state[None].mass / AstroConstants.M_sun
        phase_idx = global_state[None].phase
        status = "HYDROSTATIC" if phase_idx < 4 else "UNSTABLE" if phase_idx < 6 else "EVENT HORIZON"
        csv_writer.writerow([frame, phase_names[phase_idx], f"{current_mass:.2f} M_sun", status])
        
        if frame % 10 == 0:
            print(f"[{int((frame/total_frames)*100)}%] Rendered Frame {frame:04d} | {phase_names[phase_idx]}")

    csv_file.close()
    print(">>> SIMULATION COMPLETE. PROCEED TO BLENDER. <<<")

if __name__ == "__main__":
    run_headless_simulation()