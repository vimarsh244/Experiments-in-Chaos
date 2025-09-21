import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
import cupy as cp
import cv2
from numba import cuda, float32
import time
from tqdm import tqdm
import os

class ChuaFractalSimulator:
    def __init__(self, width=1024, height=1024, use_cuda=True):
        self.width = width
        self.height = height
        self.use_cuda = use_cuda and cp.cuda.is_available()
        
        # Chua circuit parameters (from paper)
        self.R1 = 10e3  # 10k ohm
        self.C1 = 10e-9  # 10 nF
        self.C2 = 100e-9  # 100 nF
        self.L = 20e-3  # 20 mH
        
        # Nonlinear resistor parameters
        self.m0 = -0.41e-3  # mA/V
        self.m1 = -0.76e-3  # mA/V
        self.Bp = 1.7  # V
        
        # Simulation parameters
        self.dt = 1e-5  # Time step
        self.max_time = 1000  # Maximum simulation time
        self.threshold = 10.0  # Threshold for detecting chaos
        
        # Fractal parameters
        self.max_iterations = int(self.max_time / self.dt)
        self.escape_iterations = np.zeros((height, width), dtype=np.int32)
        
        # Video recording
        self.video_writer = None
        self.frame_count = 0
        
    def chua_nonlinearity(self, v):
        """Piecewise-linear characteristic of nonlinear resistor"""
        if self.use_cuda:
            return self.m0 * v + 0.5 * (self.m1 - self.m0) * (cp.abs(v + self.Bp) - cp.abs(v - self.Bp))
        else:
            return self.m0 * v + 0.5 * (self.m1 - self.m0) * (np.abs(v + self.Bp) - np.abs(v - self.Bp))
    
    def single_chua_derivatives(self, state, R):
        """Derivatives for single Chua circuit"""
        v_C1, v_C2, i_L = state
        
        dv_C1 = (1/(R*self.C1)) * (v_C2 - v_C1) - (1/self.C1) * self.chua_nonlinearity(v_C1)
        dv_C2 = (1/(R*self.C2)) * (v_C1 - v_C2) + (1/self.C2) * i_L
        di_L = -(1/self.L) * v_C2 - (self.R1/self.L) * i_L
        
        return [dv_C1, dv_C2, di_L]
    
    def coupled_chua_derivatives(self, state, R, R_coupling):
        """Derivatives for coupled Chua circuits"""
        v_C1, v_C2, i_L1, v_C3, v_C4, i_L2 = state
        
        # Coupling term
        coupling = (1/R_coupling) * (v_C3 - v_C1)
        
        # Circuit 1
        dv_C1 = (1/(R*self.C1)) * (v_C2 - v_C1) - (1/self.C1) * self.chua_nonlinearity(v_C1) + (1/self.C1) * coupling
        dv_C2 = (1/(R*self.C2)) * (v_C1 - v_C2) + (1/self.C2) * i_L1
        di_L1 = -(1/self.L) * v_C2 - (self.R1/self.L) * i_L1
        
        # Circuit 2
        dv_C3 = (1/(R*self.C1)) * (v_C4 - v_C3) - (1/self.C1) * self.chua_nonlinearity(v_C3) - (1/self.C1) * coupling
        dv_C4 = (1/(R*self.C2)) * (v_C3 - v_C4) + (1/self.C2) * i_L2
        di_L2 = -(1/self.L) * v_C4 - (self.R1/self.L) * i_L2
        
        return [dv_C1, dv_C2, di_L1, dv_C3, dv_C4, di_L2]

    def runge_kutta4(self, state, derivatives_func, *args):
        """4th order Runge-Kutta integration"""
        k1 = derivatives_func(state, *args)
        
        if self.use_cuda:
            k1 = [cp.array(k) for k in k1]
            state_k2 = [state[i] + 0.5 * self.dt * k1[i] for i in range(len(state))]
        else:
            k1 = [np.array(k) for k in k1]
            state_k2 = [state[i] + 0.5 * self.dt * k1[i] for i in range(len(state))]
        
        k2 = derivatives_func(state_k2, *args)
        if self.use_cuda:
            k2 = [cp.array(k) for k in k2]
            state_k3 = [state[i] + 0.5 * self.dt * k2[i] for i in range(len(state))]
        else:
            k2 = [np.array(k) for k in k2]
            state_k3 = [state[i] + 0.5 * self.dt * k2[i] for i in range(len(state))]
        
        k3 = derivatives_func(state_k3, *args)
        if self.use_cuda:
            k3 = [cp.array(k) for k in k3]
            state_k4 = [state[i] + self.dt * k3[i] for i in range(len(state))]
        else:
            k3 = [np.array(k) for k in k3]
            state_k4 = [state[i] + self.dt * k3[i] for i in range(len(state))]
        
        k4 = derivatives_func(state_k4, *args)
        if self.use_cuda:
            k4 = [cp.array(k) for k in k4]
        else:
            k4 = [np.array(k) for k in k4]
        
        # Update state
        new_state = []
        for i in range(len(state)):
            new_state.append(state[i] + (self.dt/6) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]))
        
        return new_state

    def simulate_trajectory(self, initial_state, R_values, mode='single'):
        """Simulate single trajectory"""
        if mode == 'single':
            R = R_values[0] if isinstance(R_values, list) else R_values
            state = list(initial_state)
            trajectory = [state.copy()]
            
            for _ in range(self.max_iterations):
                state = self.runge_kutta4(state, self.single_chua_derivatives, R)
                trajectory.append(state.copy())
                
                # Check for escape/chaos
                if any(abs(x) > self.threshold for x in state):
                    return len(trajectory), trajectory
                    
            return self.max_iterations, trajectory
        
        elif mode == 'coupled':
            R, R_coupling = R_values
            state = list(initial_state)
            trajectory = [state.copy()]
            
            for _ in range(self.max_iterations):
                state = self.runge_kutta4(state, self.coupled_chua_derivatives, R, R_coupling)
                trajectory.append(state.copy())
                
                # Check for synchronization loss or escape
                if len(state) >= 6:
                    sync_error = abs(state[0] - state[3]) + abs(state[1] - state[4])
                    if sync_error > self.threshold or any(abs(x) > self.threshold for x in state):
                        return len(trajectory), trajectory
                        
            return self.max_iterations, trajectory

    def generate_fractal_cuda(self, param_range, initial_range, mode='single'):
        """Generate fractal using CUDA acceleration"""
        print("Generating fractal with CUDA acceleration...")
        
        # Create parameter meshes
        if mode == 'single':
            R_min, R_max = param_range
            R_vals = cp.linspace(R_min, R_max, self.width)
        else:
            (R_min, R_max), (Rc_min, Rc_max) = param_range
            R_vals = cp.linspace(R_min, R_max, self.width)
            Rc_vals = cp.linspace(Rc_min, Rc_max, self.height)
        
        # Initial condition ranges
        v_C1_range, v_C2_range = initial_range
        v_C1_vals = cp.linspace(v_C1_range[0], v_C1_range[1], self.height)
        v_C2_vals = cp.linspace(v_C2_range[0], v_C2_range[1], self.width)
        
        # Create result arrays
        escape_times = cp.zeros((self.height, self.width), dtype=cp.int32)
        
        # Process in batches to avoid memory issues
        batch_size = 64
        for i in tqdm(range(0, self.height, batch_size)):
            end_i = min(i + batch_size, self.height)
            for j in range(0, self.width, batch_size):
                end_j = min(j + batch_size, self.width)
                
                self._process_batch_cuda(escape_times, i, end_i, j, end_j, 
                                       R_vals, v_C1_vals, v_C2_vals, mode, param_range)
        
        return cp.asnumpy(escape_times)

    def _process_batch_cuda(self, escape_times, i_start, i_end, j_start, j_end, 
                          R_vals, v_C1_vals, v_C2_vals, mode, param_range):
        """Process batch of initial conditions"""
        for i in range(i_start, i_end):
            for j in range(j_start, j_end):
                if mode == 'single':
                    R = float(R_vals[j])
                    initial_state = [float(v_C1_vals[i]), float(v_C2_vals[j]), 0.0]
                    escape_time, _ = self.simulate_trajectory(initial_state, R, mode)
                else:
                    (R_min, R_max), (Rc_min, Rc_max) = param_range
                    R = R_min + (R_max - R_min) * j / self.width
                    R_coupling = Rc_min + (Rc_max - Rc_min) * i / self.height
                    initial_state = [float(v_C1_vals[i]), float(v_C2_vals[j]), 0.0,
                                   float(v_C1_vals[i]) + 0.1, float(v_C2_vals[j]) + 0.1, 0.0]
                    escape_time, _ = self.simulate_trajectory(initial_state, [R, R_coupling], mode)
                
                escape_times[i, j] = escape_time

    def generate_fractal_cpu(self, param_range, initial_range, mode='single'):
        """Generate fractal using CPU"""
        print("Generating fractal with CPU...")
        
        escape_times = np.zeros((self.height, self.width), dtype=np.int32)
        
        if mode == 'single':
            R_min, R_max = param_range
            v_C1_range, v_C2_range = initial_range
            
            for i in tqdm(range(self.height)):
                v_C1 = v_C1_range[0] + (v_C1_range[1] - v_C1_range[0]) * i / self.height
                for j in range(self.width):
                    R = R_min + (R_max - R_min) * j / self.width
                    v_C2 = v_C2_range[0] + (v_C2_range[1] - v_C2_range[0]) * j / self.width
                    
                    initial_state = [v_C1, v_C2, 0.0]
                    escape_time, _ = self.simulate_trajectory(initial_state, R, mode)
                    escape_times[i, j] = escape_time
        
        else:  # coupled mode
            (R_min, R_max), (Rc_min, Rc_max) = param_range
            v_C1_range, v_C2_range = initial_range
            
            for i in tqdm(range(self.height)):
                R_coupling = Rc_min + (Rc_max - Rc_min) * i / self.height
                v_C1 = v_C1_range[0] + (v_C1_range[1] - v_C1_range[0]) * i / self.height
                for j in range(self.width):
                    R = R_min + (R_max - R_min) * j / self.width
                    v_C2 = v_C2_range[0] + (v_C2_range[1] - v_C2_range[0]) * j / self.width
                    
                    initial_state = [v_C1, v_C2, 0.0, v_C1 + 0.1, v_C2 + 0.1, 0.0]
                    escape_time, _ = self.simulate_trajectory(initial_state, [R, R_coupling], mode)
                    escape_times[i, j] = escape_time
        
        return escape_times

    def create_fractal_image(self, escape_times, colormap='hot'):
        """Create fractal image from escape times"""
        # Normalize escape times
        normalized = np.log(escape_times + 1) / np.log(self.max_iterations + 1)
        
        # Create custom colormap
        if colormap == 'custom':
            colors = ['#000000', '#000080', '#0000FF', '#008000', '#FFFF00', '#FF8000', '#FF0000', '#FFFFFF']
            n_bins = 256
            cmap = LinearSegmentedColormap.from_list('chua', colors, N=n_bins)
        else:
            cmap = plt.cm.get_cmap(colormap)
        
        # Apply colormap
        colored = cmap(normalized)
        return (colored * 255).astype(np.uint8)

    def setup_video_recording(self, filename, fps=30):
        """Setup video recording"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(filename, fourcc, fps, (self.width, self.height))
        self.frame_count = 0

    def add_frame_to_video(self, image):
        """Add frame to video"""
        if self.video_writer is not None:
            # Convert RGB to BGR for OpenCV
            bgr_image = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
            self.video_writer.write(bgr_image)
            self.frame_count += 1

    def close_video_recording(self):
        """Close video recording"""
        if self.video_writer is not None:
            self.video_writer.release()
            print(f"Video saved with {self.frame_count} frames")

    def analyze_fractal_properties(self, escape_times):
        """Analyze fractal properties"""
        # Calculate fractal dimension using box counting
        def box_count(image, box_size):
            h, w = image.shape
            count = 0
            for i in range(0, h, box_size):
                for j in range(0, w, box_size):
                    box = image[i:i+box_size, j:j+box_size]
                    if np.any(box < self.max_iterations):
                        count += 1
            return count
        
        # Binary image of fractal boundary
        binary = (escape_times < self.max_iterations).astype(np.uint8)
        
        # Calculate box counting dimension
        sizes = [2**i for i in range(1, 8)]
        counts = [box_count(binary, size) for size in sizes]
        
        # Fit power law
        log_sizes = np.log(sizes)
        log_counts = np.log(counts)
        coeffs = np.polyfit(log_sizes, log_counts, 1)
        fractal_dimension = -coeffs[0]
        
        # Calculate other properties
        chaos_fraction = np.sum(escape_times < self.max_iterations) / (self.width * self.height)
        
        return {
            'fractal_dimension': fractal_dimension,
            'chaos_fraction': chaos_fraction,
            'mean_escape_time': np.mean(escape_times[escape_times < self.max_iterations]),
            'boundary_complexity': np.std(escape_times)
        }

    def create_zoom_sequence(self, center, zoom_factor, num_frames, param_range, initial_range, mode='single'):
        """Create zoom sequence for video"""
        if not os.path.exists('frames'):
            os.makedirs('frames')
        
        self.setup_video_recording('chua_fractal_zoom.mp4')
        
        for frame in tqdm(range(num_frames), desc="Generating zoom sequence"):
            # Calculate current zoom level
            current_zoom = zoom_factor ** frame
            
            # Adjust parameter ranges for zoom
            if mode == 'single':
                R_min, R_max = param_range
                center_R = center[0]
                width_R = (R_max - R_min) / current_zoom
                new_param_range = (center_R - width_R/2, center_R + width_R/2)
            else:
                (R_min, R_max), (Rc_min, Rc_max) = param_range
                center_R, center_Rc = center
                width_R = (R_max - R_min) / current_zoom
                width_Rc = (Rc_max - Rc_min) / current_zoom
                new_param_range = ((center_R - width_R/2, center_R + width_R/2),
                                 (center_Rc - width_Rc/2, center_Rc + width_Rc/2))
            
            # Generate fractal for current zoom
            if self.use_cuda:
                escape_times = self.generate_fractal_cuda(new_param_range, initial_range, mode)
            else:
                escape_times = self.generate_fractal_cpu(new_param_range, initial_range, mode)
            
            # Create image
            fractal_image = self.create_fractal_image(escape_times, 'custom')
            
            # Save frame
            frame_path = f'frames/frame_{frame:04d}.png'
            plt.imsave(frame_path, fractal_image)
            
            # Add to video
            self.add_frame_to_video(fractal_image)
        
        self.close_video_recording()

def main():
    # Create simulator
    sim = ChuaFractalSimulator(width=1024, height=1024, use_cuda=True)
    
    print("Chua Circuit Fractal Generator")
    print("=" * 50)
    
    # Choose simulation mode
    mode = input("Enter mode (single/coupled) [single]: ").strip().lower()
    if not mode:
        mode = 'single'
    
    if mode == 'single':
        # Single circuit fractal
        # Parameter range for R (resistance)
        param_range = (1.73e3, 1.77e3)  # From paper
        # Initial condition ranges
        initial_range = [(-3, 3), (-3, 3)]  # v_C1, v_C2 ranges
        
        print("Generating single Chua circuit fractal...")
        
    else:
        # Coupled circuits fractal
        param_range = ((1.6e3, 1.8e3), (9e3, 13e3))  # R, R_coupling ranges
        initial_range = [(-3, 3), (-3, 3)]  # v_C1, v_C2 ranges
        
        print("Generating coupled Chua circuits fractal...")
    
    # Generate fractal
    start_time = time.time()
    if sim.use_cuda:
        escape_times = sim.generate_fractal_cuda(param_range, initial_range, mode)
    else:
        escape_times = sim.generate_fractal_cpu(param_range, initial_range, mode)
    
    generation_time = time.time() - start_time
    print(f"Fractal generation completed in {generation_time:.2f} seconds")
    
    # Create and display fractal image
    fractal_image = sim.create_fractal_image(escape_times, 'custom')
    
    # Analyze properties
    properties = sim.analyze_fractal_properties(escape_times)
    print("\nFractal Properties:")
    print(f"Fractal Dimension: {properties['fractal_dimension']:.3f}")
    print(f"Chaos Fraction: {properties['chaos_fraction']:.3f}")
    print(f"Mean Escape Time: {properties['mean_escape_time']:.1f}")
    print(f"Boundary Complexity: {properties['boundary_complexity']:.1f}")
    
    # Display fractal
    plt.figure(figsize=(12, 12))
    plt.imshow(fractal_image, origin='lower')
    if mode == 'single':
        plt.xlabel('Resistance R (Ω)')
        plt.ylabel('Initial v_C1 (V)')
        plt.title('Chua Circuit Fractal - Chaotic Regions')
    else:
        plt.xlabel('Resistance R (Ω)')
        plt.ylabel('Coupling Resistance R_c (Ω)')
        plt.title('Coupled Chua Circuits Fractal - Synchronization Regions')
    
    plt.colorbar(label='Escape Time (log scale)')
    plt.tight_layout()
    
    # Save image
    plt.savefig('chua_fractal.png', dpi=300, bbox_inches='tight')
    print("Fractal image saved as 'chua_fractal.png'")
    
    # Ask if user wants to create zoom video
    create_video = input("\nCreate zoom video? (y/n) [n]: ").strip().lower()
    if create_video == 'y':
        if mode == 'single':
            center = (1.75e3,)  # Center point for zoom
        else:
            center = (1.7e3, 11e3)  # Center point for zoom
            
        print("Generating zoom sequence...")
        sim.create_zoom_sequence(center, 1.1, 100, param_range, initial_range, mode)
        print("Zoom video saved as 'chua_fractal_zoom.mp4'")
    
    plt.show()

if __name__ == "__main__":
    main()