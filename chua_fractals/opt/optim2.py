import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb
from matplotlib import cm
import time
from tqdm import tqdm
import os
from numba import jit, prange
import cv2

# Module-level Numba implementations (avoid referencing the class inside nopython code)
@jit(nopython=True)
def chua_nonlinearity_numba(x):
    """Chua diode characteristic function (numba-compatible)"""
    return 0.5 * (-1.143 * (np.abs(x + 1) - np.abs(x - 1)) - 0.714 * x)


@jit(nopython=True)
def chua_derivatives_numba(state, alpha, beta):
    """Chua circuit derivatives - normalized form (numba-compatible)"""
    x = state[0]
    y = state[1]
    z = state[2]
    dx = alpha * (y - x - chua_nonlinearity_numba(x))
    dy = x - y + z
    dz = -beta * y
    arr = np.empty(3, dtype=np.float64)
    arr[0] = dx
    arr[1] = dy
    arr[2] = dz
    return arr


@jit(nopython=True)
def detect_period_numba(trajectory, start_idx, tolerance):
    """Detect periodic behavior (numba-compatible)"""
    if trajectory.shape[0] < start_idx + 100:
        return 0

    for period in range(1, 33):
        is_periodic = True
        check_points = min(50, trajectory.shape[0] - start_idx - period)

        for i in range(check_points):
            idx1 = start_idx + i
            idx2 = start_idx + i + period

            if idx2 >= trajectory.shape[0]:
                break

            diff = 0.0
            for k in range(3):
                d = trajectory[idx1, k] - trajectory[idx2, k]
                diff += d * d
            diff = np.sqrt(diff)

            if diff > tolerance:
                is_periodic = False
                break

        if is_periodic:
            return period

    return 0


@jit(nopython=True)
def simulate_single_trajectory_numba(x0, y0, alpha, beta, dt, max_iter, escape_threshold, 
                                     period_check_start, tolerance):
    """Simulate single trajectory with early stopping (numba-compatible)"""
    state = np.empty(3, dtype=np.float64)
    state[0] = x0
    state[1] = y0
    state[2] = 0.0

    trajectory = np.zeros((max_iter, 3), dtype=np.float64)

    for i in range(max_iter):
        trajectory[i, 0] = state[0]
        trajectory[i, 1] = state[1]
        trajectory[i, 2] = state[2]

        # Check for escape (chaos indicator)
        norm2 = state[0]*state[0] + state[1]*state[1] + state[2]*state[2]
        if np.sqrt(norm2) > escape_threshold:
            return i, 0

        # RK4 integration
        k1 = chua_derivatives_numba(state, alpha, beta)
        tmp = np.empty(3, dtype=np.float64)
        for k in range(3):
            tmp[k] = state[k] + dt * k1[k] / 2.0
        k2 = chua_derivatives_numba(tmp, alpha, beta)
        for k in range(3):
            tmp[k] = state[k] + dt * k2[k] / 2.0
        k3 = chua_derivatives_numba(tmp, alpha, beta)
        for k in range(3):
            tmp[k] = state[k] + dt * k3[k]
        k4 = chua_derivatives_numba(tmp, alpha, beta)

        for k in range(3):
            state[k] = state[k] + dt * (k1[k] + 2.0*k2[k] + 2.0*k3[k] + k4[k]) / 6.0

        if i > period_check_start and i % 50 == 0:
            period = detect_period_numba(trajectory[:i+1], period_check_start, tolerance)
            if period > 0:
                return max_iter, period

    period = detect_period_numba(trajectory, period_check_start, tolerance)
    return max_iter, period


@jit(nopython=True, parallel=True)
def generate_fractal_numba_impl(width, height, x_range, y_range, param_range, 
                                dt, max_iter, escape_threshold, period_check_start, tolerance):
    """Generate fractal using Numba parallel processing (module-level)"""
    escape_times = np.zeros((height, width), dtype=np.int32)
    periods = np.zeros((height, width), dtype=np.int32)

    x_min = x_range[0]
    x_max = x_range[1]
    y_min = y_range[0]
    y_max = y_range[1]
    alpha_min = param_range[0]
    alpha_max = param_range[1]

    for i in prange(height):
        for j in prange(width):
            x0 = x_min + (x_max - x_min) * j / width
            y0 = y_min + (y_max - y_min) * (height - 1 - i) / height
            alpha = alpha_min + (alpha_max - alpha_min) * j / width

            escape_time, period = simulate_single_trajectory_numba(
                x0, y0, alpha, 28.58, dt, max_iter, escape_threshold, period_check_start, tolerance)

            escape_times[i, j] = escape_time
            periods[i, j] = period

    return escape_times, periods


class ChuaFractalSimulator:
    def __init__(self, width=512, height=512):
        self.width = width
        self.height = height
        
        # Chua circuit parameters (normalized for stability)
        self.alpha = 15.6  # C2/C1 * R
        self.beta = 28.58  # L/(R^2 * C2)
        self.m0 = -1.143
        self.m1 = -0.714
        
        # Simulation parameters - much shorter for speed
        self.dt = 0.01
        self.max_iterations = 1000  # Reduced from 100000
        self.escape_threshold = 50.0  # Threshold for chaos detection
        
        # For period detection
        self.period_check_start = 500
        self.tolerance = 0.1
        
    def chua_nonlinearity(self, x):
        """Chua diode characteristic function"""
        return chua_nonlinearity_numba(x)

    def chua_derivatives(self, state, alpha, beta):
        """Chua circuit derivatives - normalized form"""
        return chua_derivatives_numba(state, alpha, beta)

    def detect_period(self, trajectory, start_idx, tolerance):
        """Detect periodic behavior"""
        return detect_period_numba(trajectory, start_idx, tolerance)

    def simulate_single_trajectory(self, x0, y0, alpha, beta, dt, max_iter, escape_threshold, 
                                 period_check_start, tolerance):
        """Simulate single trajectory with early stopping"""
        return simulate_single_trajectory_numba(x0, y0, alpha, beta, dt, max_iter, escape_threshold, 
                                     period_check_start, tolerance)

    def generate_fractal_numba(self, width, height, x_range, y_range, param_range, 
                              dt, max_iter, escape_threshold, period_check_start, tolerance):
        """Generate fractal using Numba parallel processing"""
        return generate_fractal_numba_impl(width, height, x_range, y_range, param_range, 
                                dt, max_iter, escape_threshold, period_check_start, tolerance)

    def generate_bifurcation_fractal(self, alpha_range=(8.0, 18.0), x_range=(-3, 3), y_range=(-3, 3)):
        """Generate bifurcation diagram style fractal"""
        print(f"Generating fractal: {self.width}x{self.height} resolution")
        print(f"Alpha range: {alpha_range}, Initial conditions: x∈{x_range}, y∈{y_range}")
        
        start_time = time.time()
        
        escape_times, periods = self.generate_fractal_numba(
            self.width, self.height, x_range, y_range, alpha_range,
            self.dt, self.max_iterations, self.escape_threshold,
            self.period_check_start, self.tolerance
        )
        
        generation_time = time.time() - start_time
        print(f"Generation completed in {generation_time:.2f} seconds")
        
        return escape_times, periods

    def create_fractal_image(self, escape_times, periods, style='period', cmap='turbo', n_levels=1024, period_max=64):
        """Create fractal image with different visualization styles
        - style='escape': continuous high-res colormap over escape time
        - style='period': continuous HSV mapping by period (more distinct hues)
        - style='hybrid': periodic points colored by period hue; chaotic by escape-time colormap
        Params:
          cmap: name of matplotlib colormap (e.g., 'turbo', 'viridis', 'plasma')
          n_levels: colormap resolution
          period_max: max period treated distinctly for hue mapping
        """
        h, w = self.height, self.width

        if style == 'escape':
            # High-resolution continuous colormap on escape time
            normalized = np.log(escape_times.astype(np.float64) + 1.0) / np.log(self.max_iterations + 1.0)
            normalized = np.clip(normalized, 0.0, 1.0)
            cmap_obj = cm.get_cmap(cmap, n_levels)
            image = cmap_obj(normalized)[..., :3]  # drop alpha

        elif style == 'period':
            # Continuous HSV mapping by period (log-scaled), chaotic in black
            p = periods.astype(np.float64)
            mask_p = p > 0
            hue = np.zeros_like(p)
            denom = np.log2(period_max)
            # avoid div by zero
            if denom <= 0:
                denom = 1.0
            hue[mask_p] = np.log2(np.minimum(p[mask_p], period_max)) / denom  # 0..1
            sat = np.full_like(hue, 0.85)
            val = np.full_like(hue, 1.0)
            hsv = np.stack([hue, sat, val], axis=-1)
            rgb = hsv_to_rgb(hsv)
            rgb[~mask_p] = 0.0  # chaotic -> black
            image = rgb

        elif style == 'hybrid':
            # Periodic by HSV, chaotic by escape-time colormap for rich gradients
            p = periods.astype(np.float64)
            mask_p = p > 0

            # Periodic colors (HSV)
            hue = np.zeros_like(p)
            denom = np.log2(period_max)
            if denom <= 0:
                denom = 1.0
            hue[mask_p] = np.log2(np.minimum(p[mask_p], period_max)) / denom
            sat = np.full_like(hue, 0.9)
            val = np.full_like(hue, 1.0)
            hsv = np.stack([hue, sat, val], axis=-1)
            rgb_periodic = hsv_to_rgb(hsv)

            # Chaotic colors (escape-time colormap)
            normalized = np.log(escape_times.astype(np.float64) + 1.0) / np.log(self.max_iterations + 1.0)
            normalized = np.clip(normalized, 0.0, 1.0)
            cmap_obj = cm.get_cmap(cmap, n_levels)
            rgb_escape = cmap_obj(normalized)[..., :3]

            image = np.zeros((h, w, 3), dtype=np.float64)
            image[mask_p] = rgb_periodic[mask_p]
            image[~mask_p] = rgb_escape[~mask_p]

        else:
            # Fallback to previous simple scheme (but with smoother colormap)
            normalized = np.log(escape_times.astype(np.float64) + 1.0) / np.log(self.max_iterations + 1.0)
            normalized = np.clip(normalized, 0.0, 1.0)
            cmap_obj = cm.get_cmap(cmap, n_levels)
            image = cmap_obj(normalized)[..., :3]

        return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)

    def analyze_fractal_properties(self, escape_times, periods):
        """Analyze fractal and dynamical properties"""
        total_points = self.width * self.height
        
        # Count different behaviors
        chaotic_count = np.sum(periods == 0)
        periodic_counts = {}
        
        unique_periods = np.unique(periods)
        for period in unique_periods:
            if period > 0:
                periodic_counts[period] = np.sum(periods == period)
        
        # Calculate fractal properties
        chaos_fraction = chaotic_count / total_points
        
        # Find period-doubling sequence
        period_sequence = []
        for p in [1, 2, 4, 8, 16, 32]:
            if p in periodic_counts:
                period_sequence.append((p, periodic_counts[p] / total_points))
        
        return {
            'chaos_fraction': chaos_fraction,
            'periodic_counts': periodic_counts,
            'period_sequence': period_sequence,
            'total_chaotic': chaotic_count,
            'mean_escape_time': np.mean(escape_times[periods == 0]) if chaotic_count > 0 else 0
        }

    def create_zoom_sequence(self, center_alpha, center_x, zoom_factor, num_frames, 
                           initial_range_alpha, initial_range_x):
        """Create zoom animation"""
        print(f"Creating zoom sequence: {num_frames} frames")
        
        if not os.path.exists('frames'):
            os.makedirs('frames')
        
        frames = []
        
        for frame in tqdm(range(num_frames), desc="Generating frames"):
            current_zoom = zoom_factor ** frame
            
            # Calculate zoomed ranges
            alpha_width = (initial_range_alpha[1] - initial_range_alpha[0]) / current_zoom
            x_width = (initial_range_x[1] - initial_range_x[0]) / current_zoom
            
            alpha_range = (center_alpha - alpha_width/2, center_alpha + alpha_width/2)
            x_range = (center_x - x_width/2, center_x + x_width/2)
            y_range = (-2, 2)  # Keep y range fixed
            
            # Generate fractal
            escape_times, periods = self.generate_bifurcation_fractal(alpha_range, x_range, y_range)
            fractal_image = self.create_fractal_image(escape_times, periods, 'hybrid')
            
            frames.append(fractal_image)
            
            # Save frame
            plt.imsave(f'frames/frame_{frame:04d}.png', fractal_image)
        
        # Create video
        self.create_video_from_frames('chua_fractal_zoom.mp4', frames)
        
        return frames
    
    def create_video_from_frames(self, filename, frames, fps=10):
        """Create video from frame list"""
        if len(frames) == 0:
            return
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(filename, fourcc, fps, (self.width, self.height))
        
        for frame in frames:
            # Convert RGB to BGR for OpenCV
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(bgr_frame)
        
        out.release()
        print(f"Video saved: {filename}")

def main():
    # Quick test with smaller resolution first
    print("Chua Circuit Fractal Generator")
    print("=" * 40)
    
    # Start with small resolution for testing
    resolution = input("Enter resolution (small/medium/large) [small]: ").strip().lower()
    if resolution == 'large':
        sim = ChuaFractalSimulator(width=1024, height=1024)
    elif resolution == 'medium':
        sim = ChuaFractalSimulator(width=512, height=512)
    else:
        sim = ChuaFractalSimulator(width=256, height=256)
    
    print(f"Using resolution: {sim.width}x{sim.height}")
    
    # Generate bifurcation fractal
    print("\nGenerating Chua circuit bifurcation fractal...")
    start_time = time.time()
    
    # Parameter ranges - alpha controls bifurcations
    alpha_range = (10.0, 16.0)  # Bifurcation parameter range
    x_range = (-2, 2)           # Initial x range
    y_range = (-2, 2)           # Initial y range
    
    escape_times, periods = sim.generate_bifurcation_fractal(alpha_range, x_range, y_range)
    
    total_time = time.time() - start_time
    print(f"Total generation time: {total_time:.2f} seconds")
    
    # Analyze properties
    properties = sim.analyze_fractal_properties(escape_times, periods)
    print(f"\nFractal Analysis:")
    print(f"Chaos fraction: {properties['chaos_fraction']:.3f}")
    print(f"Total chaotic points: {properties['total_chaotic']}")
    print(f"Period sequence found:")
    for period, fraction in properties['period_sequence']:
        print(f"  Period-{period}: {fraction:.3f} ({int(fraction * sim.width * sim.height)} points)")
    
    # Create different visualizations
    styles = ['period', 'escape', 'hybrid']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, style in enumerate(styles):
        fractal_image = sim.create_fractal_image(escape_times, periods, style)
        axes[idx].imshow(fractal_image, origin='lower', interpolation='bilinear')
        axes[idx].set_title(f'{style.capitalize()} View')
        axes[idx].set_xlabel('Alpha (bifurcation parameter)')
        axes[idx].set_ylabel('Initial x value')

    plt.tight_layout()
    plt.savefig('chua_fractal_analysis.png', dpi=200, bbox_inches='tight')
    
    # Create main fractal image
    main_image = sim.create_fractal_image(escape_times, periods, 'hybrid')
    
    plt.figure(figsize=(10, 10))
    plt.imshow(main_image, origin='lower', extent=[alpha_range[0], alpha_range[1], 
                                                  y_range[0], y_range[1]],
               interpolation='bilinear')
    plt.xlabel('Alpha (Bifurcation Parameter)')
    plt.ylabel('Initial y value')
    plt.title('Chua Circuit Fractal - Period-Doubling Route to Chaos')
    plt.colorbar(label='Dynamics Type')
    plt.savefig('chua_main_fractal.png', dpi=300, bbox_inches='tight')
    
    print(f"\nImages saved:")
    print("- chua_fractal_analysis.png (comparison of visualization styles)")  
    print("- chua_main_fractal.png (main fractal)")
    
    # Ask about zoom video
    create_video = input(f"\nCreate zoom video? (y/n) [n]: ").strip().lower()
    if create_video == 'y':
        center_alpha = 13.0  # Interesting bifurcation region
        center_x = 0.0
        zoom_factor = 1.05
        num_frames = 50
        
        frames = sim.create_zoom_sequence(center_alpha, center_x, zoom_factor, num_frames,
                                        alpha_range, x_range)
        print("Zoom video created: chua_fractal_zoom.mp4")
    
    plt.show()

if __name__ == "__main__":
    main()